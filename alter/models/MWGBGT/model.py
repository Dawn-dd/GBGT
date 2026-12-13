"""Shared GBGT encoder and permutation-invariant structure-aware fusion."""
import torch
import math
from torch import nn
from omegaconf import OmegaConf
from .backbone.GBGT import BrainNetworkBallTransformer
from .windows import pearson, masked_pearson, window_bounds


def make_config(nodes, classes):
    return OmegaConf.create({"dataset": {"node_sz": nodes, "num_classes": classes}, "model": {
        "name": "BrainNetworkBallTransformer", "sizes": [nodes, min(100, nodes)],
        "pooling": [False, True], "pos_encoding": "granular", "pos_embed_dim": 32,
        "granular_walk_length": 8, "use_granular": True, "use_dynamic_granules": True,
        "granule_cache_path": "", "dyn_use_timeseries": True, "dyn_method": "spectral",
        "dyn_homogeneity_threshold": .7, "dyn_max_split_depth": 3,
        "dyn_min_granule_size": 5, "dyn_corr_threshold": .3, "max_granules": 30,
        "use_lim_dual_attention": True, "use_cross_attention": True,
        "lim_nhead": math.gcd(4, nodes+8), "lim_dropout": .1, "orthogonal": True, "freeze_center": True,
        "project_assignment": True, "dim_reduction_dim": 32, "head_dropout": .3,
        "pooling_strategy": "granule_aware", "pooling_output_dim": 128,
        "use_granule_reg": False, "use_multi_pe": False}})


@torch.no_grad()
def structure_features(membership, corr, valid_nodes=None):
    """Signed off-diagonal Pearson homogeneity; padding excluded from all stats."""
    expected = torch.ones_like(membership.sum(-2)) if valid_nodes is None else valid_nodes
    if not torch.all((membership == 0) | (membership == 1)) or not torch.all(membership.sum(-2) == expected):
        raise ValueError("Every ROI must belong to exactly one hard granule")
    sizes = membership.sum(-1)
    valid = sizes > 0
    count = valid.sum(-1)
    # Sum ordered within-ball pairs, removing the diagonal; halves cancel in eta.
    pairs = sizes * (sizes - 1)
    total = torch.einsum("bgn,bnm,bgm->bg", membership, corr, membership) - sizes
    homogeneity = torch.where(pairs > 0, total / pairs.clamp_min(1), torch.ones_like(total))
    denom = pairs.sum(-1)
    eta = torch.where(denom > 0, total.sum(-1) / denom.clamp_min(1), torch.ones_like(denom))
    mean = sizes.sum(-1) / count.clamp_min(1)
    variance = ((sizes - mean[:, None]).square() * valid).sum(-1) / count.clamp_min(1)
    cv = variance.sqrt() / mean.clamp_min(1e-8)
    nodes = expected.sum(-1).clamp_min(1)
    q = torch.stack([count / nodes, eta, cv], -1)
    q = q * (count > 0).unsqueeze(-1)
    return q, sizes, homogeneity


class StructureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(3))
        self.register_buffer("scale", torch.ones(3))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, training_q):
        q = training_q.reshape(-1, 3)
        if not len(q) or not torch.isfinite(q).all():
            raise ValueError("Invalid training structure features")
        self.mean.copy_(q.mean(0))
        std = q.std(0, unbiased=False)
        self.scale.copy_(torch.where(std < 1e-6, torch.ones_like(std), std))
        self.fitted.fill_(True)

    def forward(self, q):
        if not self.fitted:
            raise RuntimeError("Fit structure scaler on training subjects first")
        return (q-self.mean)/self.scale


class GranuleAwareFusion(nn.Module):
    def __init__(self, dimension, mode="structure", count=3, features=(0, 1, 2)):
        super().__init__()
        if mode not in ("structure", "attention", "mean", "max", "concat"):
            raise ValueError("Unknown fusion mode")
        self.mode, self.features = mode, tuple(features)
        if not self.features or any(i not in (0, 1, 2) for i in self.features):
            raise ValueError("Structure indices must be selected from 0,1,2")
        if mode in ("structure", "attention"):
            self.z_map = nn.Linear(dimension, dimension)
            self.score = nn.Linear(dimension, 1, bias=False)
        if mode == "structure":
            self.q_map = nn.Linear(len(features), dimension, bias=False)
        if mode == "concat":
            self.project = nn.Linear(count * dimension, dimension)

    def forward(self, z, q, valid=None):
        if valid is None:
            valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        z = z * valid.unsqueeze(-1)
        if self.mode == "max":
            result = z.masked_fill(~valid.unsqueeze(-1), -torch.inf).max(1).values
            return torch.where(valid.any(1, keepdim=True), result, torch.zeros_like(result)), None
        if self.mode == "concat":
            return self.project(z.flatten(1)) * valid.any(1, keepdim=True), None
        if self.mode == "mean":
            weights = valid.to(z.dtype) / valid.sum(1, keepdim=True).clamp_min(1)
        else:
            hidden = self.z_map(z)
            if self.mode == "structure":
                hidden = hidden + self.q_map(q[..., list(self.features)])
            scores = self.score(hidden.tanh()).squeeze(-1).masked_fill(~valid, -1e9)
            weights = scores.softmax(1) * valid
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        return (weights[..., None] * z).sum(1), weights


class MWGBGT(nn.Module):
    def __init__(self, config, fusion="structure", ratio=.5, count=3,
                 fixed_granules=False, full_series=False, structure_indices=(0, 1, 2)):
        super().__init__()
        m = config.model
        self.preparation_device = m.get('preparation_device', 'cpu')
        self.encoder_batch_size = int(m.get('encoder_batch_size', 16))
        if self.encoder_batch_size < 1:
            raise ValueError('encoder_batch_size must be positive')
        self.constant_roi_policy = m.get("constant_roi_policy", "mask")
        if self.constant_roi_policy not in ("mask", "error"):
            raise ValueError("constant_roi_policy must be mask or error")
        if list(m.pooling) != [False, True] or m.pooling_strategy != "granule_aware":
            raise ValueError("Use two-stage GBGT with final granule-aware pooling")
        if not m.use_dynamic_granules or not m.use_granular or m.max_granules < 2**m.dyn_max_split_depth:
            raise ValueError("Require dynamic granules and enough slots for every leaf")
        if m.pos_encoding not in ("granular", "rrwp", "identity"):
            raise ValueError("Invalid positional encoding (granule is not granular)")
        width = config.dataset.node_sz + (m.granular_walk_length if m.pos_encoding == "granular" and not m.use_multi_pe else m.pos_embed_dim)
        if width % m.lim_nhead:
            raise ValueError("ROI + positional feature width must be divisible by the attention head count")
        if any(m.get(k, False) for k in ("use_soft_granules", "use_task_adaptive_granule_refinement", "dyn_use_dual_view", "use_granule_reg")):
            raise ValueError("This experiment uses hard time-series granules without extra objectives")
        self.encoder = BrainNetworkBallTransformer(config)
        # Keep the existing classifier and infer its actual input dimension.
        self.classifier = self.encoder.fc
        first_linear = next(x for x in self.classifier.modules() if isinstance(x, nn.Linear))
        dimension = first_linear.in_features
        self.feature_dimension = dimension
        # Inspired by BrainHGT's normalized community representations. Normalize
        # each window independently, never across subjects or time windows.
        self.window_norm = (nn.LayerNorm(dimension) if m.get('window_layer_norm', False)
                            else nn.Identity())
        self.encoder.fc = nn.Identity()
        self.full_series, self.fixed_granules = full_series, fixed_granules
        self.ratio, self.count = (1., 1) if full_series else (ratio, count)
        self.scaler = StructureScaler()
        self.fusion = GranuleAwareFusion(dimension, "mean" if full_series else fusion,
                                         self.count, structure_indices)

    @torch.no_grad()
    def prepare(self, series):
        # Ragged sequences are processed individually: no padding or truncation.
        device = next(self.parameters()).device if self.preparation_device == 'model' else torch.device(self.preparation_device)
        records = []
        constructor = self.encoder.dynamic_constructor.constructor
        def graph(ts):
            if self.constant_roi_policy == "error":
                corr = pearson(ts)
                return corr, torch.ones(ts.shape[:2], device=device, dtype=torch.bool)
            return masked_pearson(ts)

        def partition(ts, corr, valid):
            indices = valid[0].nonzero(as_tuple=True)[0]
            if not len(indices):
                return ts.new_zeros((1, 1, ts.shape[1]))
            compact, _ = constructor(corr[:, indices][:, :, indices], time_series=ts[:, indices])
            mask = ts.new_zeros((1, compact.shape[1], ts.shape[1]))
            mask[:, :, indices] = compact
            return mask

        for raw in series:
            ts = torch.as_tensor(raw, dtype=torch.float32, device=device).unsqueeze(0)
            fixed = partition(ts, *graph(ts)) if self.fixed_granules else None
            bounds = window_bounds(ts.shape[-1], self.ratio, self.count)
            windows = []
            for start, end in bounds:
                view = ts[..., start:end]
                corr, valid = graph(view)
                mask = fixed * valid.unsqueeze(1) if fixed is not None else partition(view, corr, valid)
                active = mask.sum(-1)[0] > 0
                if active.any():
                    mask = mask[:, active]
                q, sizes, homogeneity = structure_features(mask, corr, valid)
                windows.append({"ts": view, "corr": corr, "mask": mask, "sizes": sizes,
                                "valid_nodes": valid,
                                "q": q, "homogeneity": homogeneity, "bounds": (start, end)})
            records.append(windows)
        return records

    def forward_prepared_sequential(self, records):
        outputs, penalties, all_q = [], [], []
        for windows in records:
            features, losses, qs = [], [], []
            for w in windows:
                if not w["valid_nodes"].any():
                    features.append(w["corr"].new_zeros((1, self.feature_dimension)))
                    qs.append(w["q"])
                    losses.append(w["corr"].new_zeros(()))
                    continue
                out = self.encoder(w["ts"], w["corr"], corr_matrix=w["corr"],
                    return_features=True, cache_granules=False, supplied_granules=(w["mask"], w["sizes"]),
                    valid_nodes=w["valid_nodes"])
                features.append(out["graph_features"])
                qs.append(w["q"])
                terms = [layer.loss(a[a.sum(-1) > 0].unsqueeze(0)) for layer, a in zip(self.encoder.attention_list, out["assignments"])
                         if a is not None and layer.is_pooling_enabled()]
                losses.append(torch.stack(terms).sum() if terms else features[-1].sum()*0)
            outputs.append(torch.stack(features, 1))
            all_q.append(torch.stack(qs, 1))
            penalties.append(torch.stack(losses).mean())
        z, q = torch.cat(outputs), torch.cat(all_q)
        normalized = self.scaler(q) if self.fusion.mode == "structure" else q
        window_valid = torch.stack([torch.stack([w["valid_nodes"].any() for w in r]) for r in records])
        z = self.window_norm(z) * window_valid.unsqueeze(-1)
        fused, weights = self.fusion(z, normalized, window_valid)
        return {"logits": self.classifier(fused), "weights": weights, "q": q,
                "window_valid": window_valid,
                "valid_roi_counts": torch.stack([torch.stack([w["valid_nodes"].sum() for w in r]) for r in records]),
                "window_features": z, "pooling_loss": torch.stack(penalties).mean()}

    def forward(self, series):
        return self.forward_prepared(self.prepare(series))

    def forward_prepared(self, records):
        """Batch compatible windows; keep DEC targets separate for each window."""
        device = next(self.parameters()).device
        if not records or any(len(r) != self.count for r in records):
            raise ValueError('Expected a nonempty batch with the configured window count')
        flat = [w for r in records for w in r]
        groups = {}
        features = [None] * len(flat)
        losses = [None] * len(flat)
        for i, w in enumerate(flat):
            valid = tuple(w['valid_nodes'][0].detach().cpu().tolist())
            if not any(valid):
                features[i] = next(self.parameters()).new_zeros((1, self.feature_dimension))
                losses[i] = features[i].sum()
                continue
            key = (valid, w['mask'].shape[1], w['ts'].shape[-1])
            groups.setdefault(key, []).append(i)
        for indices in groups.values():
            for start in range(0, len(indices), self.encoder_batch_size):
                chosen = indices[start:start+self.encoder_batch_size]
                packed = {k: torch.cat([flat[i][k] for i in chosen]).to(device)
                          for k in ('ts', 'corr', 'mask', 'sizes', 'valid_nodes')}
                out = self.encoder(packed['ts'], packed['corr'], corr_matrix=packed['corr'],
                                   return_features=True, cache_granules=False,
                                   supplied_granules=(packed['mask'], packed['sizes']),
                                   valid_nodes=packed['valid_nodes'])
                for row, index in enumerate(chosen):
                    features[index] = out['graph_features'][row:row+1]
                    terms = []
                    for layer, assignment in zip(self.encoder.attention_list, out['assignments']):
                        if assignment is not None and layer.is_pooling_enabled():
                            a = assignment[row]
                            terms.append(layer.loss(a[a.sum(-1) > 0].unsqueeze(0)))
                    losses[index] = torch.stack(terms).sum() if terms else features[index].sum()*0
        z = torch.cat(features).reshape(len(records), self.count, -1)
        q = torch.cat([w['q'] for w in flat]).reshape(len(records), self.count, 3).to(device)
        valid_counts = torch.cat([w['valid_nodes'].sum(-1) for w in flat]).reshape(len(records), self.count).to(device)
        z = self.window_norm(z) * (valid_counts > 0).unsqueeze(-1)
        normalized = self.scaler(q) if self.fusion.mode == 'structure' else q
        fused, weights = self.fusion(z, normalized, valid_counts > 0)
        return {'logits': self.classifier(fused), 'weights': weights, 'q': q,
                'window_valid': valid_counts > 0, 'valid_roi_counts': valid_counts,
                'window_features': z, 'pooling_loss': torch.stack(losses).mean()}
