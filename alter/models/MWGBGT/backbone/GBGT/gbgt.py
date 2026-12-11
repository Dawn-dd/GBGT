import os
import logging

logger = logging.getLogger(__name__)
import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer
from .ptdec import DEC
from typing import List, Optional, Tuple
from .components import InterpretableTransformerEncoder
from omegaconf import DictConfig
from ..base import BaseModel
from .granular_brain import GranularPositionalEncoding, build_granule_tensors
import torch.nn.functional as F
from .lim_granular_transformer import GranularBGABlock
from .cross_granular_transformer import CrossGranularBGABlock
from .granule_aware_pooling import HybridPooling
from .granule_hyper_interaction import CrossGranularHighOrderInteraction
from .task_adaptive_granule_refinement import TaskAdaptiveGranuleRefinement


def add_full_rrwp(data, walk_length, edge_threshold=0.3):
    pes = []
    for ids in range(data.shape[0]):
        dt = data[ids].squeeze()
        pe = add_every_rrwp(dt, walk_length, edge_threshold=edge_threshold)
        pes.append(pe)
    return torch.stack(pes)


def add_every_rrwp(data,
                  walk_length=8,
                  add_identity=True,
                  edge_threshold=0.3,
                  **kwargs):

    device = data.device
    edge_index = torch.column_stack(torch.where(data > edge_threshold)).T.contiguous()
    num_nodes = data.shape[0]
    edge_weight = data[edge_index[0], edge_index[1]]
    adj = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes))
    adj = adj.to_dense()

    deg_inv = 1.0 / adj.sum(dim=1)
    deg_inv[deg_inv == float('inf')] = 0
    adj = adj * deg_inv.view(-1, 1)

    pe_list = []
    if add_identity:
        pe_list.append(torch.eye(num_nodes, dtype=torch.float, device=device))

    out = adj
    pe_list.append(out)

    for j in range(len(pe_list), walk_length):
        out = out @ adj
        pe_list.append(out)

    pe = torch.stack(pe_list, dim=-1)
    abs_pe = pe.diagonal().transpose(0, 1)
    return abs_pe


class ResidualMLPHead(nn.Module):
    """Residual MLP classifier head with LayerNorm and Dropout."""

    def __init__(self, input_dim, hidden_dims, num_classes, dropout=0.3):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.projections = nn.ModuleList()
        prev = input_dim
        for h in hidden_dims:
            self.blocks.append(nn.Sequential(
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.LeakyReLU(),
                nn.Dropout(dropout),
            ))
            # Projection for residual when dimensions change
            if prev != h:
                self.projections.append(nn.Linear(prev, h))
            else:
                self.projections.append(None)
            prev = h
        self.output = nn.Linear(prev, num_classes)

    def forward(self, x):
        for block, proj in zip(self.blocks, self.projections):
            h = block(x)
            if proj is not None:
                x = h + proj(x)
            else:
                x = h + x
            x = h
        return self.output(x)


class TransPoolingEncoder(nn.Module):
    def __init__(self, input_feature_size, input_node_num, hidden_size, output_node_num,
                 pooling=True, orthogonal=True, freeze_center=False, project_assignment=True):
        super().__init__()

        possible_heads = [8, 4, 2, 1]
        nhead = 1
        for h in possible_heads:
            if input_feature_size % h == 0:
                nhead = h
                break

        self.transformer = InterpretableTransformerEncoder(
            d_model=input_feature_size,
            nhead=nhead,
            dim_feedforward=hidden_size,
            batch_first=True
        )

        self.pooling = pooling
        if pooling:
            encoder_hidden_size = 32
            self.encoder = nn.Sequential(
                nn.Linear(input_feature_size * input_node_num, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, input_feature_size * input_node_num),
            )
            self.dec = DEC(
                cluster_number=output_node_num,
                hidden_dimension=input_feature_size,
                encoder=self.encoder,
                orthogonal=orthogonal,
                freeze_center=freeze_center,
                project_assignment=project_assignment
            )

    def is_pooling_enabled(self):
        return self.pooling

    def forward(self, x):
        x = self.transformer(x)
        if self.pooling:
            x, assignment = self.dec(x)
            return x, assignment
        return x, None

    def get_attention_weights(self):
        return self.transformer.get_attention_weights()

    def loss(self, assignment):
        return self.dec.loss(assignment)


class BrainNetworkBallTransformer(BaseModel):

    def __init__(self, config: DictConfig):
        super().__init__()

        self.attention_list = nn.ModuleList()
        forward_dim = config.dataset.node_sz

        self.pos_encoding = config.model.pos_encoding
        self.pos_embed_dim = config.model.pos_embed_dim

        # Less is More config
        self.use_lim_dual_attention = getattr(config.model, "use_lim_dual_attention", False)

        # Granular config
        self.use_granular = getattr(config.model, "use_granular", False)
        granule_path_cfg = getattr(config.model, "granule_cache_path", "")
        self.use_dynamic_granules = getattr(config.model, "use_dynamic_granules", False)

        self.granule_cache = None
        self.granule_sample_ids = None

        if self.use_granular:
            if self.use_dynamic_granules:
                # Dynamic GPU-native granule construction (no precomputed file needed)
                from .dynamic_granule_constructor import DynamicGranuleConstructor, CachedDynamicGranuleConstructor
                base_constructor = DynamicGranuleConstructor(
                    homogeneity_threshold=getattr(config.model, "dyn_homogeneity_threshold", 0.7),
                    max_split_depth=getattr(config.model, "dyn_max_split_depth", 3),
                    min_granule_size=getattr(config.model, "dyn_min_granule_size", 5),
                    corr_threshold=getattr(config.model, "dyn_corr_threshold", 0.3),
                    max_granules=getattr(config.model, "max_granules", 50),
                    method=getattr(config.model, "dyn_method", "spectral"),
                    use_dual_view=getattr(config.model, "dyn_use_dual_view", False),
                    fusion_alpha=getattr(config.model, "dyn_fusion_alpha", 0.7),
                )
                self.dynamic_constructor = CachedDynamicGranuleConstructor(
                    base_constructor,
                    cache_on_gpu=getattr(config.model, "dyn_cache_on_gpu", True),
                )
                self.dyn_use_timeseries = getattr(config.model, "dyn_use_timeseries", True)
                self.dyn_use_dual_view = getattr(config.model, "dyn_use_dual_view", False)
                logger.debug(f"Dynamic granule construction enabled (method={base_constructor.method}, ts_homogeneity={self.dyn_use_timeseries}).")
                if self.dyn_use_dual_view:
                    logger.debug("Dynamic dual-view granule construction enabled")
                    logger.debug(f"fusion alpha = {base_constructor.fusion_alpha}")
            else:
                # Load precomputed granules from file
                granule_path = granule_path_cfg
                if not granule_path:
                    raise ValueError("Granular is enabled (use_granular=True) but granule_cache_path is empty and use_dynamic_granules is False.")

                if os.path.exists(granule_path):
                    logger.debug(f"Loading precomputed granules from: {granule_path}")
                    import numpy as np
                    granule_data = np.load(granule_path, allow_pickle=True).item()

                    if isinstance(granule_data, dict) and 'granules' in granule_data:
                        self.granule_cache = granule_data['granules']
                        self.granule_sample_ids = granule_data['sample_ids']
                        if self.use_lim_dual_attention:
                            logger.debug("LiM dual granular attention is enabled.")
                    else:
                        self.granule_cache = granule_data
                        self.granule_sample_ids = list(range(len(granule_data)))
                else:
                    raise FileNotFoundError(f"Granule file not found: {granule_path}")

            self.granular_pe = GranularPositionalEncoding(
                max_walk_length=getattr(config.model, "granular_walk_length", 8)
            )

        # === Multi-PE fusion (Step 4) ===
        self.use_multi_pe = getattr(config.model, "use_multi_pe", False)
        granular_walk_length = getattr(config.model, "granular_walk_length", 8)

        if self.use_multi_pe:
            # All three PEs are computed and fused
            self.node_identity = nn.Parameter(
                torch.zeros(config.dataset.node_sz, config.model.pos_embed_dim),
                requires_grad=True
            )
            nn.init.kaiming_normal_(self.node_identity)

            pe_total_dim = config.model.pos_embed_dim + config.model.pos_embed_dim + granular_walk_length
            self.pe_fusion = nn.Sequential(
                nn.Linear(pe_total_dim, config.model.pos_embed_dim),
                nn.LayerNorm(config.model.pos_embed_dim),
                nn.LeakyReLU(),
            )
            forward_dim = config.dataset.node_sz + config.model.pos_embed_dim
        else:
            # Original single-PE logic
            if self.pos_encoding == 'identity':
                self.node_identity = nn.Parameter(
                    torch.zeros(config.dataset.node_sz, config.model.pos_embed_dim),
                    requires_grad=True
                )
                forward_dim = config.dataset.node_sz + config.model.pos_embed_dim
                nn.init.kaiming_normal_(self.node_identity)

            if self.pos_encoding == 'rrwp':
                forward_dim = config.dataset.node_sz + config.model.pos_embed_dim

            if self.pos_encoding == 'granular':
                forward_dim = config.dataset.node_sz + granular_walk_length

        sizes = config.model.sizes
        sizes[0] = config.dataset.node_sz
        in_sizes = [config.dataset.node_sz] + sizes[:-1]
        do_pooling = config.model.pooling
        self.do_pooling = do_pooling

        # Feature flags for new improvements
        use_pma = getattr(config.model, "use_pma", False)
        use_sparse_attention = getattr(config.model, "use_sparse_attention", False)
        sparse_neighbor_threshold = getattr(config.model, "sparse_neighbor_threshold", 0.3)
        use_cross_attention = getattr(config.model, "use_cross_attention", False)

        # Build Transformer layers
        for index, size in enumerate(sizes):
            if self.use_lim_dual_attention and self.use_granular:
                BlockClass = CrossGranularBGABlock if use_cross_attention else GranularBGABlock
                block_kwargs = dict(
                    input_feature_size=forward_dim,
                    input_node_num=in_sizes[index],
                    hidden_size=1024,
                    encoder_hidden=getattr(config.model, "dec_hidden_size", 32),
                    output_node_num=size,
                    pooling=do_pooling[index],
                    nhead=getattr(config.model, "lim_nhead", 4),
                    dropout=getattr(config.model, "lim_dropout", 0.1),
                    orthogonal=config.model.orthogonal,
                    freeze_center=config.model.freeze_center,
                    project_assignment=config.model.project_assignment,
                    use_sparse_attention=use_sparse_attention,
                    sparse_neighbor_threshold=sparse_neighbor_threshold,
                )
                if not use_cross_attention:
                    block_kwargs['use_pma'] = use_pma
                self.attention_list.append(BlockClass(**block_kwargs))

            else:
                self.attention_list.append(
                    TransPoolingEncoder(
                        input_feature_size=forward_dim,
                        input_node_num=in_sizes[index],
                        hidden_size=1024,
                        output_node_num=size,
                        pooling=do_pooling[index],
                        orthogonal=config.model.orthogonal,
                        freeze_center=config.model.freeze_center,
                        project_assignment=config.model.project_assignment
                    )
                )

        # === Step 2: Configurable dimension reduction ===
        dim_reduction_dim = getattr(config.model, "dim_reduction_dim", 8)
        head_dropout = getattr(config.model, "head_dropout", 0.0)

        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, dim_reduction_dim),
            nn.LayerNorm(dim_reduction_dim),
            nn.LeakyReLU(),
            nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity(),
        )

        self.use_task_adaptive_granule_refinement = getattr(
            config.model, "use_task_adaptive_granule_refinement", False
        )
        if self.use_task_adaptive_granule_refinement:
            self.granule_refiner = TaskAdaptiveGranuleRefinement(
                dim=dim_reduction_dim,
                prior_strength=getattr(config.model, "granule_refine_prior_strength", 1.0),
                mix_ratio=getattr(config.model, "granule_refine_mix_ratio", 0.5),
                dropout=getattr(config.model, "granule_refine_dropout", 0.1),
            )
            self._task_adaptive_refine_logged = False
            logger.debug("Task-adaptive granule refinement enabled")

        self.use_granule_hyper_interaction = getattr(config.model, "use_granule_hyper_interaction", False)
        if self.use_granule_hyper_interaction:
            self.granule_hyper_interaction = CrossGranularHighOrderInteraction(
                dim=dim_reduction_dim,
                num_heads=getattr(config.model, "granule_hyper_num_heads", 4),
                dropout=getattr(config.model, "granule_hyper_dropout", 0.1),
                init_gamma=getattr(config.model, "granule_hyper_init_gamma", 0.1),
            )
            self._granule_hyper_logged = False
            logger.debug("Cross-granular high-order interaction enabled")

        self.num_classes = getattr(config.dataset, 'num_classes', 2)

        # === Step 3: Graph-level pooling strategy ===
        self.pooling_strategy = getattr(config.model, "pooling_strategy", "flatten")
        # Options: "flatten", "mean", "max", "sum", "attention", "granule_aware", "dual_stream", "dual_scale_gated", "disease_token"

        if self.pooling_strategy == "flatten":
            # Original flatten pooling
            fc_input_dim = dim_reduction_dim * sizes[-1]
        elif self.pooling_strategy in ["mean", "max", "sum"]:
            # Global pooling: mean/max/sum over nodes
            fc_input_dim = dim_reduction_dim
        elif self.pooling_strategy == "attention":
            # Attention-based pooling
            self.attn_pooling = nn.Linear(dim_reduction_dim, 1)
            fc_input_dim = dim_reduction_dim
        elif self.pooling_strategy in ["granule_aware", "dual_stream", "dual_scale_gated", "disease_token"]:
            # NEW: Granule-aware hierarchical pooling
            pooling_output_dim = getattr(config.model, "pooling_output_dim", 128)
            self.granule_pooling = HybridPooling(
                node_dim=dim_reduction_dim,
                output_dim=pooling_output_dim,
                pooling_type=self.pooling_strategy,
                dropout=head_dropout
            )
            fc_input_dim = pooling_output_dim
        else:
            raise ValueError(f"Unknown pooling_strategy: {self.pooling_strategy}")

        # === Step 4: Optional residual classifier head ===
        use_residual_head = getattr(config.model, "use_residual_head", False)

        if use_residual_head:
            self.fc = ResidualMLPHead(
                input_dim=fc_input_dim,
                hidden_dims=[256, 256, 32],
                num_classes=self.num_classes,
                dropout=head_dropout,
            )
        else:
            classifier_hidden = int(getattr(config.model, "classifier_hidden_size", 256))
            classifier_dropout = float(getattr(config.model, "classifier_dropout", 0.0))
            if classifier_hidden < 1 or not 0 <= classifier_dropout < 1:
                raise ValueError("Invalid classifier width or dropout")
            self.fc = nn.Sequential(
                nn.Linear(fc_input_dim, classifier_hidden),
                nn.LeakyReLU(),
                nn.Linear(classifier_hidden, 32),
                nn.LeakyReLU(),
                nn.Linear(32, self.num_classes)
            )
            # Preserve the original layer names and checkpoint layout by default.
            if classifier_dropout > 0:
                self.fc = nn.Sequential(
                    self.fc[0], self.fc[1], nn.Dropout(classifier_dropout),
                    self.fc[2], self.fc[3], nn.Dropout(classifier_dropout), self.fc[4],
                )

        # === Step 5: Granule-aware regularization ===
        self.use_granule_reg = getattr(config.model, "use_granule_reg", False)
        self.intra_loss_weight = getattr(config.model, "intra_loss_weight", 0.01)
        self.inter_loss_weight = getattr(config.model, "inter_loss_weight", 0.01)
        self._aux_losses = {}

        # === Step 8: Differentiable granule refinement ===
        self.use_soft_granules = getattr(config.model, "use_soft_granules", False)
        if self.use_soft_granules:
            from .soft_granule_assignment import SoftGranuleAssignment
            self.soft_assignment = SoftGranuleAssignment(
                num_nodes=config.dataset.node_sz,
                max_granules=getattr(config.model, "max_granules", 30),
                hidden_dim=getattr(config.model, "soft_granule_hidden", 64),
                tau_init=getattr(config.model, "gumbel_tau_init", 1.0),
            )
            self.granule_reg_weight = getattr(config.model, "granule_reg_weight", 0.1)

    @staticmethod
    def _project_granule_mask_after_pooling(granule_mask, assignment):
        """
        Project an original-node granule mask through DEC soft assignments.

        granule_mask: (B, M, N_old)
        assignment: (B, N_old, N_pooled)

        Returns:
            projected_mask: (B, M, N_pooled)
            projected_counts: (B, M)
        """
        projected_mask = torch.bmm(granule_mask.to(dtype=assignment.dtype), assignment)
        projected_counts = projected_mask.sum(dim=-1)
        return projected_mask, projected_counts

    def _get_granules_for_batch(self, sample_ids: torch.Tensor, num_nodes: int) -> list:
        if (not self.use_granular) or (self.granule_cache is None):
            return [[list(range(num_nodes))] for _ in range(sample_ids.shape[0])]

        batch_granules = []
        for sid in sample_ids.tolist():
            g = self.granule_cache.get(sid, [list(range(num_nodes))])

            valid = True
            for gran in g:
                if len(gran) == 0:
                    continue
                if max(gran) >= num_nodes or min(gran) < 0:
                    valid = False
                    break
            if not valid:
                g = [list(range(num_nodes))]
            batch_granules.append(g)
        return batch_granules

    def forward(self, time_series: torch.Tensor,
                node_feature: torch.Tensor,
                corr_matrix: torch.Tensor = None,
                sample_ids: torch.Tensor = None,
                return_features: bool = False,
                cache_granules: bool = True,
                supplied_granules=None, valid_nodes=None):

        bz, num_nodes, _ = node_feature.shape
        device = node_feature.device

        pe_corr_matrix = corr_matrix
        if corr_matrix is None:
            corr_matrix = node_feature

        # ===== 1. Build granule tensors =====
        granule_mask = None
        granule_counts = None
        current_granules_batch = []

        if self.use_granular:
            if sample_ids is None:
                sample_ids = torch.arange(bz, device=device)

            if supplied_granules is not None:
                granule_mask, granule_counts = supplied_granules
            elif self.use_dynamic_granules:
                # Dynamic GPU-native construction
                # Ensure time_series is (B, N, T): N should match corr_matrix dim
                ts_input = None
                if (self.dyn_use_timeseries or self.dyn_use_dual_view) and time_series is not None:
                    if time_series.shape[1] == num_nodes:
                        ts_input = time_series  # already (B, N, T)
                    else:
                        ts_input = time_series.transpose(1, 2)  # (B, T, N) -> (B, N, T)
                if cache_granules:
                    granule_mask, granule_counts = self.dynamic_constructor(
                        corr_matrix, sample_ids, time_series=ts_input, fc_profile=corr_matrix
                    )
                else:
                    # Augmented views must construct their own partitions. A cache
                    # keyed only by subject ID would silently reuse the other view.
                    granule_mask, granule_counts = self.dynamic_constructor.constructor(
                        corr_matrix, time_series=ts_input, fc_profile=corr_matrix
                    )
            else:
                # Precomputed granules from file
                current_granules_batch = self._get_granules_for_batch(sample_ids.cpu(), num_nodes)
                granule_mask, granule_counts = build_granule_tensors(
                    current_granules_batch, bz, num_nodes, device
                )

            # Differentiable refinement: override hard mask with soft assignment
            if self.use_soft_granules:
                soft_mask = self.soft_assignment(node_feature, granule_mask)  # (B, max_M, N)
                granule_mask = soft_mask
                granule_counts = soft_mask.sum(dim=-1)  # (B, max_M)

        # ===== 2. Positional encoding =====
        if self.use_multi_pe:
            pe_parts = []
            # Identity PE
            pe_parts.append(self.node_identity.expand(bz, -1, -1))
            # RRWP PE
            pe_parts.append(add_full_rrwp(node_feature, self.pos_embed_dim))
            # Granular PE
            if self.use_granular and granule_mask is not None:
                pe_parts.append(self.granular_pe(
                    node_feature, current_granules_batch, pe_corr_matrix,
                    granule_mask=granule_mask, granule_counts=granule_counts
                ))
            else:
                granular_walk_length = self.granular_pe.max_walk_length if hasattr(self, 'granular_pe') else 8
                pe_parts.append(torch.zeros(bz, num_nodes, granular_walk_length, device=device))
            pe_cat = torch.cat(pe_parts, dim=-1)
            pos_emb = self.pe_fusion(pe_cat)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)
        else:
            # Original single-PE logic
            if self.pos_encoding == 'identity':
                pos_emb = self.node_identity.expand(bz, *self.node_identity.shape)
                node_feature = torch.cat([node_feature, pos_emb], dim=-1)
            elif self.pos_encoding == 'rrwp':
                pos_emb = add_full_rrwp(node_feature, self.pos_embed_dim)
                node_feature = torch.cat([node_feature, pos_emb], dim=-1)
            elif self.pos_encoding == 'granular' and self.use_granular:
                pos_emb = self.granular_pe(
                    node_feature, current_granules_batch, pe_corr_matrix,
                    granule_mask=granule_mask, granule_counts=granule_counts
                )
                node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        # Save pre-encoder features for granule regularization
        node_feature_pre_enc = node_feature

        assignments = []
        last_pool_assignment = None

        # ===== 3. Encoder layers =====
        for atten in self.attention_list:
            if valid_nodes is not None and not valid_nodes.all():
                # MWGBGT encodes one window at a time. Remove invalid tokens from
                # attention, then pad zeros for the fixed-size DEC encoder.
                if not valid_nodes.any() or not torch.equal(valid_nodes, valid_nodes[:1].expand_as(valid_nodes)):
                    raise ValueError("Masked batch requires identical nonempty validity patterns")
                indices = valid_nodes[0].nonzero(as_tuple=True)[0]
                compact = node_feature[:, indices]
                if isinstance(atten, (GranularBGABlock, CrossGranularBGABlock)):
                    compact = atten.layer(compact, granule_mask[:, :, indices], granule_counts,
                                          corr_matrix[:, indices][:, :, indices])
                else:
                    compact = atten.transformer(compact)
                padded = torch.zeros_like(node_feature)
                padded[:, indices] = compact
                assignment = None
                if atten.is_pooling_enabled():
                    node_feature, assignment = atten.dec(padded, valid_nodes=valid_nodes)
                    valid_nodes = None
                else:
                    node_feature = padded
            elif isinstance(atten, (GranularBGABlock, CrossGranularBGABlock)):
                if granule_mask is not None:
                    node_feature, assignment = atten(
                        node_feature, granule_mask, granule_counts, corr_matrix
                    )
                else:
                    # Fallback: create trivial mask (single granule with all nodes)
                    trivial_mask = torch.ones(bz, 1, num_nodes, device=device)
                    trivial_counts = torch.full((bz, 1), float(num_nodes), device=device)
                    node_feature, assignment = atten(
                        node_feature, trivial_mask, trivial_counts, corr_matrix
                    )
            else:
                node_feature, assignment = atten(node_feature)
            if assignment is not None:
                last_pool_assignment = assignment
            assignments.append(assignment)

        # ===== 4. Granule-aware regularization (Step 5) =====
        self._aux_losses = {}
        if self.use_granule_reg and granule_mask is not None:
            from .granule_losses import intra_granule_consistency_loss, inter_granule_separation_loss
            self._aux_losses['intra'] = intra_granule_consistency_loss(
                node_feature_pre_enc, granule_mask, granule_counts
            )
            self._aux_losses['inter'] = inter_granule_separation_loss(
                node_feature_pre_enc, granule_mask, granule_counts
            )

        # ===== 5. Output layers =====
        node_feature = self.dim_reduction(node_feature)  # (B, N, dim_reduction_dim)

        # Graph-level pooling
        if self.pooling_strategy == "flatten":
            # Flatten pooling: concatenate all node features
            graph_feature = node_feature.reshape((bz, -1))  # (B, N*dim_reduction_dim)
            pooling_weights = None
        elif self.pooling_strategy == "mean":
            # Global average pooling
            graph_feature = node_feature.mean(dim=1)  # (B, dim_reduction_dim)
            pooling_weights = None
        elif self.pooling_strategy == "max":
            # Global max pooling
            graph_feature = node_feature.max(dim=1)[0]  # (B, dim_reduction_dim)
            pooling_weights = None
        elif self.pooling_strategy == "sum":
            # Global sum pooling
            graph_feature = node_feature.sum(dim=1)  # (B, dim_reduction_dim)
            pooling_weights = None
        elif self.pooling_strategy == "attention":
            # Attention-based pooling
            attn_weights = self.attn_pooling(node_feature)  # (B, N, 1)
            attn_weights = F.softmax(attn_weights, dim=1)  # (B, N, 1)
            graph_feature = (node_feature * attn_weights).sum(dim=1)  # (B, dim_reduction_dim)
            pooling_weights = attn_weights
        elif self.pooling_strategy in ["granule_aware", "dual_stream", "dual_scale_gated", "disease_token"]:
            # NEW: Granule-aware hierarchical pooling
            # If DEC pooling changed node count, project the original granule mask
            # through the pooling assignment so final readout can stay granule-aware.
            current_num_nodes = node_feature.shape[1]
            original_granule_mask_shape = None if granule_mask is None else tuple(granule_mask.shape)
            granule_mask_last_dim = None if granule_mask is None else granule_mask.shape[-1]
            final_mask_is_valid = granule_mask is not None and current_num_nodes == num_nodes
            projected_mask = None
            projected_counts = None
            can_project_mask = (
                granule_mask is not None
                and last_pool_assignment is not None
                and granule_mask.shape[-1] == last_pool_assignment.shape[1]
                and current_num_nodes == last_pool_assignment.shape[2]
            )
            if (not final_mask_is_valid) and can_project_mask:
                projected_mask, projected_counts = self._project_granule_mask_after_pooling(
                    granule_mask, last_pool_assignment
                )
            current_granule_mask = None
            current_granule_counts = None
            if projected_mask is not None:
                current_granule_mask = projected_mask
                current_granule_counts = projected_counts
            elif final_mask_is_valid:
                current_granule_mask = granule_mask
                current_granule_counts = granule_counts
            logger.debug(f"final node_feature shape: {tuple(node_feature.shape)}")
            logger.debug(f"original granule_mask shape: {original_granule_mask_shape}")
            logger.debug(f"current node number: {current_num_nodes}")
            logger.debug(f"granule_mask last dim: {granule_mask_last_dim}")
            logger.debug(
                "final HybridPooling granule_mask: "
                f"{'valid mask' if final_mask_is_valid else ('projected mask' if projected_mask is not None else 'None')}"
            )
            if projected_mask is not None:
                logger.debug(f"Final readout uses projected granule_mask: {tuple(projected_mask.shape)}")
            elif granule_mask is not None and current_num_nodes != granule_mask.shape[-1]:
                logger.debug("Final readout granule_mask disabled due to node number mismatch")
            elif final_mask_is_valid:
                logger.debug("Final readout uses original granule_mask")

            if self.use_granule_hyper_interaction:
                if current_granule_mask is None:
                    logger.warning("High-order interaction skipped because no aligned granule_mask is available")
                elif node_feature.shape[1] != current_granule_mask.shape[-1]:
                    raise ValueError(
                        "High-order interaction requires node_feature.shape[1] to match "
                        "current_granule_mask.shape[-1], "
                        f"got {node_feature.shape[1]} and {current_granule_mask.shape[-1]}."
                    )
                else:
                    if not self._granule_hyper_logged:
                        logger.debug(f"High-order interaction node_feature shape: {tuple(node_feature.shape)}")
                        logger.debug(f"High-order interaction granule_mask shape: {tuple(current_granule_mask.shape)}")
                        self._granule_hyper_logged = True
                    node_feature = self.granule_hyper_interaction(node_feature, current_granule_mask)

            if self.use_task_adaptive_granule_refinement and current_granule_mask is not None:
                if node_feature.shape[1] != current_granule_mask.shape[-1]:
                    raise ValueError(
                        "Task-adaptive granule refinement requires node_feature.shape[1] "
                        "to match current_granule_mask.shape[-1], "
                        f"got {node_feature.shape[1]} and {current_granule_mask.shape[-1]}."
                    )
                if not self._task_adaptive_refine_logged:
                    logger.debug(f"projected granule_mask shape: {tuple(current_granule_mask.shape)}")
                current_granule_mask = self.granule_refiner(node_feature, current_granule_mask)
                current_granule_counts = current_granule_mask.sum(dim=-1)
                if not self._task_adaptive_refine_logged:
                    logger.debug("Final readout uses refined granule_mask")
                    self._task_adaptive_refine_logged = True

            if current_granule_mask is not None:
                graph_feature, pooling_weights = self.granule_pooling(
                    node_feature, current_granule_mask, current_granule_counts
                )
            elif current_num_nodes != num_nodes:
                # Node count changed due to DEC pooling and no assignment is available.
                graph_feature, pooling_weights = self.granule_pooling(
                    node_feature, granule_mask=None, granule_counts=None
                )
            else:
                # Node count unchanged, can use original granule structure
                graph_feature, pooling_weights = self.granule_pooling(
                    node_feature, granule_mask, granule_counts
                )

        out = self.fc(graph_feature)

        if return_features:
            if self.pooling_strategy not in ["granule_aware", "dual_stream", "dual_scale_gated", "disease_token"]:
                raise ValueError("return_features requires a granule-aware readout")
            if current_granule_mask is None or granule_mask is None:
                raise ValueError("Granule features require aligned membership after pooling")
            tokens = torch.bmm(current_granule_mask, node_feature)
            tokens = tokens / current_granule_counts.unsqueeze(-1).clamp_min(1e-8)
            return {
                "logits": out,
                "graph_features": graph_feature,
                "granule_features": tokens,
                "granule_membership": granule_mask,
                "assignments": assignments,
                "granule_weights": pooling_weights,
            }
        return out, assignments

    def get_attention_weights(self):
        return [atten.get_attention_weights() for atten in self.attention_list]

    def get_cluster_centers(self) -> torch.Tensor:
        for atten in self.attention_list:
            if atten.is_pooling_enabled() and hasattr(atten, "dec"):
                return atten.dec.get_cluster_centers()
        return None

    def loss(self, assignments):
        """
        Compute KL loss + auxiliary granule losses.
        """
        decs = [m for m in self.attention_list if m.is_pooling_enabled()]
        pairs = [
            (dec, assign) for dec, assign in zip(decs, assignments)
            if assign is not None
        ]

        device = next(self.parameters()).device

        if not pairs:
            loss_all = torch.tensor(0.0, device=device)
        else:
            loss_all = None
            for dec, assign in pairs:
                cur_loss = dec.loss(assign)
                if loss_all is None:
                    loss_all = cur_loss
                else:
                    loss_all += cur_loss

        # Auxiliary granule losses (Step 5)
        if self._aux_losses:
            if self._aux_losses.get('intra') is not None:
                loss_all = loss_all + self.intra_loss_weight * self._aux_losses['intra']
            if self._aux_losses.get('inter') is not None:
                loss_all = loss_all + self.inter_loss_weight * self._aux_losses['inter']

        # Soft granule regularization (Step 8)
        if self.use_soft_granules and hasattr(self, 'soft_assignment'):
            loss_all = loss_all + self.granule_reg_weight * self.soft_assignment.granule_reg_loss()

        return loss_all

    def anneal_tau(self, epoch: int, total_epochs: int = 200, min_tau: float = 0.1):
        """Anneal Gumbel-Softmax temperature for soft granule assignment."""
        if self.use_soft_granules and hasattr(self, 'soft_assignment'):
            self.soft_assignment.anneal_tau(epoch, total_epochs, min_tau)
