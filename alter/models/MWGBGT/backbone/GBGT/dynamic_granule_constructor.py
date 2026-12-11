"""
Dynamic GPU-native granule construction.

Two algorithms available (selected via `method` parameter):
- "spectral": Fiedler vector bisection (global optimal cut)
- "bfs": Degree-based center selection + multi-source BFS (matches precomputed method)

Both use time-series Pearson correlation as homogeneity stopping criterion when available.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class DynamicGranuleConstructor(nn.Module):
    """
    GPU-native dynamic granule construction.
    Supports spectral bisection and BFS partitioning.
    """

    def __init__(self,
                 homogeneity_threshold: float = 0.7,
                 max_split_depth: int = 3,
                 min_granule_size: int = 5,
                 corr_threshold: float = 0.3,
                 max_granules: int = 50,
                 method: str = "spectral",
                 use_dual_view: bool = False,
                 fusion_alpha: float = 0.7):
        super().__init__()
        self.homogeneity_threshold = homogeneity_threshold
        self.max_split_depth = max_split_depth
        self.min_granule_size = min_granule_size
        self.corr_threshold = corr_threshold
        self.max_granules = max_granules
        self.method = method  # "spectral" or "bfs"
        self.use_dual_view = use_dual_view
        self.fusion_alpha = float(max(0.0, min(1.0, fusion_alpha)))
        self._dual_view_shape_logged = False

    # ==================== Similarity ====================

    @torch.no_grad()
    def _pearson_similarity(self, features: torch.Tensor) -> torch.Tensor:
        """Compute ROI-by-ROI Pearson similarity from row-wise features."""
        if features.dim() != 2:
            raise ValueError(f"Expected a 2D tensor, got shape {tuple(features.shape)}")

        features = torch.nan_to_num(features.float(), nan=0.0, posinf=0.0, neginf=0.0)
        centered = features - features.mean(dim=1, keepdim=True)
        normed = centered / (centered.norm(dim=1, keepdim=True) + 1e-8)
        similarity = normed @ normed.t()
        similarity = torch.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)
        similarity = 0.5 * (similarity + similarity.t())
        similarity.fill_diagonal_(1.0)
        return similarity

    @torch.no_grad()
    def _build_dual_view_similarity(self, corr_matrix: torch.Tensor,
                                    time_series: torch.Tensor,
                                    fc_profile: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Fuse time-series and functional-connectivity-profile similarities."""
        if time_series is None:
            return torch.nan_to_num(corr_matrix.float(), nan=0.0, posinf=0.0, neginf=0.0)

        if fc_profile is None:
            fc_profile = corr_matrix

        S_ts = self._pearson_similarity(time_series)
        S_fc = self._pearson_similarity(fc_profile)
        S_fused = self.fusion_alpha * S_ts + (1.0 - self.fusion_alpha) * S_fc
        S_fused = torch.nan_to_num(S_fused, nan=0.0, posinf=0.0, neginf=0.0)
        S_fused = 0.5 * (S_fused + S_fused.t())
        S_fused.fill_diagonal_(1.0)

        if not self._dual_view_shape_logged:
            print(f"S_ts shape: {tuple(S_ts.shape)}")
            print(f"S_fc shape: {tuple(S_fc.shape)}")
            print(f"S_fused shape: {tuple(S_fused.shape)}")
            self._dual_view_shape_logged = True

        return S_fused

    # ==================== Homogeneity ====================

    @torch.no_grad()
    def compute_homogeneity(self, corr_sub: torch.Tensor) -> float:
        """Fallback: homogeneity from correlation submatrix."""
        K = corr_sub.shape[0]
        if K <= 1:
            return 1.0
        mask = torch.triu(torch.ones(K, K, device=corr_sub.device, dtype=torch.bool), diagonal=1)
        upper = corr_sub[mask]
        if upper.numel() == 0:
            return 1.0
        return upper.mean().item()

    @torch.no_grad()
    def compute_homogeneity_from_ts(self, time_series: torch.Tensor,
                                     node_indices: torch.Tensor) -> float:
        """Homogeneity via Pearson correlation on raw time series."""
        ts_sub = time_series[node_indices]
        K = ts_sub.shape[0]
        if K <= 1:
            return 1.0

        stds = ts_sub.std(dim=1)
        valid = stds > 1e-6
        if valid.sum() <= 1:
            return 1.0

        ts_valid = ts_sub[valid]
        centered = ts_valid - ts_valid.mean(dim=1, keepdim=True)
        normed = centered / (centered.norm(dim=1, keepdim=True) + 1e-8)
        corr = normed @ normed.t()

        K2 = corr.shape[0]
        mask = torch.triu(torch.ones(K2, K2, device=corr.device, dtype=torch.bool), diagonal=1)
        upper = corr[mask]
        if upper.numel() == 0:
            return 1.0
        return upper.mean().item()

    @torch.no_grad()
    def _get_homogeneity(self, corr_matrix: torch.Tensor, node_indices: torch.Tensor,
                          time_series: Optional[torch.Tensor] = None) -> float:
        if time_series is not None:
            return self.compute_homogeneity_from_ts(time_series, node_indices)
        return self.compute_homogeneity(corr_matrix[node_indices][:, node_indices])

    # ==================== Spectral Bisection ====================

    @torch.no_grad()
    def fiedler_bisect(self, adj: torch.Tensor, node_indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bisect using Fiedler vector."""
        K = adj.shape[0]

        deg = adj.sum(dim=1)
        L = torch.diag(deg) - adj
        deg_inv_sqrt = torch.where(deg > 1e-8, 1.0 / torch.sqrt(deg), torch.zeros_like(deg))
        L_sym = torch.diag(deg_inv_sqrt) @ L @ torch.diag(deg_inv_sqrt)

        try:
            _, eigvecs = torch.linalg.eigh(L_sym)
        except Exception:
            mid = K // 2
            return node_indices[:mid], node_indices[mid:]

        fiedler = eigvecs[:, 1]
        mask_a = fiedler <= 0
        mask_b = fiedler > 0

        if mask_a.sum() == 0 or mask_b.sum() == 0:
            mid = K // 2
            return node_indices[:mid], node_indices[mid:]

        return node_indices[mask_a], node_indices[mask_b]

    # ==================== BFS Bisection ====================

    @torch.no_grad()
    def bfs_bisect(self, adj: torch.Tensor, node_indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bisect using degree-based center selection + multi-source BFS."""
        K = adj.shape[0]
        device = adj.device

        # Select 2 highest-degree nodes as centers
        degrees = adj.sum(dim=1)
        if (degrees > 0).sum() < 2:
            mid = K // 2
            return node_indices[:mid], node_indices[mid:]

        top2 = degrees.topk(2).indices
        c_a, c_b = top2[0].item(), top2[1].item()

        # Multi-source BFS
        dist_a = torch.full((K,), -1, dtype=torch.long, device=device)
        dist_b = torch.full((K,), -1, dtype=torch.long, device=device)
        dist_a[c_a] = 0
        dist_b[c_b] = 0

        front_a = torch.zeros(K, dtype=torch.bool, device=device)
        front_b = torch.zeros(K, dtype=torch.bool, device=device)
        front_a[c_a] = True
        front_b[c_b] = True

        visited = torch.zeros(K, dtype=torch.bool, device=device)
        visited[c_a] = True
        visited[c_b] = True

        level = 1
        for _ in range(K):
            if not front_a.any() and not front_b.any():
                break

            # Expand A
            if front_a.any():
                nb_a = (adj[front_a].sum(dim=0) > 0) & ~visited
                dist_a[nb_a] = level
                visited = visited | nb_a
                front_a = nb_a
            else:
                front_a = torch.zeros(K, dtype=torch.bool, device=device)

            # Expand B
            if front_b.any():
                nb_b = (adj[front_b].sum(dim=0) > 0) & ~visited
                dist_b[nb_b] = level
                visited = visited | nb_b
                front_b = nb_b
            else:
                front_b = torch.zeros(K, dtype=torch.bool, device=device)

            level += 1

        # Assign isolated nodes alternately
        unvisited = (dist_a < 0) & (dist_b < 0)
        if unvisited.any():
            for i, idx in enumerate(unvisited.nonzero(as_tuple=True)[0]):
                if i % 2 == 0:
                    dist_a[idx] = level
                else:
                    dist_b[idx] = level

        # Assign to nearest center
        reached_a = dist_a >= 0
        reached_b = dist_b >= 0
        mask_a = (reached_a & ~reached_b) | (reached_a & reached_b & (dist_a <= dist_b))
        mask_b = ~mask_a

        if mask_a.sum() == 0 or mask_b.sum() == 0:
            mid = K // 2
            return node_indices[:mid], node_indices[mid:]

        return node_indices[mask_a], node_indices[mask_b]

    # ==================== Core Logic ====================

    @torch.no_grad()
    def _bisect(self, adj: torch.Tensor, node_indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dispatch to selected bisection method."""
        if self.method == "bfs":
            return self.bfs_bisect(adj, node_indices)
        return self.fiedler_bisect(adj, node_indices)

    @torch.no_grad()
    def _recursive_split(self, corr_matrix: torch.Tensor, node_indices: torch.Tensor,
                          depth: int, time_series: Optional[torch.Tensor] = None) -> list:
        K = node_indices.shape[0]

        if depth >= self.max_split_depth or K < 2 * self.min_granule_size:
            return [node_indices]

        hom = self._get_homogeneity(corr_matrix, node_indices, time_series)
        if hom >= self.homogeneity_threshold:
            return [node_indices]

        corr_sub = corr_matrix[node_indices][:, node_indices]
        adj = (corr_sub.abs() >= self.corr_threshold).float() * corr_sub.abs()
        adj.fill_diagonal_(0)

        if adj.sum() < 1e-6:
            return [node_indices]

        indices_a, indices_b = self._bisect(adj, node_indices)

        if indices_a.shape[0] < self.min_granule_size or indices_b.shape[0] < self.min_granule_size:
            return [node_indices]

        result = []
        result.extend(self._recursive_split(corr_matrix, indices_a, depth + 1, time_series))
        result.extend(self._recursive_split(corr_matrix, indices_b, depth + 1, time_series))
        return result

    @torch.no_grad()
    def construct_single(self, corr_matrix: torch.Tensor,
                         time_series: Optional[torch.Tensor] = None,
                         fc_profile: Optional[torch.Tensor] = None) -> list:
        N = corr_matrix.shape[0]
        device = corr_matrix.device

        all_nodes = torch.arange(N, device=device)
        split_matrix = corr_matrix
        split_time_series = time_series
        if self.use_dual_view:
            split_matrix = self._build_dual_view_similarity(corr_matrix, time_series, fc_profile)
            split_time_series = None

        granules = self._recursive_split(
            split_matrix, all_nodes, depth=0, time_series=split_time_series
        )

        granules = [g for g in granules if g.shape[0] >= self.min_granule_size]
        if not granules:
            granules = [all_nodes]

        if len(granules) > self.max_granules:
            granules.sort(key=lambda g: g.shape[0], reverse=True)
            granules = granules[:self.max_granules]

        return granules

    @torch.no_grad()
    def forward(self, corr_matrix: torch.Tensor,
                time_series: Optional[torch.Tensor] = None,
                fc_profile: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = corr_matrix.shape
        device = corr_matrix.device

        batch_granules = []
        for b in range(B):
            ts_b = time_series[b] if time_series is not None else None
            fc_b = fc_profile[b] if fc_profile is not None else None
            granules = self.construct_single(corr_matrix[b], ts_b, fc_b)
            batch_granules.append(granules)

        max_M = max(len(g_list) for g_list in batch_granules)
        max_M = min(max_M, self.max_granules)

        granule_mask = torch.zeros(B, max_M, N, device=device)
        granule_counts = torch.zeros(B, max_M, device=device)

        for b, granules in enumerate(batch_granules):
            for g_idx, node_indices in enumerate(granules):
                if g_idx >= max_M:
                    break
                granule_mask[b, g_idx, node_indices] = 1.0
                granule_counts[b, g_idx] = node_indices.shape[0]

        return granule_mask, granule_counts


class CachedDynamicGranuleConstructor(nn.Module):
    """Dynamic granule constructor with per-sample caching."""

    def __init__(self, constructor: DynamicGranuleConstructor, cache_on_gpu: bool = True):
        super().__init__()
        self.constructor = constructor
        self.cache_on_gpu = cache_on_gpu
        self._cache = {}

    def reset_cache(self):
        self._cache.clear()

    @torch.no_grad()
    def forward(self, corr_matrix: torch.Tensor,
                sample_ids: torch.Tensor = None,
                time_series: Optional[torch.Tensor] = None,
                fc_profile: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = corr_matrix.shape
        device = corr_matrix.device

        batch_granules = []
        for b in range(B):
            sid = sample_ids[b].item() if sample_ids is not None else None

            if sid is not None and sid in self._cache:
                granules = self._cache[sid]
                granules = [g.to(device) for g in granules]
            else:
                ts_b = time_series[b] if time_series is not None else None
                fc_b = fc_profile[b] if fc_profile is not None else None
                granules = self.constructor.construct_single(corr_matrix[b], ts_b, fc_b)
                if sid is not None:
                    if self.cache_on_gpu:
                        self._cache[sid] = granules
                    else:
                        self._cache[sid] = [g.cpu() for g in granules]

            batch_granules.append(granules)

        max_M = max(len(g_list) for g_list in batch_granules)
        max_M = min(max_M, self.constructor.max_granules)

        granule_mask = torch.zeros(B, max_M, N, device=device)
        granule_counts = torch.zeros(B, max_M, device=device)

        for b, granules in enumerate(batch_granules):
            for g_idx, node_indices in enumerate(granules):
                if g_idx >= max_M:
                    break
                granule_mask[b, g_idx, node_indices] = 1.0
                granule_counts[b, g_idx] = node_indices.shape[0]

        return granule_mask, granule_counts
