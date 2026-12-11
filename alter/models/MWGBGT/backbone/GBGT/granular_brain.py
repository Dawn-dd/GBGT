import torch
import torch.nn as nn
from typing import List, Tuple, Optional


def build_granule_tensors(
    granules_batch: List[List[List[int]]], B: int, N: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert list-of-lists granule structure to batched tensors.

    Args:
        granules_batch: List[B] of List[M_b] of List[int] (node indices per granule)
        B: batch size
        N: number of nodes
        device: target device

    Returns:
        granule_mask: (B, max_M, N) float tensor, mask[b,g,n]=1 if node n in granule g
        granule_counts: (B, max_M) float tensor, number of nodes per granule
    """
    max_M = max(len(g_list) for g_list in granules_batch) if granules_batch else 1

    granule_mask = torch.zeros(B, max_M, N, device=device)
    granule_counts = torch.zeros(B, max_M, device=device)

    for b, granules in enumerate(granules_batch):
        for g_idx, node_list in enumerate(granules):
            if len(node_list) > 0:
                indices = torch.tensor(node_list, device=device, dtype=torch.long)
                granule_mask[b, g_idx, indices] = 1.0
                granule_counts[b, g_idx] = len(node_list)

    return granule_mask, granule_counts


class GranularPositionalEncoding(nn.Module):
    """
    Batched granule-based random walk positional encoding.
    """
    def __init__(self, max_walk_length: int = 8):
        super().__init__()
        self.max_walk_length = max_walk_length

    def batched_granule_random_walk(self, granule_corr: torch.Tensor, walk_length: int,
                                     granule_counts: torch.Tensor) -> torch.Tensor:
        """
        Batched random walk on granule-level graphs.

        Args:
            granule_corr: (B, max_M, max_M) granule correlation matrix
            walk_length: number of walk steps
            granule_counts: (B, max_M) for masking invalid granules

        Returns:
            pe: (B, max_M, walk_length) positional encoding per granule
        """
        B, M, _ = granule_corr.shape
        device = granule_corr.device

        # Mask invalid granules (count == 0)
        valid_mask = (granule_counts > 0).float()  # (B, max_M)
        valid_mask_2d = valid_mask.unsqueeze(1) * valid_mask.unsqueeze(2)  # (B, M, M)

        # Build adjacency: clamp to non-negative + self-loop + mask invalid
        adj = torch.clamp(granule_corr, min=0) * valid_mask_2d
        adj = adj + torch.eye(M, device=device).unsqueeze(0) * 0.1 * valid_mask.unsqueeze(2)

        # Row-normalize to get transition matrix
        deg = adj.sum(dim=-1, keepdim=True)  # (B, M, 1)
        P = adj / torch.clamp(deg, min=1e-8)

        # Compute walk: [I, P, P^2, ...]
        eye = torch.eye(M, device=device).unsqueeze(0).expand(B, -1, -1)
        pe_list = [eye]
        pe_cur = P
        pe_list.append(pe_cur)
        for _ in range(2, walk_length):
            pe_cur = torch.bmm(pe_cur, P)
            pe_list.append(pe_cur)

        pe_stack = torch.stack(pe_list, dim=-1)  # (B, M, M, L)
        # Diagonal elements: self-return probabilities
        pe_diag = torch.diagonal(pe_stack, dim1=1, dim2=2)  # (B, L, M)
        pe_diag = pe_diag.permute(0, 2, 1)  # (B, M, L)

        return pe_diag

    def forward(self,
                node_features: torch.Tensor,
                granules_batch: List[List[List[int]]],
                corr_matrix: Optional[torch.Tensor] = None,
                granule_mask: Optional[torch.Tensor] = None,
                granule_counts: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            node_features: (B, N, F)
            granules_batch: List[Batch] of List[Granules] -> List[List[List[int]]]
            corr_matrix: (B, N, N) optional correlation matrix
            granule_mask: (B, max_M, N) precomputed mask (if None, built from granules_batch)
            granule_counts: (B, max_M) precomputed counts

        Returns:
            roi_pe: (B, N, walk_length)
        """
        B, N, F = node_features.shape
        device = node_features.device

        # Build tensors if not provided
        if granule_mask is None or granule_counts is None:
            granule_mask, granule_counts = build_granule_tensors(
                granules_batch, B, N, device
            )

        max_M = granule_mask.shape[1]
        counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)  # (B, max_M, 1)

        # 1. Compute granule correlation matrix (B, max_M, max_M)
        if corr_matrix is not None:
            # granule_corr[b,i,j] = mean of corr_matrix[b, nodes_in_g_i, nodes_in_g_j]
            left = torch.bmm(granule_mask, corr_matrix)  # (B, max_M, N)
            granule_corr = torch.bmm(left, granule_mask.transpose(1, 2))  # (B, max_M, max_M)
            # Normalize by product of granule sizes
            size_product = counts_safe * counts_safe.transpose(1, 2)  # (B, max_M, max_M)
            granule_corr = granule_corr / size_product
        else:
            # Cosine similarity between granule centers
            centers = torch.bmm(granule_mask, node_features) / counts_safe  # (B, max_M, F)
            c_norm = centers / (centers.norm(dim=-1, keepdim=True) + 1e-8)
            granule_corr = torch.bmm(c_norm, c_norm.transpose(1, 2))  # (B, max_M, max_M)

        # 2. Batched random walk PE (B, max_M, L)
        granule_pe = self.batched_granule_random_walk(
            granule_corr, self.max_walk_length, granule_counts
        )

        # 3. Broadcast granule PE to nodes: (B, N, L)
        # granule_mask^T: (B, N, max_M), granule_pe: (B, max_M, L)
        roi_pe = torch.bmm(granule_mask.transpose(1, 2), granule_pe)  # (B, N, L)

        return roi_pe
