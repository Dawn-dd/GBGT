import torch
import torch.nn.functional as F


def intra_granule_consistency_loss(
    node_features: torch.Tensor,
    granule_mask: torch.Tensor,
    granule_counts: torch.Tensor,
) -> torch.Tensor:
    """
    Nodes in the same granule should have similar features.
    Minimizes variance of features within each granule.

    Args:
        node_features: (B, N, C)
        granule_mask: (B, max_M, N) float
        granule_counts: (B, max_M) float

    Returns:
        scalar loss
    """
    counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)  # (B, max_M, 1)

    # Granule centers: (B, max_M, C)
    centers = torch.bmm(granule_mask, node_features) / counts_safe

    # Broadcast centers to node level: (B, N, C)
    node_centers = torch.bmm(granule_mask.transpose(1, 2), centers)

    # Mask: only count nodes that belong to at least one granule
    node_assigned = granule_mask.sum(dim=1)  # (B, N)
    node_assigned = (node_assigned > 0).float()

    diff = ((node_features - node_centers) ** 2).mean(dim=-1)  # (B, N)
    diff = diff * node_assigned

    total = node_assigned.sum().clamp(min=1)
    return diff.sum() / total


def inter_granule_separation_loss(
    node_features: torch.Tensor,
    granule_mask: torch.Tensor,
    granule_counts: torch.Tensor,
) -> torch.Tensor:
    """
    Granule centers should be distinct from each other.
    Minimizes cosine similarity between granule centers (returns positive value to minimize).

    Args:
        node_features: (B, N, C)
        granule_mask: (B, max_M, N) float
        granule_counts: (B, max_M) float

    Returns:
        scalar loss
    """
    counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)  # (B, max_M, 1)

    # Granule centers: (B, max_M, C)
    centers = torch.bmm(granule_mask, node_features) / counts_safe

    # Cosine similarity: (B, max_M, max_M)
    c_norm = F.normalize(centers, dim=-1)
    sim = torch.bmm(c_norm, c_norm.transpose(1, 2))

    # Mask: only valid granule pairs
    valid = (granule_counts > 0).float()  # (B, max_M)
    pair_mask = valid.unsqueeze(1) * valid.unsqueeze(2)  # (B, M, M)

    # Exclude diagonal (self-similarity)
    M = sim.size(1)
    eye = torch.eye(M, device=sim.device).unsqueeze(0)
    off_diag_mask = pair_mask * (1 - eye)

    num_pairs = off_diag_mask.sum().clamp(min=1)
    return (sim * off_diag_mask).sum() / num_pairs
