import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskAdaptiveGranuleRefinement(nn.Module):
    """
    Refine a projected granule mask with task-adaptive node/granule matching.

    Args:
        dim: node feature dimension d.
        prior_strength: coefficient for the log prior from projected_granule_mask.
        mix_ratio: residual mixture weight for learned mask vs. prior.
        dropout: dropout applied to projected node/granule embeddings.
        eps: numerical stability constant.
    """

    def __init__(
        self,
        dim: int,
        prior_strength: float = 1.0,
        mix_ratio: float = 0.5,
        dropout: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.dim = dim
        self.prior_strength = prior_strength
        self.mix_ratio = mix_ratio
        self.eps = eps

        self.granule_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
        )
        self.node_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
        )

        self._logged = False

    def _normalize_prior(self, projected_granule_mask: torch.Tensor) -> torch.Tensor:
        prior_sum = projected_granule_mask.sum(dim=1, keepdim=True)
        prior = projected_granule_mask / prior_sum.clamp_min(self.eps)

        empty_nodes = prior_sum <= self.eps
        if empty_nodes.any():
            uniform = torch.full_like(prior, 1.0 / projected_granule_mask.shape[1])
            prior = torch.where(empty_nodes.expand_as(prior), uniform, prior)
        return prior

    def forward(
        self,
        node_features: torch.Tensor,
        projected_granule_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            node_features: (B, K, d)
            projected_granule_mask: (B, M, K)

        Returns:
            refined_granule_mask: (B, M, K)
        """
        if node_features.dim() != 3:
            raise ValueError("node_features must have shape (B, K, d)")
        if projected_granule_mask.dim() != 3:
            raise ValueError("projected_granule_mask must have shape (B, M, K)")
        if projected_granule_mask.shape[0] != node_features.shape[0]:
            raise ValueError("Batch size mismatch between node_features and projected_granule_mask")
        if projected_granule_mask.shape[-1] != node_features.shape[1]:
            raise ValueError(
                "projected_granule_mask.shape[-1] must match node_features.shape[1], "
                f"got {projected_granule_mask.shape[-1]} and {node_features.shape[1]}."
            )

        mask = projected_granule_mask.to(dtype=node_features.dtype)
        granule_sizes = mask.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        granule_weights = mask / granule_sizes
        granule_tokens = torch.bmm(granule_weights, node_features)  # (B, M, d)

        granule_emb = self.granule_proj(granule_tokens)
        node_emb = self.node_proj(node_features)
        scores = torch.bmm(granule_emb, node_emb.transpose(1, 2)) / math.sqrt(self.dim)

        prior = self._normalize_prior(mask)
        scores = scores + self.prior_strength * torch.log(prior + self.eps)
        learned_mask = F.softmax(scores, dim=1)

        mix_ratio = min(max(float(self.mix_ratio), 0.0), 1.0)
        refined_mask = (1.0 - mix_ratio) * prior + mix_ratio * learned_mask
        refined_mask = refined_mask / refined_mask.sum(dim=1, keepdim=True).clamp_min(self.eps)

        if not self._logged:
            with torch.no_grad():
                sum_over_granules = refined_mask.sum(dim=1)
                print(f"refined granule_mask shape: {tuple(refined_mask.shape)}")
                print(
                    "refined mask min/max/mean: "
                    f"{refined_mask.min().item():.6f}/"
                    f"{refined_mask.max().item():.6f}/"
                    f"{refined_mask.mean().item():.6f}"
                )
                print(
                    "refined mask sum over granules mean: "
                    f"{sum_over_granules.mean().item():.6f}"
                )
            self._logged = True

        return refined_mask
