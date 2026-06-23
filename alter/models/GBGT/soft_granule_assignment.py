import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SoftGranuleAssignment(nn.Module):
    """
    Differentiable granule assignment using Gumbel-Softmax.

    Learns a soft assignment of nodes to granules, initialized from
    precomputed hard granule assignments. During training, uses
    Gumbel-Softmax with straight-through estimator. During eval,
    uses hard argmax.
    """

    def __init__(self, num_nodes: int, max_granules: int, hidden_dim: int = 64,
                 tau_init: float = 1.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.max_granules = max_granules
        self.tau = tau_init

        # Learnable assignment logits: (N, max_M)
        self.assignment_logits = nn.Parameter(torch.zeros(num_nodes, max_granules))

        # Feature-conditioned refinement: small MLP that adjusts logits per sample
        self.refine_mlp = nn.Sequential(
            nn.Linear(num_nodes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_granules),
        )

    def init_from_hard_granules(self, granule_mask: torch.Tensor):
        """
        Initialize assignment logits from a precomputed hard mask.

        Args:
            granule_mask: (B, max_M, N) - use first sample or averaged
        """
        # Take first sample's mask: (max_M, N) -> transpose to (N, max_M)
        hard = granule_mask[0].transpose(0, 1)  # (N, max_M)

        # Pad or truncate to match max_granules
        M_actual = hard.shape[1]
        if M_actual < self.max_granules:
            padding = torch.zeros(self.num_nodes, self.max_granules - M_actual,
                                  device=hard.device)
            hard = torch.cat([hard, padding], dim=1)
        elif M_actual > self.max_granules:
            hard = hard[:, :self.max_granules]

        # Convert to logit space: large positive for assigned, small negative otherwise
        logits = hard * 5.0 - 2.5  # assigned: 2.5, not assigned: -2.5
        self.assignment_logits.data.copy_(logits)

    def forward(self, node_features: torch.Tensor,
                hard_granule_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute soft granule assignment.

        Args:
            node_features: (B, N, N) or (B, N, F) - node features
            hard_granule_mask: (B, max_M_hard, N) - precomputed hard mask for initialization

        Returns:
            soft_mask: (B, max_M, N) float - soft assignment
        """
        B, N, _ = node_features.shape

        # Initialize from hard granules on first call
        if hard_granule_mask is not None and not hasattr(self, '_initialized'):
            self.init_from_hard_granules(hard_granule_mask)
            self._initialized = True

        # Base logits: (N, max_M)
        base_logits = self.assignment_logits

        # Per-sample refinement from node features: (B, N, max_M)
        # Use diagonal of feature matrix as per-node summary
        node_summary = node_features.diagonal(dim1=1, dim2=2) if node_features.shape[1] == node_features.shape[2] else node_features.mean(dim=-1)
        # node_summary: (B, N) -> refine: (B, N, max_M)
        refinement = self.refine_mlp(node_summary).unsqueeze(1).expand(-1, N, -1) * 0.1

        logits = base_logits.unsqueeze(0) + refinement  # (B, N, max_M)

        if self.training:
            # Gumbel-Softmax with straight-through
            soft = F.gumbel_softmax(logits, tau=self.tau, hard=True, dim=-1)
        else:
            # Hard argmax during eval
            idx = logits.argmax(dim=-1)
            soft = F.one_hot(idx, self.max_granules).float()

        # Transpose to (B, max_M, N)
        soft_mask = soft.transpose(1, 2)

        return soft_mask

    def granule_reg_loss(self) -> torch.Tensor:
        """
        Regularization loss for granule assignments:
        1. Entropy penalty: encourage sharp assignments
        2. Balance penalty: encourage even granule sizes
        """
        logits = self.assignment_logits  # (N, max_M)
        probs = F.softmax(logits, dim=-1)  # (N, max_M)

        # Entropy penalty: minimize entropy (encourage sharpness)
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1).mean()

        # Balance penalty: minimize variance of granule sizes
        granule_sizes = probs.sum(dim=0)  # (max_M,)
        mean_size = granule_sizes.mean()
        balance = ((granule_sizes - mean_size) ** 2).mean()

        return entropy + 0.1 * balance

    def anneal_tau(self, epoch: int, total_epochs: int = 200, min_tau: float = 0.1):
        """Anneal temperature from initial value to min_tau over training."""
        progress = min(epoch / max(total_epochs, 1), 1.0)
        self.tau = max(min_tau, 1.0 - progress * (1.0 - min_tau))
