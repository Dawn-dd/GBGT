import torch
import torch.nn as nn


class CrossGranularHighOrderInteraction(nn.Module):
    """Cross-granular high-order interaction block.

    The block first aggregates node features into granule tokens with a soft or
    hard granule mask, models granule-to-granule interactions, then lets nodes
    read back from the updated granule tokens.
    """

    def __init__(self, dim, num_heads=4, dropout=0.1, init_gamma=0.1):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")

        self.granule_self_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.node_cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.gate_proj = nn.Linear(dim * 2, dim)
        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))
        self.norm = nn.LayerNorm(dim)

    def forward(self, node_features, granule_mask):
        if node_features.dim() != 3:
            raise ValueError("node_features must have shape (B, N, d).")
        if granule_mask.dim() != 3:
            raise ValueError("granule_mask must have shape (B, M, N).")
        if node_features.shape[0] != granule_mask.shape[0]:
            raise ValueError("node_features and granule_mask batch sizes must match.")
        if node_features.shape[1] != granule_mask.shape[-1]:
            raise ValueError(
                "granule_mask.shape[-1] must match node_features.shape[1], "
                f"got {granule_mask.shape[-1]} and {node_features.shape[1]}."
            )

        mask = granule_mask.to(dtype=node_features.dtype)
        granule_counts = mask.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        granule_tokens = torch.bmm(mask, node_features) / granule_counts

        empty_granules = mask.sum(dim=-1) <= 1e-6
        all_empty = empty_granules.all(dim=1)
        if all_empty.any():
            empty_granules = empty_granules.clone()
            empty_granules[all_empty] = False

        granule_tokens_updated, _ = self.granule_self_attn(
            query=granule_tokens,
            key=granule_tokens,
            value=granule_tokens,
            key_padding_mask=empty_granules,
            need_weights=False,
        )
        granule_tokens_updated = granule_tokens_updated.masked_fill(empty_granules.unsqueeze(-1), 0.0)

        granule_context, _ = self.node_cross_attn(
            query=node_features,
            key=granule_tokens_updated,
            value=granule_tokens_updated,
            key_padding_mask=empty_granules,
            need_weights=False,
        )

        gate = torch.sigmoid(self.gate_proj(torch.cat([node_features, granule_context], dim=-1)))
        fused = gate * node_features + (1.0 - gate) * granule_context
        updated_node_features = node_features + self.gamma * self.out_proj(fused)
        return self.norm(updated_node_features)
