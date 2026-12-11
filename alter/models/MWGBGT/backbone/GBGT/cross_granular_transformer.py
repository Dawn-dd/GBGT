"""
Cross-level Granular Transformer with gated fusion.

Key innovation over GranularBGALayer:
1. Cross-attention: granule-level features attend back to node-level features
   (bidirectional information flow instead of one-way broadcast)
2. Gated fusion: learned gate adaptively weights local vs global information per node
3. Iterative refinement: node and granule representations refine each other
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .lim_granular_transformer import (
    MultiHeadAttention, FFN, ScaledDotProductAttention, StructuralGatingNetwork
)


class CrossLevelGranularLayer(nn.Module):
    """
    Cross-level granular attention with gated fusion.

    Flow:
        Stage 1: Intra-granule attention (nodes attend within their granule)
        Stage 2: Node→Granule aggregation + Granule-level self-attention
        Stage 3: Granule→Node cross-attention (granules query, nodes are keys/values)
        Stage 4: Gated fusion of local (node) and global (granule) representations
    """

    def __init__(self, n_head, channels, dropout=0.1,
                 use_structural_gating=False, struct_threshold=0.3,
                 use_sparse_attention=False, sparse_neighbor_threshold=0.3):
        super().__init__()
        self.use_structural_gating = use_structural_gating
        self.use_sparse_attention = use_sparse_attention
        self.sparse_neighbor_threshold = sparse_neighbor_threshold

        if use_structural_gating:
            from .structural_features import StructuralFeatureExtractor
            self.struct_extractor = StructuralFeatureExtractor(threshold=struct_threshold)
            struct_feature_dim = self.struct_extractor.get_feature_dim()
        else:
            struct_feature_dim = 4

        # Stage 1: Intra-granule node attention
        self.node_norm = nn.LayerNorm(channels)
        self.node_attn = MultiHeadAttention(
            n_head, channels, dropout,
            use_structural_gating=use_structural_gating,
            struct_feature_dim=struct_feature_dim
        )
        self.node_ffn = FFN(channels, dropout)

        # Stage 2: Granule-level self-attention
        self.granule_norm = nn.LayerNorm(channels)
        self.granule_attn = MultiHeadAttention(
            n_head, channels, dropout,
            use_structural_gating=use_structural_gating,
            struct_feature_dim=struct_feature_dim
        )
        self.granule_ffn = FFN(channels, dropout)

        # Stage 3: Granule→Node cross-attention
        # Nodes as Q, granule features as K/V
        self.cross_norm = nn.LayerNorm(channels)
        self.cross_attn = MultiHeadAttention(n_head, channels, dropout)
        self.cross_ffn = FFN(channels, dropout)

        # Stage 4: Gated fusion
        # Gate: decides how much global (granule) info to mix into each node
        self.gate = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.Sigmoid()
        )
        self.out_proj = nn.Linear(channels, channels)
        self.out_norm = nn.LayerNorm(channels)

    def _build_intra_granule_mask(self, granule_mask: torch.Tensor,
                                   granule_corr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Build block-diagonal mask for intra-granule attention."""
        node_mask = torch.bmm(granule_mask.transpose(1, 2), granule_mask)

        if self.use_sparse_attention and granule_corr is not None:
            granule_adj = (granule_corr > self.sparse_neighbor_threshold).float()
            left = torch.bmm(granule_mask.transpose(1, 2), granule_adj)
            neighbor_mask = torch.bmm(left, granule_mask)
            node_mask = (node_mask + neighbor_mask).clamp(max=1.0)

        return node_mask

    def forward(self, x: torch.Tensor,
                granule_mask: torch.Tensor,
                granule_counts: torch.Tensor,
                corr_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, N, C)
            granule_mask: (B, max_M, N)
            granule_counts: (B, max_M)
            corr_matrix: (B, N, N) optional

        Returns:
            x_out: (B, N, C)
        """
        B, N, C = x.shape
        counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)  # (B, M, 1)

        # Structural features
        struct_node = None
        if self.use_structural_gating and corr_matrix is not None:
            struct_node = self.struct_extractor(corr_matrix)

        # ===== Stage 1: Intra-granule node attention =====
        x_normed = self.node_norm(x)

        granule_corr = None
        if self.use_sparse_attention and corr_matrix is not None:
            left = torch.bmm(granule_mask, corr_matrix)
            granule_corr = torch.bmm(left, granule_mask.transpose(1, 2))
            granule_corr = granule_corr / (counts_safe * counts_safe.transpose(1, 2))

        intra_mask = self._build_intra_granule_mask(granule_mask, granule_corr)

        x_local, _ = self.node_attn(
            x_normed, x_normed, x_normed,
            mask=intra_mask, struct_features=struct_node
        )
        x_local = self.node_ffn(x_local)  # (B, N, C)

        # ===== Stage 2: Granule-level self-attention =====
        gran_feats = torch.bmm(granule_mask, x_local) / counts_safe  # (B, M, C)
        gran_feats = self.granule_norm(gran_feats)

        gran_struct = None
        if self.use_structural_gating and corr_matrix is not None:
            if granule_corr is None:
                left = torch.bmm(granule_mask, corr_matrix)
                granule_corr = torch.bmm(left, granule_mask.transpose(1, 2))
                granule_corr = granule_corr / (counts_safe * counts_safe.transpose(1, 2))
            gran_struct = self.struct_extractor(granule_corr)

        gran_valid = (granule_counts > 0).float()
        gran_attn_mask = gran_valid.unsqueeze(1) * gran_valid.unsqueeze(2)

        gran_feats, _ = self.granule_attn(
            gran_feats, gran_feats, gran_feats,
            mask=gran_attn_mask, struct_features=gran_struct
        )
        gran_feats = self.granule_ffn(gran_feats)  # (B, M, C)

        # ===== Stage 3: Cross-attention (nodes query granules) =====
        # Each node attends to all granule representations
        # This lets nodes pull in global context from any granule, not just their own
        x_cross_q = self.cross_norm(x_local)  # (B, N, C) as queries
        # gran_feats: (B, M, C) as keys/values

        # Build cross-attention mask: valid granules only
        # (B, N, M): each node can attend to all valid granules
        cross_mask = gran_valid.unsqueeze(1).expand(-1, N, -1)  # (B, N, M)
        # Reshape for MultiHeadAttention: (B, N, M)
        # MHA expects (B, L_q, L_k) mask
        cross_attn_out, _ = self.cross_attn(
            x_cross_q, gran_feats, gran_feats,
            mask=cross_mask
        )
        x_global = self.cross_ffn(cross_attn_out)  # (B, N, C)

        # ===== Stage 4: Gated fusion =====
        # Gate adaptively blends local (intra-granule) and global (cross-granule) info
        gate_input = torch.cat([x_local, x_global], dim=-1)  # (B, N, 2C)
        g = self.gate(gate_input)  # (B, N, C), values in [0, 1]

        fused = g * x_global + (1 - g) * x_local  # (B, N, C)
        x_out = self.out_norm(x + self.out_proj(fused))  # residual from input

        return x_out


class CrossGranularBGABlock(nn.Module):
    """CrossLevelGranularLayer + DEC pooling."""

    def __init__(self, input_feature_size, input_node_num, hidden_size,
                 output_node_num, pooling=True, nhead=4, dropout=0.1,
                 orthogonal=True, freeze_center=False, project_assignment=True,
                 use_structural_gating=False, struct_threshold=0.3,
                 use_sparse_attention=False, sparse_neighbor_threshold=0.3, encoder_hidden=32):
        super().__init__()
        self.pooling = pooling

        # Auto-select compatible nhead
        for h in [nhead, 8, 4, 2, 1]:
            if input_feature_size % h == 0:
                nhead = h
                break

        self.layer = CrossLevelGranularLayer(
            n_head=nhead,
            channels=input_feature_size,
            dropout=dropout,
            use_structural_gating=use_structural_gating,
            struct_threshold=struct_threshold,
            use_sparse_attention=use_sparse_attention,
            sparse_neighbor_threshold=sparse_neighbor_threshold,
        )

        if pooling:
            from .ptdec import DEC
            encoder_hidden = int(encoder_hidden)
            if encoder_hidden < 1:
                raise ValueError("DEC encoder width must be positive")
            self.encoder = nn.Sequential(
                nn.Linear(input_feature_size * input_node_num, encoder_hidden),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden, encoder_hidden),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden, input_feature_size * input_node_num),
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

    def forward(self, x, granule_mask, granule_counts, corr_matrix=None):
        x = self.layer(x, granule_mask, granule_counts, corr_matrix)
        if self.pooling:
            x, assignment = self.dec(x)
            return x, assignment
        return x, None

    def get_attention_weights(self):
        return None

    def loss(self, assignment):
        if not self.pooling:
            return torch.tensor(0.0, device=assignment.device if assignment is not None else torch.device('cpu'))
        return self.dec.loss(assignment)
