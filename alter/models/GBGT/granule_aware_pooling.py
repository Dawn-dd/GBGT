"""
Granule-Aware Pooling Module

Hierarchical pooling that preserves granule structure:
1. Intra-granule pooling: aggregate nodes within each granule
2. Inter-granule pooling: aggregate granules to graph-level representation
3. Optional dual-stream: combine node-level and granule-level features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GranuleAwarePooling(nn.Module):
    """
    Granule-aware hierarchical pooling.

    Flow:
        Node features (B, N, C)
        -> Intra-granule pooling
        -> Granule features (B, M, granule_dim)
        -> Inter-granule attention pooling
        -> Graph feature (B, granule_dim)
    """

    def __init__(self, node_dim: int, granule_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.node_dim = node_dim
        self.granule_dim = granule_dim

        # Intra-granule: transform node features before aggregation
        self.intra_granule_transform = nn.Sequential(
            nn.Linear(node_dim, granule_dim),
            nn.LayerNorm(granule_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Inter-granule: attention-based pooling over granules
        self.inter_granule_attention = nn.Sequential(
            nn.Linear(granule_dim, granule_dim // 2),
            nn.Tanh(),
            nn.Linear(granule_dim // 2, 1)
        )

    def forward(self, node_features: torch.Tensor,
                granule_mask: torch.Tensor,
                granule_counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: (B, N, node_dim)
            granule_mask: (B, M, N) - binary mask indicating granule membership
            granule_counts: (B, M) - number of nodes in each granule

        Returns:
            graph_feature: (B, granule_dim) - graph-level representation
            granule_weights: (B, M, 1) - attention weights for interpretability
        """
        B, N, C = node_features.shape
        M = granule_mask.shape[1]

        # Step 1: Intra-granule pooling (weighted average within each granule)
        node_transformed = self.intra_granule_transform(node_features)  # (B, N, granule_dim)

        # Aggregate to granule level: sum over nodes in each granule
        granule_features = torch.bmm(granule_mask, node_transformed)  # (B, M, granule_dim)

        # Average by granule size
        counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)  # (B, M, 1)
        granule_features = granule_features / counts_safe  # (B, M, granule_dim)

        # Step 2: Inter-granule pooling (attention-weighted aggregation)
        attn_scores = self.inter_granule_attention(granule_features)  # (B, M, 1)

        # Mask out empty granules (count == 0)
        valid_mask = (granule_counts > 0).unsqueeze(-1).float()  # (B, M, 1)
        attn_scores = attn_scores.masked_fill(valid_mask == 0, -1e9)

        # Softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=1)  # (B, M, 1)

        # Weighted sum to get graph-level representation
        graph_feature = (granule_features * attn_weights).sum(dim=1)  # (B, granule_dim)

        return graph_feature, attn_weights


class DualStreamPooling(nn.Module):
    """
    Dual-stream pooling: combines node-level and granule-level information.

    Node stream: global average pooling over all nodes
    Granule stream: granule-aware hierarchical pooling
    Fusion: concatenate and project
    """

    def __init__(self, node_dim: int, stream_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.node_dim = node_dim
        self.stream_dim = stream_dim

        # Node stream: simple global pooling
        self.node_stream = nn.Sequential(
            nn.Linear(node_dim, stream_dim),
            nn.LayerNorm(stream_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Granule stream: granule-aware pooling
        self.granule_stream_transform = nn.Sequential(
            nn.Linear(node_dim, stream_dim),
            nn.LayerNorm(stream_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.granule_attention = nn.Sequential(
            nn.Linear(stream_dim, stream_dim // 2),
            nn.Tanh(),
            nn.Linear(stream_dim // 2, 1)
        )

        # Fusion gate: learn how much to weight each stream
        self.fusion_gate = nn.Sequential(
            nn.Linear(stream_dim * 2, stream_dim),
            nn.Sigmoid()
        )

        self.fusion_proj = nn.Sequential(
            nn.Linear(stream_dim * 2, stream_dim),
            nn.LayerNorm(stream_dim),
            nn.ReLU()
        )

    def forward(self, node_features: torch.Tensor,
                granule_mask: torch.Tensor,
                granule_counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: (B, N, node_dim)
            granule_mask: (B, M, N)
            granule_counts: (B, M)

        Returns:
            graph_feature: (B, stream_dim) - fused graph representation
            granule_weights: (B, M, 1) - granule attention weights
        """
        B, N, C = node_features.shape

        # Node stream: global average pooling
        node_stream_feat = self.node_stream(node_features).mean(dim=1)  # (B, stream_dim)

        # Granule stream: hierarchical pooling
        granule_transformed = self.granule_stream_transform(node_features)  # (B, N, stream_dim)
        granule_features = torch.bmm(granule_mask, granule_transformed)  # (B, M, stream_dim)
        counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)
        granule_features = granule_features / counts_safe

        # Attention pooling over granules
        attn_scores = self.granule_attention(granule_features)  # (B, M, 1)
        valid_mask = (granule_counts > 0).unsqueeze(-1).float()
        attn_scores = attn_scores.masked_fill(valid_mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=1)
        granule_stream_feat = (granule_features * attn_weights).sum(dim=1)  # (B, stream_dim)

        # Fusion with gating
        combined = torch.cat([node_stream_feat, granule_stream_feat], dim=-1)  # (B, 2*stream_dim)
        gate = self.fusion_gate(combined)  # (B, stream_dim)

        # Gated fusion: adaptively weight the two streams
        fused = gate * node_stream_feat + (1 - gate) * granule_stream_feat  # (B, stream_dim)

        # Final projection (only use fused, not concatenating again)
        graph_feature = self.fusion_proj(combined)  # (B, stream_dim)

        return graph_feature, attn_weights


class HybridPooling(nn.Module):
    """
    Hybrid pooling: supports both granule-aware and traditional pooling.

    Automatically falls back to traditional pooling when granule_mask is None.
    """

    def __init__(self, node_dim: int, output_dim: int = 128,
                 pooling_type: str = "granule_aware", dropout: float = 0.3):
        """
        Args:
            node_dim: dimension of node features
            output_dim: dimension of output graph features
            pooling_type: "granule_aware", "dual_stream", "mean", "max", "attention"
            dropout: dropout rate
        """
        super().__init__()
        self.node_dim = node_dim
        self.output_dim = output_dim
        self.pooling_type = pooling_type

        if pooling_type == "granule_aware":
            self.pooling = GranuleAwarePooling(node_dim, output_dim, dropout)
        elif pooling_type == "dual_stream":
            self.pooling = DualStreamPooling(node_dim, output_dim, dropout)
        elif pooling_type in ["mean", "max", "sum"]:
            self.pooling = nn.Sequential(
                nn.Linear(node_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        elif pooling_type == "attention":
            self.node_transform = nn.Sequential(
                nn.Linear(node_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.attention = nn.Linear(output_dim, 1)
        else:
            raise ValueError(f"Unknown pooling_type: {pooling_type}")

    def forward(self, node_features: torch.Tensor,
                granule_mask: Optional[torch.Tensor] = None,
                granule_counts: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            node_features: (B, N, node_dim)
            granule_mask: (B, M, N) or None
            granule_counts: (B, M) or None

        Returns:
            graph_feature: (B, output_dim)
            weights: attention/granule weights for interpretability (or None)
        """
        if self.pooling_type in ["granule_aware", "dual_stream"]:
            if granule_mask is None or granule_counts is None:
                # Fallback: treat all nodes as one granule
                B, N, C = node_features.shape
                granule_mask = torch.ones(B, 1, N, device=node_features.device)
                granule_counts = torch.full((B, 1), float(N), device=node_features.device)
            return self.pooling(node_features, granule_mask, granule_counts)

        elif self.pooling_type == "mean":
            transformed = self.pooling(node_features)
            return transformed.mean(dim=1), None

        elif self.pooling_type == "max":
            transformed = self.pooling(node_features)
            return transformed.max(dim=1)[0], None

        elif self.pooling_type == "sum":
            transformed = self.pooling(node_features)
            return transformed.sum(dim=1), None

        elif self.pooling_type == "attention":
            transformed = self.node_transform(node_features)  # (B, N, output_dim)
            attn_scores = self.attention(transformed)  # (B, N, 1)
            attn_weights = F.softmax(attn_scores, dim=1)
            graph_feature = (transformed * attn_weights).sum(dim=1)  # (B, output_dim)
            return graph_feature, attn_weights
