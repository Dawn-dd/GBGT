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


def _assert_granule_shapes(node_features: torch.Tensor,
                           granule_mask: torch.Tensor,
                           granule_counts: torch.Tensor) -> None:
    assert node_features.dim() == 3, "node_features must have shape (B, N, C)"
    assert granule_mask.dim() == 3, "granule_mask must have shape (B, M, N)"
    assert granule_mask.shape[-1] == node_features.shape[1], (
        "granule_mask.shape[-1] must match node_features.shape[1]"
    )
    assert granule_counts.shape[:2] == granule_mask.shape[:2], (
        "granule_counts.shape[:2] must match granule_mask.shape[:2]"
    )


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
        _assert_granule_shapes(node_features, granule_mask, granule_counts)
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
        _assert_granule_shapes(node_features, granule_mask, granule_counts)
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

        # Final projection uses the gated fusion path.
        graph_feature = self.fusion_proj(fused)  # (B, stream_dim)

        return graph_feature, attn_weights


class DualScaleGatedReadout(nn.Module):
    """
    Dual-scale gated readout: adaptively fuses node-level and granule-level graph features.

    Node scale: mean pooling over projected node features.
    Granule scale: existing granule-aware hierarchical pooling.
    Fusion: vector gate over the two graph-level representations.
    """

    def __init__(self, node_dim: int, output_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.node_dim = node_dim
        self.output_dim = output_dim

        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.granule_pooling = GranuleAwarePooling(node_dim, output_dim, dropout)
        self.gate_mlp = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, node_features: torch.Tensor,
                granule_mask: torch.Tensor,
                granule_counts: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: (B, N, node_dim)
            granule_mask: (B, M, N), aligned to node_features. For the dynamic model this is
                the projected granule mask after DEC pooling.
            granule_counts: (B, M), optional; recomputed from granule_mask when omitted.

        Returns:
            graph_feature: (B, output_dim)
            granule_weights: (B, M, 1)
        """
        if granule_counts is None:
            granule_counts = granule_mask.sum(dim=-1)

        _assert_granule_shapes(node_features, granule_mask, granule_counts)

        z_node = self.node_proj(node_features.mean(dim=1))  # (B, output_dim)
        z_gran, granule_weights = self.granule_pooling(
            node_features, granule_mask, granule_counts
        )  # (B, output_dim), (B, M, 1)

        gate = self.gate_mlp(torch.cat([z_node, z_gran], dim=-1))  # (B, output_dim)
        graph_feature = gate * z_node + (1 - gate) * z_gran

        print(f"z_node shape: {tuple(z_node.shape)}")
        print(f"z_gran shape: {tuple(z_gran.shape)}")
        print(f"gate mean: {gate.mean().item():.6f}")

        return graph_feature, granule_weights


class DiseaseTokenGranulePooling(nn.Module):
    """
    Disease-token readout over granule tokens.

    Flow:
        Node features (B, N, C)
        -> Intra-granule pooling
        -> Granule tokens (B, M, output_dim)
        -> Disease token cross-attention over non-empty granules
        -> Graph feature (B, output_dim)
    """

    def __init__(self, node_dim: int, output_dim: int = 128,
                 num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.node_dim = node_dim
        self.output_dim = output_dim

        self.node_to_granule = nn.Sequential(
            nn.Linear(node_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        possible_heads = [num_heads, 4, 2, 1]
        attn_heads = 1
        for h in possible_heads:
            if h > 0 and output_dim % h == 0:
                attn_heads = h
                break

        self.disease_token = nn.Parameter(torch.zeros(1, 1, output_dim))
        nn.init.normal_(self.disease_token, std=0.02)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=attn_heads,
            dropout=dropout,
            batch_first=True
        )
        self.output_norm = nn.LayerNorm(output_dim)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, node_features: torch.Tensor,
                granule_mask: torch.Tensor,
                granule_counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: (B, N, node_dim)
            granule_mask: (B, M, N)
            granule_counts: (B, M)

        Returns:
            graph_feature: (B, output_dim)
            granule_weights: (B, M, 1)
        """
        _assert_granule_shapes(node_features, granule_mask, granule_counts)
        B, N, C = node_features.shape

        node_transformed = self.node_to_granule(node_features)  # (B, N, output_dim)
        granule_mask = granule_mask.to(dtype=node_transformed.dtype)
        granule_tokens = torch.bmm(granule_mask, node_transformed)  # (B, M, output_dim)
        counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)
        granule_tokens = granule_tokens / counts_safe

        valid_granules = granule_counts > 0  # (B, M)
        empty_graphs = ~valid_granules.any(dim=1)
        if empty_graphs.any():
            valid_granules = valid_granules.clone()
            granule_tokens = granule_tokens.clone()
            valid_granules[empty_graphs, 0] = True
            granule_tokens[empty_graphs, 0] = 0

        disease_query = self.disease_token.expand(B, -1, -1)  # (B, 1, output_dim)
        attn_output, attn_weights = self.cross_attention(
            query=disease_query,
            key=granule_tokens,
            value=granule_tokens,
            key_padding_mask=~valid_granules,
            need_weights=True,
            average_attn_weights=True
        )

        graph_feature = self.output_norm(
            disease_query.squeeze(1) + self.output_dropout(attn_output.squeeze(1))
        )  # (B, output_dim)
        granule_weights = attn_weights.transpose(1, 2)  # (B, M, 1)

        return graph_feature, granule_weights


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
            pooling_type: "granule_aware", "dual_stream", "dual_scale_gated", "disease_token", "mean", "max", "attention"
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
        elif pooling_type == "dual_scale_gated":
            self.pooling = DualScaleGatedReadout(node_dim, output_dim, dropout)
            print("Dual-scale gated readout enabled")
        elif pooling_type == "disease_token":
            self.pooling = DiseaseTokenGranulePooling(node_dim, output_dim, dropout=dropout)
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
        if self.pooling_type in ["granule_aware", "dual_stream", "dual_scale_gated", "disease_token"]:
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


# Minimal smoke test:
# B, N, M, node_dim = 2, 200, 30, 32
# node_features = torch.randn(B, N, node_dim)
# granule_mask = torch.zeros(B, M, N)
# for m in range(M):
#     granule_mask[:, m, (m * N) // M:((m + 1) * N) // M] = 1
# granule_counts = granule_mask.sum(dim=-1)
# pool = DiseaseTokenGranulePooling(node_dim=node_dim, output_dim=128)
# graph_feature, granule_weights = pool(node_features, granule_mask, granule_counts)
# assert graph_feature.shape == (2, 128)
# assert granule_weights.shape == (2, 30, 1)
