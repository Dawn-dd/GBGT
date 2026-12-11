import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):
        # q: [B, h, L_q, d], k: [B, h, L_k, d], v: [B, h, L_k, d]
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))  # [B, h, L_q, L_k]
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v)  # [B, h, L_q, d]
        return out, attn


class StructuralGatingNetwork(nn.Module):
    """Structural gating network: F_struct -> head_weights"""

    def __init__(self, struct_feature_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.gating_mlp = nn.Sequential(
            nn.Linear(struct_feature_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_heads)
        )
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, struct_features: torch.Tensor) -> torch.Tensor:
        logits = self.gating_mlp(struct_features)
        head_weights = F.softmax(logits / self.temperature, dim=-1)
        return head_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, channels, dropout=0.1,
                 use_structural_gating=False, struct_feature_dim=4):
        super().__init__()
        self.n_head = n_head
        self.channels = channels
        self.d = channels // n_head
        self.use_structural_gating = use_structural_gating

        self.w_qs = nn.Linear(channels, channels, bias=False)
        self.w_ks = nn.Linear(channels, channels, bias=False)
        self.w_vs = nn.Linear(channels, channels, bias=False)
        self.fc = nn.Linear(channels, channels, bias=False)

        self.attention = ScaledDotProductAttention(
            temperature=self.d ** 0.5,
            attn_dropout=dropout
        )

        if use_structural_gating:
            self.gating_network = StructuralGatingNetwork(
                struct_feature_dim=struct_feature_dim,
                num_heads=n_head,
                dropout=dropout
            )

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(channels)

    def forward(self, q, k, v, mask=None, struct_features=None):
        residual = q
        B, L, C = q.shape
        h, d = self.n_head, self.d

        q = self.w_qs(q).view(B, L, h, d).transpose(1, 2)
        k = self.w_ks(k).view(B, -1, h, d).transpose(1, 2)
        v = self.w_vs(v).view(B, -1, h, d).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)  # [B,1,L,L]

        head_outputs, attn = self.attention(q, k, v, mask)

        if self.use_structural_gating and struct_features is not None:
            head_weights = self.gating_network(struct_features)
            head_outputs_t = head_outputs.transpose(1, 2)
            weighted = head_weights.unsqueeze(-1) * head_outputs_t
            out = weighted.sum(dim=2)
        else:
            out = head_outputs.transpose(1, 2).contiguous().view(B, L, C)

        out = self.dropout(self.fc(out))
        out = self.layer_norm(out + residual)
        return out, attn


class FFN(nn.Module):
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.lin1 = nn.Linear(channels, channels)
        self.lin2 = nn.Linear(channels, channels)
        self.layer_norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.layer_norm(x)
        x = self.dropout(x)
        x = F.relu(self.lin1(x))
        x = self.lin2(x) + residual
        return x


class PoolingByMultiheadAttention(nn.Module):
    """PMA: learnable seed vectors attend to input to produce pooled output."""

    def __init__(self, num_seeds, channels, n_head=4, dropout=0.1):
        super().__init__()
        self.seed_vectors = nn.Parameter(torch.randn(1000, num_seeds, channels))
        nn.init.xavier_uniform_(self.seed_vectors)
        self.attn = MultiHeadAttention(n_head, channels, dropout)
        self.ffn = FFN(channels, dropout)

    def forward(self, x, mask=None, struct_features=None):
        """x: (B, M, C) -> output: (B, num_seeds, C)"""
        seeds = self.seed_vectors.expand(x.size(0), -1, -1)
        pooled, _ = self.attn(seeds, x, x, mask=mask, struct_features=struct_features)
        return self.ffn(pooled)


class GranularBGALayer(nn.Module):
    """
    Batched granular dual-layer attention:
    - Intra-granule attention on all nodes (with block-diagonal mask)
    - Granule-level attention on aggregated granule features
    - Fuse and broadcast back to nodes
    """

    def __init__(self, n_head, channels, dropout=0.1,
                 use_structural_gating=False, struct_threshold=0.3,
                 use_pma=False, use_sparse_attention=False, sparse_neighbor_threshold=0.3):
        super().__init__()
        self.use_structural_gating = use_structural_gating
        self.use_pma = use_pma
        self.use_sparse_attention = use_sparse_attention
        self.sparse_neighbor_threshold = sparse_neighbor_threshold

        if use_structural_gating:
            from .structural_features import StructuralFeatureExtractor
            self.struct_extractor = StructuralFeatureExtractor(threshold=struct_threshold)
            struct_feature_dim = self.struct_extractor.get_feature_dim()
        else:
            struct_feature_dim = 4

        # Node-level components
        self.node_norm = nn.LayerNorm(channels)
        self.node_attn = MultiHeadAttention(
            n_head, channels, dropout,
            use_structural_gating=use_structural_gating,
            struct_feature_dim=struct_feature_dim
        )
        self.node_ffn = FFN(channels, dropout)

        # Granule-level components
        self.granule_norm = nn.LayerNorm(channels)
        self.granule_attn = MultiHeadAttention(
            n_head, channels, dropout,
            use_structural_gating=use_structural_gating,
            struct_feature_dim=struct_feature_dim
        )
        self.granule_ffn = FFN(channels, dropout)

        # Optional PMA pooling for granule features
        if use_pma:
            self.pma = PoolingByMultiheadAttention(
                num_seeds=1, channels=channels, n_head=n_head, dropout=dropout
            )

        self.fuse_lin = nn.Linear(2 * channels, channels)

    def _build_intra_granule_mask(self, granule_mask: torch.Tensor,
                                   granule_corr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Build attention mask for intra-granule attention.

        Args:
            granule_mask: (B, max_M, N)
            granule_corr: (B, max_M, max_M) optional, for sparse attention

        Returns:
            node_mask: (B, N, N) float, 1 where attention is allowed
        """
        # Basic intra-granule mask: nodes in same granule can attend to each other
        # mask^T @ mask: (B, N, max_M) @ (B, max_M, N) -> (B, N, N)
        node_mask = torch.bmm(granule_mask.transpose(1, 2), granule_mask)

        if self.use_sparse_attention and granule_corr is not None:
            # Extend to neighboring granules
            granule_adj = (granule_corr > self.sparse_neighbor_threshold).float()
            # node_mask += mask^T @ adj @ mask
            left = torch.bmm(granule_mask.transpose(1, 2), granule_adj)  # (B, N, max_M)
            neighbor_mask = torch.bmm(left, granule_mask)  # (B, N, N)
            node_mask = (node_mask + neighbor_mask).clamp(max=1.0)

        return node_mask

    def forward(self, x: torch.Tensor,
                granule_mask: torch.Tensor,
                granule_counts: torch.Tensor,
                corr_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Batched forward pass.

        Args:
            x: (B, N, C)
            granule_mask: (B, max_M, N) float
            granule_counts: (B, max_M) float
            corr_matrix: (B, N, N) optional

        Returns:
            x_out: (B, N, C)
        """
        B, N, C = x.shape
        device = x.device
        max_M = granule_mask.shape[1]

        counts_safe = granule_counts.unsqueeze(-1).clamp(min=1)  # (B, max_M, 1)

        # Extract structural features if needed
        struct_features_node = None
        if self.use_structural_gating and corr_matrix is not None:
            struct_features_node = self.struct_extractor(corr_matrix)  # (B, N, 4)

        x_normed = self.node_norm(x)

        # === Stage 1: Intra-granule attention (batched) ===
        # Build granule-level correlation for sparse attention
        granule_corr = None
        if self.use_sparse_attention and corr_matrix is not None:
            left = torch.bmm(granule_mask, corr_matrix)
            granule_corr = torch.bmm(left, granule_mask.transpose(1, 2))
            size_product = counts_safe * counts_safe.transpose(1, 2)
            granule_corr = granule_corr / size_product

        intra_mask = self._build_intra_granule_mask(granule_mask, granule_corr)  # (B, N, N)

        x_node, _ = self.node_attn(
            x_normed, x_normed, x_normed,
            mask=intra_mask,
            struct_features=struct_features_node
        )
        x_node = self.node_ffn(x_node)  # (B, N, C)

        # === Stage 2: Granule-level attention (batched) ===
        # Aggregate node features to granule level
        gran_feats = torch.bmm(granule_mask, x_node) / counts_safe  # (B, max_M, C)
        gran_feats = self.granule_norm(gran_feats)

        # Granule structural features
        gran_struct = None
        if self.use_structural_gating and corr_matrix is not None:
            if granule_corr is None:
                left = torch.bmm(granule_mask, corr_matrix)
                granule_corr = torch.bmm(left, granule_mask.transpose(1, 2))
                size_product = counts_safe * counts_safe.transpose(1, 2)
                granule_corr = granule_corr / size_product
            gran_struct = self.struct_extractor(granule_corr)  # (B, max_M, 4)

        # Padding mask for invalid granules
        gran_valid = (granule_counts > 0).float()  # (B, max_M)
        gran_attn_mask = gran_valid.unsqueeze(1) * gran_valid.unsqueeze(2)  # (B, M, M)

        gran_feats, _ = self.granule_attn(
            gran_feats, gran_feats, gran_feats,
            mask=gran_attn_mask,
            struct_features=gran_struct
        )
        gran_feats = self.granule_ffn(gran_feats)  # (B, max_M, C)

        # === Stage 3: Broadcast granule features back to nodes & fuse ===
        # (B, N, max_M) @ (B, max_M, C) -> (B, N, C)
        gran_broadcast = torch.bmm(granule_mask.transpose(1, 2), gran_feats)

        z = torch.cat([x_node, gran_broadcast], dim=-1)  # (B, N, 2C)
        x_out = F.relu(self.fuse_lin(z)) + x_node  # residual

        return x_out


class GranularBGABlock(nn.Module):
    """GranularBGALayer + DEC pooling, with batched granule support."""

    def __init__(self, input_feature_size, input_node_num, hidden_size,
                 output_node_num, pooling=True, nhead=4, dropout=0.1,
                 orthogonal=True, freeze_center=False, project_assignment=True,
                 use_structural_gating=False, struct_threshold=0.3,
                 use_pma=False, use_sparse_attention=False, sparse_neighbor_threshold=0.3, encoder_hidden=32):
        super().__init__()
        self.pooling = pooling

        # Auto-select compatible nhead
        for h in [nhead, 8, 4, 2, 1]:
            if input_feature_size % h == 0:
                nhead = h
                break

        self.layer = GranularBGALayer(
            n_head=nhead,
            channels=input_feature_size,
            dropout=dropout,
            use_structural_gating=use_structural_gating,
            struct_threshold=struct_threshold,
            use_pma=use_pma,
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
        """
        Args:
            x: (B, N, C)
            granule_mask: (B, max_M, N) float
            granule_counts: (B, max_M) float
            corr_matrix: (B, N, N) optional
        """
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
