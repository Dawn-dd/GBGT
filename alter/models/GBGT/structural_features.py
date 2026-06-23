import torch
import torch.nn as nn
import torch.nn.functional as F


class StructuralFeatureExtractor(nn.Module):
    """
    轻量级结构特征提取（用于门控网络）
    
    特征包括：
    1. 度数（Degree）
    2. 聚类系数（Clustering Coefficient）
    3. 符号连接强度（Positive/Negative Strength）
    """
    
    def __init__(self, threshold: float = 0.3):
        super().__init__()
        self.threshold = threshold
        # 特征维度：Degree + Clustering + Pos_Strength + Neg_Strength
        self.feature_dim = 4
    
    def forward(self, corr_matrix: torch.Tensor) -> torch.Tensor:
        """
        Args:
            corr_matrix: (B, N, N) 相关矩阵
        
        Returns:
            struct_features: (B, N, 4)
        """
        B, N, _ = corr_matrix.shape
        device = corr_matrix.device
        
        # 1. 度数
        adj = (torch.abs(corr_matrix) > self.threshold).float()
        degree = adj.sum(dim=-1).unsqueeze(-1)  # (B, N, 1)
        
        # 2. 聚类系数（简化版：三角形密度）
        adj_squared = torch.bmm(adj, adj)  # (B, N, N)
        triangles = (adj * adj_squared).sum(dim=-1)  # (B, N)
        possible_triangles = degree.squeeze(-1) * (degree.squeeze(-1) - 1)  # (B, N)
        clustering = triangles / (possible_triangles + 1e-8)
        clustering = clustering.unsqueeze(-1)  # (B, N, 1)
        
        # 3. 符号连接强度
        corr_pos = F.relu(corr_matrix)
        corr_neg = F.relu(-corr_matrix)
        
        pos_strength = torch.where(
            corr_pos > self.threshold,
            corr_pos,
            torch.zeros_like(corr_pos)
        ).sum(dim=-1).unsqueeze(-1)  # (B, N, 1)
        
        neg_strength = torch.where(
            corr_neg > self.threshold,
            corr_neg,
            torch.zeros_like(corr_neg)
        ).sum(dim=-1).unsqueeze(-1)  # (B, N, 1)
        
        # 拼接
        struct_features = torch.cat([
            degree,        # (B, N, 1)
            clustering,    # (B, N, 1)
            pos_strength,  # (B, N, 1)
            neg_strength   # (B, N, 1)
        ], dim=-1)  # (B, N, 4)
        
        # 归一化
        struct_features = F.layer_norm(struct_features, [self.feature_dim])
        
        return struct_features
    
    def get_feature_dim(self) -> int:
        return self.feature_dim