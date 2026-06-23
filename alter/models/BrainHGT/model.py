import torch
import torch.nn as nn
from omegaconf import DictConfig
from .components.attention import LSRATransformerEncoder
from .components.clustering import PriorGuidedClustering
from .utils import calculate_shortest_path_distances, get_dice


class BrainHGT(nn.Module):
    def __init__(self, cfg: DictConfig):
        super().__init__()

        num_nodes = cfg.dataset.node_sz
        node_feature_sz = cfg.dataset.node_feature_sz
        dim_hidden = cfg.model.dim_hidden
        num_heads = cfg.model.num_heads
        num_layers = cfg.model.num_layers
        dropout = cfg.model.dropout
        dim_feedforward = cfg.model.dim_feedforward
        num_clusters = cfg.model.num_communities
        encoder_hidden_dim = cfg.model.encoder_hidden_dim
        num_class = cfg.dataset.get("num_class", 2)
        dice_prior = get_dice(cfg.model.dice_path)

        # 动态将聚类数设置为先验矩阵的实际列数，解决 17 vs 18 的冲突
        num_clusters = dice_prior.shape[1]

        self.embedding = nn.Linear(in_features=node_feature_sz, out_features=dim_hidden)

        self.lsra_layers = nn.ModuleList([
            LSRATransformerEncoder(d_model=dim_hidden, nhead=num_heads, dim_feedforward=dim_feedforward, dropout=dropout)
            for _ in range(num_layers)
        ])
        

        self.embedding = nn.Linear(in_features=node_feature_sz, out_features=dim_hidden)

        self.lsra_layers = nn.ModuleList([
            LSRATransformerEncoder(d_model=dim_hidden, nhead=num_heads, dim_feedforward=dim_feedforward, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.clustering_module = PriorGuidedClustering(
            cluster_number=num_clusters,
            embedding_dimension=dim_hidden,
            node_number=num_nodes,
            dice_prior=dice_prior,
            encoder_hidden_dimension=encoder_hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(dim_hidden, 32),
            nn.LeakyReLU(),
            nn.Linear(32, num_class)
        )

    def forward(self, time_series, node_feature: torch.Tensor, sample_ids=None):
        # node_feature is actually correlation matrix (B, N, N) from dataloader
        # We use it as both adjacency matrix and node features
        corr_matrix = node_feature  # (B, N, N)

        # Construct adjacency matrix by thresholding
        adj = (corr_matrix.abs() > 0.3).float()  # (B, N, N)

        shp = calculate_shortest_path_distances(adj)

        # Use correlation matrix rows as node features
        node_feat = corr_matrix  # (B, N, N) - each row is a node's feature

        node_embed = self.embedding(node_feat)

        # Node-level Feature Learning (LSRA)
        node_interaction = None
        for lsra_layer in self.lsra_layers:
            node_embed, node_interaction = lsra_layer(node_embed, sph=shp)

        # Community-level Feature Learning
        community_features, assignment, community_interaction = self.clustering_module(node_embed)

        # Classification
        graph_representation = torch.mean(community_features, dim=1)
        output = self.classifier(graph_representation)

        return output, node_interaction, assignment, community_interaction