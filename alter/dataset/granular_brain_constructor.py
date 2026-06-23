import numpy as np
import networkx as nx
from collections import deque

class GranularBrainConstructor:
    def __init__(self,
                 homogeneity_threshold: float = 0.7,
                 max_split_depth: int = 3,
                 min_granule_size: int = 3,
                 corr_threshold: float = 0.3):
        """
        基于 ROI 时间序列同质性 + 相关图 的粒球构造器

        homogeneity_threshold: 同质性阈值，越高表示粒球内部需要越相似才停止分裂
        max_split_depth:      最大递归深度
        min_granule_size:     粒球最小大小
        corr_threshold:       构图时的相关性阈值（绝对值小于该值的边会被忽略）
        """
        self.homogeneity_threshold = homogeneity_threshold
        self.max_split_depth = max_split_depth
        self.min_granule_size = min_granule_size
        self.corr_threshold = corr_threshold

    # -------- 同质性计算 --------
    def compute_homogeneity(self, ts_group: np.ndarray) -> float:
        """
        ts_group: (n_rois, T)
        返回粒球内同质性 [0,1]，简单用相关系数平均。
        """
        if ts_group.shape[0] <= 1:
            return 1.0

        # 去掉标准差为 0 的时间序列，避免 corrcoef 报警
        stds = ts_group.std(axis=1)
        mask = stds > 1e-6
        if mask.sum() <= 1:
            return 1.0

        ts_valid = ts_group[mask]
        corr = np.corrcoef(ts_valid)
        corr = np.nan_to_num(corr, nan=0.0)

        if corr.shape[0] <= 1:
            return 1.0

        upper = corr[np.triu_indices_from(corr, k=1)]
        return float(upper.mean())

    # -------- 基于相关矩阵构图 --------
    def _build_corr_graph(self,
                          roi_indices: list[int],
                          corr_all: np.ndarray) -> nx.Graph:
        """
        根据全局相关矩阵，在当前粒球内构建一张无向图。
        只保留 |corr| >= self.corr_threshold 的边。
        """
        G = nx.Graph()
        # 添加节点
        for i in roi_indices:
            G.add_node(i)

        # 添加边
        n = len(roi_indices)
        for idx_i in range(n):
            for idx_j in range(idx_i + 1, n):
                u = roi_indices[idx_i]
                v = roi_indices[idx_j]
                w = float(corr_all[u, v])
                if np.isnan(w):
                    continue
                if abs(w) >= self.corr_threshold:
                    G.add_edge(u, v, weight=w)

        return G

    # -------- 多源 BFS，把节点分配给两个中心 --------
    def _assign_to_two_centers(self,
                               G: nx.Graph,
                               centers: list[int]) -> tuple[list[int], list[int]]:
        """
        参考 GBGC 的多源 BFS，将图中节点分配给两个中心。
        返回两个簇对应的节点列表 (cluster_a, cluster_b)。
        """
        assert len(centers) == 2
        c1, c2 = centers

        center_nodes_dict = {c1: set(), c2: set()}
        queues = {c1: deque([c1]), c2: deque([c2])}
        visited_center = {c1: c1, c2: c2}

        while queues[c1] or queues[c2]:
            for c in (c1, c2):
                if not queues[c]:
                    continue
                cur = queues[c].popleft()
                center_nodes_dict[c].add(cur)
                for nb in G.neighbors(cur):
                    if nb not in visited_center:
                        visited_center[nb] = c
                        queues[c].append(nb)

        cluster_a = list(center_nodes_dict[c1])
        cluster_b = list(center_nodes_dict[c2])

        # 可能还有孤立点（没有被 BFS 到），给它们就近分配或随机分配
        all_nodes = set(G.nodes())
        assigned = set(cluster_a) | set(cluster_b)
        remaining = list(all_nodes - assigned)
        for k, node in enumerate(remaining):
            if k % 2 == 0:
                cluster_a.append(node)
            else:
                cluster_b.append(node)

        return cluster_a, cluster_b

    # --------二分函数 --------
    def split_granule(self,
                      roi_indices: list[int],
                      ts_all: np.ndarray,
                      corr_all: np.ndarray | None = None) -> list[list[int]]:
        # 粒球太小无法再切
        if len(roi_indices) < 2 * self.min_granule_size:
            return [roi_indices]

        if corr_all is None:
            # 没有相关矩阵信息就不切
            return [roi_indices]

        # 1) 先用当前 corr_threshold 构图
        G = self._build_corr_graph(roi_indices, corr_all)
        # 如果图几乎没边，可以尝试降低阈值再构一次
        if G.number_of_edges() == 0:
            # 临时降一档阈值再试
            old_th = self.corr_threshold
            tmp_th = max(0.0, old_th * 0.5)
            if tmp_th < old_th:
                self.corr_threshold = tmp_th
                G = self._build_corr_graph(roi_indices, corr_all)
                self.corr_threshold = old_th
            # 如果还是没边，就不分裂
            if G.number_of_edges() == 0:
                return [roi_indices]

        if G.number_of_nodes() < 2:
            return [roi_indices]

        # 2) 选两个中心
        degree_dict = dict(G.degree())
        if len(degree_dict) < 2:
            return [roi_indices]
        sorted_nodes = sorted(degree_dict, key=degree_dict.get, reverse=True)
        centers = sorted_nodes[:2]

        # 3) 多源 BFS
        cluster_a, cluster_b = self._assign_to_two_centers(G, centers)

        # 4) 如果某一边太小
        if len(cluster_a) < self.min_granule_size or len(cluster_b) < self.min_granule_size:
            # 把较小一边合并到较大一边的一部分，或者 simple split
            all_nodes = list(roi_indices)
            mid = len(all_nodes) // 2
            g1, g2 = all_nodes[:mid], all_nodes[mid:]
            if len(g1) >= self.min_granule_size and len(g2) >= self.min_granule_size:
                return [g1, g2]
            else:
                return [roi_indices]

        return [cluster_a, cluster_b]

    # -------- 递归分裂 --------
    def _recursive_split(self,
                         granule: list[int],
                         ts_all: np.ndarray,
                         corr_all: np.ndarray | None,
                         depth: int) -> list[list[int]]:
        """
        granule: 当前粒球包含的 ROI 索引列表
        ts_all:  所有 ROI 的时间序列 (N, T)
        """
        # 停止条件：深度到达上限，或者粒球太小
        if depth >= self.max_split_depth or len(granule) < 2 * self.min_granule_size:
            return [granule]

        # 计算当前粒球的同质性
        ts_group = ts_all[granule]
        hom = self.compute_homogeneity(ts_group)

        # 同质性已经足够高，则不再分裂
        if hom >= self.homogeneity_threshold:
            return [granule]

        # 尝试二分
        sub_granules = self.split_granule(granule, ts_all, corr_all)
        if len(sub_granules) == 1:
            # 分裂失败（或不合理），保持原粒球
            return [granule]

        out = []
        for g in sub_granules:
            out.extend(self._recursive_split(g, ts_all, corr_all, depth + 1))
        return out

    # -------- 对单个样本构建粒球 --------
    def build_granules(self,
                       timeseries_data: np.ndarray,
                       correlation_matrix: np.ndarray | None = None) -> list[list[int]]:
        """
        为单个样本构建粒球
        timeseries_data: (N, T)
        correlation_matrix: (N, N) 或 None
        """
        if timeseries_data.ndim != 2:
            raise ValueError("timeseries_data must be 2D array with shape (N, T)")

        N, T = timeseries_data.shape
        if N <= self.min_granule_size:
            return [list(range(N))]

        granule0 = list(range(N))
        granules = self._recursive_split(granule0, timeseries_data, correlation_matrix, depth=0)

        # 去掉过小粒球
        granules = [g for g in granules if len(g) >= self.min_granule_size]
        if not granules:
            granules = [granule0]
        return granules