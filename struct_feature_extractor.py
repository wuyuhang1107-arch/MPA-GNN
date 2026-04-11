import torch
import networkx as nx
from torch_geometric.utils import to_networkx, degree

class StructFeatureExtractor:
    def __init__(self, num_anchors=5, anchor_method='pagerank', max_spe_dist=10):
        self.num_anchors = num_anchors
        self.anchor_method = anchor_method
        self.max_spe_dist = max_spe_dist

    def compute_degree(self, edge_index, num_nodes):
        return degree(edge_index[0], num_nodes=num_nodes)

    def compute_pagerank(self, data):
        G = to_networkx(data, to_undirected=True)
        pr = nx.pagerank(G)
        pr_tensor = torch.zeros(data.num_nodes)
        for i in range(data.num_nodes):
            pr_tensor[i] = pr.get(i, 0.0)
        return pr_tensor

    def compute_anchor_spe(self, data):
        G = to_networkx(data, to_undirected=True)
        num_nodes = data.num_nodes

        # 选择 anchor 节点
        if self.anchor_method == 'pagerank':
            pr = nx.pagerank(G)
            anchor_ids = sorted(pr, key=pr.get, reverse=True)[:self.num_anchors]
        elif self.anchor_method == 'degree':
            degs = dict(G.degree)
            anchor_ids = sorted(degs, key=degs.get, reverse=True)[:self.num_anchors]
        elif self.anchor_method == 'random':
            anchor_ids = torch.randperm(num_nodes)[:self.num_anchors].tolist()
        else:
            raise ValueError("Invalid anchor_method")

        # 计算 SPE: 每个节点到每个 anchor 的最短路径跳数
        spe = torch.full((num_nodes, self.num_anchors), fill_value=self.max_spe_dist, dtype=torch.float)
        for j, anchor in enumerate(anchor_ids):
            lengths = nx.single_source_shortest_path_length(G, source=anchor, cutoff=self.max_spe_dist)
            for node_id, dist in lengths.items():
                spe[node_id, j] = dist

        return spe

    def extract_all(self, data):

        deg = self.compute_degree(data.edge_index, data.num_nodes)

        pr = self.compute_pagerank(data)

        spe = self.compute_anchor_spe(data)
        return deg, pr, spe