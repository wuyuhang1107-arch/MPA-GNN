import torch
import numpy as np
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, Amazon, Coauthor, WikiCS, DeezerEurope
from torch_geometric.data import Data, InMemoryDataset
from ogb.nodeproppred import NodePropPredDataset
from torch_geometric.datasets import Actor, CoraFull, HeterophilousGraphDataset

class UnifiedDataset(InMemoryDataset):
    def __init__(self, data, root=None, transform=None):
        super().__init__(root, transform)
        self.data, self.slices = self.collate([data])
        self._num_classes = int(data.y.max()) + 1
        self._num_node_features = data.x.size(1)

    @property
    def num_classes(self): return self._num_classes
    @property
    def num_node_features(self): return self._num_node_features
    def _download(self): pass
    def _process(self): pass

def load_npz_dataset(path):
    raw = np.load(path, allow_pickle=True)
    x = torch.tensor(raw['node_features'], dtype=torch.float)
    y = torch.tensor(raw['node_labels'], dtype=torch.long)
    edge_index = torch.tensor(raw['edges'], dtype=torch.long).t().contiguous()

    def process_mask(mask_array):
        return torch.tensor(mask_array, dtype=torch.bool).flatten()[:x.size(0)]

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=process_mask(raw['train_masks']),
                val_mask=process_mask(raw['val_masks']),
                test_mask=process_mask(raw['test_masks']))
    return UnifiedDataset(data)

def load_dataset(name):
    if name in ['Cora', 'CiteSeer', 'PubMed']:
        return UnifiedDataset(Planetoid(root='./data', name=name, transform=T.NormalizeFeatures())[0])
    elif name == 'CoraFull':
        return UnifiedDataset(CoraFull(root='./data/CoraFull', transform=T.NormalizeFeatures())[0])
    elif name in ['Computers', 'Photo']:
        return UnifiedDataset(Amazon(root='./data/Amazon', name=name, transform=T.NormalizeFeatures())[0])
    elif name in ['CS', 'Physics']:
        return UnifiedDataset(Coauthor(root='./data/Coauthor', name=name, transform=T.NormalizeFeatures())[0])
    elif name == 'DeezerEurope':
        return UnifiedDataset(DeezerEurope(root='./data', transform=T.NormalizeFeatures())[0])
    elif name == 'WikiCS':
        return UnifiedDataset(WikiCS(root='./data', transform=T.NormalizeFeatures())[0])
    elif name == 'Actor':
        return load_npz_dataset('./data/actor.npz')
    elif name == 'Squirrel':
        return load_npz_dataset('./data/squirrel_filtered.npz')
    elif name == 'Chameleon':
        return load_npz_dataset('./data/chameleon_filtered.npz')
    elif name in ['roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions']:
        return UnifiedDataset(HeterophilousGraphDataset(root='./data', name=name, transform=T.NormalizeFeatures())[0])
    elif name == 'ogbn-arxiv':
        dataset = NodePropPredDataset(name='ogbn-arxiv', root='./data')
        split_idx = dataset.get_idx_split()
        graph, labels = dataset[0]
        data = Data(x=torch.tensor(graph['node_feat'], dtype=torch.float),
                    edge_index=torch.tensor(graph['edge_index'], dtype=torch.long),
                    y=torch.tensor(labels).squeeze())
        data.train_mask = torch.zeros(data.y.size(0), dtype=torch.bool)
        data.val_mask = torch.zeros(data.y.size(0), dtype=torch.bool)
        data.test_mask = torch.zeros(data.y.size(0), dtype=torch.bool)
        data.train_mask[split_idx['train']] = True
        data.val_mask[split_idx['valid']] = True
        data.test_mask[split_idx['test']] = True
        return UnifiedDataset(data)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

def split_masks(data, seed):
    torch.manual_seed(seed)
    perm = torch.randperm(data.num_nodes)
    n_train = int(0.5 * data.num_nodes)
    n_val = int(0.25 * data.num_nodes)

    for key, indices in zip(['train_mask', 'val_mask', 'test_mask'],
                            [perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]]):
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[indices] = True
        setattr(data, key, mask)
    return data