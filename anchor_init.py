import torch
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, FastICA
from sklearn.cluster import KMeans, MiniBatchKMeans, SpectralClustering
from sklearn.mixture import GaussianMixture

def select_anchors_community_aware_optimized(data, num_anchors, rho=0.1, device=None,
                                             pca_dim=2, spatial_method='pca', semantic_method='spectral'):
    X = data.x.cpu().numpy()
    N = X.shape[0]
    edge_index = data.edge_index.cpu()
    actual_pca_dim = min(pca_dim, X.shape[1])

    def topk_by_value(indices, values, k):
        if len(indices) <= k: return list(indices)
        top_k_local_idx = np.argsort(values)[-k:]
        return [indices[i] for i in top_k_local_idx]

    # Step 1: Spatial Partition
    if spatial_method == 'pca':
        X_space = PCA(n_components=actual_pca_dim).fit_transform(X)
    elif spatial_method == 'fastica':
        X_space = FastICA(n_components=actual_pca_dim, random_state=42).fit_transform(X)
    else:
        X_space = X

    spatial_labels = KMeans(n_clusters=num_anchors, random_state=42, n_init=10).fit_predict(X_space)

    # Step 2: Semantic Proxy
    n_pseudo_classes = max(5, int(num_anchors))
    if semantic_method == 'spectral':
        try:
            if N > 20000: raise MemoryError()
            adj_matrix = sp.coo_matrix((np.ones(edge_index.size(1)), (edge_index[0], edge_index[1])), shape=(N, N))
            Y_pseudo = SpectralClustering(n_clusters=n_pseudo_classes, affinity='precomputed',
                                          assign_labels='discretize', random_state=42).fit_predict(adj_matrix)
        except:
            Y_pseudo = MiniBatchKMeans(n_clusters=n_pseudo_classes, batch_size=1024, n_init=3,
                                       random_state=42).fit_predict(X)
    elif semantic_method == 'kmeans_feat':
        Y_pseudo = MiniBatchKMeans(n_clusters=n_pseudo_classes, batch_size=1024, n_init=3, random_state=42).fit_predict(X)
    elif semantic_method == 'gmm':
        Y_pseudo = GaussianMixture(n_components=n_pseudo_classes, random_state=42).fit_predict(X)

    unique_classes = np.unique(Y_pseudo)
    class_map = {c: i for i, c in enumerate(unique_classes)}
    Y_pseudo_mapped = np.array([class_map[c] for c in Y_pseudo])

    deg = torch.zeros(N, dtype=torch.long)
    deg.index_add_(0, edge_index[0], torch.ones(edge_index.size(1), dtype=torch.long))
    degrees = deg.numpy()

    target_r_c = np.ceil(rho * num_anchors * (np.bincount(Y_pseudo_mapped) / N)).astype(int)
    Count = np.zeros(len(unique_classes), dtype=int)
    anchor_indices = []

    # Step 3: Cluster-wise Selection
    for j in range(num_anchors):
        V_j = np.where(spatial_labels == j)[0]
        if len(V_j) == 0: continue

        S_candidates = []
        for c in np.unique(Y_pseudo_mapped[V_j]):
            V_jc_indices = np.where((Y_pseudo_mapped == c) & (spatial_labels == j))[0]
            if len(V_jc_indices) > 0:
                S_candidates.extend(topk_by_value(V_jc_indices, degrees[V_jc_indices], k=2))

        S_candidates = np.array(list(set(S_candidates)))
        if len(S_candidates) == 0:
            S_candidates = np.array(topk_by_value(V_j, degrees[V_j], k=5))

        max_local_deg = max(np.max(degrees[V_j]), 1.0)
        S_scores = np.zeros(len(S_candidates))

        for idx, u in enumerate(S_candidates):
            c = Y_pseudo_mapped[u]
            minor_bonus = 2.0 if Count[c] < target_r_c[c] else 0.0
            if Count[c] < target_r_c[c] / 2: minor_bonus += 1.0
            S_scores[idx] = (degrees[u] / max_local_deg) + minor_bonus * 10.0

        a_final = S_candidates[np.argmax(S_scores)]
        anchor_indices.append(a_final)
        Count[Y_pseudo_mapped[a_final]] += 1

    # Step 4: Completion
    anchor_indices = list(set(anchor_indices))
    if len(anchor_indices) < num_anchors:
        remaining_array = np.array(list(set(range(N)) - set(anchor_indices)))
        if len(remaining_array) > 0:
            completion_scores = degrees[remaining_array].astype(np.float64)
            for c in np.where(Count < target_r_c)[0]:
                completion_scores[Y_pseudo_mapped[remaining_array] == c] += 2.0 * np.max(degrees)
            top_k_idx = np.argsort(completion_scores)[-(num_anchors - len(anchor_indices)):]
            anchor_indices.extend(remaining_array[top_k_idx].tolist())

    return data.x[anchor_indices].to(device) if device else data.x[anchor_indices]

def initialize_anchors(data, method, num_anchors, args, device=None, pca_dim=2):
    """注意这里增加了 args 参数，解除了与 main.py 的耦合"""
    deg = torch.zeros(data.num_nodes, dtype=torch.long, device=data.edge_index.device)
    deg.index_add_(0, data.edge_index[0],
                   torch.ones(data.edge_index.size(1), dtype=torch.long, device=data.edge_index.device))
    degrees = deg.cpu().numpy()

    if method == 'random':
        anchor_indices = np.random.choice(data.num_nodes, num_anchors, replace=False)
        anchor_feats = data.x[anchor_indices]
    elif method == 'degree':
        anchor_indices = np.argsort(-degrees)[:num_anchors]
        anchor_feats = data.x[anchor_indices]
    elif method == 'kmeans':
        coords = PCA(n_components=min(pca_dim, data.x.shape[1])).fit_transform(data.x.cpu().numpy())
        cluster_labels = KMeans(n_clusters=num_anchors, random_state=42, n_init=10).fit_predict(coords)
        anchor_indices = [idx[np.argmax(degrees[idx])] for c in range(num_anchors) if
                          len((idx := np.where(cluster_labels == c)[0])) > 0]

        anchor_indices = list(set(anchor_indices))
        if len(anchor_indices) < num_anchors:
            rest = list(set(range(data.num_nodes)) - set(anchor_indices))
            anchor_indices.extend(list(np.array(rest)[np.argsort(-degrees[rest])][:num_anchors - len(anchor_indices)]))
        anchor_feats = data.x[anchor_indices]
    elif method in ['semantic', 'multi_prior']:
        return select_anchors_community_aware_optimized(
            data, num_anchors, device=device, pca_dim=pca_dim,
            spatial_method=getattr(args, 'spatial_method', 'pca'),
            semantic_method=getattr(args, 'semantic_method', 'spectral')
        ).detach()
    else:
        raise ValueError(f"Unsupported anchor init method: {method}")

    return anchor_feats.to(device).detach() if device else anchor_feats.detach()