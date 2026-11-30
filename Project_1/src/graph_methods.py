"""Connected symmetric kNN graphs and a sparse diffusion-map implementation.

Diffusion maps uses W_ij=exp(-d_ij^2/epsilon) on the union kNN graph,
epsilon=median positive squared edge distance; W_ii=1. Density normalization
K=Q^-alpha W Q^-alpha precedes Markov row normalization P=D^-1 K.
We solve its symmetric conjugate S=D^-1/2 K D^-1/2 and convert eigenvectors
back to right eigenvectors of P. Exclude the stationary eigenvector; select
the largest positive nontrivial eigenvalues and return lambda^t * psi.
Eigenvalues measure persistence under this kernel, NOT explained variance.
This is a truncated sparse-kernel approximation, without out-of-sample extension.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors


def neighbor_graph(X, n_neighbors, *, weighted=False):
    nn = NearestNeighbors(n_neighbors=n_neighbors).fit(X)
    distances, indices = nn.kneighbors()
    rows = np.repeat(np.arange(X.shape[0]), n_neighbors)
    epsilon = 1.0
    if weighted:
        positive = distances[distances > 0] ** 2
        if not positive.size:
            raise ValueError("Degenerate graph: all neighbor distances are zero.")
        epsilon = float(np.median(positive))
        values = np.exp(-np.minimum(distances.ravel() ** 2 / epsilon, 700))
    else:
        values = np.ones(indices.size)
    graph = sparse.csr_matrix((values, (rows, indices.ravel())), shape=(len(indices), len(indices)))
    graph = graph.maximum(graph.T)
    components = int(connected_components(graph)[0])
    if components != 1:
        raise ValueError(f"Neighborhood graph has {components} disconnected components; increase neighbors or choose another method.")
    return graph, {"graph_components": components, "graph_edges": int(graph.nnz // 2),
                   "graph_construction": "symmetric union kNN; Euclidean distance", "kernel_epsilon": epsilon}


class DiffusionMap:
    def __init__(self, n_components, n_neighbors, alpha, diffusion_time, seed):
        self.n_components, self.n_neighbors = n_components, n_neighbors
        self.alpha, self.diffusion_time, self.seed = alpha, diffusion_time, seed

    def fit_transform(self, X):
        W, diagnostics = neighbor_graph(X, self.n_neighbors, weighted=True)
        W.setdiag(1.0)
        q = np.asarray(W.sum(axis=1)).ravel()
        K = sparse.diags(q ** -self.alpha) @ W @ sparse.diags(q ** -self.alpha)
        degree = np.asarray(K.sum(axis=1)).ravel()
        S = sparse.diags(degree ** -.5) @ K @ sparse.diags(degree ** -.5)
        values, vectors = eigsh(S, k=self.n_components + 1, which="LA", tol=1e-7,
                                 v0=np.random.default_rng(self.seed).normal(size=X.shape[0]))
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        if not np.isclose(values[0], 1, atol=1e-5) or np.any(values[1:] <= 0):
            raise ValueError("Diffusion spectrum lacks requested positive nontrivial eigenvalues.")
        psi = degree[:, None] ** -.5 * vectors[:, 1:] * np.sqrt(degree.sum())
        self.diagnostics_ = {**diagnostics, "diffusion_eigenvalues": values[1:].tolist(),
                             "stationary_eigenvalue": float(values[0]),
                             "kernel_normalization": "Q^-alpha W Q^-alpha, then Markov row normalization",
                             "eigenvector_selection": "largest positive nontrivial right eigenvectors; stationary excluded"}
        return psi * values[1:] ** self.diffusion_time
