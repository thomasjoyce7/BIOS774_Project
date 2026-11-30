"""Bounded aggregate geometry on raw numeric features, never a retained approach."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits

INSPECTION_KEYS = ("n_samples", "n_features", "original_shape", "kind", "is_sparse",
                   "missing_values", "overall_missingness", "infinite_values", "sparsity",
                   "value_min", "value_max", "nonnegative_integer_values", "storage_bytes",
                   "dense_float64_bytes")
GEOMETRY_KEYS = ("status", "sample_size", "feature_count", "seed", "reference", "pairwise_quantiles",
                 "nearest_neighbor_quantiles", "graph_neighbors", "graph_components",
                 "scree_method", "scree_variance_ratio")


def compact_inspection(summary):
    result = {k: summary[k] for k in INSPECTION_KEYS if k in summary}
    if "geometry" in summary:
        result["geometry"] = {k: summary["geometry"][k] for k in GEOMETRY_KEYS if k in summary["geometry"]}
    return result


def geometric_diagnostics(X, *, seed=774):
    """At most 256 rows, 512 seeded features, and ten scree components.

    No imputation or transformation is inferred here. Feature subsampling and raw
    units limit interpretation; these diagnostics are not retained fitted methods.
    """
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(X.shape[0], min(256, X.shape[0]), replace=False))
    if not sparse.issparse(X):
        X = np.asarray(X).reshape(X.shape[0], -1)
    cols = np.sort(rng.choice(X.shape[1], min(512, X.shape[1]), replace=False))
    sample = X[rows][:, cols].astype(float)
    if not np.isfinite(sample.data if sparse.issparse(sample) else sample).all():
        return {"status": "skipped: sampled values are nonfinite"}
    with threadpool_limits(limits=2):
        distances = pairwise_distances(sample)
        pairwise = distances[np.triu_indices(len(rows), 1)]
        np.fill_diagonal(distances, np.inf)
        neighbors = min(10, len(rows) - 1)
        graph = kneighbors_graph(sample, neighbors, include_self=False)
        graph = graph.maximum(graph.T)
        result = {"status": "complete", "sample_size": len(rows), "feature_count": len(cols),
                  "seed": seed, "reference": "raw units; seeded row/feature subset; diagnostic only",
                  "pairwise_quantiles": np.quantile(pairwise, [0, .25, .5, .75, 1]).tolist(),
                  "nearest_neighbor_quantiles": np.quantile(distances.min(axis=1), [0, .5, 1]).tolist(),
                  "graph_neighbors": neighbors, "graph_components": int(connected_components(graph)[0])}
        k = min(10, len(rows) - 1, len(cols) - 1)
        if k >= 2 and pairwise.max() > 0:
            model = TruncatedSVD(k, random_state=seed) if sparse.issparse(sample) else PCA(k, svd_solver="randomized", random_state=seed)
            model.fit(sample)
            if np.isfinite(model.explained_variance_ratio_).all():
                result.update(scree_method="uncentered_svd" if sparse.issparse(sample) else "centered_pca",
                              scree_variance_ratio=model.explained_variance_ratio_.tolist())
    return result
