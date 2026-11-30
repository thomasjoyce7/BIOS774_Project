"""Bounded quantitative evaluation in explicit reference spaces."""
from time import perf_counter
import numpy as np
from scipy import sparse
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score, pairwise_distances


def evaluation_rows(outputs, *, seed=774, max_samples=500):
    """Use the same rows in every representation, including nonlinear subsets."""
    common = outputs[0].row_indices
    for result in outputs[1:]:
        common = np.intersect1d(common, result.row_indices)
    return np.sort(np.random.default_rng(seed).choice(common, min(max_samples, len(common)), replace=False))


def evaluate(X, result, *, labels=None, neighborhoods=True, seed=774, max_samples=500,
             row_indices=None, reference_id=None):
    """Compare embeddings to processed features, using a recorded row subset."""
    start = perf_counter()
    rng = np.random.default_rng(seed)
    if row_indices is None:
        local = np.sort(rng.choice(len(result.embedding), min(max_samples, len(result.embedding)), replace=False))
    else:
        positions = {int(row): i for i, row in enumerate(result.row_indices)}
        local = np.array([positions[int(row)] for row in row_indices])
    rows = result.row_indices[local]
    Z = result.embedding[local]
    reference = X[rows]
    metrics = {"method": result.name, "n_samples": len(result.embedding),
               "n_components": result.embedding.shape[1], "runtime_seconds": result.runtime_seconds,
               "parameters": result.parameters, "evaluation_row_indices": rows.tolist(),
               "warnings": list(result.warnings), "reference_space": "preprocessed selected features",
               "reference_id": reference_id}
    if hasattr(result.model, "explained_variance_ratio_"):
        ratios = result.model.explained_variance_ratio_
        metrics["explained_variance_ratio"] = ratios.tolist()
        metrics["explained_variance_ratio_sum"] = float(ratios.sum())
        metrics["cumulative_explained_variance"] = np.cumsum(ratios).tolist()
        metrics["plot_2d_explained_variance"] = float(ratios[:2].sum())
        target = result.parameters.get("variance_target")
        if target is not None:
            metrics["variance_target_shortfall"] = float(max(0, target - ratios.sum()))
        metrics["variance_interpretation"] = "centered PCA" if result.name == "pca" else "uncentered SVD projected variance; not centered PCA"
        # Bounded row blocks avoid materializing a full dense reconstruction.
        squared_error = 0.0
        for offset in range(0, len(rows), 32):
            original = reference[offset:offset + 32]
            if sparse.issparse(original):
                original = original.toarray()
            residual = original - result.model.inverse_transform(Z[offset:offset + 32])
            squared_error += float(np.square(residual).sum())
        metrics["reconstruction_mse_sample"] = squared_error / (len(rows) * X.shape[1])
    if hasattr(result.model, "diagnostics_"):
        metrics.update(result.model.diagnostics_)
    if result.name == "sparse_pca":
        squared_error = 0.0
        for offset in range(0, len(rows), 32):
            original = reference[offset:offset + 32]
            if sparse.issparse(original):
                original = original.toarray()
            reconstruction = Z[offset:offset + 32] @ result.model.components_ + result.model.mean_
            squared_error += float(np.square(original - reconstruction).sum())
        metrics["reconstruction_mse_sample"] = squared_error / (len(rows) * X.shape[1])
    if neighborhoods and len(rows) >= 5:
        k = min(10, (len(rows) - 1) // 2)
        metrics["trustworthiness_neighbors"] = k
        metrics["trustworthiness"] = float(trustworthiness(reference, Z, n_neighbors=k))
        # Continuity is trustworthiness with reference/embedding distances reversed.
        metrics["continuity"] = continuity(reference, Z, k)
        if Z.shape[1] > 2:
            metrics["plot_2d_trustworthiness"] = float(trustworthiness(reference, Z[:, :2], n_neighbors=k))
            metrics["plot_2d_continuity"] = continuity(reference, Z[:, :2], k)
    if labels is not None:
        y = np.asarray(labels)[rows]
        if 1 < len(np.unique(y)) < len(rows):
            metrics["label_silhouette_sample"] = float(silhouette_score(Z, y))
        else:
            metrics["warnings"].append("Label silhouette undefined for the evaluation subset.")
    metrics["evaluation_runtime_seconds"] = perf_counter() - start
    return metrics


def continuity(reference, embedding, k):
    """Rank penalty for original neighbors missing in embedding (bounded evaluation rows)."""
    original = pairwise_distances(reference)
    embedded = pairwise_distances(embedding)
    np.fill_diagonal(original, np.inf)
    np.fill_diagonal(embedded, np.inf)
    a = np.argsort(original, axis=1, kind="stable")[:, :k]
    order = np.argsort(embedded, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[np.arange(len(order))[:, None], order] = np.arange(1, len(order) + 1)
    penalty = np.maximum(ranks[np.arange(len(order))[:, None], a] - k, 0).sum()
    n = len(order)
    return float(1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1)))
