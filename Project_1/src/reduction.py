"""Whitelisted dimension reduction tools with bounded nonlinear work."""
from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD, SparsePCA
from sklearn.manifold import TSNE, MDS, LocallyLinearEmbedding, SpectralEmbedding
from sklearn.metrics import pairwise_distances
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import laplacian
from .pipeline import stages_for, input_method, LINEAR
from .graph_methods import neighbor_graph, DiffusionMap
import inspect


@dataclass
class Representation:
    name: str
    embedding: np.ndarray
    row_indices: np.ndarray
    model: object
    runtime_seconds: float
    parameters: dict
    warnings: list


def dense_checked(X, memory_limit_mb, *, factor=6):
    if X.shape[0] * X.shape[1] * 8 * factor > memory_limit_mb * 1024**2:
        raise ValueError("Dense method working memory exceeds memory budget; use SVD or reduce features.")
    return X.toarray() if sparse.issparse(X) else X


def fit_linear(X, stage, seed, memory_limit_mb):
    requested = stage.n_components if stage.component_strategy == "fixed" else stage.component_cap
    k = min(requested, X.shape[0] - 1, X.shape[1])
    if k < 2:
        raise ValueError("At least two components are required.")
    if (X.shape[0] + X.shape[1]) * k * 8 * 4 > memory_limit_mb * 1024**2:
        raise ValueError("Estimated linear working memory exceeds memory budget.")
    if stage.method == "pca" and sparse.issparse(X):
        raise ValueError("PCA is not permitted on sparse input; choose SVD.")
    params = {"n_components": k, "random_state": seed}
    if stage.method == "sparse_pca":
        if X.shape[0] > 3000 or X.shape[1] > 2000 or k > 50:
            raise ValueError("Sparse PCA limit: 3000 samples, 2000 features, 50 components.")
        X = dense_checked(X, memory_limit_mb)
        params.update(alpha=stage.alpha, ridge_alpha=stage.ridge_alpha, max_iter=stage.max_iter,
                      tol=stage.tol, method="cd", n_jobs=1)
        model = SparsePCA(**params)
    elif stage.method == "pca":
        model = PCA(**params, svd_solver="randomized")
        params["svd_solver"] = "randomized"
    else:
        model = TruncatedSVD(**params, algorithm="randomized")
        params["algorithm"] = "randomized"
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Z = model.fit_transform(X)
    notices = [str(w.message) for w in caught]
    fitted_k = k
    if stage.method == "sparse_pca":
        converged = model.n_iter_ < stage.max_iter
        if not converged:
            notices.append("Sparse PCA reached the iteration cap; convergence is unconfirmed.")
        if not np.any(np.abs(model.components_) > 1e-12):
            raise ValueError("Sparse PCA regularization collapsed all loadings; lower alpha.")
        model.diagnostics_ = {"loading_sparsity": float(np.mean(np.abs(model.components_) <= 1e-12)),
                              "iterations": int(model.n_iter_), "converged": bool(converged)}
    else:
        ratios = model.explained_variance_ratio_
        if not np.isfinite(ratios).all():
            raise ValueError("Linear reduction produced nonfinite variance.")
        target = stage.variance_target if stage.component_strategy == "variance_target" else None
        reached = None
        if target is not None:
            cumulative = np.cumsum(ratios)
            reached = bool(cumulative[-1] >= target)
            k = max(2, int(np.searchsorted(cumulative, target)) + 1) if reached else fitted_k
            if not reached:
                notices.append(f"Variance target {target:.1%} not reached within the effective cap of {fitted_k} components; behavior beyond the cap is unknown.")
        elif stage.component_strategy == "elbow" and fitted_k > 2:
            # Maximum distance below the chord of a normalized singular-value scree.
            spectrum = model.singular_values_ ** 2
            y = (spectrum - spectrum[-1]) / max(spectrum[0] - spectrum[-1], np.finfo(float).eps)
            x = np.linspace(0, 1, fitted_k)
            k = max(2, int(np.argmax(1 - x - y)) + 1)
            notices.append("Elbow is a heuristic within the fitted capped singular-value spectrum, not a tested intrinsic dimension.")
        if k != fitted_k:
            Z = Z[:, :k]
            for attribute in ("components_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
                setattr(model, attribute, getattr(model, attribute)[:k])
            model.n_components = k
            if hasattr(model, "n_components_"):
                model.n_components_ = k
        params.update(n_components=k, component_strategy=stage.component_strategy,
                      fitted_components=fitted_k, variance_target=target, target_reached=reached)
        if stage.component_strategy != "fixed":
            params["component_cap"] = stage.component_cap
    if k != requested and stage.component_strategy == "fixed":
        notices.append(f"Reduced requested components from {requested} to {k} after feature filtering.")
    params.update(input_representation="preprocessed", role=stage.role)
    return Representation(stage.method, Z, np.arange(X.shape[0]), model, perf_counter() - start, params, notices)


def fit_nonlinear(X, stage, seed, rows, memory_limit_mb):
    start = perf_counter()
    params = {"n_components": stage.n_components, "random_state": seed}
    n = len(rows)
    if n <= stage.n_components + 1:
        raise ValueError("Too few observations for nonlinear output dimensions.")
    # Conservative pairwise/solver workspace estimate even for graph methods.
    if n * n * 8 * 8 > memory_limit_mb * 1024**2:
        raise ValueError("Pairwise-distance working memory exceeds memory budget.")
    notices, diagnostics = [], {}
    neighbors = min(stage.n_neighbors, n - 1)
    if stage.method in ("lle", "laplacian", "diffusion", "umap"):
        params["n_neighbors"] = neighbors
    if stage.method == "tsne":
        params.update(perplexity=min(stage.perplexity, max(2.0, (n - 1) / 3)),
                      init="random", learning_rate="auto", max_iter=stage.max_iter)
        model = TSNE(**params)
    elif stage.method == "umap":
        from umap import UMAP
        params.update(min_dist=stage.min_dist, n_jobs=1)
        model = UMAP(**params)
    elif stage.method == "mds":
        X = dense_checked(X, memory_limit_mb)
        params.update(n_init=1, max_iter=stage.max_iter, eps=1e-6, normalized_stress=False)
        # sklearn 1.9 renamed metric -> metric_mds and dissimilarity -> metric.
        if "metric_mds" in inspect.signature(MDS).parameters:
            params.update(metric_mds=True, metric="euclidean", init="random")
        else:
            params.update(metric=True, dissimilarity="euclidean")
        model = MDS(**params)
    elif stage.method == "lle":
        X = dense_checked(X, memory_limit_mb)
        if neighbors <= stage.n_components:
            raise ValueError("LLE needs more neighbors than output dimensions.")
        distances = pairwise_distances(X)
        np.fill_diagonal(distances, np.inf)
        if np.any(distances.min(axis=1) <= 1e-12):
            raise ValueError("LLE has duplicate/degenerate neighborhoods; choose another method.")
        del distances
        _, diagnostics = neighbor_graph(X, neighbors)
        params.update(method="standard", eigen_solver="arpack", reg=stage.reg, max_iter=stage.max_iter)
        model = LocallyLinearEmbedding(**params)
    elif stage.method == "laplacian":
        X, diagnostics = neighbor_graph(X, neighbors)
        params.pop("n_neighbors")
        params.update(affinity="precomputed", eigen_solver="arpack")
        model = SpectralEmbedding(**params)
        spectrum = eigsh(laplacian(X, normed=True), k=stage.n_components + 1, which="SM",
                         return_eigenvectors=False, v0=np.random.default_rng(seed).normal(size=n))
        diagnostics["laplacian_eigenvalues"] = np.sort(spectrum).tolist()
    else:
        model = DiffusionMap(stage.n_components, neighbors, stage.diffusion_alpha, stage.diffusion_time, seed)
        params.update(diffusion_alpha=stage.diffusion_alpha, diffusion_time=stage.diffusion_time)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Z = model.fit_transform(X)
    notices += [str(w.message) for w in caught]
    if stage.method == "mds":
        diagnostics["stress"] = float(model.stress_)
        diagnostics["stress_definition"] = "raw sum of squared pairwise distance residuals (upper triangle)"
    if stage.method == "lle":
        diagnostics["local_reconstruction_error"] = float(model.reconstruction_error_)
    if stage.method != "diffusion":
        model.diagnostics_ = diagnostics
    params.update(input_representation=stage.input, role=stage.role)
    if stage.method == "laplacian":
        params["graph_n_neighbors"] = neighbors
    return Representation(stage.method, Z, rows, model, perf_counter() - start, params, notices)


def reduce_dimensions(X, plan, *, seed=774, max_nonlinear_samples=3000,
                      linear_result=None, sampling_seed=None, memory_limit_mb=1024):
    """Fit independent analyses and reuse named linear inputs within resource bounds."""
    if not 10 <= max_nonlinear_samples <= 10000:
        raise ValueError("max_nonlinear_samples must be between 10 and 10000.")
    stages = stages_for(plan)
    outputs = []
    caps = {s.method: min(max_nonlinear_samples, {"mds": 1000, "lle": 1500}.get(s.method, 10000))
            for s in stages if s.method not in LINEAR}
    if caps:
        # Nested subsets ensure shared evaluation rows even when method caps differ.
        sampled_rows = np.random.default_rng(seed if sampling_seed is None else sampling_seed).choice(
            X.shape[0], min(X.shape[0], max(caps.values())), replace=False)
    for index, stage in enumerate(stages):
        source_name = input_method(stages, index)
        if stage.method in LINEAR:
            result = linear_result if index == 0 and linear_result is not None else fit_linear(X, stage, seed, memory_limit_mb)
        else:
            rows = np.sort(sampled_rows[:caps[stage.method]])
            source = next(r.embedding for r in outputs if r.name == source_name) if source_name != "preprocessed" else X
            result = fit_nonlinear(source[rows], stage, seed, rows, memory_limit_mb)
            result.parameters["input_representation"] = source_name
            if len(rows) < X.shape[0]:
                result.warnings.append(f"Nonlinear embedding uses a seeded uniform subset of {len(rows)} / {X.shape[0]} rows; indices saved.")
        if not np.isfinite(result.embedding).all():
            raise ValueError("Reduction produced nonfinite coordinates.")
        outputs.append(result)
    return outputs
