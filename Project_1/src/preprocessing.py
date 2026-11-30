"""Explicit, sparse-safe numerical preprocessing with an execution audit."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from sklearn.utils.sparsefuncs import mean_variance_axis
from .pipeline import stages_for, LINEAR


def preprocess(dataset, plan, *, memory_limit_mb=1024):
    """Return processed features and an audit; source values are never changed."""
    X = dataset.X
    is_sparse = sparse.issparse(X)
    if is_sparse:
        stage = stages_for(plan)[0]
        components = (stage.component_cap if stage.component_strategy != "fixed" else stage.n_components) if stage.method in LINEAR else 0
        estimated_bytes = X.nnz * 24 + (X.shape[0] + X.shape[1]) * components * 8 * 4
        if estimated_bytes > memory_limit_mb * 1024**2:
            raise ValueError("Estimated sparse working memory exceeds --memory-limit-mb; use a smaller input.")
    if not is_sparse and np.prod(X.shape) * 8 * 4 > memory_limit_mb * 1024**2:
        raise ValueError("Estimated dense working memory exceeds --memory-limit-mb; use a smaller input.")
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy(dtype=np.float64, na_value=np.nan)
    elif is_sparse:
        X = X.tocsr().astype(np.float64, copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
    else:
        X = np.array(X, dtype=np.float64).reshape(X.shape[0], -1)
    values = X.data if is_sparse else X
    if np.isinf(values).any():
        raise ValueError("Infinite feature values require explicit correction before analysis.")
    steps = []
    if len(dataset.X.shape) > 2:
        steps.append("Flattened images in row-major order; spatial structure is not modeled.")
    if np.isnan(values).any():
        if plan.imputation in ("none", "error"):
            raise ValueError("Missing values present and plan requests error instead of imputation.")
        if is_sparse:
            if plan.imputation != "zero":
                raise ValueError("Sparse input supports only explicit zero imputation.")
            X.data[np.isnan(X.data)] = 0
            X.eliminate_zeros()
        else:
            X = SimpleImputer(strategy="median" if plan.imputation == "median" else "constant", fill_value=0, keep_empty_features=True).fit_transform(X)
        steps.append(f"Imputed missing values using {plan.imputation}; entirely missing dense columns become zero and are filtered.")
    hvg_scores = None
    if plan.feature_selection == "count_hvg":
        hvg_scores = count_hvg_scores(X)
    if plan.normalize_counts:
        values = X.data if is_sparse else X
        if (values < 0).any() or not np.equal(values, np.floor(values)).all() or len(dataset.X.shape) > 2:
            raise ValueError("Count normalization requires nonnegative integer, non-image input.")
        totals = np.asarray(X.sum(axis=1)).ravel()
        factors = np.divide(10000.0, totals, out=np.zeros_like(totals), where=totals > 0)
        if is_sparse:
            X = X.multiply(factors[:, None]).tocsr()
            X.data = np.log1p(X.data)
        else:
            X = np.log1p(X * factors[:, None])
        steps.append("Normalized each nonzero row total to 10000, then log1p; zero-total rows retained.")
    variances = mean_variance_axis(X, axis=0)[1] if is_sparse else X.var(axis=0)
    if not np.isfinite(variances).all():
        raise ValueError("Feature variance overflow; rescale extreme values before analysis.")
    selected = np.arange(X.shape[1]) if plan.feature_selection == "none" else np.flatnonzero(variances > 0)
    if np.count_nonzero(variances) < 2:
        raise ValueError("Dimension reduction needs at least two nonconstant features.")
    if plan.feature_selection != "none" and len(selected) > plan.max_features:
        scores = variances if hvg_scores is None else hvg_scores
        selected = np.sort(selected[np.argsort(-scores[selected], kind="stable")[:plan.max_features]])
    if len(selected) < 2:
        raise ValueError("Dimension reduction needs at least two nonconstant features after preprocessing.")
    original_features = X.shape[1]
    X = X[:, selected]
    steps.append(f"Retained {len(selected)} of {original_features} features using {plan.feature_selection} selection (before scaling).")
    if plan.scaling == "standard":
        X = StandardScaler(with_mean=not is_sparse).fit_transform(X)
        steps.append("Standardized feature scales" + (" without centering to preserve sparsity." if is_sparse else " with centering."))
    elif plan.scaling == "maxabs":
        X = MaxAbsScaler().fit_transform(X)
        steps.append("Scaled each feature by its maximum absolute value.")
    if not np.isfinite(X.data if is_sparse else X).all():
        raise ValueError("Preprocessing produced nonfinite values.")
    return X, {"steps": steps, "shape": list(X.shape), "is_sparse": sparse.issparse(X), "selected_feature_indices": selected.tolist()}


def count_hvg_scores(X):
    """Heuristic HVG score: raw count log-dispersion standardized in mean bins.

    Twenty equal-frequency mean bins reduce mean/variance confounding. This is
    not a named biological HVG protocol or a substitute for domain-specific QC.
    Scores are computed before row normalization/log1p, with sparse moments.
    """
    values = X.data if sparse.issparse(X) else X
    if np.any(values < 0) or not np.equal(values, np.floor(values)).all():
        raise ValueError("Count HVG requires nonnegative integer values.")
    means, variances = mean_variance_axis(X, axis=0) if sparse.issparse(X) else (X.mean(0), X.var(0))
    valid = np.flatnonzero((means > 0) & (variances > 0))
    scores = np.full(X.shape[1], -np.inf)
    ordered = valid[np.argsort(means[valid], kind="stable")]
    for group in np.array_split(ordered, min(20, max(1, len(valid) // 20))):
        if not len(group):
            continue
        dispersion = np.log(variances[group] / means[group])
        scale = dispersion.std()
        scores[group] = (dispersion - dispersion.mean()) / scale if scale > 0 else 0
    return scores
