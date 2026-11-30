"""Matrix/image diagnostics plus the original, unchanged DataFrame inspector."""
import numpy as np
import pandas as pd
from scipy import sparse
from .data_inspector import inspect_data
from .geometry import geometric_diagnostics


def inspect_dataset(dataset, *, seed=774):
    """Inspect values without densifying sparse matrices or transmitting raw records."""
    X = dataset.X
    is_sparse = sparse.issparse(X)
    table = inspect_data(X) if isinstance(X, pd.DataFrame) else None
    if table and table["n_categorical_features"]:
        raise ValueError("v0.1 accepts real numeric features only; encode categorical columns explicitly.")
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy(dtype=float, na_value=np.nan)
    if is_sparse:
        X = X.tocsr(copy=True)
        X.sum_duplicates()
        X.eliminate_zeros()
    if np.dtype(X.dtype).kind not in "biuf":
        raise ValueError("Features must be real numeric values.")
    values = X.data if is_sparse else np.asarray(X).reshape(-1)
    total = int(np.prod(X.shape))
    finite = values[np.isfinite(values)]
    missing = int(np.isnan(values).sum())
    low = float(finite.min()) if finite.size else None
    high = float(finite.max()) if finite.size else None
    if is_sparse and X.nnz < total:
        low, high = min(low or 0, 0), max(high or 0, 0)
    n_features = int(np.prod(X.shape[1:]))
    result = {
        "n_samples": int(X.shape[0]), "n_features": n_features,
        "original_shape": list(X.shape), "dtype": str(X.dtype),
        "kind": "sparse_matrix" if is_sparse else "image" if X.ndim > 2 else "tabular",
        "is_sparse": is_sparse, "missing_values": missing,
        "overall_missingness": missing / total,
        "infinite_values": int(np.isinf(values).sum()),
        "sparsity": float(1 - np.count_nonzero(values[~np.isnan(values)]) / (total - missing)) if total > missing else 0.0,
        "value_min": low, "value_max": high,
        "nonnegative_integer_values": bool(finite.size and missing == 0 and np.isfinite(values).all() and low >= 0 and np.equal(finite, np.floor(finite)).all()),
        "storage_bytes": int(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) if is_sparse else int(X.nbytes),
        "dense_float64_bytes": total * 8,
        "labels_available": dataset.labels is not None,
        "metadata_available": bool(dataset.metadata),
    }
    if table is not None:
        result["tabular_details"] = table
    if dataset.labels is not None:
        result["n_label_classes"] = int(pd.Series(dataset.labels).nunique())
    result["geometry"] = geometric_diagnostics(X, seed=seed)
    return result
