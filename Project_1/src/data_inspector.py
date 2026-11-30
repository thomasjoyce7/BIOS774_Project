"""Read-only structural and scale diagnostics for tabular EDA inputs."""

import math

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _json_number(value):
    """Return a finite Python float, or None for an undefined statistic."""
    value = float(value)
    return value if math.isfinite(value) else None


def inspect_data(df: pd.DataFrame) -> dict:
    """Describe a DataFrame without changing, filtering, or scaling its data.

    Returns
    -------
    dict
        ``n_samples`` and ``n_features`` are row and column counts.
        ``n_numeric_features`` counts real numeric columns, excluding booleans.
        ``n_categorical_features`` counts all remaining columns, including
        booleans, strings, categories, and datetime-like columns. This is a
        dtype-based partition; numeric codes are not inferred as categories.

        ``overall_missingness`` is the fraction of all cells marked missing by
        pandas. ``max_feature_missingness`` is the largest column missing
        fraction. Both are 0.0 when the table has no cells. Infinity is not
        treated as missing.

        ``sparsity`` is the number of observed numeric zeros divided by the
        number of observed numeric cells. Missing values are excluded from
        the denominator; booleans and strings do not contribute. The value is
        0.0 if there are no observed numeric cells. This measures numeric zero
        prevalence, not the DataFrame's memory storage format.

        ``n_constant_features`` counts columns with exactly one distinct
        nonmissing value, even if some values are missing. Entirely missing
        columns and columns with no rows are not constant.

        ``numeric_scale_summaries`` is a list of records, one per numeric
        column: feature (string label), position (zero-based column index),
        n_finite, n_infinite, min, max, mean, median, std, and iqr. Statistics
        describe finite values only; std uses the population definition
        (ddof=0), and iqr is the 75th minus 25th percentile using linear
        interpolation. Undefined or overflowing statistics become None.
        Positions preserve identity when column labels are duplicated.

        All values are JSON-compatible, including with ``allow_nan=False``.
        Fractions are in [0, 1], rather than percentages.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame or contains complex-valued columns.
        Feature values must be scalar values supported by pandas nunique.

    Notes
    -----
    No preprocessing is performed. Finite-value selection is used only to
    compute diagnostics; the input DataFrame remains unchanged.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("inspect_data expects a pandas DataFrame")

    n_samples, n_features = df.shape
    missing_counts = df.isna().sum()
    n_cells = n_samples * n_features
    numeric_count = 0
    constant_count = 0
    zero_count = 0
    observed_numeric_count = 0
    summaries = []

    for position in range(n_features):
        column = df.iloc[:, position]
        if is_complex_dtype(column.dtype):
            raise TypeError("Complex-valued features are not supported")
        constant_count += int(column.nunique(dropna=True) == 1)
        if is_bool_dtype(column.dtype) or not is_numeric_dtype(column.dtype):
            continue

        numeric_count += 1
        zero_count += int(column.eq(0).sum())
        observed_numeric_count += int(column.notna().sum())
        # Densify only the current column if pandas sparse storage is used.
        values_column = column.sparse.to_dense() if isinstance(
            column.dtype, pd.SparseDtype
        ) else column
        values = values_column.to_numpy(dtype=float, na_value=np.nan)
        finite = values[np.isfinite(values)]
        record = {
            "feature": str(df.columns[position]),
            "position": position,
            "n_finite": int(finite.size),
            "n_infinite": int(np.isinf(values).sum()),
        }
        stats = dict.fromkeys(("min", "max", "mean", "median", "std", "iqr"))
        if finite.size:
            with np.errstate(over="ignore", invalid="ignore"):
                q25, q75 = np.quantile(finite, [0.25, 0.75])
                stats = {
                    "min": _json_number(finite.min()),
                    "max": _json_number(finite.max()),
                    "mean": _json_number(finite.mean()),
                    "median": _json_number(np.median(finite)),
                    "std": _json_number(finite.std(ddof=0)),
                    "iqr": _json_number(q75 - q25),
                }
        record.update(stats)
        summaries.append(record)

    return {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "n_numeric_features": numeric_count,
        "n_categorical_features": int(n_features - numeric_count),
        "overall_missingness": float(missing_counts.sum() / n_cells) if n_cells else 0.0,
        "max_feature_missingness": float(missing_counts.max() / n_samples) if n_cells else 0.0,
        "sparsity": float(zero_count / observed_numeric_count) if observed_numeric_count else 0.0,
        "n_constant_features": constant_count,
        "numeric_scale_summaries": summaries,
    }
