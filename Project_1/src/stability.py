"""Optional seeded refits on identical rows, evaluated without label tuning."""
from itertools import combinations

import numpy as np
from scipy.spatial import procrustes
from sklearn.neighbors import NearestNeighbors

from .evaluation import evaluate
from .reduction import reduce_dimensions


def evaluate_stability(X, plan, outputs, rows, *, runs=1, seed=774, max_nonlinear_samples=3000, memory_limit_mb=1024):
    """Summarize seed variation; fit seeds vary, observation selection stays fixed."""
    if not 1 <= runs <= 5:
        raise ValueError("stability_runs must be between 1 and 5.")
    if runs == 1:
        return {"runs": 1, "seeds": [seed], "status": "not requested"}
    seeds = [seed + i for i in range(runs)]
    results = {r.name: [] for r in outputs}
    coordinates = {r.name: [] for r in outputs}
    for i, fit_seed in enumerate(seeds):
        fitted = outputs if i == 0 else reduce_dimensions(
            X, plan, seed=fit_seed, sampling_seed=seed, max_nonlinear_samples=max_nonlinear_samples, memory_limit_mb=memory_limit_mb)
        for result in fitted:
            metric = evaluate(X, result, row_indices=rows, seed=seed)
            results[result.name].append(metric)
            positions = np.searchsorted(result.row_indices, rows)
            coordinates[result.name].append(result.embedding[positions, :2])
    methods = {}
    for name, metrics in results.items():
        entry = {"solver_behavior": "seeded randomized fitting", "per_seed": [
            {"seed": fit_seed, **{k: m[k] for k in ("trustworthiness", "plot_2d_trustworthiness",
                                                   "explained_variance_ratio_sum", "n_components") if k in m}}
            for fit_seed, m in zip(seeds, metrics)]}
        for key in ("trustworthiness", "explained_variance_ratio_sum"):
            values = [m[key] for m in metrics if key in m]
            if values:
                entry[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                              "min": float(min(values)), "max": float(max(values))}
        disparities, overlaps = [], []
        k = min(10, len(rows) - 1)
        for left, right in combinations(coordinates[name], 2):
            if np.linalg.norm(left - left.mean(0)) and np.linalg.norm(right - right.mean(0)):
                disparities.append(float(procrustes(left, right)[2]))
            a = NearestNeighbors(n_neighbors=k).fit(left).kneighbors(return_distance=False)
            b = NearestNeighbors(n_neighbors=k).fit(right).kneighbors(return_distance=False)
            overlaps.append(float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)])))
        entry["mean_pairwise_2d_procrustes_disparity"] = float(np.mean(disparities)) if disparities else None
        entry["mean_pairwise_2d_neighbor_overlap"] = float(np.mean(overlaps))
        entry["identical_2d_coordinates_across_seeds"] = all(np.array_equal(coordinates[name][0], z) for z in coordinates[name][1:])
        methods[name] = entry
    return {"runs": runs, "seeds": seeds, "evaluation_row_indices": rows.tolist(), "methods": methods,
            "interpretation": "Same observations and preprocessing; alignment removes rotation, reflection, translation and scale. Identical outputs do not prove a solver is deterministic. Stability is not biological validation."}
