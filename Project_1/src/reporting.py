"""Persist transparent reports, metrics, and labeled visualizations."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .pipeline import stages_for, input_method


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def plot_embedding(result, dataset, destination, *, color_labels=None, legend_title="Provided label"):
    """Plot first two coordinates; labels are used only for color."""
    Z = result.embedding
    full_labels = dataset.labels if color_labels is None else np.asarray(color_labels)
    fig, ax = plt.subplots(figsize=(9, 6))
    if full_labels is None:
        ax.scatter(Z[:, 0], Z[:, 1], s=5, alpha=0.5, rasterized=True)
    else:
        labels = full_labels[result.row_indices]
        # Use the full input label order so colors agree across sampled plots.
        classes = pd.unique(full_labels)
        if len(classes) <= 20:
            colors = plt.get_cmap("tab20")
            for i, label in enumerate(classes):
                selected = labels == label
                ax.scatter(Z[selected, 0], Z[selected, 1], label=str(label), color=colors(i), s=6, alpha=0.6, rasterized=True)
            ax.legend(title=legend_title, loc="center left", bbox_to_anchor=(1, 0.5), markerscale=2)
        else:
            ax.scatter(Z[:, 0], Z[:, 1], s=5, alpha=0.5)
    ax.set(title=f"{dataset.name}: {result.name.upper()} ({len(Z):,} samples; first two coordinates)",
           xlabel="Component 1", ylabel="Component 2")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plain_rationale(value):
    """Render model prose as one plain paragraph, not model-supplied Markdown."""
    return re.sub(r"[\\`*#<>\[\]_]+", "", " ".join(str(value).split()))


def qualitative_rationale(value):
    """Keep model selection prose qualitative; all quantitative report facts are Python-owned."""
    sentences = re.split(r"(?<=[.!?])\s+", plain_rationale(value))
    kept = [sentence for sentence in sentences if not re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|percent)\b", sentence, re.I)]
    return " ".join(kept) or "Quantitative planner prose is archived in plan.json; executed measurements below are authoritative."


def plot_variance(metric, destination):
    """Plot the retained cumulative variance with selection target and count."""
    cumulative = metric["cumulative_explained_variance"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative)
    target = metric["parameters"].get("variance_target")
    if target is not None:
        ax.axhline(target, color="tab:red", linestyle="--", label=f"Target {target:.0%}")
    ax.axvline(len(cumulative), color="tab:green", linestyle=":", label=f"Selected {len(cumulative)}")
    ax.set(xlabel="Components", ylabel="Cumulative explained variance", ylim=(0, 1.02),
           title=metric["variance_interpretation"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def metric_text(key, value):
    """Format report values only; never round or mutate saved numerical evidence."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(metric_text(key, item) for item in value) + "]"
    if isinstance(value, (float, np.floating)):
        if any(name in key for name in ("trustworthiness", "continuity", "silhouette", "overlap", "disparity", "loading_sparsity")):
            return f"{value:.3f}"
        if key.endswith("_seconds"):
            return f"{value:.2f}"
        return f"{value:.5g}"
    return json.dumps(value)


def label_sources(dataset, has_annotations):
    """Keep dataset labels distinct from the separate visualization annotation layer."""
    if dataset.labels is None:
        text = "No labels were supplied directly with the input dataset; input-label silhouette evaluation is unavailable."
    else:
        text = ("Input labels were supplied directly with the dataset. They are used for plot colors and optional "
                "label-based evaluation, not preprocessing, method selection, or fitting.")
    if has_annotations:
        text += (" External cell-type annotations form a separate visualization-only layer; they are not input labels "
                 "and are not used for silhouette scores, preprocessing, method selection, or fitting. "
                 "Unmatched cells are shown as Unannotated.")
    return text


def reconstruction_scale(dataset, inspection, audit):
    """Describe the reconstruction reference using executed preprocessing steps."""
    feature_type = ("processed pixel intensities" if inspection["kind"] == "image" else
                    "processed numeric features")
    steps = audit["steps"]
    transformations = [step for step in steps if step.startswith(("Imputed", "Normalized", "Standardized", "Scaled"))]
    if not any(step.startswith(("Standardized", "Scaled")) for step in steps):
        transformations.append("No additional feature scaling was applied.")
    if not any(step.startswith("Normalized") for step in steps):
        transformations.append("No row-total normalization or log1p was applied by this workflow.")
    return (f"Reference: preprocessed selected features ({feature_type}), after the executed preprocessing. "
            + " ".join(transformations)
            + " MSE is averaged over evaluation rows and retained input features, in squared units of this processed feature scale; "
              "it is not error in embedding coordinates. No inverse preprocessing is performed to recover raw input units.")


def report_warnings(notices, inspection, plan, audit, metrics):
    """Consolidate known subset notices, then deduplicate rendered warning text."""
    sampled = [m for m in metrics if m["n_samples"] < inspection["n_samples"]]
    redundant = {"Nonlinear fitting used a seeded uniform observation subset; row indices are saved."}
    redundant.update(f"Nonlinear embedding uses a seeded uniform subset of {m['n_samples']} / {inspection['n_samples']} rows; indices saved."
                     for m in sampled)
    warnings = notices + [w for m in metrics for w in m["warnings"]] + limitations(inspection, plan, audit, metrics)
    warnings = [plain_rationale(w) for w in warnings if not (sampled and w in redundant)]
    if sampled:
        counts = "; ".join(f"{m['method'].upper()}: {m['n_samples']:,} / {inspection['n_samples']:,} rows" for m in sampled)
        warnings.append("Nonlinear fitting used seeded uniform observation subsets (" + counts
                        + "); row indices are saved with each embedding for reproducibility.")
    return list(dict.fromkeys(warnings))


def limitations(inspection, plan, audit, metrics):
    """Only describe limitations of data and operations actually used."""
    notes = ["This is exploratory, in-sample analysis; apparent clusters are not validated discoveries.",
             f"Feature selection: {plan.feature_selection}; domain-specific QC and batch correction are not performed."]
    if any("trustworthiness" in m for m in metrics):
        notes.append("Neighborhood evaluation uses at most 500 shared seeded rows. Compare scores only with matching reference IDs (preprocessing and evaluation rows).")
    else:
        notes.append("Neighborhood preservation was not evaluated; trustworthiness does not require labels and can be enabled with neighborhood evaluation.")
    if any(m["method"] not in ("pca", "svd", "sparse_pca") for m in metrics):
        notes.append("Nonlinear coordinates have no explained-variance interpretation. Their recorded input may be preprocessed features or an intermediate representation; lost upstream information cannot be recovered.")
    if any(m["n_samples"] < inspection["n_samples"] for m in metrics):
        notes.append("Nonlinear fitting used a seeded uniform observation subset; row indices are saved.")
    if any(m["method"] == "svd" for m in metrics):
        notes.append("SVD is uncentered: projected feature variance is not the same optimization or interpretation as centered PCA.")
    if any("Flattened" in step for step in audit["steps"]):
        notes.append("Image flattening ignores spatial structure.")
    if plan.normalize_counts:
        notes.append("Count normalization and log1p are heuristic; observed count zeros are not missing values.")
    if any("Imputed" in step for step in audit["steps"]):
        notes.append("Imputation handled genuinely missing values and may alter variance and neighborhoods.")
    if not inspection["labels_available"]:
        notes.append("No labels were provided with the input dataset; label-based evaluation is unavailable, even when external visualization annotations are present.")
    else:
        notes.append("Input labels are for plotting and optional evaluation only; label metrics are withheld from the reviewer to avoid supervised tuning.")
    return notes


def key_findings(metrics):
    """Summarize executed measurements without making new scientific claims."""
    findings = []
    for metric in metrics:
        summary = (f"**{metric['method'].upper()}** produced {metric['n_components']} dimensions "
                   f"for {metric['n_samples']:,} observations")
        if "explained_variance_ratio_sum" in metric:
            qualifier = "centered feature variance" if metric["method"] == "pca" else "projected feature variance (uncentered SVD)"
            summary += f"; retained {metric['explained_variance_ratio_sum']:.1%} of {qualifier}"
        if "trustworthiness" in metric:
            summary += f"; trustworthiness was {metric['trustworthiness']:.3f} on the evaluation subset"
        findings.append(summary + ".")
    findings.append("These are exploratory, in-sample results; apparent groups do not establish validated discoveries. "
                    "See evaluation details, seed stability, and limitations below.")
    return findings


def write_report(directory, dataset, inspection, plan, source, audit, metrics, notices, report_name="report",
                 *, attempts=None, retained_attempt=0, selection_reason="", stability=None):
    """Generate a numerical-evidence-based narrative without an additional API call."""
    has_annotations = any((Path(directory) / f"{m['method']}_cell_types.png").is_file() for m in metrics)
    lines = [f"# {dataset.name}: automated EDA report", "",
             f"Inspected **{inspection['n_samples']:,} samples** and **{inspection['n_features']:,} features** "
             f"({inspection['kind']}; {inspection['sparsity']:.1%} observed numeric zeros).",
             f"Missing values: {inspection['missing_values']:,}. Input shape: {inspection['original_shape']}. "
             f"Storage: {inspection['storage_bytes'] / 1024**2:.1f} MiB; dense float64 estimate: {inspection['dense_float64_bytes'] / 1024**2:.1f} MiB.",
             f"Dataset split: {dataset.metadata.get('split') or 'not specified'}. Input dataset labels available: {inspection['labels_available']}.",
             "", "## Label sources", "", label_sources(dataset, has_annotations),
             "", "## Key Findings", "", *[f"- {finding}" for finding in key_findings(metrics)], "",
             "## Decisions", "", f"Initial planner: **{source}**. Retained plan rationale (model/policy prose): {qualitative_rationale(plan.rationale)}", "",
             "## Executed preprocessing", "", *[f"- {step}" for step in audit["steps"]], "",
             "## Results", ""]
    workflow = stages_for(plan)
    stages = {stage.method: stage for stage in workflow}
    consumers = {s.method: [other.method for i, other in enumerate(workflow)
                           if input_method(workflow, i) == s.method] for s in workflow}
    for m in metrics:
        stage = stages[m["method"]]
        lines += [f"### {m['method'].upper()}", "",
                  f"Produced {m['n_components']} dimensions for {m['n_samples']:,} rows in {m['runtime_seconds']:.2f} seconds.",
                  f"Role: **{stage.role}**. Input: **{m['parameters'].get('input_representation', 'preprocessed')}**.",
                  f"Selection rationale (planner/policy): {qualitative_rationale(stage.rationale)}",
                  f"Exploratory question / purpose (planner/policy): {qualitative_rationale(stage.objective or stage.rationale)}",
                  f"Executed settings: `{json.dumps(m['parameters'], sort_keys=True)}`.", ""]
        if stage.role == "intermediate":
            lines.append("This stage supplies compression only; its plots and diagnostics assess that intermediate representation, rather than a separately motivated exploratory result.")
        if consumers[stage.method]:
            lines.append(f"This fitted representation supplies {', '.join(name.upper() for name in consumers[stage.method])}; it is reused without another execution.")
            if stage.role in ("analysis", "both"):
                lines.append("It also serves an independently motivated exploratory analysis through the same plots and diagnostics (dual purpose).")
        if m["parameters"].get("input_representation", "preprocessed") == "preprocessed":
            lines.append("Fitted independently on preprocessed features.")
        else:
            lines.append("Fitted sequentially on the recorded upstream representation.")
        objectives = {"pca": "Centered linear variance preservation; the plotted axes show only a prefix of the representation.",
                      "svd": "Uncentered low-rank approximation; projected variance is not centered PCA variance.",
                      "sparse_pca": "Sparse loadings support component interpretation; nonorthogonal components do not have additive PCA explained variance.",
                      "tsne": "Local neighborhood visualization; distances between apparent groups and group sizes are not reliable global quantities.",
                      "umap": "Neighborhood visualization; visible groups do not establish discrete biological populations.",
                      "mds": "Pairwise dissimilarity preservation; stress depends on scale and the fitted observations.",
                      "lle": "Local linear reconstruction; results depend on neighborhood conditioning and regularization.",
                      "laplacian": "Local graph structure; spectral coordinates depend on graph connectivity and neighborhood size.",
                      "diffusion": "Diffusion connectivity; eigenvalues describe kernel persistence, not explained variance."}
        lines.append(objectives[m["method"]])
        for key in ("loading_sparsity", "stress", "local_reconstruction_error",
                    "graph_components", "graph_edges", "kernel_epsilon", "diffusion_eigenvalues", "laplacian_eigenvalues", "converged", "iterations"):
            if key in m:
                lines.append(f"- {key}: `{metric_text(key, m[key])}`.")
        if "reconstruction_mse_sample" in m:
            lines.append(f"Sample reconstruction MSE: {metric_text('reconstruction_mse_sample', m['reconstruction_mse_sample'])}. "
                         + reconstruction_scale(dataset, inspection, audit))
        if "explained_variance_ratio_sum" in m:
            lines.append(f"Retained {m['explained_variance_ratio_sum']:.1%} of feature variance across all retained components. "
                         f"The first two plotted components explain {sum(m['explained_variance_ratio'][:2]):.1%}.")
            target = m["parameters"].get("variance_target")
            if target is not None:
                lines.append(f"Variance target: {target:.1%}; selected {m['n_components']} components from a fit of "
                             f"{m['parameters']['fitted_components']}. Target reached: {m['parameters']['target_reached']}.")
                if m.get("variance_target_shortfall", 0) > 0:
                    lines.append(f"Measured target shortfall: {100 * m['variance_target_shortfall']:.2f} percentage points.")
            lines += ["", f"![Cumulative variance]({m['method']}_variance.png)", ""]
        if "trustworthiness" in m:
            lines.append(f"Trustworthiness: {m['trustworthiness']:.3f} for the full {m['n_components']}-dimensional {m['method'].upper()} representation (k={m['trustworthiness_neighbors']}, "
                         f"{len(m['evaluation_row_indices'])} evaluation rows, relative to preprocessed features). "
                         "Values closer to 1 indicate fewer false neighbors; this does not establish biological validity.")
        if "plot_2d_trustworthiness" in m:
            lines.append(f"Trustworthiness of the two plotted coordinates: {m['plot_2d_trustworthiness']:.3f}.")
        if "continuity" in m:
            lines.append(f"Continuity: {m['continuity']:.3f} for the full {m['n_components']}-dimensional {m['method'].upper()} representation, relative to preprocessed features.")
        if "plot_2d_continuity" in m:
            lines.append(f"Continuity of the two plotted coordinates: {m['plot_2d_continuity']:.3f}.")
        if "label_silhouette_sample" in m:
            lines.append(f"Input-label silhouette: {m['label_silhouette_sample']:.3f}, calculated using the full "
                         f"{m['n_components']}-dimensional {m['method'].upper()} representation on "
                         f"{len(m['evaluation_row_indices'])} evaluation rows, with labels supplied directly with the input dataset. "
                         + ("This is also the two-dimensional representation shown in the plot. " if m['n_components'] == 2 else
                            "It does not evaluate just the two plotted coordinates; a separate silhouette for that projection was not calculated. ")
                         + "Higher values indicate greater input-label separation in the fitted representation; labels did not guide fitting.")
        lines += ["", f"![{m['method']} embedding]({m['method']}.png)", ""]
        if (Path(directory) / f"{m['method']}_cell_types.png").is_file():
            lines += ["Plot colored by external reference cell-type annotations (visualization only; see Label sources).",
                      "", f"![{m['method']} by cell type]({m['method']}_cell_types.png)", ""]
    if len(metrics) > 1:
        lines += ["## Relationship between retained methods", "",
                  "Complementary findings are interpreted against each method's purpose, not as a benchmarking competition.", ""]
        for m in metrics:
            stage = stages[m["method"]]
            source_name = m["parameters"].get("input_representation", "preprocessed")
            relationship = ("independent input from preprocessed features" if source_name == "preprocessed"
                            else f"sequential input from {source_name.upper()}")
            lines.append(f"- **{m['method'].upper()}** ({relationship}; {stage.role}): "
                         f"{qualitative_rationale(stage.objective or stage.rationale)} "
                         + key_findings([m])[0])
        lines += ["", "Variance and reconstruction describe retained linear information; neighborhood diagnostics describe local fidelity. "
                  "Other method-specific diagnostics address their stated objectives and cannot be ranked against each other. "
                  "These measurements do not establish that different visual patterns or scientific structure were discovered. "
                  "Use the accompanying plots to explore those questions; omitted upstream information cannot be recovered downstream.", ""]
        if all("trustworthiness" in m for m in metrics) and len({m.get("reference_id") for m in metrics}) == 1 and metrics[0].get("reference_id") is not None:
            lines += ["Neighborhood scores use matching observations and processed-feature references.", ""]
    if attempts:
        lines += ["## Compact audit/history", "", "Earlier attempts are archived, not additional retained approaches.", "",
                  "| Attempt | Status | Methods | Artifacts |", "| --- | --- | --- | --- |"]
        for a in attempts:
            methods = ", ".join(m["method"] for m in a.get("metrics", []))
            lines.append(f"| {a['attempt']} | {a['status']} | {methods} | [Saved attempt]({a['directory']}/) |")
        lines += ["", f"Final retained analysis: **attempt {retained_attempt}**. {plain_rationale(selection_reason)}", ""]
        for a in attempts:
            r = a.get("review")
            if r:
                lines += [f"Attempt {a['attempt']} reviewer: **{r['decision']}**. {qualitative_rationale(r['rationale'])}", ""]
                for key in r.get("evidence", []):
                    # Evidence values are always resolved from saved computed metrics.
                    prefix, method, metric_key = key.split(".")
                    index = int(prefix.removeprefix("attempt_"))
                    values = [m for item in attempts if item["attempt"] == index for m in item.get("metrics", []) if m["method"] == method]
                    if values and metric_key in values[0]:
                        lines.append(f"- Measured evidence `{key}`: `{metric_text(metric_key, values[0][metric_key])}`.")
                lines += ["", f"Disposition: {a.get('revision_status', 'none')}.", ""]
            else:
                lines += [f"Attempt {a['attempt']} reviewer status: {a.get('review_source', 'not reached')}.", ""]
        lines += ["## Runtime", ""]
        for a in attempts:
            if a["status"] == "complete":
                lines.append(f"- Attempt {a['attempt']}: " + "; ".join(f"{k}: {v:.2f}s" for k, v in a["runtime"].items()) + ".")
        lines += ["", "Reused metrics retain original fit time; attempt fitting time counts new work. Full provenance and total wall time are in run.json.", ""]
    if stability:
        lines += ["## Seed stability", "", f"Runs: {stability['runs']}; seeds: {stability['seeds']}.", ""]
        if stability["runs"] == 1:
            lines += ["Repeated-seed stability was not requested.", ""]
        else:
            for name, values in stability["methods"].items():
                tw = values.get("trustworthiness")
                if tw:
                    lines.append(f"- {name.upper()}: trustworthiness mean {tw['mean']:.3f}, SD {tw['std']:.3f}; "
                                 f"2D neighborhood overlap {values['mean_pairwise_2d_neighbor_overlap']:.3f}; "
                                 f"Procrustes disparity {metric_text('disparity', values['mean_pairwise_2d_procrustes_disparity'])}.")
            lines += ["", stability["interpretation"], ""]
    lines += ["## Warnings and limitations", ""]
    lines.extend(f"- {w}" for w in report_warnings(notices, inspection, plan, audit, metrics))
    Path(directory, f"{report_name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
