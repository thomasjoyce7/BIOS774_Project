"""Bounded plan -> execute -> evaluate -> review orchestration."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import platform
import shutil
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .loading import load_dataset, load_cell_types, resolve_cell_type_annotations
from .inspection import inspect_dataset
from .planning import ANALYSIS_OBJECTIVES, Plan, make_plan, validate_plan
from .pipeline import stages_for, active_stage, LINEAR
from .provenance import provenance
from .preprocessing import preprocess
from .reduction import reduce_dimensions
from .evaluation import evaluate, evaluation_rows
from .reviewing import Review, review_payload, review_results
from .stability import evaluate_stability
from .reporting import save_json, plot_embedding, plot_variance, write_report, limitations


PREPROCESSING_FIELDS = ("imputation", "scaling", "normalize_counts", "max_features", "feature_selection")
LINEAR_FIELDS = ("linear_method", "component_strategy", "n_components", "component_cap", "variance_target")
NONLINEAR_FIELDS = ("nonlinear_method", "perplexity", "n_neighbors", "min_dist")


def signature(plan, fields):
    """Hash effective settings, ignoring inactive parameters and prose."""
    values = plan.model_dump()
    selected = {k: values[k] for k in PREPROCESSING_FIELDS if k in fields}
    stages = stages_for(plan)
    if "linear_method" in fields:
        selected["linear"] = [active_stage(s) for s in stages if s.method in LINEAR]
    if "nonlinear_method" in fields:
        selected["nonlinear"] = [active_stage(s) for s in stages if s.method not in LINEAR]
    if "linear_method" in fields and "nonlinear_method" in fields:
        # Order determines the meaning of legacy previous dependencies.
        selected["pipeline"] = [active_stage(s) for s in stages]
    if "evaluation" in fields:
        selected["evaluation"] = plan.evaluation
    return sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()[:16]


def execute_attempt(data, summary, plan, directory, *, seed, max_nonlinear_samples,
                    memory_limit_mb, stability_runs, cache, cell_types=None):
    """Execute one validated plan, reusing only compatible previous computations."""
    started = perf_counter()
    prep_key = signature(plan, PREPROCESSING_FIELDS)
    first_stage = stages_for(plan)[0]
    linear_key = (prep_key, json.dumps(active_stage(first_stage), sort_keys=True))
    fit_key = signature(plan, PREPROCESSING_FIELDS + LINEAR_FIELDS + NONLINEAR_FIELDS)
    t = perf_counter()
    reused_preprocessing = cache.get("prep_key") == prep_key
    if reused_preprocessing:
        X, audit = cache["X"], cache["audit"]
    else:
        X, audit = preprocess(data, plan, memory_limit_mb=memory_limit_mb)
    prep_time = perf_counter() - t
    reused_linear = (stages_for(plan)[0].method in LINEAR and cache.get("linear_key") == linear_key
                     and cache.get("outputs", [None])[0].name in LINEAR)
    reused_outputs = cache.get("fit_key") == fit_key
    t = perf_counter()
    if reused_outputs:
        outputs = cache["outputs"]
    else:
        outputs = reduce_dimensions(X, plan, seed=seed, max_nonlinear_samples=max_nonlinear_samples,
                                    linear_result=cache["outputs"][0] if reused_linear else None, memory_limit_mb=memory_limit_mb)
    fit_time = perf_counter() - t
    rows = evaluation_rows(outputs, seed=seed)
    reference_id = prep_key + "-" + sha256(rows.tobytes()).hexdigest()[:12]
    t = perf_counter()
    metrics = [evaluate(X, result, labels=data.labels, neighborhoods=plan.evaluation == "neighborhood",
                        seed=seed, row_indices=rows, reference_id=reference_id) for result in outputs]
    evaluation_time = perf_counter() - t
    t = perf_counter()
    stability = evaluate_stability(X, plan, outputs, rows, runs=stability_runs, seed=seed,
                                   max_nonlinear_samples=max_nonlinear_samples, memory_limit_mb=memory_limit_mb)
    stability_time = perf_counter() - t
    save_json(directory / "active_plan.json", {"preprocessing": {k: getattr(plan, k) for k in PREPROCESSING_FIELDS},
              "pipeline": [active_stage(s) for s in stages_for(plan)]})
    save_json(directory / "preprocessing.json", audit)
    save_json(directory / "metrics.json", metrics)
    save_json(directory / "stability.json", stability)
    for result, metric in zip(outputs, metrics):
        np.savez_compressed(directory / f"{result.name}.npz", embedding=result.embedding, row_indices=result.row_indices)
        plot_embedding(result, data, directory / f"{result.name}.png")
        if cell_types is not None:
            plot_embedding(result, data, directory / f"{result.name}_cell_types.png",
                           color_labels=cell_types, legend_title="Cell type")
        if "cumulative_explained_variance" in metric:
            plot_variance(metric, directory / f"{result.name}_variance.png")
    cache.clear()
    cache.update(prep_key=prep_key, linear_key=linear_key, fit_key=fit_key, X=X, audit=audit, outputs=outputs)
    return {"audit": audit, "metrics": metrics, "stability": stability,
            "limitations": limitations(summary, plan, audit, metrics),
            "reuse": {"preprocessing": reused_preprocessing, "linear": reused_linear, "all_representations": reused_outputs},
            "runtime": {"preprocessing_seconds": prep_time, "fitting_seconds": fit_time,
                        "evaluation_seconds": evaluation_time, "stability_seconds": stability_time,
                        "total_seconds": perf_counter() - started}}


def run_agent(*, dataset=None, path=None, data_dir="data/raw", split="train", label_column=None,
              output_dir="outputs/runs", planner="auto", model="gpt-5.6-sol", seed=774,
              max_nonlinear_samples=3000, memory_limit_mb=1024, report_name="report",
              review=True, max_revisions=1, reviewer_model=None, component_strategy=None,
              variance_target=None, component_cap=None, stability_runs=1, cell_type_annotations=None,
              analysis_objective="auto", pdf=False):
    """Run up to three attempts; reviewer failures never invalidate completed results."""
    if analysis_objective not in ANALYSIS_OBJECTIVES:
        raise ValueError(f"analysis_objective must be one of {', '.join(ANALYSIS_OBJECTIVES)}.")
    if Path(report_name).name != report_name or report_name in ("", ".", ".."):
        raise ValueError("report_name must be a simple filename stem.")
    if memory_limit_mb <= 0 or not 0 <= seed <= 2**32 - 6 or not 10 <= max_nonlinear_samples <= 10000:
        raise ValueError("Require positive memory budget, valid nonnegative seed, and nonlinear sample cap 10..10000.")
    if type(max_revisions) is not int or not 0 <= max_revisions <= 2:
        raise ValueError("max_revisions must be 0, 1 or 2.")
    if type(stability_runs) is not int or not 1 <= stability_runs <= 5:
        raise ValueError("stability_runs must be between 1 and 5.")
    if planner not in ("offline", "auto"):
        raise ValueError("planner must be auto or offline.")
    start = perf_counter()
    data = load_dataset(dataset, path=path, data_dir=data_dir, split=split, label_column=label_column)
    cell_type_annotations = resolve_cell_type_annotations(data, cell_type_annotations)
    cell_types = load_cell_types(cell_type_annotations, data) if cell_type_annotations is not None else None
    summary = inspect_dataset(data, seed=seed)
    if summary["infinite_values"]:
        raise ValueError("Dataset contains infinite values; correct them explicitly before analysis.")
    plan, source, notices = make_plan(summary, mode=planner, model=model, memory_limit_mb=memory_limit_mb,
                                     max_nonlinear_samples=max_nonlinear_samples, analysis_objective=analysis_objective)
    proposed_initial = plan.model_dump()
    overrides = {k: v for k, v in {"component_strategy": component_strategy,
                 "variance_target": variance_target, "component_cap": component_cap}.items() if v is not None}
    if variance_target is not None and component_strategy is None:
        overrides["component_strategy"] = "variance_target"
    proposed = {**proposed_initial, **overrides}
    if overrides and plan.pipeline is not None:
        if plan.pipeline[0].method not in ("pca", "svd"):
            raise ValueError("Component selection CLI overrides require a PCA/SVD stage.")
        proposed["pipeline"][0].update(overrides)
    plan = validate_plan(proposed, summary)
    reviewer_model = reviewer_model or model
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    directory = Path(output_dir) / f"{data.name}-{run_id}"
    directory.mkdir(parents=True)
    if cell_types is not None:
        pd.DataFrame({"barcode": data.observation_names, "cell_type": cell_types}).to_csv(
            directory / "cell_type_annotations.csv", index=False)
    save_json(directory / "inspection.json", summary)
    save_json(directory / "initial_plan.json", {"source": source, "model": model if source == "openai" else None,
              "analysis_objective": analysis_objective,
              "proposed_plan": proposed_initial, "overrides": overrides, "plan": plan.model_dump(), "warnings": notices})
    manifest = {"status": "running", "agent_version": "0.4.0", "provenance": provenance(data), "seed": seed, "dataset": data.name,
                "metadata": data.metadata, "python_version": platform.python_version(),
                "planner_model": model, "analysis_objective": analysis_objective,
                "reviewer_model": reviewer_model, "review_enabled": review,
                "max_revisions": max_revisions, "stability_runs": stability_runs,
                "max_nonlinear_samples": max_nonlinear_samples, "memory_limit_mb": memory_limit_mb,
                "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "openai", "pydantic")}}
    save_json(directory / "run.json", manifest)
    attempts, cache = [], {}
    retained = None
    reason = "Latest completed supported analysis retained; no claim of superiority."
    try:
        with threadpool_limits(limits=2):
            for index in range(max_revisions + 1):
                attempt_dir = directory / "attempts" / f"attempt_{index:02d}"
                attempt_dir.mkdir(parents=True)
                record = {"attempt": index, "plan": plan.model_dump(), "status": "running",
                          "directory": attempt_dir.relative_to(directory).as_posix()}
                attempts.append(record)
                save_json(attempt_dir / "plan.json", record["plan"])
                save_json(directory / "attempts.json", attempts)
                try:
                    record.update(execute_attempt(data, summary, plan, attempt_dir, seed=seed,
                                  max_nonlinear_samples=max_nonlinear_samples, memory_limit_mb=memory_limit_mb,
                                  stability_runs=stability_runs, cache=cache, cell_types=cell_types))
                except Exception as error:
                    record.update(status="failed", error_type=type(error).__name__)
                    if retained is None:
                        raise
                    attempts[index - 1]["revision_status"] = "execution_failed"
                    reason = f"Revision execution failed ({type(error).__name__}); retained attempt {retained}."
                    notices.append(reason)
                    break
                record["status"] = "complete"
                if index > 0:
                    attempts[index - 1]["revision_status"] = "executed"
                retained = index
                if any(s.method == "umap" for s in stages_for(plan)):
                    manifest["versions"]["umap-learn"] = version("umap-learn")
                payload = review_payload(summary, attempts, max_revisions=max_revisions,
                                         memory_limit_mb=memory_limit_mb, max_nonlinear_samples=max_nonlinear_samples,
                                         analysis_objective=analysis_objective)
                save_json(attempt_dir / "review_input.json", payload)
                t = perf_counter()
                assessment, review_source, warnings = review_results(payload, mode=planner, enabled=review, model=reviewer_model)
                record["runtime"]["review_seconds"] = perf_counter() - t
                notices.extend(warnings)
                record["review_source"] = review_source
                if assessment is None:
                    record["review"] = None
                    reason = warnings[0] if warnings else "Reviewer unavailable; retained completed analysis."
                    break
                try:
                    assessment = Review.model_validate(assessment)
                    record["review"] = assessment.model_dump()
                    if assessment.decision == "accept":
                        selected = index if assessment.retained_attempt is None else assessment.retained_attempt
                        if selected > index or attempts[selected]["status"] != "complete":
                            raise ValueError("Reviewer selected an unavailable attempt.")
                        retained = selected
                        reason = f"Reviewer accepted attempt {selected}; rationale appears once in the audit history."
                        record["revision_status"] = "accepted_results"
                        break
                    revised = validate_plan(assessment.recommended_revision, summary)
                    if index == max_revisions:
                        record["revision_status"] = "rejected_limit"
                        reason = f"Revision limit ({max_revisions}) reached; retained latest completed attempt {index}."
                        break
                    effective_fields = PREPROCESSING_FIELDS + LINEAR_FIELDS + NONLINEAR_FIELDS + ("evaluation",)
                    if signature(revised, effective_fields) in [signature(Plan.model_validate(a["plan"]), effective_fields) for a in attempts]:
                        record["revision_status"] = "rejected_no_meaningful_change"
                        reason = "No new supported fitting change; retained completed analysis."
                        break
                    record["revision_status"] = "validated_and_scheduled"
                    plan = revised
                except (ValueError, TypeError) as error:
                    record["revision_status"] = "rejected_invalid"
                    reason = f"Invalid review/revision ({type(error).__name__}); retained completed analysis."
                    notices.append(reason)
                    break
                finally:
                    save_json(attempt_dir / "review.json", {k: record.get(k) for k in ("review", "review_source", "revision_status")})
                    save_json(directory / "attempts.json", attempts)
        final = attempts[retained]
        # Root artifacts are compatibility copies; every original attempt remains immutable.
        for artifact in (directory / final["directory"]).iterdir():
            if artifact.name not in ("plan.json", "review_input.json", "review.json"):
                shutil.copy2(artifact, directory / artifact.name)
        final_plan = Plan.model_validate(final["plan"])
        save_json(directory / "plan.json", {"source": source if retained == 0 else "review_revision",
                  "model": (model if retained == 0 else reviewer_model) if source == "openai" or retained > 0 else None,
                  "plan": final["plan"], "warnings": notices})
        save_json(directory / "selection.json", {"retained_attempt": retained, "rationale": reason})
        write_report(directory, data, summary, final_plan, source, final["audit"], final["metrics"], notices,
                     report_name, attempts=attempts, retained_attempt=retained, selection_reason=reason,
                     stability=final["stability"])
        manifest.update(status="complete", retained_attempt=retained, completed_attempts=sum(a["status"] == "complete" for a in attempts),
                        runtime_seconds=perf_counter() - start)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        save_json(directory / "attempts.json", attempts)
        for attempt in attempts:
            save_json(directory / attempt["directory"] / "attempt.json", attempt)
            save_json(directory / attempt["directory"] / "review.json", {k: attempt.get(k) for k in ("review", "review_source", "revision_status")})
        save_json(directory / "run.json", manifest)
    if pdf:
        try:
            from .pdf_reporting import render_pdf
            render_pdf(directory / f"{report_name}.md")
        except Exception as error:
            # Presentation errors must not change the completed analysis manifest.
            print(f"Warning: PDF rendering failed ({error}); Markdown and analysis artifacts are available in {directory}.",
                  file=sys.stderr)
    return directory
