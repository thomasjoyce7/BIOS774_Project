"""Constrained API planning and deterministic, property-based fallback rules."""
import importlib.util
import json
import os
from typing import Literal

from pydantic import ConfigDict, Field
from .pipeline import PreprocessingPlan, PipelinePlan, Stage, stages_for
from .geometry import compact_inspection


ANALYSIS_OBJECTIVES = ("auto", "visualization", "interpretability", "distance_preservation", "manifold_structure")


class Plan(PreprocessingPlan):
    model_config = ConfigDict(extra="forbid", strict=True, revalidate_instances="always")
    imputation: Literal["none", "median", "zero", "error"]
    scaling: Literal["standard", "maxabs", "none"]
    normalize_counts: bool
    max_features: int = Field(ge=2, le=10000)
    pipeline: list[Stage] | None = Field(default=None, min_length=1)
    linear_method: Literal["pca", "svd", "sparse_pca", "none"] = "none"
    n_components: int = Field(default=2, ge=2, le=100)
    component_strategy: Literal["fixed", "variance_target", "elbow"] = "fixed"
    variance_target: float = Field(default=0.9, gt=0, le=1)
    component_cap: int = Field(default=100, ge=2, le=500)
    nonlinear_method: Literal["tsne", "umap", "mds", "lle", "laplacian", "diffusion", "none"] = "none"
    perplexity: float = Field(default=30.0, ge=2, le=100)
    n_neighbors: int = Field(default=15, ge=2, le=100)
    min_dist: float = Field(default=0.1, ge=0, le=1)
    evaluation: Literal["basic", "neighborhood"]
    rationale: str = Field(min_length=1, max_length=3000)


def validate_plan(plan, summary):
    """Reject incompatible plans before execution; validate again after preprocessing."""
    plan = Plan.model_validate(plan)
    stages = stages_for(plan)
    if summary["is_sparse"] and (any(s.method == "pca" for s in stages) or plan.imputation == "median"):
        raise ValueError("Sparse matrices require SVD, bounded Sparse PCA, or a direct nonlinear method; no median imputation.")
    if summary["missing_values"] and plan.imputation == "none":
        raise ValueError("Missing values require an explicit imputation or error policy.")
    if (plan.normalize_counts or plan.feature_selection == "count_hvg") and not (summary["nonnegative_integer_values"] and summary["kind"] != "image"):
        raise ValueError("Count normalization/HVG requires nonnegative integer, non-image features.")
    budget = summary["n_features"] if plan.feature_selection == "none" else min(summary["n_features"], plan.max_features)
    for stage in stages:
        if stage.method in ("pca", "svd", "sparse_pca") and stage.component_strategy == "fixed" and stage.n_components > min(summary["n_samples"] - 1, budget):
            raise ValueError("Too many linear components for the input shape or feature budget.")
        if stage.method not in ("pca", "svd", "sparse_pca") and summary["n_samples"] < 5:
            raise ValueError("Nonlinear visualization requires at least five samples.")
        if stage.method == "umap" and importlib.util.find_spec("umap") is None:
            raise ValueError("UMAP is unavailable; install umap-learn.")
    return plan


def fallback_plan(s):
    """Conservative offline compression: one property-selected linear method."""
    counts = s["is_sparse"] and s["nonnegative_integer_values"] and s["sparsity"] > 0.8
    plan = Plan(
        imputation="none" if not s["missing_values"] else "zero" if s["is_sparse"] else "median",
        scaling="none" if counts else "maxabs" if s["kind"] == "image" else "standard",
        normalize_counts=counts, max_features=3000,
        linear_method="svd" if s["is_sparse"] else "pca",
        n_components=min(50, s["n_samples"] - 1, s["n_features"]),
        component_strategy="fixed",
        nonlinear_method="none",
        perplexity=30.0, n_neighbors=15, min_dist=0.1, evaluation="neighborhood",
        rationale=("Sparse storage calls for uncentered SVD." if s["is_sparse"] else "Dense numeric features permit centered PCA.")
        + (" Sparse nonnegative integer values suggest counts: normalize row totals and log1p; this is a heuristic, not a biological diagnosis." if counts else " Scale image pixels by maximum magnitude or standardize tabular feature scales.")
        + " Use a fixed bounded representation for compression, without a universal variance target. Limit features to 3000 to bound cost. Retain one linear approach; nonlinear structure is not established by these diagnostics.",
    )
    return validate_plan(plan, s)


def make_plan(summary, *, mode="auto", model="gpt-5.6-sol", client=None, memory_limit_mb=1024, max_nonlinear_samples=3000,
              analysis_objective="auto"):
    """Send aggregate diagnostics only. Fail closed to a validated local plan."""
    if analysis_objective not in ANALYSIS_OBJECTIVES:
        raise ValueError(f"analysis_objective must be one of {', '.join(ANALYSIS_OBJECTIVES)}.")
    fallback = fallback_plan(summary)
    if mode == "offline":
        return fallback, "deterministic", []
    if client is None and not os.environ.get("OPENAI_API_KEY"):
        return fallback, "fallback", ["OPENAI_API_KEY unavailable; used deterministic planning."]
    try:
        if client is None:
            from openai import OpenAI
            client = OpenAI(timeout=90, max_retries=0)
        compact = compact_inspection(summary)
        response = client.responses.parse(
            model=model, store=False,
            instructions=PLANNER_INSTRUCTIONS,
            input=json.dumps({"inspection": compact, "analysis_objective": analysis_objective,
                              "constraints": {"memory_limit_mb": memory_limit_mb, "max_nonlinear_samples": max_nonlinear_samples}, "umap_available": importlib.util.find_spec("umap") is not None}),
            text_format=PipelinePlan,
        )
        if response.output_parsed is None:
            raise ValueError("No parsed plan")
        return validate_plan(response.output_parsed.model_dump(), summary), "openai", []
    except Exception as error:
        # API exception messages may include request details; retain only the type.
        return fallback, "fallback", [f"API plan unavailable or invalid ({type(error).__name__}); used deterministic planning."]


PLANNER_INSTRUCTIONS = """Plan unsupervised exploratory dimension reduction using the schema.
Select one or more suitable methods based on dataset characteristics, exploratory objectives,
and computational constraints. Consider complementary perspectives, such as dominant linear
variation and local nonlinear neighborhoods, only when they offer meaningfully different information.
Use a single method when additional methods are unlikely to add exploratory value. Do not add
methods solely to increase the analysis count; no fixed method count is preferred. Consider the
full implemented method set; UMAP is not the default final method. A linear baseline is OPTIONAL.
Each stage must state its exploratory question in objective and explain its selection in rationale.
Methods can run independently on preprocessed features or sequentially on earlier linear coordinates.
Use role intermediate for compression only, analysis for independently motivated exploration, and
both when compression also supplies useful exploratory plots and diagnostics. Reuse that fitted
result for downstream methods; do not execute it again as a baseline. Explain the anticipated
complementary information without inventing findings or turning EDA into a benchmark competition.

Use analysis_objective alongside observed data characteristics, computational feasibility, and
method assumptions; it is a preference, not a mapping to a prescribed method:
- auto: infer and explain a conservative exploratory objective from the available diagnostics.
- visualization: prioritize a useful low-dimensional view and explain which relationships it retains.
- interpretability: prioritize explaining coordinates through original features and loading patterns.
- distance_preservation: prioritize fidelity to meaningful pairwise distances after preprocessing.
- manifold_structure: prioritize local geometry or connectivity when manifold assumptions are plausible.
Any supported method may be chosen when justified. Explain tradeoffs if the requested objective is
poorly supported by the data or resource limits; do not assert it was achieved before evaluation.

Method guidance (objective; appropriate use; limitations):
- PCA: preserve centered variance with orthogonal linear components. Consider for dense numeric
  features with correlated variation, linear compression, or interpretable loading directions.
  Scaling and outliers affect the result; high variance need not be relevant, and curved structure
  may not be captured. This executor requires dense input.
- Sparse PCA: explain variation using components with few nonzero feature loadings. Consider when
  a small subset of features per component would aid interpretation and a modest dense workspace
  is feasible, especially with redundant features. Regularization trades reconstruction for sparse
  loadings; correlated features can make selections unstable. Components are not orthogonal and
  ordinary PCA explained-variance ratios and variance-target selection do not apply.
- Truncated SVD: obtain an uncentered low-rank approximation while preserving sparse storage.
  Consider large sparse feature matrices where centering is impractical and dominant linear
  directions are useful. Mean or magnitude effects can dominate; it is not centered PCA and does
  not resolve nonlinear geometry. Sparse storage alone does not require a linear first stage.
- t-SNE: visualize local similarity neighborhoods. Consider exploratory views when local groupings
  matter more than global distances and a bounded observation subset is adequate. Perplexity and
  optimization affect the layout; cluster sizes, intercluster distances, and apparent gaps are not
  reliable evidence of original geometry or true clusters.
- UMAP: visualize neighborhood graph relationships. Consider when local connectivity is meaningful
  and neighborhood scale can be justified for the processed features. Neighbors and min_dist affect
  the layout; global distances and density are not guaranteed to be preserved, and apparent groups
  are not validated clusters. Use only when the supplied availability flag permits it.
- Metric MDS: approximate pairwise dissimilarities by embedding distances. Consider modest datasets
  where Euclidean distances after preprocessing are scientifically meaningful and overall distance
  fidelity matters. This executor uses Euclidean feature distances, not arbitrary supplied distances;
  pairwise work is costly, outliers and scaling matter, and low-dimensional stress may remain high.
- Standard LLE: preserve local linear reconstruction weights. Consider well-sampled, smooth curved
  structure whose small neighborhoods are approximately linear, with meaningful local distances.
  Noise, uneven sampling, neighborhood size, and degeneracy can destabilize the result; global
  distances are not preserved. Requires connected neighborhoods, no duplicates, and regularization.
- Laplacian Eigenmaps: represent local adjacency through a graph spectral embedding. Consider a
  connected neighbor graph when local connectivity or smooth variation over that graph is the
  analytical focus, without requiring global distance fidelity. Graph scale and sampling density
  influence results; disconnected graphs are rejected and coordinates do not explain feature loadings.
- Diffusion Maps: represent multistep connectivity through diffusion coordinates. Consider a connected
  sampled structure when paths through neighborhoods and persistent connectivity are more meaningful
  than direct Euclidean separation. Kernel scale, density normalization, and diffusion time influence
  results; this sparse graph approximation requires positive nontrivial eigenvalues, has no
  out-of-sample transform, and diffusion eigenvalues are not explained variance.

PCA is dense-only in this executor: never select standard PCA on sparse storage. Use SVD or a direct sparse-compatible nonlinear method; only bounded Sparse PCA explicitly permits checked densification.
Geometry diagnostics are small raw-data subsets, not proof of a manifold.
Choose scaling explicitly: sparse count normalization plus log1p often needs no further scaling;
maxabs is not mandatory. Count HVG uses mean-binned standardized raw-count dispersion, a heuristic.
No filtering preserves all features; variance filtering may discard useful low-variance features.
Zeros are not missing. No sparse median imputation. Counts require nonnegative integer non-image data.
Choose fixed components for exploratory compression, a justified variance target for variance
preservation, or capped elbow for a heuristic spectrum knee. Never universally demand 90%.
Distinguish standalone linear analysis from compression feeding a nonlinear stage, even when the
linear stage also has an analysis role. For standalone PCA/SVD, an elbow may give a compact summary
of dominant variation, with its limited retained variance acknowledged. For intermediate compression,
the goal is to preserve useful information and neighborhoods for the downstream method, not to match
the final plot dimensions or find the smallest visible knee. The elbow is the maximum deviation from
a chord within a capped spectrum; its location depends on the cap and does not establish that omitted
directions are noise or irrelevant. A small raw-data diagnostic spectrum is not an adequate fitting cap.
For intermediate PCA/SVD, prefer a dataset-justified fixed budget or a dataset-justified variance target
with a feasible cap when information preservation is the purpose. Choose budgets using sample/feature
counts, scaling, observed spectrum, resource limits, and objective; impose no universal count or target.
Elbow remains available when specifically justified for downstream compression, but a knee alone is
insufficient justification. Request neighborhood evaluation to assess the intermediate and final
representations against processed features. Consider retained variance and reconstruction alongside
those scores; no variance threshold alone guarantees neighborhood or task-relevant preservation.
Information discarded upstream cannot be recovered downstream. Do not call compression denoising
without evidence that discarded variation is noise. Explain the tradeoff and uncertainty so review
can consider a larger budget, a different strategy/cap, or direct nonlinear fitting if feasible.
Sparse PCA requires fixed components and alpha, has at most 3000 rows, 2000 features and 50 components;
its dense workspace is checked. MDS caps at 1000 rows, LLE at 1500; other nonlinear fits use the configured
sample cap. Graph methods require a connected graph. Neighbors must exceed LLE output dimension.
Nonlinear output dimensions are 2 or 3. Input preprocessed starts an independent analysis.
Input previous consumes the immediately preceding linear stage; an explicit pca, svd, or sparse_pca
input reuses that earlier linear stage, including across branches. Linear stages consume preprocessed
features; nonlinear-to-nonlinear chains are unsupported. Intermediate and both roles require a consumer.
Each implemented method can occur once because artifacts and evidence are keyed by method name.
Respect per-method memory, sample, component and iteration limits, and consider total workflow cost.
Keep rationale qualitative without digits: put all requested numerical settings in schema fields. For elbow/variance targeting the executor selects the count, so do not justify the inactive n_components value.
Labels, dataset names, and biological assumptions must not drive choices. Prefer neighborhood
evaluation independent of labels. Explain limitations and objectives without inventing results.
"""
