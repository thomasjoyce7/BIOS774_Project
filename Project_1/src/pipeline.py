"""Canonical v0.4 workflow schema and active settings; legacy plans adapt here."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LINEAR = ("pca", "svd", "sparse_pca")
NONLINEAR = ("tsne", "umap", "mds", "lle", "laplacian", "diffusion")


class Stage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, revalidate_instances="always")
    method: Literal["pca", "svd", "sparse_pca", "tsne", "umap", "mds", "lle", "laplacian", "diffusion"]
    input: Literal["preprocessed", "previous", "pca", "svd", "sparse_pca"] = "preprocessed"
    role: Literal["analysis", "intermediate", "both"] = "analysis"
    objective: str = Field(default="", max_length=1500)
    n_components: int = Field(default=2, ge=2, le=500)
    component_strategy: Literal["fixed", "variance_target", "elbow"] = "fixed"
    component_cap: int = Field(default=100, ge=2, le=500)
    variance_target: float = Field(default=0.9, gt=0, le=1)
    alpha: float = Field(default=1.0, gt=0, le=100)
    ridge_alpha: float = Field(default=0.01, gt=0, le=10)
    max_iter: int = Field(default=1000, ge=250, le=2000)
    tol: float = Field(default=1e-6, gt=0, le=0.01)
    perplexity: float = Field(default=30.0, ge=2, le=100)
    n_neighbors: int = Field(default=15, ge=3, le=100)
    min_dist: float = Field(default=0.1, ge=0, le=1)
    reg: float = Field(default=0.001, gt=0, le=1)
    diffusion_alpha: float = Field(default=0.5, ge=0, le=1)
    diffusion_time: int = Field(default=1, ge=1, le=20)
    rationale: str = Field(default="Selected for the stated analysis objective.", min_length=1, max_length=1500)

    @model_validator(mode="after")
    def compatible(self):
        if self.method not in ("pca", "svd") and self.component_strategy != "fixed":
            raise ValueError("Only PCA/SVD support variance_target or elbow selection.")
        if self.method in NONLINEAR and self.n_components > 3:
            raise ValueError("Nonlinear visualization supports two or three dimensions.")
        if self.method == "lle" and self.n_neighbors <= self.n_components:
            raise ValueError("LLE requires more neighbors than output dimensions.")
        return self


class PreprocessingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, revalidate_instances="always")
    imputation: Literal["none", "median", "zero", "error"]
    scaling: Literal["standard", "maxabs", "none"]
    normalize_counts: bool
    max_features: int = Field(ge=2, le=10000)
    feature_selection: Literal["none", "variance", "count_hvg"] = "variance"
    evaluation: Literal["basic", "neighborhood"]
    rationale: str = Field(min_length=1, max_length=3000)


def check_pipeline(stages):
    if not stages or len({s.method for s in stages}) != len(stages):
        raise ValueError("Require at least one method, with no repeated methods (artifact and evidence identity).")
    seen, consumed = {}, set()
    for index, stage in enumerate(stages):
        source = input_method(stages, index)
        if source != "preprocessed":
            if source not in seen or source not in LINEAR or stage.method not in NONLINEAR:
                raise ValueError("Dependencies must consume an earlier linear method from a nonlinear stage.")
            consumed.add(source)
        seen[stage.method] = stage
    for stage in stages:
        if stage.role in ("intermediate", "both") and stage.method not in consumed:
            raise ValueError("An intermediate or dual-purpose stage must feed a downstream method.")
    if not any(s.role in ("analysis", "both") for s in stages):
        raise ValueError("Require an exploratory analysis role.")
    return stages


def input_method(stages, index):
    """Resolve legacy previous inputs and explicit reusable linear dependencies."""
    source = stages[index].input
    if source == "previous":
        if index == 0:
            raise ValueError("First stage must consume preprocessed features.")
        return stages[index - 1].method
    return source


class PipelinePlan(PreprocessingPlan):
    pipeline: list[Stage] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_pipeline(self):
        check_pipeline(self.pipeline)
        return self


def stages_for(plan):
    """Translate v0.1/v0.2 plans without changing old files or the public CLI."""
    if plan.pipeline is not None:
        return check_pipeline([Stage.model_validate(s) for s in plan.pipeline])
    stages = []
    if plan.linear_method != "none":
        stages.append(Stage(method=plan.linear_method, n_components=plan.n_components,
                            component_strategy=plan.component_strategy, component_cap=plan.component_cap,
                            variance_target=plan.variance_target, rationale=plan.rationale[:1500]))
    if plan.nonlinear_method != "none":
        stages.append(Stage(method=plan.nonlinear_method, input="previous" if stages else "preprocessed",
                            perplexity=plan.perplexity, n_neighbors=max(3, plan.n_neighbors), min_dist=plan.min_dist,
                            rationale=plan.rationale[:1500]))
    return check_pipeline(stages)


def active_stage(stage):
    """Single allowlist of active requested parameters, never inactive defaults."""
    keys = ["method", "input", "role", "n_components"]
    if stage.method in ("pca", "svd"):
        keys += ["component_strategy"]
        if stage.component_strategy != "fixed":
            keys.remove("n_components")
            keys += ["component_cap"]
        if stage.component_strategy == "variance_target":
            keys += ["variance_target"]
    if stage.method == "sparse_pca":
        keys += ["alpha", "ridge_alpha", "max_iter", "tol"]
    if stage.method in ("tsne", "mds", "lle"):
        keys += ["max_iter"]
    if stage.method == "tsne":
        keys += ["perplexity"]
    if stage.method in ("umap", "lle", "laplacian", "diffusion"):
        keys += ["n_neighbors"]
    if stage.method == "umap":
        keys += ["min_dist"]
    if stage.method == "lle":
        keys += ["reg"]
    if stage.method == "diffusion":
        keys += ["diffusion_alpha", "diffusion_time"]
    raw = stage.model_dump()
    return {k: raw[k] for k in keys}
