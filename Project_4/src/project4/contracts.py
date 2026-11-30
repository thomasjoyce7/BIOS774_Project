"""Versioned data and execution boundaries; no arbitrary code in a plan."""
from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Resources(Contract):
    cpus: int = Field(default=1, ge=1, le=8)
    memory_mb: int = Field(default=512, ge=64, le=32768)
    wall_seconds: float = Field(default=60, ge=1, le=86400)
    gpu_count: int = Field(default=0, ge=0, le=1)


class ModalitySpec(Contract):
    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$")
    kind: Literal["tabular", "numerical", "representation", "image", "text", "time_series"]
    stage: Literal["raw", "preprocessed", "learned_current_run", "historical"] = "raw"
    format: Literal["csv", "npy", "npz", "sparse_npz", "h5ad", "image_manifest", "text_csv", "waveform_npy", "tenx_counts"]
    path: str
    feature_columns: list[str] = Field(default_factory=list)
    id_column: str = "sample_id"
    ids_path: str | None = None
    array_key: str = "X"
    image_size: int = Field(default=32,ge=8,le=224)
    max_features: int = Field(default=512,ge=2,le=10000)
    feature_types: dict[str,Literal['continuous','categorical']] = Field(default_factory=dict)
    sampling_frequency: int | None = Field(default=None, ge=1, le=1000)
    lead_names: list[str] = Field(default_factory=list)
    count_assay: Literal['rna','atac'] | None = None
    representation_group: str | None = Field(default=None,max_length=80)
    preprocessing_history: str = Field(default='',max_length=1500)

    @model_validator(mode="after")
    def explicit_features(self):
        if self.format=='tenx_counts' and (self.kind!='numerical' or self.stage!='raw' or not self.count_assay or not self.representation_group):
            raise ValueError('10x counts require raw numerical data, count_assay and representation_group')
        if self.format == 'waveform_npy':
            if self.kind != 'time_series' or self.sampling_frequency != 100 or self.lead_names != ['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']:
                raise ValueError('Waveform CNN input requires time_series, 100 Hz and the explicit standard 12-lead order')
        if self.format in ("csv", "image_manifest", "text_csv") and not self.feature_columns:
            raise ValueError("CSV inputs require explicit feature_columns")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("Duplicate feature columns")
        if self.id_column in self.feature_columns:
            raise ValueError("Identifiers cannot be predictors")
        if self.format not in ("csv", "image_manifest", "text_csv", "h5ad") and not self.ids_path:
            raise ValueError("Array inputs require an IDs CSV via ids_path")
        return self


class TargetSpec(Contract):
    kind: Literal["none", "binary", "multilabel", "continuous", "multiclass"] = "none"
    columns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def target_columns(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Duplicate target columns")
        if self.kind == "none" and self.columns:
            raise ValueError("No-target specification cannot name outcome columns")
        if self.kind != "none" and not self.columns:
            raise ValueError("Outcome columns must be explicit")
        if self.kind != "none" and self.kind != "multilabel" and len(self.columns) != 1:
            raise ValueError("This target type requires one column")
        return self


class AnnotationSpec(Contract):
    path: str
    source_manifest_path: str
    id_column: str = 'sample_id'
    label_column: str = 'cell_type'
    confidence_column: str | None = None
    role: Literal['biological_evaluation'] = 'biological_evaluation'
    barcode_transform: Literal['exact','strip_dash1'] = 'exact'
    provenance: str
    derived_from: Literal['external_measurement','reference_transfer_rna','marker_inference_rna','manual_inference','unknown']


class DatasetSpec(Contract):
    schema_version: Literal["1.0"] = "1.0"
    dataset_id: str
    display_name: str | None = None
    loader_id: str = "aligned_numeric"
    modalities: list[ModalitySpec] = Field(min_length=1)
    metadata_path: str
    id_column: str = "sample_id"
    group_column: str | None = None
    split_column: str | None = None
    batch_column: str | None = None
    target: TargetSpec = Field(default_factory=TargetSpec)
    validation_fraction: float = Field(default=.25, gt=0, lt=.5)
    preparation_manifest_path: str | None = None
    paired_image_text_root: str | None = None
    frozen_feature_cache_root: str | None = None
    pretrained_cache_root: str | None = None
    auxiliary_annotations_path: str | None = None
    auxiliary_mapping_path: str | None = None
    auxiliary_annotation_provenance: str = ""
    analysis_notes: list[Annotated[str, Field(max_length=1500)]] = Field(default_factory=list, max_length=20)
    evaluation_annotations: AnnotationSpec | None = None
    evaluation_metadata_path: str | None = None
    evaluation_metadata_id_column: str = 'sample_id'
    evaluation_group_columns: list[str] = Field(default_factory=list,max_length=8)

    @model_validator(mode="after")
    def roles(self):
        names = [m.name for m in self.modalities]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate modality names")
        roles = [x for x in [self.id_column, self.group_column, self.split_column, self.batch_column] if x]
        if len(set(roles)) != len(roles) or set(roles) & set(self.target.columns):
            raise ValueError("Identifier, group, split, batch and target roles must be distinct")
        forbidden = set(roles + self.target.columns)
        if set(self.evaluation_group_columns)&set(self.target.columns):raise ValueError('Subgroup metadata cannot contain outcomes')
        if self.evaluation_annotations:
            annotation=self.evaluation_annotations
            if annotation.label_column in self.target.columns:raise ValueError('Biological evaluation annotations cannot be supervised targets')
            forbidden.update([annotation.label_column]+([annotation.confidence_column] if annotation.confidence_column else []))
        if self.auxiliary_annotations_path:forbidden.update(['manual','concepts'])
        for modality in self.modalities:
            if self.auxiliary_annotations_path and modality.path==self.auxiliary_annotations_path:raise ValueError('Auxiliary annotations cannot be predictor modalities')
            if self.evaluation_annotations and modality.path==self.evaluation_annotations.path:raise ValueError('Annotation files cannot be predictor modalities')
            if forbidden & (set(modality.feature_columns)|set(modality.feature_types)):
                raise ValueError("Predictors overlap identifiers, targets or protected metadata")
        return self


class ScientificProvenance(Contract):
    mode: Literal["fresh_fit", "fresh_transform", "inspection", "historical_reuse"]
    fit_split: str | None = None
    evaluation_split: str | None = None
    source_hashes: dict[str, str] = Field(default_factory=dict)
    input_hashes: dict[str, str] = Field(default_factory=dict)
    package_versions: dict[str, str] = Field(default_factory=dict)
    seed: int = 42
    notes: list[str] = Field(default_factory=list)


class ModalityProfile(Contract):
    name: str
    kind: str
    format: str
    stage: str
    sample_count: int
    feature_count: int
    numeric_features: int
    categorical_features: int
    training_missing_values: int
    training_infinite_values: int
    training_all_missing_features: list[str]
    original_shape: list[int] = Field(default_factory=list)
    inspected_rows: int = 0
    sparsity: float | None = None
    inspection_exact: bool = True
    content_summary: dict[str,str | int | float | bool | None] = Field(default_factory=dict)
    feature_names: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)


class DatasetProfile(Contract):
    schema_version: Literal["1.0"] = "1.0"
    dataset_id: str
    modalities: list[ModalityProfile]
    split_counts: dict[str, int]
    target_type: str
    target_names: list[str]
    training_target_summary: dict[str, dict[str, int]]
    pairing: Literal["verified_by_unique_ids"]
    grouping: dict[str, str | int | bool | None]
    batch: dict[str, str | int | bool | None]
    estimated_dense_bytes: int
    challenges: list[str]
    unmeasured: list[str]
    inspection_scope: str = "Predictor diagnostics and outcome summaries use training rows only."
    preparation_notes: list[str] = Field(default_factory=list)
    annotation_summary: dict = Field(default_factory=dict)
    auxiliary_annotation_summary: dict = Field(default_factory=dict)


class LLMSettings(Contract):
    model: str = "gpt-5.6-sol"
    timeout_seconds: float = Field(default=120, ge=1, le=600)
    max_output_tokens: int = Field(default=8000, ge=500, le=32000)
    reasoning_effort: Literal["low", "medium", "high"] | None = "medium"


class RoleBudget(Contract):
    max_output_tokens: int = Field(default=6000, ge=1000, le=32000)
    incomplete_retry_max_output_tokens: int | None = Field(default=None, ge=1000, le=32000)
    max_context_chars: int = Field(default=40000, ge=4000, le=240000)
    allow_essential_context_expansion: bool = False
    reasoning_effort: Literal['low','medium','high'] | None = 'medium'

    @model_validator(mode='after')
    def larger_incomplete_retry(self):
        if self.incomplete_retry_max_output_tokens is not None and self.incomplete_retry_max_output_tokens <= self.max_output_tokens:
            raise ValueError('An incomplete-response retry requires a strictly larger output ceiling')
        return self


class TokenPolicy(Contract):
    compact: bool = True
    planner: RoleBudget = Field(default_factory=RoleBudget)
    revision_planner: RoleBudget = Field(default_factory=lambda: RoleBudget(max_context_chars=80000))
    specialist: RoleBudget = Field(default_factory=lambda: RoleBudget(max_output_tokens=4000,max_context_chars=24000))
    reviewer: RoleBudget = Field(default_factory=lambda: RoleBudget(max_output_tokens=5000,max_context_chars=70000))
    max_total_tokens: int | None = Field(default=120000, ge=1000, description='Explicit null disables cumulative token enforcement; usage and attempt accounting remain enabled')
    max_estimated_cost_usd: float | None = Field(default=None, gt=0)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    cached_input_usd_per_million: float | None = Field(default=None, ge=0)
    cache_write_usd_per_million: float | None = Field(default=None, ge=0)
    pricing_source: str | None = None

    @model_validator(mode='after')
    def reliable_price(self):
        if self.max_estimated_cost_usd is not None and (self.input_usd_per_million is None or self.output_usd_per_million is None or not self.pricing_source):
            raise ValueError('Cost ceiling requires explicit input/output rates and pricing source')
        return self


class OrchestrationSettings(Contract):
    mode: Literal['centralized','hierarchical'] = 'centralized'
    specialist_planners: dict[str,bool] = Field(default_factory=lambda: {'project1':True,'project2':True,'project3':True})
    specialist_reviewers: Literal[False] = False
    specialist_max_revisions: Literal[0] = 0
    central_max_iterations: Literal[2] = 2


class AnalysisRequest(Contract):
    dataset: DatasetSpec
    scientific_objective: str = Field(min_length=5, max_length=4000)
    output_root: str = "outputs/runs"
    seed: int = Field(default=42, ge=0, le=2**32-1)
    resources: Resources = Field(default_factory=Resources)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    token_policy: TokenPolicy = Field(default_factory=TokenPolicy)
    orchestration: OrchestrationSettings = Field(default_factory=OrchestrationSettings)
    report_style: Literal["scientific","audit"] = "scientific"
    report_title: str | None = Field(default=None,min_length=5,max_length=200)
    allow_historical_inputs: bool = False
    max_revisions: int = Field(default=1, ge=0, le=1)
    max_api_calls: int = Field(default=12, ge=0, le=20)
    report_stem: str = Field(default="report", pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,79}$")
    render_pdf: bool = False
    slurm_wall_seconds: int | None = Field(default=None,ge=121,le=172800)
    initial_iteration_fraction: float = Field(default=1.,gt=0,le=1.)
    finalization_reserve_seconds: float = Field(default=0.,ge=0,le=3600)
    require_selection_metric: bool = False
    require_decision_explanations: bool = False
    review_images: bool = False
    review_max_images: int = Field(default=3,ge=1,le=4)

    @model_validator(mode='after')
    def budget_reserves(self):
        if self.slurm_wall_seconds is not None and self.slurm_wall_seconds < self.resources.wall_seconds+120:
            raise ValueError('Slurm wall time must cover analysis plus at least two minutes finalization')
        if self.finalization_reserve_seconds >= self.resources.wall_seconds:
            raise ValueError('Finalization reserve must leave time for analysis')
        return self


class Capability(Contract):
    module_id: str
    tasks: list[str]
    modalities: list[str]
    formats: list[str]
    target_types: list[str]
    methods: list[str]
    decision_owners: list[str] = ["central"]
    assumptions: list[str]
    limitations: list[str]
    resources: Resources = Field(default_factory=Resources)
    input_contract: str
    output_contract: str
    verification_status: str = "software_tested"
    requires_compute: bool = False


class VariableBound(Contract):
    column: str
    lower: float | None
    upper: float | None

    @model_validator(mode='after')
    def ordered(self):
        if self.lower is not None and self.upper is not None and self.lower>self.upper:raise ValueError('Bounds are reversed')
        return self


class CountTransform(Contract):
    modality: str
    normalization: Literal['library_log1p','tfidf','binary','none']
    feature_selection: Literal['dispersion','variance','detection','none']
    n_features: int = Field(default=2000,ge=20,le=5000)
    min_cells: int = Field(default=3,ge=1,le=100)
    min_fraction: float = Field(default=0.,ge=0,le=.1)
    exclude_mitochondrial: bool = True
    binary_accessibility: bool = True
    reduction: Literal['pca','svd','none']
    n_components: int = Field(default=50,ge=2,le=100)
    feature_scaling: Literal['variance','none'] = 'none'
    output_scaling: Literal['standard','none'] = 'standard'
    depth_policy: Literal['keep','omit_first_if_correlated'] = 'keep'


class CategoryGrouping(Contract):
    column: str
    method: Literal['none','frequency'] = 'frequency'
    min_count: int = Field(default=2,ge=1,le=100)
    min_proportion: float = Field(default=0.,ge=0,le=.25)
    rationale: str = 'Training-only rare-category grouping; protected nonresponse labels remain distinct.'


class TaskParameters(Contract):
    method: Literal["median_standard", "mixed_standard", "sparse_counts", "logistic_regression", "random_forest",
        "linear", "ridge", "mean_baseline", "pca", "svd", "sparse_pca", "tsne", "umap", "mds", "lle", "laplacian", "diffusion",
        "native_auto", "tabular_vae", "tabular_gan", "conv_vae", "gan", "supervised_fusion", "contrastive", "cross_prediction", "ecg_cnn",
        "kmeans", "agglomerative", "dbscan", "descriptive", "correlation", "group_comparison", "prediction_comparison",
        "regularized_cca","annotation_agreement","annotation_probe","cluster_characterization","prediction_bootstrap","subgroup_evaluation",
        "pretrained_contrastive","empirical_marginal","bootstrap_records","synthetic_fidelity","semantic_characterization"]
    encoder_tuning: Literal['frozen','partial','full'] = 'frozen'
    category_grouping: list[CategoryGrouping] = Field(default_factory=list,max_length=20)
    annotation_source: Literal['manual','concepts'] = 'manual'
    mask_mechanism: Literal['mcar'] = 'mcar'
    imputation_reference: Literal['mean_mode','median_mode'] = 'mean_mode'
    mask_repeats: int = Field(default=1,ge=1,le=5)
    n_components: int = Field(default=2, ge=2, le=50)
    objective: str = ""
    input_artifact: str | None = None
    pipeline: list[str] = Field(default_factory=list)
    n_neighbors: int = Field(default=5,ge=3,le=100)
    perplexity: float = Field(default=5.,ge=2,le=100)
    max_iter: int = Field(default=250,ge=250,le=2000)
    alpha: float = Field(default=1.,gt=0,le=100)
    n_clusters: int = Field(default=3,ge=2,le=20)
    eps: float = Field(default=.5,gt=0,le=100)
    min_samples: int = Field(default=3,ge=2,le=100)
    n_estimators: int = Field(default=50,ge=5,le=200)
    class_weight: Literal["balanced"] | None = None
    add_indicators: bool = False
    filter_features: bool = False
    normalization: Literal["standard", "l2", "none"] = "standard"
    reduction: Literal["none", "pca", "svd"] = "none"
    epochs: int = Field(default=2,ge=1,le=200)
    batch_size: int = Field(default=32,ge=4,le=128)
    hidden_dim: int = Field(default=16,ge=8,le=64)
    latent_dim: int = Field(default=2,ge=1,le=8)
    fitting_seconds: float = Field(default=5.,ge=.1,le=21600)
    learning_rate: float = Field(default=.001,ge=.00001,le=.01)
    weight_decay: float = Field(default=0.,ge=0,le=.1)
    patience: int = Field(default=2,ge=1,le=20)
    specialist_revisions: int = Field(default=0,ge=0,le=0)
    n_samples: int = Field(default=32,ge=1,le=1000)
    mask_rate: float = Field(default=.2,ge=.05,le=.5)
    variable_bounds: list[VariableBound] = Field(default_factory=list)
    bootstrap_replicates: int = Field(default=1000,ge=20,le=2000)
    variable: str | None = None
    comparison_variable: str | None = None
    test: Literal["welch", "mannwhitney", "paired_t", "wilcoxon"] = "welch"
    correlation: Literal["pearson", "spearman"] = "spearman"
    count_transforms: list[CountTransform] = Field(default_factory=list,max_length=2)
    stability_seeds: list[Annotated[int,Field(ge=0,le=2**32-1)]] = Field(default_factory=list,max_length=5)
    sensitivity_cluster_counts: list[Annotated[int,Field(ge=2,le=20)]] = Field(default_factory=list,max_length=3)
    cca_regularization: float = Field(default=.01,ge=.000001,le=10)
    marker_genes: list[str] = Field(default_factory=list,max_length=40)
    count_sources: list[str] = Field(default_factory=list,max_length=2)
    min_support: int = Field(default=20,ge=5,le=500)
    bootstrap_metrics: list[Literal['macro_auroc','macro_auprc','macro_f1','per_label_auroc','per_label_auprc','per_label_f1']] = Field(default_factory=lambda:['macro_auroc','macro_auprc','macro_f1'],max_length=6)
    subgroup_variable: str | None = None

    @model_validator(mode='before')
    @classmethod
    def legacy_bound_mapping(cls,value):
        if isinstance(value,dict) and isinstance(value.get('variable_bounds'),dict):
            value=dict(value);bounds=value['variable_bounds'];items=[]
            for column,pair in bounds.items():
                if not isinstance(pair,(list,tuple)) or len(pair)!=2:raise ValueError('Bounds require [lower, upper]')
                items.append({'column':column,'lower':pair[0],'upper':pair[1]})
            value['variable_bounds']=items
        return value


class TaskSpec(Contract):
    task_id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$")
    module_id: str
    depends_on: list[str]
    input_modalities: list[str]
    decision_owner: Literal["central", "specialist"]
    rationale: str = Field(min_length=5, max_length=2000)
    parameters: TaskParameters
    resources: Resources
    expected_outputs: list[str] = Field(default_factory=list,max_length=10)
    evaluation_criteria: list[str] = Field(default_factory=list,max_length=10)
    preprocessing_requirements: str | None = None


class SelectionMetric(Contract):
    task_id: str
    metric_name: str
    split: Literal['train','validation'] = 'validation'
    direction: Literal['maximize','minimize']


class ModuleDecision(Contract):
    module_id: str
    applicability: Literal['applicable','conditional','inapplicable']
    feasibility: Literal['feasible','input_incompatible','unsupported','resource_limited']
    disposition: Literal['selected','rejected','deferred']
    justification: str = Field(min_length=5,max_length=1800)


class MethodDecision(Contract):
    module_id: str
    category: Literal['method','input_representation','preprocessing','evaluation'] = 'method'
    candidate: str
    disposition: Literal['selected','rejected','deferred']
    feasibility: Literal['feasible','input_incompatible','unsupported','resource_limited']
    justification: str = Field(min_length=5,max_length=1800)


class AnalysisPlan(Contract):
    objective_interpretation: str = Field(min_length=5)
    analytical_challenges: list[str]
    method_justification: str = Field(min_length=5)
    objective_coverage: str = Field(min_length=5)
    limitations: list[str]
    evaluation_strategy: str = "Evaluation populations and metrics follow the validated task contracts."
    tasks: list[TaskSpec] = Field(min_length=1, max_length=8)
    selection_metric: SelectionMetric | None = None
    module_decisions: list[ModuleDecision] = Field(default_factory=list,max_length=30)
    method_decisions: list[MethodDecision] = Field(default_factory=list,max_length=40)
    revision_rationale: str | None = None


class ReviewFinding(Contract):
    description: str
    severity: Literal['minor', 'major', 'critical']
    evidence_refs: list[str] = Field(min_length=1)
    recommended_revision: str
    expected_benefit: str


class QuantitativeClaim(Contract):
    evidence_ref: str
    value: float | None


class ScientificReview(Contract):
    decision: Literal['accept', 'accept_with_limitations', 'revise', 'incomplete']
    objective_coverage: str
    strengths: list[str]
    evidence_refs: list[str] = Field(min_length=1)
    deficiencies: list[ReviewFinding]
    quantitative_claims: list[QuantitativeClaim]
    interpretation: str
    remaining_limitations: list[str]
    execution_validity: str | None = None
    scientific_adequacy: str | None = None
    workflow_assessment: str | None = None
    preprocessing_evaluation: str | None = None
    learning_evidence: str | None = None
    baseline_assessment: str | None = None
    biological_relevance: str | None = None
    revision_justification: str | None = None
    direct_observations: list[str] = Field(default_factory=list)
    scientific_interpretations: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)
    figure_evidence_refs: list[str] = Field(default_factory=list)


class Metric(Contract):
    name: str
    value: float | None
    split: Literal["train", "validation", "synthetic"]
    n: int = Field(ge=0)
    definition: str
    unit: str = "proportion"
    undefined_reason: str | None = None


class Artifact(Contract):
    artifact_id: str
    kind: str
    path: str
    sha256: str
    split: str
    sample_ids_path: str | None = None
    fit_scope: Literal["train_only", "exploratory", "not_applicable"] = "not_applicable"


class ExecutionResult(Contract):
    schema_version: Literal["1.0"] = "1.0"
    task_id: str
    module_id: str
    status: Literal["succeeded", "failed", "timed_out", "blocked"]
    metrics: list[Metric] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    provenance: ScientificProvenance
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    elapsed_seconds: float = 0
