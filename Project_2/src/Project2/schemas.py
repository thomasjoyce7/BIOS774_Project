"""Strict JSON contracts adapted from Project 1's typed plan/review pattern."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


def strip_schema_defaults(schema):
    """Retain Python loading defaults without emitting API schema default keywords."""
    if isinstance(schema, dict):
        schema.pop('default', None)
        for value in schema.values():
            strip_schema_defaults(value)
    elif isinstance(schema, list):
        for value in schema:
            strip_schema_defaults(value)


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False,
                             json_schema_extra=strip_schema_defaults)


class CategoryGrouping(Contract):
    column: str = Field(min_length=1, max_length=80)
    method: Literal['none', 'frequency', 'manual']
    min_count: int = Field(default=2, ge=1, le=100)
    min_proportion: float = Field(default=0.0, ge=0, le=0.25)
    manual_mapping: Literal['mimic_race_broad_v1'] | None = None
    rationale: str = Field(min_length=1, max_length=800)


class CandidateDecision(Contract):
    model: Literal['tabular_vae', 'tabular_gan', 'conv_vae', 'gan']
    selected: bool
    reason: str = Field(min_length=1, max_length=800)


class DecisionSummary(Contract):
    candidates: list[CandidateDecision] = Field(min_length=1, max_length=4)
    dataset_evidence: str = Field(min_length=1, max_length=800)
    preprocessing_rationale: str = Field(min_length=1, max_length=800)
    missingness_handling: str = Field(min_length=1, max_length=800)
    hyperparameter_rationale: str = Field(min_length=1, max_length=800)
    primary_evaluation: str = Field(min_length=1, max_length=800)
    secondary_diagnostics: str = Field(min_length=1, max_length=800)
    evaluation_rationale: str = Field(min_length=1, max_length=800)
    intended_use: str = Field(min_length=1, max_length=800)
    unsuitable_uses: str = Field(min_length=1, max_length=800)


class TabularGANSettings(Contract):
    discriminator_learning_rate: float = Field(default=0.0002, ge=0.0001, le=0.01)
    discriminator_steps: int = Field(default=1, ge=1, le=3)
    beta1: float = Field(default=0.5, ge=0, le=0.9)
    gumbel_temperature: float = Field(default=0.7, ge=0.2, le=2)
    moment_weight: float = Field(default=1.0, ge=0, le=10)


class PreprocessingPlan(Contract):
    continuous_scaling: Literal['standard']
    los_transform: Literal['identity', 'log1p']
    category_encoding: Literal['one_hot_observed']
    missing_policy: Literal['mask_observed_loss', 'generate_observed_masks']
    category_smoothing: float = Field(ge=0, le=0.1)
    category_grouping: list[CategoryGrouping] = Field(default_factory=list, max_length=20)


class Architecture(Contract):
    latent_dim: int = Field(ge=1, le=8)
    hidden_dims: list[int] = Field(min_length=1, max_length=2)
    dropout: float = Field(ge=0, le=0.3)


class Training(Contract):
    learning_rate: float = Field(ge=0.0001, le=0.01)
    batch_size: int = Field(ge=4, le=64)
    max_epochs: int = Field(ge=1, le=300)
    kl_weight: float = Field(ge=0.001, le=1)
    weight_decay: float = Field(ge=0, le=0.1)
    patience: int = Field(ge=1, le=50)
    max_seconds: float = Field(ge=0.1, le=86400)


class VariableBound(Contract):
    column: str
    lower: float | None
    upper: float | None


class Generation(Contract):
    n_samples: int = Field(ge=1, le=10000)
    temperature: float = Field(ge=0.5, le=1.5)
    constraints: Literal['nonnegative_age_los', 'none', 'explicit_bounds']
    variable_bounds: list[VariableBound] = Field(default_factory=list)


class EvaluationPlan(Contract):
    continuous_metric: Literal['ks', 'wasserstein', 'both']
    categorical_metric: Literal['total_variation']
    associations: Literal['all_pairs', 'continuous_only']
    memorization: Literal['gower']


class ImputationConfig(Contract):
    mask_rate: float = Field(ge=0.05, le=0.5)
    inference: Literal['encoder_mean']


class Plan(Contract):
    dataset: Literal['mimic', 'generic']
    objective: Literal['synthetic_generation', 'imputation']
    model: Literal['tabular_vae', 'tabular_gan']
    rationale: str = Field(min_length=1, max_length=3000)
    preprocessing: PreprocessingPlan
    architecture: Architecture
    training: Training
    generation: Generation
    evaluation: EvaluationPlan
    downstream_use: str = Field(min_length=1, max_length=2000)
    imputation: ImputationConfig | None = None
    gan: TabularGANSettings | None = None
    decision_summary: DecisionSummary | None = None


class ImagePreprocessing(Contract):
    normalization: Literal['unit_interval', 'minus_one_one']


class ImageArchitecture(Contract):
    latent_dim: int = Field(ge=4, le=64)
    base_channels: int = Field(ge=4, le=64)


class ImageTraining(Training):
    batch_size: int = Field(ge=4, le=128)
    discriminator_learning_rate: float = Field(ge=0.0001, le=0.01)
    beta1: float = Field(ge=0, le=0.9)
    label_smoothing: float = Field(ge=0, le=0.2)


class ImageGeneration(Contract):
    n_samples: int = Field(ge=1, le=10000)
    latent_scale: float = Field(ge=0.5, le=1.5)


class ImageEvaluation(Contract):
    feature_space: Literal['pooled_7x7_rgb']
    diversity_pairs: int = Field(ge=8, le=256)
    nearest_neighbors: Literal['pixel_and_pooled']


class ImagePlan(Contract):
    dataset: Literal['bloodmnist', 'generic_image']
    objective: Literal['synthetic_generation']
    model: Literal['conv_vae', 'gan']
    rationale: str = Field(min_length=1, max_length=3000)
    preprocessing: ImagePreprocessing
    architecture: ImageArchitecture
    training: ImageTraining
    generation: ImageGeneration
    evaluation: ImageEvaluation
    downstream_use: str = Field(min_length=1, max_length=2000)
    decision_summary: DecisionSummary | None = None


class PlanEnvelope(Contract):
    plan: Plan | ImagePlan


class DownstreamRecommendation(Contract):
    application: str = Field(min_length=1, max_length=120)
    suitability: Literal['suitable', 'limited', 'not_recommended']
    justification: str = Field(min_length=1, max_length=800)
    evidence: list[str] = Field(min_length=1, max_length=6)


class Review(Contract):
    decision: Literal['accept', 'revise']
    rationale: str = Field(min_length=1, max_length=3000)
    identified_issue: str = Field(max_length=2000)
    evidence: list[str] = Field(min_length=1, max_length=12)
    revised_plan: Plan | ImagePlan | None
    # Historical reviews remain loadable; the live response schema requires entries.
    downstream_recommendations: list[DownstreamRecommendation] | None = Field(default=None, min_length=1, max_length=6)

    @model_validator(mode='after')
    def consistent(self):
        if self.decision == 'revise' and (self.revised_plan is None or not self.identified_issue.strip()):
            raise ValueError('Revision requires an actionable issue and a complete plan.')
        if self.decision == 'accept' and self.revised_plan is not None:
            raise ValueError('Acceptance cannot include a revised plan.')
        return self
