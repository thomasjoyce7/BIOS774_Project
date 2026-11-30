"""Closed, executable contracts. No code, shell commands, or arbitrary model names."""
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)

class Encoder(Contract):
    modality: Literal['ecg', 'tabular', 'image', 'text']
    architecture: Literal['cnn1d', 'mlp', 'cnn2d', 'resnet18', 'text_mean', 'distilbert']
    initialization: Literal['random', 'pretrained']
    tuning: Literal['frozen', 'partial', 'full']

class Preprocessing(Contract):
    ecg_normalization: Literal['train_lead_standard', 'none']
    tabular_scaling: Literal['train_standard']
    age_policy: Literal['flag_and_missing']
    image_size: int = Field(ge=32, le=224)
    image_normalization: Literal['unit_centered', 'imagenet']
    image_augmentation: Literal['none', 'mild_intensity']
    max_tokens: int = Field(ge=8, le=256)
    vocabulary_size: int = Field(ge=128, le=8192)

class Training(Contract):
    epochs: int = Field(ge=1, le=200)
    patience: int = Field(ge=1, le=20)
    batch_size: int = Field(ge=4, le=128)
    learning_rate: float = Field(ge=1e-5, le=.01)
    weight_decay: float = Field(ge=0., le=.1)
    temperature: float | None = Field(default=None, ge=.03, le=1.)
    alignment_weight: float | None = Field(default=None, ge=.01, le=1.)
    backbone_learning_rate: float | None = Field(default=None, ge=1e-6, le=.01)
    max_seconds: float = Field(ge=1., le=21600.)

class Evaluation(Contract):
    primary: Literal['macro_auroc', 'bidirectional_recall_at_1', 'silhouette']
    linear_probe: bool
    clusters: int = Field(ge=2, le=12)

class AlternativeReason(Contract):
    strategy: Literal['supervised_fusion','contrastive','cross_prediction']
    feasible: bool
    reason: str = Field(min_length=10,max_length=1000)

class DecisionReasoning(Contract):
    strategy: str = Field(min_length=10,max_length=1000)
    encoders: str = Field(min_length=10,max_length=1000)
    fusion_or_alignment: str = Field(min_length=10,max_length=1000)
    resources: str = Field(min_length=10,max_length=1000)
    evaluation_and_baselines: str = Field(min_length=10,max_length=1000)
    alternatives: list[AlternativeReason] = Field(min_length=2,max_length=2)

class Plan(Contract):
    strategy: Literal['supervised_fusion', 'contrastive', 'cross_prediction']
    encoders: list[Encoder] = Field(min_length=2, max_length=2)
    preprocessing: Preprocessing
    fusion: Literal['concat_mlp', 'shared_space']
    loss: Literal['bce_logits', 'symmetric_infonce', 'cross_prediction_with_alignment']
    embedding_dim: int = Field(ge=8, le=256)
    hidden_dim: int = Field(ge=8, le=256)
    training: Training
    evaluation: Evaluation
    rationale: str = Field(min_length=10, max_length=3000)
    rejected_alternatives: list[str] = Field(min_length=1, max_length=6)
    feature_caching: bool = False
    decision_reasoning: DecisionReasoning | None = None

class Review(Contract):
    decision: Literal['accept', 'revise']
    reasons: list[str] = Field(min_length=1, max_length=6)
    recommendations: list[str] = Field(min_length=1, max_length=6)
    evidence: list[str] = Field(min_length=1, max_length=12)

class Request(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    execution_policy: Literal['legacy','autonomous','controlled'] = 'legacy'
    cache_policy: Literal['legacy','plan','auto','disabled'] = 'legacy'
    permit_pretrained_tuning: bool = True
    pretrained_verification_file: str | None = None
    recovery_plan_source: str | None = None
    resource_notes: str = ''
    dataset: Literal['ptbxl', 'rocov2']
    data_path: str
    processed_path: str | None = None
    objective: Literal['classification', 'retrieval', 'clustering']
    instructions: str = Field(default='', max_length=3000)
    budget: Literal['small', 'standard', 'extended', 'full'] = 'small'
    seed: int = Field(default=42, ge=0, le=2**32-1)
    max_revisions: int = Field(default=1, ge=0, le=3)
    output: str = 'outputs/runs'
    device: Literal['cpu', 'cuda', 'auto'] = 'cpu'
    llm_mode: Literal['live', 'mock'] = 'live'
    model: str = 'gpt-5.6-sol'
    reviewer_model: str | None = None
    reasoning_effort: Literal['none','low','medium','high'] | None = 'medium'
    reviewer_reasoning_effort: Literal['none','low','medium','high'] | None = None
    llm_max_output_tokens: int = Field(default=16000,ge=1000,le=64000)
    llm_timeout_seconds: float = Field(default=240.,ge=10.,le=600.)
    smoke: bool = False
    allow_downloads: bool = False
    plan_file: str | None = None
    evaluation_mode: Literal['final', 'validation'] = 'final'
    train_limit: int | None = Field(default=None, ge=4)
    validation_limit: int | None = Field(default=None, ge=4)
    epochs_cap: int | None = Field(default=None, ge=1)
    training_seconds: float | None = Field(default=None, ge=1.)
    image_size_cap: int | None = Field(default=None, ge=32)
    batch_size_cap: int | None = Field(default=None, ge=4, le=128)
    dimension_cap: int | None = Field(default=None, ge=8)
    minimum_epochs: int = Field(default=1, ge=1)
    attempt_seconds: float | None = Field(default=None, ge=1.)
    lightweight_only: bool = False
    ecg_neural_baseline: bool = True
    demographics: Literal['full', 'age_sex'] = 'full'
    publication_sensitivity: bool = False
    untrained_retrieval_baseline: bool = False
    subset_selection: Literal['random', 'label_aware'] = 'random'
    protocol_file: str | None = None
    continuation_recovery: str | None = None
    cache_frozen_features: bool = False
    feature_cache_root: str = "outputs/frozen_features"
    post_training_reserve_seconds: float = Field(default=30., ge=0.)


BUDGETS = {
    'full': dict(epochs=100, train_limit=100000, eval_limit=20000, total_seconds=43200, batch=128, dim=256, image_size=224),
    'small': dict(epochs=5, train_limit=1024, eval_limit=128, total_seconds=300, batch=32, dim=64, image_size=96),
    'standard': dict(epochs=30, train_limit=10000, eval_limit=512, total_seconds=1800, batch=64, dim=128, image_size=160),
    'extended': dict(epochs=100, train_limit=100000, eval_limit=1024, total_seconds=7200, batch=128, dim=256, image_size=224),
}

def budget_for(request):
    budget = BUDGETS[request.budget].copy()
    for field,key in [('train_limit','train_limit'),('validation_limit','eval_limit'),('epochs_cap','epochs'),('training_seconds','total_seconds'),('image_size_cap','image_size'),('dimension_cap','dim'),('batch_size_cap','batch')]:
        value=getattr(request,field)
        if value is not None:
            # Keep the default 12-hour full workflow; explicitly configured full
            # workflows may reserve up to 18 hours for longer fits and revisions.
            limit=64800 if field=='training_seconds' and request.budget=='full' else budget[key]
            if value>limit: raise ValueError(f'{field} exceeds {request.budget} tier cap {limit}')
            budget[key]=value
    if request.smoke:
        budget.update(epochs=2, train_limit=32, eval_limit=16, total_seconds=120, batch=8, dim=32, image_size=64)
    budget['execution_policy']=request.execution_policy
    budget['minimum_epochs']=request.minimum_epochs
    budget['attempt_seconds']=min(request.attempt_seconds or budget['total_seconds'],budget['total_seconds'])
    if request.minimum_epochs>budget['epochs']: raise ValueError('minimum_epochs exceeds epoch cap')
    return budget


def bounded_plan_schema(budget):
    """Constrain generation to this request's caps; Python still checks cross-field semantics."""
    from pydantic import create_model
    training = create_model('BudgetedTraining', __base__=Training,
        epochs=(int, Field(ge=budget.get('minimum_epochs',1), le=budget['epochs'])),
        patience=(int, Field(ge=1, le=min(20,budget['epochs']))),
        batch_size=(int, Field(ge=4, le=budget['batch'])),
        max_seconds=(float, Field(ge=1., le=float(budget.get('attempt_seconds',budget['total_seconds'])))))
    preprocessing = create_model('BudgetedPreprocessing', __base__=Preprocessing,
        image_size=(int, Field(ge=32, le=budget['image_size'])))
    reasoning={'decision_reasoning':(DecisionReasoning,...)} if budget.get('execution_policy')=='autonomous' else {}
    return create_model('BudgetedPlan', __base__=Plan,
        **reasoning,
        embedding_dim=(int, Field(ge=8, le=budget['dim'])),
        hidden_dim=(int, Field(ge=8, le=budget['dim'])),
        training=(training, ...), preprocessing=(preprocessing, ...))


class ScientificAssessment(Contract):
    verdict: Literal['supported', 'uncertain', 'unsupported']
    explanation: str = Field(min_length=10,max_length=2000)

class ScientificReview(Review):
    execution_validity: ScientificAssessment
    useful_learning: ScientificAssessment
    experimental_adequacy: ScientificAssessment


class MetricComparison(Contract):
    comparison_id: str
    observed: float
    reference: float
    interpretation: str = Field(min_length=10,max_length=1500)

class ReviewInterpretation(Contract):
    kind: Literal['observed','interpretation','hypothesis','proposed_experiment']
    statement: str = Field(min_length=10,max_length=1500)
    evidence: list[str] = Field(max_length=12)

class AutonomousReview(ScientificReview):
    incremental_multimodal_benefit: ScientificAssessment | None
    limitations: list[str] = Field(min_length=1,max_length=8)
    metric_comparisons: list[MetricComparison] = Field(min_length=1,max_length=8)
    interpretations: list[ReviewInterpretation] = Field(min_length=1,max_length=10)


class WorkflowReview(ScientificReview):
    """Interpretation-only review: deterministic comparisons are supplied, never re-transcribed."""
    incremental_multimodal_benefit: ScientificAssessment | None
    limitations: list[str] = Field(min_length=1,max_length=6)
    interpretations: list[ReviewInterpretation] = Field(max_length=5)
