"""Semantic safeguards adapted from Project 1; all proposals pass here."""
from dataclasses import dataclass
import math
from .training_profiles import PROFILES
from .schemas import Plan, ImagePlan

MODEL_REGISTRY = {
    'tabular_vae': {'modality': 'mixed_tabular', 'objectives': ['synthetic_generation', 'imputation']},
    'tabular_gan': {'modality': 'mixed_tabular', 'objectives': ['synthetic_generation']},
    'conv_vae': {'modality': 'rgb_image', 'objectives': ['synthetic_generation']},
    'gan': {'modality': 'rgb_image', 'objectives': ['synthetic_generation']},
}


@dataclass(frozen=True)
class Budget:
    max_epochs: int = 100
    max_seconds: float = 30.0  # Per attempt; at most two attempts.
    n_samples: int = 100
    objective: str = 'synthetic_generation'
    mask_rate: float = 0.2
    image_model: str = 'auto'
    train_limit: int = 128
    eval_limit: int = 64
    profile: str = 'legacy'
    evaluation_mode: str = 'final'
    max_patience: int | None = None  # None preserves the historical schema ceiling.

    def __post_init__(self):
        if self.profile not in PROFILES or self.evaluation_mode not in ('validation', 'final'):
            raise ValueError('Unsupported profile or evaluation mode.')
        if self.objective not in ('synthetic_generation', 'imputation') or not 0.05 <= self.mask_rate <= 0.5:
            raise ValueError('Require supported objective and masking rate 0.05..0.5.')
        if type(self.train_limit) is not int or type(self.eval_limit) is not int:
            raise ValueError('Image subset limits must be integers.')
        if self.image_model not in ('auto', 'conv_vae', 'gan') or not 8 <= self.train_limit <= 11959 or not 8 <= self.eval_limit <= 512:
            raise ValueError('Invalid image model or subset limits (train 8..11959, evaluation 8..512).')
        if type(self.max_epochs) is not int or not 1 <= self.max_epochs <= 300:
            raise ValueError('max_epochs must be an integer in 1..300.')
        if not math.isfinite(self.max_seconds) or not 0.1 <= self.max_seconds <= PROFILES[self.profile]['seconds_limit']:
            raise ValueError(f'max_seconds must be in 0.1..{PROFILES[self.profile]["seconds_limit"]:g} per attempt for profile {self.profile}.')
        if self.max_patience is not None and (type(self.max_patience) is not int or not 1 <= self.max_patience <= 50):
            raise ValueError('max_patience must be an integer in 1..50, or omitted.')
        if type(self.n_samples) is not int or not 1 <= self.n_samples <= 10000:
            raise ValueError('n_samples must be an integer in 1..10000.')


def validate_plan(proposal, summary, budget):
    data = proposal.model_dump() if hasattr(proposal, 'model_dump') else proposal
    schema = ImagePlan if data.get('dataset') == 'bloodmnist' else Plan
    plan = schema.model_validate(data)
    if summary['modality'] != MODEL_REGISTRY[plan.model]['modality'] or summary['dataset'] != plan.dataset:
        raise ValueError('Model is incompatible with dataset modality.')
    if plan.objective != budget.objective:
        raise ValueError('Plan objective must match the user request.')
    if plan.objective not in MODEL_REGISTRY[plan.model]['objectives']:
        raise ValueError('Model does not support this objective.')
    if isinstance(plan, ImagePlan):
        expected = 'unit_interval' if plan.model == 'conv_vae' else 'minus_one_one'
        if plan.preprocessing.normalization != expected:
            raise ValueError('Image normalization must match the model.')
        if budget.image_model != 'auto' and plan.model != budget.image_model:
            raise ValueError('Image model must match the explicit user constraint.')
        if summary.get('image_shape') != [28, 28, 3]:
            raise ValueError('Image models require 28x28 RGB images.')
    else:
        if summary['n_samples'] < 10:
            raise ValueError('At least ten training patients are required.')
        if plan.objective == 'imputation':
            if plan.imputation is None or plan.imputation.mask_rate != budget.mask_rate:
                raise ValueError('Imputation plan must match the requested masking rate.')
            if any(s.method != 'none' for s in plan.preprocessing.category_grouping):
                raise ValueError('Category grouping is generation-only; imputation preserves original observed labels.')
        elif plan.imputation is not None:
            raise ValueError('Synthetic generation cannot include imputation settings.')
        from .category_grouping import validate_grouping
        validate_grouping(plan.preprocessing.category_grouping, {k:v['type'] for k,v in summary['features'].items()})
        if plan.model == 'tabular_gan':
            if plan.gan is None or plan.preprocessing.category_smoothing != 0 or plan.preprocessing.missing_policy != 'generate_observed_masks':
                raise ValueError('Tabular GAN requires GAN settings, zero VAE category smoothing, and generate_observed_masks.')
        elif plan.gan is not None or plan.preprocessing.missing_policy != 'mask_observed_loss':
            raise ValueError('Tabular VAE requires masked observed loss and no GAN settings.')
        dims = plan.architecture.hidden_dims
        if any(type(d) is not int or not 8 <= d <= 64 for d in dims):
            raise ValueError('Each hidden dimension must be an integer in 8..64.')
        if plan.architecture.latent_dim > min(dims):
            raise ValueError('Latent dimension must not exceed hidden dimensions.')
    if plan.training.max_epochs > budget.max_epochs or plan.training.max_seconds > budget.max_seconds:
        raise ValueError('Plan exceeds the user training budget.')
    if budget.max_patience is not None and plan.training.patience > budget.max_patience:
        raise ValueError('Plan exceeds the user early-stopping patience limit.')
    if plan.training.patience > plan.training.max_epochs:
        raise ValueError('Patience must not exceed max_epochs.')
    if plan.generation.n_samples != budget.n_samples:
        raise ValueError('Generation count must match the user request.')
    if plan.decision_summary is not None:
        eligible = {name for name,info in MODEL_REGISTRY.items()
                    if info['modality'] == summary['modality'] and plan.objective in info['objectives']}
        choices = plan.decision_summary.candidates
        names = [c.model for c in choices]
        if len(set(names)) != len(names) or not set(names) <= eligible:
            raise ValueError('Decision summary must use distinct feasible candidate models.')
        if [c.model for c in choices if c.selected] != [plan.model]:
            raise ValueError('Decision summary selection must match the executable plan.')
        if len(eligible) > 1 and len(names) < 2:
            raise ValueError('Explain the selection against at least one viable alternative.')
    if isinstance(plan, ImagePlan):
        return plan
    if not any(s['type'] == 'continuous' for s in summary['features'].values()):
        raise ValueError('Tabular models require continuous features.')
    if not any(s['type'] == 'categorical' for s in summary['features'].values()):
        raise ValueError('Tabular models require categorical features.')
    return plan
