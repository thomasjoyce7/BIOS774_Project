"""Explicit validation-only calibration context, separate from executable plans."""
import json
from pathlib import Path
from pydantic import BaseModel, ConfigDict


class CalibrationEvidence(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    model: str
    objective: str
    training_count: int
    validation_count: int
    epochs_completed: int
    best_epoch: int
    training_seconds: float
    validation_findings: str
    human_visual_assessment: str | None
    limitations: str


class CalibrationContext(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    dataset: str
    evaluation_mode: str
    experiments: list[CalibrationEvidence]


def load_context(path):
    context=CalibrationContext.model_validate(json.loads(Path(path).read_text()))
    if context.evaluation_mode != 'validation' or context.dataset not in ('mimic','bloodmnist'):
        raise ValueError('Calibration context must describe validation-only evidence.')
    return context.model_dump()


def planning_context(summary, objective, mode='independent', historical_context=None):
    """Separate authorized historical evidence; never mutate training inspection."""
    from copy import deepcopy
    from .io_utils import file_hash
    if mode not in ('independent', 'experience-informed'):
        raise ValueError('Unknown planning mode.')
    clean = deepcopy(summary)
    clean.pop('calibration_evidence', None)
    if mode == 'independent':
        if historical_context is not None:
            raise ValueError('Historical context requires explicit experience-informed planning.')
        return clean, None
    if historical_context is None:
        raise ValueError('Experience-informed planning requires an explicit calibration context file.')
    context = load_context(historical_context)
    if context['dataset'] != clean['dataset']:
        raise ValueError('Historical dataset does not match current dataset.')
    context['experiments'] = [e for e in context['experiments'] if e['objective'] == objective]
    if not context['experiments']:
        raise ValueError('No historical evidence matches the selected objective.')
    return clean, {'label': 'Historical training/validation evidence, explicitly authorized',
        'source_path': str(Path(historical_context).resolve()), 'source_sha256': file_hash(historical_context), **context}
