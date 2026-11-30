"""Deterministic validation of model, objective, preprocessing and resource compatibility."""
from .schemas import Plan

REGISTRY = {'ecg': ['cnn1d'], 'tabular': ['mlp'],
            'image': ['cnn2d', 'resnet18'], 'text': ['text_mean', 'distilbert']}

class InvalidPlan(ValueError):
    def __init__(self, errors):
        self.feedback = {'valid': False, 'errors': errors}
        super().__init__('; '.join(errors))


def validate_plan(value, summary, request, budget):
    try:
        plan = Plan.model_validate(value)
    except ValueError as exc:
        raise InvalidPlan(['Schema: ' + str(exc)[:2000]]) from exc
    errors = []
    if request.budget=='full' and request.evaluation_mode!='validation':
        errors.append('Full-scale held-out evaluation requires the separate locked-protocol inference entry point.')
    encoders = {e.modality: e for e in plan.encoders}
    if set(encoders) != set(summary['modalities']) or len(encoders) != 2:
        errors.append('Exactly one registered encoder per detected modality is required.')
    for e in plan.encoders:
        if request.lightweight_only and (e.architecture in ('resnet18','distilbert') or e.initialization!='random'):
            errors.append('This experiment permits only lightweight randomly initialized encoders.')
        if e.architecture not in REGISTRY[e.modality]:
            errors.append(f'{e.architecture} does not support {e.modality}.')
        if e.initialization == 'pretrained' and e.architecture not in ('resnet18', 'distilbert'):
            errors.append('Pretrained weights are supported only for resnet18 and distilbert.')
        if e.architecture == 'distilbert' and e.initialization != 'pretrained':
            errors.append('distilbert requires pretrained initialization; text_mean is the offline alternative.')
        if e.initialization == 'random' and e.tuning != 'full':
            errors.append('Randomly initialized encoders must be fully trainable.')
        if e.architecture == 'resnet18' and not summary['capabilities']['torchvision']:
            errors.append('torchvision unavailable; choose cnn2d or install the optional dependency.')
        if e.architecture == 'distilbert' and not summary['capabilities']['transformers']:
            errors.append('transformers unavailable; choose text_mean or install the optional dependency.')
        cache_key={'resnet18':'pretrained_resnet_cached','distilbert':'pretrained_text_cached'}.get(e.architecture)
        if e.initialization=='pretrained' and cache_key and not request.allow_downloads and not summary['capabilities'].get(cache_key,False):
            errors.append('Selected pretrained weights/tokenizer are not cached; choose lightweight encoders or explicitly enable downloads.')
        if request.smoke and e.initialization == 'pretrained':
            errors.append('Smoke tests use lightweight random encoders; test pretrained adapters separately.')
    expected = {'supervised_fusion': ('concat_mlp', 'bce_logits'),
                'contrastive': ('shared_space', 'symmetric_infonce'),
                'cross_prediction': ('shared_space', 'cross_prediction_with_alignment')}
    if (plan.fusion, plan.loss) != expected[plan.strategy]:
        errors.append('Strategy, fusion and loss must agree with the registered implementation.')
    if plan.strategy == 'supervised_fusion' and (not summary['n_labels'] or request.objective != 'classification'):
        errors.append('Supervised fusion requires classification with available labels.')
    if request.objective == 'classification' and not summary['n_labels']:
        errors.append('Classification requires diagnostic labels; captions/concepts are not implicit targets.')
    primary = {'classification': 'macro_auroc', 'retrieval': 'bidirectional_recall_at_1', 'clustering': 'silhouette'}
    if plan.evaluation.primary != primary[request.objective]:
        errors.append('Primary metric must match the requested objective.')
    if request.objective == 'classification' and not plan.evaluation.linear_probe:
        errors.append('Classification requires the common train-fitted linear-probe protocol for fair strategy comparison.')
    if not budget.get('minimum_epochs',1)<=plan.training.epochs<=budget['epochs'] or plan.training.patience > plan.training.epochs:
        errors.append('Epoch/patience limits exceed the permitted budget.')
    if plan.training.max_seconds > budget.get('attempt_seconds',budget['total_seconds']):
        errors.append('Per-attempt seconds exceed the total run allowance.')
    for field,value,limit in [('training.batch_size',plan.training.batch_size,budget['batch']),
                              ('embedding_dim',plan.embedding_dim,budget['dim']),('hidden_dim',plan.hidden_dim,budget['dim'])]:
        if value>limit: errors.append(f'{field}={value} exceeds the budget maximum {limit}.')
    if plan.preprocessing.image_size > budget['image_size']:
        errors.append('Image resolution exceeds the budget.')
    if any(e.architecture == 'resnet18' and e.initialization == 'pretrained' for e in plan.encoders):
        if plan.preprocessing.image_size != 224:
            errors.append('Pretrained ResNet uses the official 224 crop; declare image_size=224 and sufficient budget.')
        if plan.preprocessing.image_augmentation != 'none':
            errors.append('Pretrained ResNet currently supports deterministic official preprocessing only.')
        if plan.preprocessing.image_normalization != 'imagenet':
            errors.append('Pretrained ResNet requires ImageNet normalization.')
    if summary['alignment_errors'] or summary['split_errors']:
        errors.append('Dataset alignment or official partition integrity failed.')
    if min(summary['usable_split_counts'].values()) < 4:
        errors.append('Need at least four usable observations in every split.')
    estimated = plan.training.batch_size * (plan.preprocessing.image_size**2 * 3 * 4 + plan.hidden_dim * 8192) * 10
    if estimated > 2 * 1024**3 and request.budget == 'small':
        errors.append('Estimated activation allocation is too large for the small tier.')
    from .feature_cache import caching_for
    if caching_for(plan,request):
        from .feature_cache import compatible
        if request.dataset!='rocov2' or not compatible(plan):
            errors.append('Frozen-feature caching requires ROCOv2 contrastive, frozen pretrained ResNet18/DistilBERT, no augmentation. With cache_policy=plan, set feature_caching=false to use the uncached trainable/random/cross-prediction path.')
    if not request.permit_pretrained_tuning and any(e.initialization=='pretrained' and e.tuning!='frozen' for e in plan.encoders):
        errors.append('Pretrained tuning is unavailable until required runtime verification; frozen options remain supported.')
    if plan.strategy in ('contrastive','cross_prediction') and plan.training.temperature is None:
        errors.append('Contrastive alignment requires a non-null temperature.')
    if plan.strategy=='cross_prediction' and plan.training.alignment_weight is None:
        errors.append('Cross prediction requires a non-null alignment weight.')
    if request.execution_policy=='autonomous':
        if 'not requested' in (' '.join(plan.rejected_alternatives)+' '+plan.rationale).lower():
            errors.append('A missing preference is not a prohibition in autonomous mode; explain alternatives scientifically or technically.')
        if not plan.decision_reasoning:errors.append('Autonomous planning requires strategy/encoder/alignment/resource/evaluation reasoning.')
        else:
            expected_alternatives=set(['supervised_fusion','contrastive','cross_prediction'])-{plan.strategy}
            if {a.strategy for a in plan.decision_reasoning.alternatives}!=expected_alternatives:
                errors.append('Explain each alternative strategy once, distinguishing technical feasibility and scientific suitability.')
            for alternative in plan.decision_reasoning.alternatives:
                technically_feasible=alternative.strategy!='supervised_fusion' or bool(summary['n_labels'] and request.objective=='classification')
                if alternative.feasible!=technically_feasible:
                    errors.append('Alternative feasibility must match the executable registry; distinguish feasible-but-less-suitable methods from label/target incompatibility.')
            if any('not requested' in a.reason.lower() for a in plan.decision_reasoning.alternatives):
                errors.append('The high-level request does not prohibit alternative strategies; give actual feasibility or scientific reasons.')
        if plan.strategy!='cross_prediction' and plan.training.alignment_weight is not None:
            errors.append('alignment_weight is inactive outside cross_prediction; set it to null.')
        if plan.strategy=='supervised_fusion' and plan.training.temperature is not None:
            errors.append('temperature is inactive for supervised fusion; set it to null.')
        if plan.training.backbone_learning_rate is not None and not any(e.initialization=='pretrained' and e.tuning!='frozen' for e in plan.encoders):
            errors.append('backbone_learning_rate applies only to trainable pretrained backbones; otherwise set null.')
    if errors:
        raise InvalidPlan(errors)
    return plan
