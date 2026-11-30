"""Executable method registry and execution constraints, separate from scientific requests."""
from .feature_cache import compatible,caching_for
import json
from pathlib import Path


def pretrained_runtime_status(request):
    """Expose the verified gate outcome, without publishing paths or choosing encoders."""
    status={'status':'not_supplied','verified_policies':[]}
    if not request.pretrained_verification_file:return status
    try:
        receipt=json.loads(Path(request.pretrained_verification_file).read_text())
        policies=receipt.get('policies',{})
        passed=receipt.get('status')=='passed' and set(policies)=={'frozen','partial','full'}
        if passed and isinstance(policies,dict):
            passed=all(isinstance(v,dict) and v.get('status')=='passed' for v in policies.values())
        status.update(status='passed' if passed else 'not_passed',verified_policies=sorted(policies) if passed else [])
    except (OSError,ValueError,TypeError):status['status']='unreadable_or_invalid'
    return status


def execution_contract(summary,request,budget,plan=None):
    return {'policy':request.execution_policy,'resources':request.resource_notes,'budget':budget,
        'max_revisions':0 if request.execution_policy=='controlled' else request.max_revisions,'pretrained_tuning_permitted':request.permit_pretrained_tuning,'pretrained_runtime_gate':'Autonomous CUDA tuning requires a passed frozen/partial/full verification receipt before planning',
        'pretrained_runtime_verification':pretrained_runtime_status(request),
        'strategies':{
            'supervised_fusion':{'implemented':True,'feasible':bool(summary.get('n_labels')) and request.objective=='classification',
                'requirement':'Classification targets; concat_mlp with BCE logits. No contrastive temperature or alignment weight.',
                'active_loss_parameters':[]},
            'contrastive':{'implemented':True,'feasible':True,'requirement':'Paired modalities; shared projections; symmetric normalized InfoNCE.',
                'active_loss_parameters':['temperature']},
            'cross_prediction':{'implemented':True,'feasible':True,'requirement':'Paired modalities; prediction of fixed descriptors plus contrastive alignment. Raw descriptors require uncached batches.',
                'active_loss_parameters':['temperature','alignment_weight']}},
        'encoders':{
            'cnn1d':{'modality':'ecg','initializations':['random'],'tuning':['full']},
            'mlp':{'modality':'tabular','initializations':['random'],'tuning':['full']},
            'cnn2d':{'modality':'image','initializations':['random'],'tuning':['full']},
            'text_mean':{'modality':'text','initializations':['random'],'tuning':['full'],'tokenization':'train-fitted vocabulary'},
            'resnet18':{'modality':'image','initializations':['random','pretrained'],'tuning':['frozen','partial','full'] if request.permit_pretrained_tuning else ['frozen'],
                'pretrained_requirement':'Cached ImageNet V1 weights, RGB resize256/crop224, ImageNet normalization, no augmentation in this adapter; random initialization requires full tuning.'},
            'distilbert':{'modality':'text','initializations':['pretrained'],'tuning':['frozen','partial','full'] if request.permit_pretrained_tuning else ['frozen'],
                'requirement':'Cached pinned model/tokenizer; masked mean pooling; no custom vocabulary substitution.'}},
        'cache_rules':{'policy':request.cache_policy,'plan_controls_cache':False if request.execution_policy=='autonomous' else request.cache_policy=='plan',
            'execution_optimization':'Executor automatically caches eligible frozen deterministic backbones unless cache_policy=disabled. Planner feature_caching is advisory and does not determine execution.',
            'supported':'contrastive with frozen pretrained ResNet18/DistilBERT and deterministic preprocessing only',
            'fine_tuning':'Set feature_caching=false before changing any backbone parameters; use uncached forward path.',
            'augmentation':'Stochastic augmentation requires feature_caching=false; pretrained ResNet adapter currently rejects augmentation independently of cache.',
            'invalidation':'Changed weights, preprocessing, IDs or feature code produce a different cache identity; projections are never cached.'},
        'evaluation_protocol':{'selection':'fixed validation pool; primary metric fixed by objective for cross-attempt comparability; ties retain earlier attempt',
            'classification':'macro AUROC; matched ECG-only/fusion direct heads and independent probes, demographics-only logistic evaluation; threshold 0.5 fixed without test outcomes',
            'retrieval':'full-pool bidirectional R@1/R@5/R@10 and ranks; separate strict/caption-aware metrics; random and initialized neural baselines',
            'publication_sensitivity':'report only, excluded from planning/review/selection',
            'test_access':'prohibited in development'},
        'current_plan_active_parameters':active_parameters(plan) if plan is not None else None}


def active_parameters(plan):
    return {'preprocessing_note':'Only fields for detected modalities apply; vocabulary_size applies to text_mean only, not the fixed pretrained tokenizer. Compatibility-only fields do not make a distinct model revision.',
        'optimizer':['learning_rate','weight_decay','batch_size','epochs','patience','max_seconds'],
        'loss':[] if plan.strategy=='supervised_fusion' else ['temperature']+(['alignment_weight'] if plan.strategy=='cross_prediction' else []),
        'backbone_learning_rate_applicable':any(e.initialization=='pretrained' and e.tuning!='frozen' for e in plan.encoders),
        'cache_enabled':plan.feature_caching}


def validate_recovery_plan(request):
    """A saved initial plan can recover failed execution, never bootstrap a fresh autonomous claim."""
    import json
    from pathlib import Path
    from .io_utils import file_hash
    source=Path(request.recovery_plan_source).resolve()
    run=json.loads((source/'run.json').read_text());original=json.loads((source/'request.json').read_text())
    if original.get('execution_policy')!='autonomous' or run.get('status') not in ('failed','partial'):
        raise ValueError('Autonomous recovery requires an actual failed autonomous source run')
    if run.get('failure_stage') not in ('training','evaluation') or run.get('completed_training_preserved'):
        raise ValueError('Completed training must use artifact-stage recovery rather than repeating initial training')
    if original.get('llm_mode')!='live' and not request.smoke:raise ValueError('Production recovery requires original live Planner provenance')
    for field in ['dataset','objective','instructions','seed','data_path','processed_path']:
        if original.get(field)!=getattr(request,field):raise ValueError('Recovery changes the original scientific request/cohort/seed')
    saved=source/'attempts/attempt_00/plan.json'
    if file_hash(saved)!=file_hash(request.plan_file):raise ValueError('Recovery plan differs from saved original decision')
    if not request.protocol_file or Path(request.protocol_file).resolve()!=source/'validation_protocol.json':
        raise ValueError('Recovery must preserve the exact original validation protocol')
    output=Path(request.output).resolve()
    if output==source or source in output.parents:raise ValueError('Recovery outputs must be separate from preserved source artifacts')
    return {'source_run':str(source),'plan_sha256':file_hash(saved),'original_decision_mode':original.get('llm_mode'),
        'source_status':run['status'],'source_failure_stage':run['failure_stage'],'retraining_completed_model':False}
