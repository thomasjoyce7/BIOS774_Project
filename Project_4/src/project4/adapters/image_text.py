"""Expose existing Project 3 image/text training without its planner or test evaluation."""
import os
from pathlib import Path
import numpy as np
from ..io import save_json, artifact
from ..modules.common import save_features
from .project2 import native_metrics, collect_native


def native_plan(task):
    from project3.schemas import Plan
    p=task.parameters
    return Plan.model_validate(dict(strategy='contrastive',encoders=[dict(modality=m,architecture=a,initialization='pretrained',tuning=p.encoder_tuning)
        for m,a in [('image','resnet18'),('text','distilbert')]],
        preprocessing=dict(ecg_normalization='none',tabular_scaling='train_standard',age_policy='flag_and_missing',image_size=224,
            image_normalization='imagenet',image_augmentation='none',max_tokens=64,vocabulary_size=3000),
        fusion='shared_space',loss='symmetric_infonce',embedding_dim=p.n_components,hidden_dim=p.hidden_dim,
        training=dict(epochs=p.epochs,patience=p.patience,batch_size=p.batch_size,learning_rate=p.learning_rate,
            backbone_learning_rate=min(p.learning_rate,0.00001),weight_decay=p.weight_decay,temperature=.07,alignment_weight=.035,max_seconds=p.fitting_seconds),
        evaluation=dict(primary='bidirectional_recall_at_1',linear_probe=False,clusters=p.n_clusters),
        rationale=task.rationale,rejected_alternatives=['Methods and alternatives are recorded in the current Central Planner decision.']))


def execute_native(task,data,directory,parents,runtime,seed):
    if parents or not data.spec.paired_image_text_root or task.input_modalities!=['image','text']:
        raise ValueError('Native image/text path requires direct image,text inputs and an explicit raw-data root')
    if not os.getenv('SLURM_JOB_ID'):raise ValueError('Image/text training requires a compute allocation')
    import torch
    from project3.schemas import Request
    from project3.data import DataBundle
    from project3.training import train_attempt
    from project3.evaluation import retrieval_metrics
    from .waveform import training_metrics
    spec=data.spec
    if spec.pretrained_cache_root:
        os.environ.update(TORCH_HOME=str(Path(spec.pretrained_cache_root)/'torch'),HF_HOME=str(Path(spec.pretrained_cache_root)/'huggingface'),
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if spec.preparation_manifest_path:
        manifest=__import__('json').loads(Path(spec.preparation_manifest_path).read_text())
        for path,stat in manifest.get('source_stat',{}).items():
            actual=Path(path).stat()
            if actual.st_size!=stat['bytes'] or actual.st_mtime_ns!=stat['mtime_ns']:raise ValueError('Previously hashed raw image/text input changed')
    plan=native_plan(task)
    req=Request(dataset='rocov2',data_path=spec.paired_image_text_root,objective='retrieval',seed=seed,
        evaluation_mode='validation',allow_downloads=False,execution_policy='autonomous',cache_policy='auto',
        feature_cache_root=spec.frozen_feature_cache_root or str(directory/'cache'),post_training_reserve_seconds=30.,
        untrained_retrieval_baseline=True,ecg_neural_baseline=False)
    bundle=DataBundle(req)
    ids={s:data.splits.index[data.splits.eq(s)].to_numpy(dtype=str) for s in ['train','validation']}
    bundle.protocol_indices={}
    for s in ids:
        source=__import__('pandas').Index(bundle.frames[s].id.astype(str))
        positions=source.get_indexer(ids[s])
        if (positions<0).any():raise ValueError('Image/text source identity mismatch')
        bundle.protocol_indices[s]=positions
    native=directory/'native';native.mkdir()
    save_json(native/'native_plan.json',plan)
    model,prep,train,valid,diagnostics=train_attempt(bundle,plan,req,dict(train_limit=len(ids['train']),eval_limit=len(ids['validation'])),
        native,task.resources.wall_seconds-20,torch.device('cuda' if task.resources.gpu_count else 'cpu'))
    from project3.feature_cache import backbone_digest
    save_json(native/'encoder_policy_audit.json',{'tuning':task.parameters.encoder_tuning,'backbone_trainable':{name:sum(p.numel() for p in enc.backbone.parameters() if p.requires_grad) for name,enc in model.encoders.items()},'backbone_total':{name:sum(p.numel() for p in enc.backbone.parameters()) for name,enc in model.encoders.items()},'cache_reused':diagnostics.get('cache_policy',{}).get('reused'),'post_training_backbone_sha256':backbone_digest(model)})
    for s,values in [('train',train),('validation',valid)]:
        if not np.array_equal(ids[s],values['ids'].astype(str)):raise ValueError('Native embedding output IDs changed')
    measured=retrieval_metrics(valid['modalities']['image'],valid['modalities']['text'],valid['groups'])
    if 'untrained_baseline' in valid:measured['untrained_baseline']=valid['untrained_baseline']
    save_json(native/'evaluation.json',measured)
    from project3.report_figures import figures
    generated_figures=figures(native,native.parent,{'directory':native.name,'validation':measured,'plan':plan.model_dump()}, {},{},req)
    save_json(native/'figure_captions.json',{name:caption for name,caption in generated_figures})
    branches={s+'_'+m:values['modalities'][m] for s,values in [('train',train),('validation',valid)] for m in ['image','text']}
    output=save_features(directory,train['joint'],valid['joint'],ids['train'],ids['validation'],**branches)
    return native_metrics(measured,len(ids['validation']))+training_metrics(diagnostics),collect_native(native)+[output],[
        'Fresh task-specific projections; ImageNet ResNet18 and general-English DistilBERT pretrained backbones; tuning='+task.parameters.encoder_tuning+'.',
        'Frozen mode reuses identity-checked task-independent backbone features. Partial/full tuning reads original paired images/captions; downloads disabled.',
        'Exact-pair and normalized-caption-group retrieval are distinct; caption groups are not independent clinical semantic labels.',
        'Checkpoint selection uses validation; no protected test evaluation. Official splits can share publications or duplicate captions.']
