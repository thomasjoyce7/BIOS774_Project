"""Bounded paired training, independent ECG baseline, and explicit embedding export."""
import copy
import random
from time import monotonic
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import Preprocessor
from .models import MultimodalModel, ECGOnlyModel, Encoder
from .io_utils import save_json


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)


def device_batch(batch,device):
    return {key:value.to(device) if isinstance(value,torch.Tensor) else value for key,value in batch.items()}


def loader(dataset,batch_size,shuffle=False,seed=0):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=0,
        generator=torch.Generator().manual_seed(seed),drop_last=False)


def embeddings(model,dataset,device,batch_size):
    model.eval(); joint=[]; targets=[]; ids=[]; groups=[]; modalities={m:[] for m in model.modalities}
    raw_tabular=[]; probabilities=[]
    with torch.no_grad():
        for batch in loader(dataset,batch_size):
            moved=device_batch(batch,device); output=model(moved)
            if not torch.isfinite(output['joint']).all(): raise FloatingPointError('Nonfinite embeddings')
            joint.append(output['joint'].cpu().numpy()); targets.append(batch['target'].numpy())
            ids.extend(batch['id']); groups.extend(batch['group'])
            for m in modalities: modalities[m].append(output['modalities'][m].cpu().numpy())
            if 'tabular' in batch: raw_tabular.append(batch['tabular'].numpy())
            if 'logits' in output: probabilities.append(output['logits'].sigmoid().cpu().numpy())
    result={'joint':np.concatenate(joint),'targets':np.concatenate(targets),'ids':np.array(ids),
            'groups':np.array(groups),'modalities':{m:np.concatenate(v) for m,v in modalities.items()}}
    if raw_tabular: result['raw_tabular']=np.concatenate(raw_tabular)
    if probabilities: result['head_probabilities']=np.concatenate(probabilities)
    return result


def export_embeddings(path,values,plan):
    payload={key:values[key] for key in ['joint','ids','groups','targets']}
    for optional in ['head_probabilities','raw_tabular']:
        if optional in values:payload[optional]=values[optional]
    for modality,z in values['modalities'].items():
        payload[modality]=z if plan.strategy=='supervised_fusion' else z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    np.savez_compressed(path,**payload)


def optimizer_for(model,plan):
    backbone=[]
    for module in model.modules():
        if isinstance(module,Encoder) and module.initialization=='pretrained':
            backbone.extend(p for p in module.backbone.parameters() if p.requires_grad)
    ids={id(p) for p in backbone}
    heads=[p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    groups=[]
    if heads:groups.append({'params':heads,'lr':plan.training.learning_rate,'name':'heads_or_random_encoders'})
    if backbone:groups.append({'params':backbone,'lr':plan.training.backbone_learning_rate or plan.training.learning_rate,'name':'pretrained_backbones'})
    return torch.optim.AdamW(groups,weight_decay=plan.training.weight_decay)


def _fit_model(model,train,validation,plan,device,directory,seed,time_cap,preprocessing):
    """Identical optimizer, data order, BCE/selected objective and stopping protocol for each neural model."""
    directory.mkdir(parents=True,exist_ok=True)
    optimizer=optimizer_for(model,plan)
    started=monotonic(); best=float('inf'); history=[]; stale=0; stopping_reason='epoch_budget'
    save_json(directory/'training.json',{'training_completed_successfully':False,'stopping_reason':'running',
        'planned_epochs':plan.training.epochs,'fitting_time_limit_seconds':time_cap})
    for epoch in range(plan.training.epochs):
        if monotonic()-started>=time_cap:
            stopping_reason='time_budget'; break
        model.train(); totals={}; count=0
        for batch in loader(train,plan.training.batch_size,True,seed+epoch):
            if monotonic()-started>=time_cap:
                stopping_reason='time_budget'; break
            batch=device_batch(batch,device); optimizer.zero_grad(set_to_none=True)
            losses=model.loss_components(batch,model(batch))
            if not all(torch.isfinite(value).all() for value in losses.values()): raise FloatingPointError('Nonfinite training loss')
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step(); size=len(batch['id']); count+=size
            for key,value in losses.items(): totals[key]=totals.get(key,0.)+value.item()*size
        if not count: break
        model.eval(); val_totals={}; val_count=0
        with torch.no_grad():
            for batch in loader(validation,plan.training.batch_size):
                batch=device_batch(batch,device); losses=model.loss_components(batch,model(batch)); size=len(batch['id'])
                if not all(torch.isfinite(value).all() for value in losses.values()): raise FloatingPointError('Nonfinite validation loss')
                val_count+=size
                for key,value in losses.items(): val_totals[key]=val_totals.get(key,0.)+value.item()*size
        val_loss=val_totals['total']/val_count
        row={'epoch':epoch+1,'train_loss':totals['total']/count,'validation_loss':val_loss,
             'training_rows':count,'epoch_complete':count==len(train),'elapsed_seconds':monotonic()-started}
        row.update({f'train_{key}':value/count for key,value in totals.items() if key!='total'})
        row.update({f'validation_{key}':value/val_count for key,value in val_totals.items() if key!='total'})
        history.append(row); save_json(directory/'history.json',history)
        if val_loss<best-1e-7:
            best=val_loss; stale=0
            torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                'plan':plan.model_dump(),'preprocessing':preprocessing,'seed':seed,
                'epoch':epoch+1,'validation_loss':best},directory/'checkpoint.pt')
        else: stale+=1
        if monotonic()-started>=time_cap:
            stopping_reason='time_budget'; break
        if stale>=plan.training.patience:
            stopping_reason='early_stopping'; break
    if not (directory/'checkpoint.pt').exists():
        save_json(directory/'training.json',{'training_completed_successfully':False,'stopping_reason':'time_budget_no_checkpoint',
            'planned_epochs':plan.training.epochs,'epochs_completed':0,'training_seconds':monotonic()-started,
            'fitting_time_limit_seconds':time_cap,'time_limit_reached':True})
        raise TimeoutError('No checkpoint within training allowance')
    checkpoint=torch.load(directory/'checkpoint.pt',map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    diagnostics={'epochs_completed':sum(r['epoch_complete'] for r in history),'epochs_evaluated':len(history),
        'stopping_reason':stopping_reason,'training_completed_successfully':True,
        'fitting_time_limit_seconds':time_cap,'configured_fitting_time_limit_seconds':plan.training.max_seconds,
        'budget_enforcement':'checked before every training batch; a started batch and complete validation/checkpoint may overrun; no asynchronous cancellation',
        'epochs_started':len(history),'best_epoch':checkpoint['epoch'],'best_validation_loss':best,
        'training_seconds':monotonic()-started,'train_observations':len(train),'validation_observations':len(validation),
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'total_parameters':sum(p.numel() for p in model.parameters()),'device':str(device),
        'time_limit_reached':monotonic()-started>=time_cap,
        'optimizer_groups':[{'name':g.get('name'),'learning_rate':g['lr'],'weight_decay':g['weight_decay'],'parameters':sum(p.numel() for p in g['params'])} for g in optimizer.param_groups]}
    from .training_status import training_facts,validate_training_facts
    diagnostics=training_facts(diagnostics,plan,history);validate_training_facts(diagnostics)
    save_json(directory/'training.json',diagnostics)
    return diagnostics


def fit_model(model,train,validation,plan,device,directory,seed,time_cap,preprocessing):
    wrapper_started=monotonic()
    try:
        return _fit_model(model,train,validation,plan,device,directory,seed,time_cap,preprocessing)
    except BaseException as exc:
        import json
        path=directory/'training.json'
        d=json.loads(path.read_text()) if path.exists() else {}
        h=json.loads((directory/'history.json').read_text()) if (directory/'history.json').exists() else []
        elapsed=monotonic()-wrapper_started
        d.update(planned_epochs=plan.training.epochs,epochs_evaluated=len(h),
                 epochs_completed=sum(r.get('epoch_complete',r.get('training_rows')==len(train)) for r in h),
                 best_epoch=d.get('best_epoch'),early_stopping_patience=plan.training.patience,
                 training_seconds=elapsed,fitting_time_limit_seconds=time_cap,
                 configured_fitting_time_limit_seconds=plan.training.max_seconds,
                 time_limit_reached=elapsed>=time_cap,time_limit_exceeded=elapsed>time_cap,
                 training_completed_successfully=False,
                 stopping_reason='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed',
                 error_type=type(exc).__name__,checkpoint_preserved=(directory/'checkpoint.pt').exists(),
                 history_preserved=(directory/'history.json').exists())
        save_json(path,d)
        raise


def train_attempt(bundle,plan,request,budget,directory,seconds_left,device):
    seed_all(request.seed); overall_started=monotonic()
    indices=getattr(bundle,'protocol_indices',None)
    if indices is None:
        indices={s:bundle.indices(s,budget['train_limit'] if s=='train' else budget['eval_limit'],request.seed+i)
                 for i,s in enumerate(['train','validation'])}
    prep=Preprocessor(plan).fit(bundle,indices['train'],request.allow_downloads)
    save_json(directory/'preprocessing.json',{'configuration':prep.config,'state':prep.state})
    save_json(directory/'subset_indices.json',{s:x.tolist() for s,x in indices.items()})
    train=bundle.dataset('train',indices['train'],prep,True)
    validation=bundle.dataset('validation',indices['validation'],prep)
    model=MultimodalModel(plan,prep,bundle.n_labels,request.allow_downloads).to(device)
    baseline=None
    if request.ecg_neural_baseline and request.objective=='classification' and 'ecg' in model.encoders:
        # Same untrained ECG parameters; separate trainable head, no tabular access in forward().
        baseline=ECGOnlyModel(copy.deepcopy(model.encoders['ecg']),plan.embedding_dim,bundle.n_labels).to(device)
    try:
        cache_records={};cache_started=monotonic()
        from .feature_cache import caching_for,cache_decision
        if caching_for(plan,request):
            from .feature_cache import cache_features
            provenance=bundle.provenance()
            for split,dataset in [("train",train),("validation",validation)]:
                cached,record=cache_features(model,dataset,plan,prep,request.feature_cache_root,request.dataset,split,
                    provenance,device,plan.training.batch_size,
                    max_seconds=max(0.,seconds_left-(monotonic()-overall_started)-request.post_training_reserve_seconds))
                dataset.close();cache_records[split]=record
                if split=="train":train=cached
                else:validation=cached
            save_json(directory/"feature_cache.json",cache_records)
        cache_call_seconds=monotonic()-cache_started
        cache_policy_record=cache_decision(plan,request)
        cache_policy_record.update(reused=bool(cache_records) and all(r['cache_hit'] for r in cache_records.values()),loading_and_identity_seconds=max(0.,cache_call_seconds-sum(r['extraction_seconds'] for r in cache_records.values() if not r['cache_hit'])))
        save_json(directory/'cache_decision.json',cache_policy_record)
        untrained=None
        if request.untrained_retrieval_baseline and request.objective=='retrieval':
            from .evaluation import Evaluator
            initial=embeddings(model,validation,device,plan.training.batch_size)
            untrained=Evaluator(plan,'retrieval',initial).evaluate(initial)
            save_json(directory/'untrained_retrieval_metrics.json',untrained)
        available=seconds_left-(monotonic()-overall_started)-request.post_training_reserve_seconds
        if available<=0: raise TimeoutError('No fitting budget after initialization/cache and evaluation reserve')
        diagnostics=fit_model(model,train,validation,plan,device,directory,request.seed,
                              min(available,plan.training.max_seconds),prep.state)
        embedding_started=monotonic()
        train.training=False
        train_values=embeddings(model,train,device,plan.training.batch_size)
        val_values=embeddings(model,validation,device,plan.training.batch_size)
        for split,values in [('train',train_values),('validation',val_values)]:
            export_embeddings(directory/f'{split}_embeddings.npz',values,plan)
        if untrained is not None:
            val_values['untrained_baseline']=untrained
        if baseline is not None:
            baseline_dir=directory/'ecg_only_baseline'
            available=seconds_left-(monotonic()-overall_started)-request.post_training_reserve_seconds
            if available>1:
                baseline_diagnostics=fit_model(baseline,train,validation,plan,device,baseline_dir,request.seed,
                    min(available,plan.training.max_seconds),prep.state)
                train_values['ecg_baseline']=embeddings(baseline,train,device,plan.training.batch_size)
                val_values['ecg_baseline']=embeddings(baseline,validation,device,plan.training.batch_size)
                # Keep the independent baseline for a permitted final evaluation; intermediate runs never access test.
                prep.ecg_baseline=baseline
                diagnostics['ecg_only_baseline']=baseline_diagnostics
            else:
                diagnostics['ecg_only_baseline']={'status':'not_run_budget_exhausted'}
        diagnostics['embedding_export_seconds']=max(0.,monotonic()-embedding_started-diagnostics.get('ecg_only_baseline',{}).get('training_seconds',0.))
        diagnostics['cache_policy']=cache_policy_record
        diagnostics['cache_call_seconds']=cache_call_seconds
        diagnostics['feature_extraction_seconds']=sum(r['extraction_seconds'] for r in cache_records.values() if not r['cache_hit'])
        tuning=any(e.initialization=='pretrained' and e.tuning!='frozen' for e in plan.encoders)
        frozen=all(e.initialization=='pretrained' and e.tuning=='frozen' for e in plan.encoders)
        diagnostics['backbone_fine_tuning_seconds']=diagnostics['training_seconds'] if tuning else 0.
        diagnostics['projection_fitting_seconds']=diagnostics['training_seconds'] if frozen else None
        diagnostics['fitting_time_definition']='Optimizer steps and per-epoch validation/checkpointing; excludes feature extraction and final embedding/evaluation/report work.'
        diagnostics['feature_caching']={s:{k:r[k] for k in ['directory','cache_hit','extraction_seconds','dimensions','features_sha256']} for s,r in cache_records.items()}
        diagnostics['attempt_seconds']=monotonic()-overall_started
        if device.type=='cuda':
            diagnostics['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated(device)
            diagnostics['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved(device)
        save_json(directory/'training.json',diagnostics)
        return model,prep,train_values,val_values,diagnostics
    finally:
        train.close(); validation.close()
