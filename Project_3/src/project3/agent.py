"""Bounded Planner -> Validator -> train -> Evaluator -> Reviewer, adapted from Project 2."""
from datetime import datetime,timezone
from importlib.metadata import version,PackageNotFoundError
import json
import os
from pathlib import Path
import platform
from time import monotonic
from uuid import uuid4
import torch
from .schemas import budget_for,Plan
from .validation import validate_plan
from .llm import make_plan,review
from .data import DataBundle
from .training import train_attempt,embeddings,export_embeddings
from .evaluation import Evaluator
from .reporting import plot_representation,write_report
from .api_audit import audit_path
from .llm_config import settings_for,recorded_calls
from .io_utils import save_json,file_hash


def signature(plan):
    values=plan.model_dump(); values.pop('rationale'); values.pop('rejected_alternatives')
    values.pop('decision_reasoning',None);values.pop('feature_caching',None)
    modalities={e.modality for e in plan.encoders}
    if 'text' not in modalities:
        values['preprocessing'].pop('max_tokens',None);values['preprocessing'].pop('vocabulary_size',None)
    elif any(e.architecture=='distilbert' for e in plan.encoders):values['preprocessing'].pop('vocabulary_size',None)
    if 'image' not in modalities:
        for key in ['image_size','image_normalization','image_augmentation']:values['preprocessing'].pop(key,None)
    if 'ecg' not in modalities:values['preprocessing'].pop('ecg_normalization',None)
    if 'tabular' not in modalities:
        for key in ['tabular_scaling','age_policy']:values['preprocessing'].pop(key,None)
    if plan.evaluation.primary!='silhouette':values['evaluation'].pop('clusters',None)
    if plan.evaluation.primary!='macro_auroc':values['evaluation'].pop('linear_probe',None)
    if plan.strategy!='cross_prediction':values['training'].pop('alignment_weight',None)
    if plan.strategy=='supervised_fusion':values['training'].pop('temperature',None)
    if all(e.tuning=='frozen' or e.initialization=='random' for e in plan.encoders):values['training'].pop('backbone_learning_rate',None)
    return json.dumps(values,sort_keys=True)


def run(request,client=None,review_function=None,max_new_attempts=None):
    if 'login' in platform.node().lower():
        raise RuntimeError('Submit through Slurm or run inside a compute-backed session; CPU fitting also requires compute.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1)
    continuation=None
    if request.continuation_recovery:
        from .continuation import load_continuation
        continuation=load_continuation(request)
    if max_new_attempts is not None:
        if max_new_attempts!=1 or not (continuation and continuation.get('autonomous')) or request.evaluation_mode!='validation':
            raise ValueError('A one-attempt submission limit requires a linked autonomous validation revision')
    if request.execution_policy=='autonomous':
        if request.plan_file and not request.recovery_plan_source and not (continuation and continuation.get('autonomous')):raise ValueError('Fresh autonomous runs require a live initial Planner; supplied plans are recovery-only with provenance.')
        if request.llm_mode!='live' and not request.smoke:raise ValueError('Production autonomous mode requires live decisions; mock autonomy is a smoke-test fixture only.')
        if request.minimum_epochs!=1 or request.lightweight_only or request.cache_policy not in ('plan','auto','disabled') or request.cache_frozen_features:
            raise ValueError('Autonomous mode must not hide fixed minimum epochs, lightweight-only encoders or request-imposed caching.')
    recovery_provenance=None
    if request.execution_policy=='autonomous' and request.plan_file and not (continuation and continuation.get('autonomous')):
        from .decision_space import validate_recovery_plan
        recovery_provenance=validate_recovery_plan(request)
    budget=budget_for(request)
    device=torch.device('cuda' if request.device=='auto' and torch.cuda.is_available() else request.device if request.device!='auto' else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if request.execution_policy=='autonomous' and request.dataset=='rocov2' and device.type=='cuda' and request.permit_pretrained_tuning:
        if not request.pretrained_verification_file:raise ValueError('Autonomous pretrained tuning requires a passed GPU verification receipt before planning.')
        verified=json.loads(Path(request.pretrained_verification_file).read_text())
        if verified.get('status')!='passed' or set(verified.get('policies',{}))!={'frozen','partial','full'}:
            raise ValueError('Incomplete pretrained runtime verification; do not expose unverified tuning options.')
    output_root=Path(request.output).resolve()
    protected=[Path(request.data_path).resolve()]
    if request.dataset=='ptbxl':
        protected.append((Path(request.processed_path) if request.processed_path else Path(request.data_path).parent/'ptbxl_processed').resolve())
    if any(output_root==source or source in output_root.parents for source in protected):
        raise ValueError('Output directory must be outside both raw and processed dataset locations')
    if (request.cache_frozen_features or request.cache_policy in ('plan','auto') or request.execution_policy=='autonomous') and any(Path(request.feature_cache_root).resolve()==p or p in Path(request.feature_cache_root).resolve().parents for p in protected):
        raise ValueError('Feature cache must be outside raw and processed dataset locations')
    directory=Path(request.output)/f'{request.dataset}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}_{uuid4().hex[:8]}'
    directory.mkdir(parents=True,exist_ok=False)
    print('Run directory:',directory,flush=True)
    token=audit_path.set(directory/'api_calls.jsonl')
    started=monotonic(); attempts=[]; reviews=[]; results={}; selected=None; best_score=-float('inf')
    if continuation and continuation.get('autonomous'):
        attempts=continuation['parent_attempts'];reviews=continuation['parent_reviews'];selected=continuation['selected_attempt']
        best_score=next(a['selection_score'] for a in attempts if a['index']==selected)
    summary={}; final_metrics=None; bundle=None; stage='planning'; unresolved=False
    manifest={'status':'running','seed':request.seed,'mode':request.llm_mode,'smoke':request.smoke,
        'execution_policy':request.execution_policy,'effective_max_revisions':0 if request.execution_policy=='controlled' else request.max_revisions,'timings':{},'reviewer_accepted_retained':False,
        'llm_settings':{'planner':settings_for(request,'planner'),'reviewer':settings_for(request,'reviewer')},
        'test_evaluations':0,'request':request.model_dump(),'budget':budget,'stages':{},
        'submission_attempt_limit':max_new_attempts,
        'host':platform.node(),'slurm_job_id':os.getenv('SLURM_JOB_ID'),
        'source_hashes':{p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')},
        'packages':{}}
    for package in ['torch','numpy','pandas','scikit-learn','pydantic','openai','transformers','torchvision']:
        try: manifest['packages'][package]=version(package)
        except PackageNotFoundError: manifest['packages'][package]=None
    save_json(directory/'run.json',manifest); save_json(directory/'request.json',request.model_dump())
    if continuation: save_json(directory/'continuation.json',continuation)
    try:
        bundle=DataBundle(request); summary=bundle.summary(); save_json(directory/'dataset_summary.json',summary)
        save_json(directory/'data_provenance.json',bundle.provenance())
        bundle.protocol_indices={s:bundle.indices(s,budget['train_limit'] if s=='train' else budget['eval_limit'],request.seed+i)
                                 for i,s in enumerate(['train','validation'])}
        if request.protocol_file:
            from .data import fixed_protocol_indices
            bundle.protocol_indices=fixed_protocol_indices(bundle,json.loads(Path(request.protocol_file).read_text()),budget)
        import hashlib
        validation_ids=bundle.frames['validation'].iloc[bundle.protocol_indices['validation']].id.tolist()
        save_json(directory/'validation_protocol.json',{'fixed_across_attempts':True,
            'validation_ids_sha256':hashlib.sha256('\n'.join(validation_ids).encode()).hexdigest(),
            'counts':{s:len(v) for s,v in bundle.protocol_indices.items()},
            'subset_selection':request.subset_selection,
            'indices':{s:v.tolist() for s,v in bundle.protocol_indices.items()}})
        sensitivity_positions=None
        if request.publication_sensitivity and request.dataset=='rocov2':
            sensitivity_positions=bundle.publication_sensitivity_positions(bundle.protocol_indices['validation'])
            save_json(directory/'publication_sensitivity_protocol.json',{'selection_use':False,
                'positions_in_fixed_validation_pool':sensitivity_positions.tolist(),
                'policy':'one validation image per publication; exclude publications present in train or test; metadata only, no test outcomes'})
        planning_started=monotonic()
        if request.plan_file:
            plan=validate_plan(json.loads(Path(request.plan_file).read_text()),summary,request,budget)
            save_json(directory/'initial_plan_input.json',{'source':'linked_live_revision' if continuation and continuation.get('autonomous') else 'recovered_live_plan' if request.recovery_plan_source else 'provided','recovery_source':recovery_provenance,'no_planner_API':True})
        else:
            plan,payload=make_plan(summary,request,budget,client=client)
            save_json(directory/'initial_plan_input.json',payload)
        manifest['timings']['initial_planner_seconds']=monotonic()-planning_started
        save_json(directory/'run.json',manifest)
        iterations=1 if request.execution_policy=='controlled' else request.max_revisions+1
        if continuation and continuation.get('autonomous'):iterations=request.max_revisions-continuation['attempt_index']+1
        if max_new_attempts is not None:iterations=min(iterations,max_new_attempts)
        for local_index in range(iterations):
            index=continuation['attempt_index']+local_index if continuation else local_index
            remaining_seconds=budget['total_seconds']-(monotonic()-started)
            if remaining_seconds<=request.post_training_reserve_seconds+1:
                manifest['stop_reason']='budget_exhausted'; break
            plan=validate_plan(plan,summary,request,budget)
            attempt_dir=directory/'attempts'/f'attempt_{index:02d}'; attempt_dir.mkdir(parents=True)
            attempt={'index':index,'status':'running','plan':plan.model_dump(),'directory':str(attempt_dir.relative_to(directory))}
            attempts.append(attempt); save_json(directory/'attempts.json',attempts); save_json(attempt_dir/'plan.json',plan.model_dump())
            try:
                stage='training'; attempt['stages']={'training':'running','validation':'pending','review':'pending'}
                model,prep,train_values,val_values,diagnostics=train_attempt(bundle,plan,request,budget,attempt_dir,remaining_seconds,device)
                attempt['stages']['training']='complete'
                stage='evaluation'; attempt['stages']['validation']='running'
                evaluation_started=monotonic()
                evaluator=Evaluator(plan,request.objective,train_values)
                metrics=evaluator.evaluate(val_values); score,criterion=evaluator.score(metrics)
                if sensitivity_positions is not None:
                    from .evaluation import publication_sensitivity
                    metrics['publication_sensitivity']=publication_sensitivity(val_values,sensitivity_positions)
                diagnostics['evaluation_seconds']=monotonic()-evaluation_started
                representation=metrics['representation']
                diagnostics['joint_embedding_dim']=int(val_values['joint'].shape[1])
                diagnostics['modality_embedding_dim']=plan.embedding_dim
                diagnostics['nonfinite_embeddings']=representation['nonfinite']
                diagnostics['near_constant_axes']=representation['near_constant_axes']
                attempt.update(status='complete',diagnostics=diagnostics,validation=metrics,selection_score=score,selection_criterion=criterion)
                attempt['stages']['validation']='complete'
                save_json(attempt_dir/'validation_metrics.json',metrics)
                if not results:results={'model':model,'prep':prep,'train':train_values,'validation':val_values,'evaluator':evaluator,'plan':plan}
                if selected is None or score>best_score:
                    selected=index; best_score=score
                    results={'model':model,'prep':prep,'train':train_values,'validation':val_values,'evaluator':evaluator,'plan':plan}
                save_json(directory/'attempts.json',attempts)
            except Exception as exc:
                attempt.update(status=stage+'_failed',error_type=type(exc).__name__,failure_stage=stage)
                attempt['stages']['training' if stage=='training' else 'validation']='failed'
                save_json(attempt_dir/'failure.json',attempt)
                save_json(directory/'attempts.json',attempts)
                if selected is None: raise
                manifest['stop_reason']='revision_failed_previous_valid_result_retained'
                if request.execution_policy=='autonomous':unresolved=True
                break
            if continuation:
                diagnostics['original_attempt_training']=continuation['original_training']
                metrics['original_attempt_validation']=continuation['original_validation']
                diagnostics['revision_context']={'original_strategy':continuation['original_plan']['strategy'],
                    'original_encoders':continuation['original_plan']['encoders'],
                    'recovered_reviewer':continuation['review']}
                save_json(attempt_dir/'validation_metrics.json',metrics)
                save_json(directory/'attempts.json',attempts)
            diagnostics['previous_attempts']=[{'attempt':a['index'],'strategy':a['plan']['strategy'],'validation_score':a.get('selection_score'),'criterion':a.get('selection_criterion')} for a in attempts if a['index']!=index and a.get('status')=='complete']
            remaining=0 if request.execution_policy=='controlled' else request.max_revisions-(index if continuation and continuation.get('autonomous') else local_index)
            seconds_left=budget['total_seconds']-(monotonic()-started)
            review_fn=review_function or review
            stage='review';review_started=monotonic()
            try:
                assessment,payload=review_fn(plan,summary,diagnostics,{k:v for k,v in metrics.items() if k!='publication_sensitivity'},request,remaining,seconds_left,client=client)
            except Exception as exc:
                unresolved=True; attempt['stages']['review']='unresolved'
                save_json(attempt_dir/'review_failure.json',{'status':'unresolved','error_type':type(exc).__name__,
                    'training_preserved':True,'validation_preserved':True})
                manifest['stop_reason']='review_unresolved'; break
            diagnostics['reviewer_seconds']=monotonic()-review_started
            seconds_left=budget['total_seconds']-(monotonic()-started)
            attempt['stages']['review']='complete'
            record={'attempt':index,'mode':request.llm_mode,'assessment':assessment.model_dump()}
            reviews.append(record)
            save_json(attempt_dir/'review_input.json',payload); save_json(attempt_dir/'review.json',record)
            save_json(directory/'reviews.json',reviews)
            if request.execution_policy=='controlled':
                manifest['stop_reason']='controlled_no_revision_permitted';break
            if assessment.decision=='accept':
                manifest['stop_reason']='reviewer_accepted';break
            if remaining<=0 or seconds_left<=1:
                unresolved=bool(continuation) and not continuation.get('autonomous')
                manifest['stop_reason']='revision_pending' if continuation and not continuation.get('autonomous') else ('revision_budget_exhausted' if remaining<=0 else 'runtime_budget_exhausted') if request.execution_policy=='autonomous' else 'revision_requested_but_budget_or_revision_limit_exhausted'; break
            if max_new_attempts is not None and local_index+1>=max_new_attempts:
                unresolved=True
                manifest['stop_reason']='revision_pending'
                save_json(attempt_dir/'revision_pending.json',{'status':'pending','review':assessment.model_dump(),
                    'revisions_remaining':remaining,'training_preserved':True,
                    'reason':'Authorized single revision completed; further training requires a user decision.'})
                break
            if seconds_left<=request.post_training_reserve_seconds+1:
                manifest['stop_reason']='runtime_budget_exhausted';break
            stage='revision_planning';revision_started=monotonic()
            manifest['workflow_state']='revision_in_progress';save_json(directory/'run.json',manifest)
            try:
                new_plan,payload=make_plan(summary,request,budget,
                    feedback={'review':assessment.model_dump(),'validation_metrics':{k:v for k,v in metrics.items() if k!='publication_sensitivity'}},client=client,previous=plan)
            except Exception as exc:
                from .validation import InvalidPlan
                unresolved=not (request.execution_policy=='autonomous' and isinstance(exc,InvalidPlan))
                manifest['stop_reason']=('revision_infeasible' if isinstance(exc,InvalidPlan) else 'revision_blocked') if request.execution_policy=='autonomous' else 'revision_pending'
                save_json(attempt_dir/'revision_pending.json',{'status':'pending','error_type':type(exc).__name__,
                    'review':assessment.model_dump(),'training_preserved':True,'validation_feedback':getattr(exc,'feedback',None),
                    'reason':'No valid revised plan after bounded correction; previous model retained.'})
                break
            diagnostics['revision_planner_seconds']=monotonic()-revision_started
            save_json(attempt_dir/'revision_planner_input.json',payload)
            if signature(new_plan) in {signature(Plan.model_validate(a['plan'])) for a in attempts}:
                manifest['stop_reason']='unchanged_revision_rejected'; break
            plan=new_plan
        if selected is None: raise TimeoutError('No complete attempt within budget')
        if continuation and continuation.get('autonomous'):
            from .workflow_recovery import compare_saved_attempts
            save_json(directory/'selection_audit.json',compare_saved_attempts(directory,attempts,request.objective))
            consumed=max(a['index'] for a in attempts)
            manifest.update(revisions_consumed=consumed,revisions_remaining=max(0,request.max_revisions-consumed))
        # No test dataset loader or model predictions are created until all review/selection ends.
        save_json(directory/'selection.json',{'selected_attempt':selected,'criterion':next(a for a in attempts if a['index']==selected)['selection_criterion'],
            'validation_score':best_score,'test_metrics_available_at_selection':False})
        if continuation and not continuation.get('autonomous'):
            original_score=continuation['original_validation']['bidirectional_recall_at_1']
            save_json(directory/'comparison_selection.json',{'criterion':'bidirectional_recall_at_1',
                'original_score':original_score,'revision_score':best_score,
                'selected_global_attempt':1 if best_score>original_score else 0,
                'tie_policy':'retain original','test_evaluations':0})
        test_values=None
        stage='final_evaluation'
        if request.evaluation_mode=='final' and not unresolved:
            test_indices=bundle.indices('test',budget['eval_limit'],request.seed+2)
            test=bundle.dataset('test',test_indices,results['prep'])
            try:
                test_values=embeddings(results['model'],test,device,results['plan'].training.batch_size)
                if hasattr(results['prep'],'ecg_baseline'):
                    test_values['ecg_baseline']=embeddings(results['prep'].ecg_baseline,test,device,results['plan'].training.batch_size)
            finally: test.close()
            final_metrics=results['evaluator'].evaluate(test_values)
            manifest['test_evaluations']=1
            export_embeddings(directory/'test_embeddings.npz',test_values,results['plan'])
            save_json(directory/'test_subset_indices.json',test_indices.tolist())
            save_json(directory/'test_metrics.json',final_metrics)
        else:
            save_json(directory/'evaluation_policy.json',{'mode':'validation','test_evaluations':0,
                'test_loader_created':False,'selection':'fixed validation pool only'})
        manifest['reviewer_accepted_retained']=any(r['attempt']==selected and r['assessment']['decision']=='accept' for r in reviews)
        manifest['workflow_state']={
            'reviewer_accepted':'retained_model_accepted' if manifest['reviewer_accepted_retained'] else 'earlier_stronger_model_retained',
            'controlled_no_revision_permitted':'controlled_benchmark_complete',
            'revision_budget_exhausted':'revision_budget_exhausted','runtime_budget_exhausted':'runtime_budget_exhausted',
            'budget_exhausted':'runtime_budget_exhausted','revision_infeasible':'revision_infeasible',
            'unchanged_revision_rejected':'no_distinct_feasible_revision',
            'revision_blocked':'revision_blocked','review_unresolved':'review_unresolved',
            'revision_pending':'revision_pending',
            'revision_failed_previous_valid_result_retained':'revision_blocked_by_execution'
        }.get(manifest.get('stop_reason'),'retained_completed_attempt')
        manifest['selection_policy']='Maximum fixed-pool primary validation score across eligible completed attempts; earlier wins ties. Scientific acceptance is separately recorded.'
        manifest['elapsed_seconds']=monotonic()-started
        save_json(directory/'run.json',manifest)
        manifest['llm_calls']=recorded_calls(directory/'api_calls.jsonl')
        save_json(directory/'run.json',manifest)
        stage='reporting';report_started=monotonic()
        save_json(directory/'attempts.json',attempts)
        if results and (not continuation or not continuation.get('autonomous') or selected>=continuation['attempt_index']):
            plot_representation(directory,results['train'],results['validation'],test_values)
        name=write_report(directory,request,summary,attempts,selected,final_metrics,reviews,
                          status=manifest.get('stop_reason','partial') if unresolved else 'complete')
        manifest['timings']['report_seconds']=monotonic()-report_started
        manifest.update(status='partial' if unresolved else 'complete',selected_attempt=selected,report=name,
                        stages={'training':'complete','validation':'complete',
                            'review':'unresolved' if manifest.get('stop_reason')=='review_unresolved' else 'complete',
                            'revision':manifest.get('workflow_state','pending' if manifest.get('stop_reason')=='revision_pending' else 'finished'),
                            'reporting':'complete'},
                        elapsed_seconds=monotonic()-started,split_access_log=bundle.access_log)
        save_json(directory/'run.json',manifest)
        print(f'Complete: {directory/name}.md',flush=True)
        return directory
    except BaseException as exc:
        import traceback
        manifest.update(status='partial' if selected is not None else 'failed',failure_stage=stage,
            completed_training_preserved=any(a.get('stages',{}).get('training')=='complete' for a in attempts),
            selected_attempt=selected,error_type=type(exc).__name__,elapsed_seconds=monotonic()-started,
            error_frames=[{'file':Path(frame.filename).name,'line':frame.lineno,'function':frame.name}
                          for frame in traceback.extract_tb(exc.__traceback__)])
        if hasattr(exc,'feedback'): manifest['validation_feedback']=exc.feedback
        if bundle is not None: manifest['split_access_log']=bundle.access_log
        save_json(directory/'run.json',manifest); save_json(directory/'attempts.json',attempts)
        # API exception messages may contain request text; persist only the class.
        if stage!='reporting':
            try:
                write_report(directory,request,summary,attempts,selected,final_metrics,reviews,status=manifest['status'],error=type(exc).__name__)
            except Exception as report_error:
                save_json(directory/'report_failure.json',{'status':'unresolved','error_type':type(report_error).__name__})
        raise
    finally:
        manifest['llm_calls']=recorded_calls(directory/'api_calls.jsonl')
        save_json(directory/'run.json',manifest)
        audit_path.reset(token)
