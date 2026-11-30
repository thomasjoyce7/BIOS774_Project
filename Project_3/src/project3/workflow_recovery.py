"""Recover completed autonomous attempts from immutable artifacts; never trains a model."""
from datetime import datetime,timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4
import json
import numpy as np
import torch
from .schemas import Request,Plan,budget_for
from .io_utils import file_hash,save_json
from .api_audit import audit_path
from .llm import review,make_plan


def compare_saved_attempts(source,attempts,objective):
    """Require the same saved labels/IDs, pools and training-only probe protocol."""
    source=Path(source);protocol=json.loads((source/'validation_protocol.json').read_text());reference=None;records=[]
    for a in attempts:
        if a['status']!='complete':continue
        folder=source/a['directory'];indices=json.loads((folder/'subset_indices.json').read_text())
        if indices!=protocol['indices']:raise ValueError('Incompatible observation pool; attempt excluded from retention')
        metric='macro_auroc' if objective=='classification' else 'bidirectional_recall_at_1'
        if a['selection_criterion']!=metric:raise ValueError('Incompatible primary selection metric')
        shapes={};data={}
        for split in ['train','validation']:
            with np.load(folder/f'{split}_embeddings.npz',allow_pickle=False) as archive:
                data[split]={k:archive[k].copy() for k in ['ids','targets']};shapes[split]={k:list(archive[k].shape) for k in archive.files if k in ['joint','image','text','ecg','tabular']}
        if reference is not None:
            for split in data:
                for key in ['ids','targets']:
                    if not np.array_equal(reference[split][key],data[split][key]):raise ValueError('Incompatible observation ordering or diagnostic labels')
        reference=data
        if objective=='classification' and a['validation'].get('probe_protocol')!='Fixed C=1 logistic models; scaler and probes fitted on training embeddings only.':raise ValueError('Incompatible downstream probe protocol')
        if not np.isclose(a['selection_score'],a['validation'][metric],rtol=0,atol=1e-12):raise ValueError('Selection score does not match common validation protocol')
        records.append({'attempt':a['index'],'selection_metric':('Training-fitted joint linear-probe macro AUROC' if objective=='classification' else 'Full-pool strict-pair bidirectional Recall@1'),
            'score':a['selection_score'],'embedding_shapes':shapes,'same_ids_labels_and_pools':True,
            'aggregation':'Equal weighting of five defined diagnostic label AUROCs' if objective=='classification' else 'Mean of the two strict-pair directions',
            'preprocessing':'Same training-only fitting rules; plan-specific representation transforms remain permitted'})
    return {'compatible':True,'attempts':records,'validation_protocol_sha256':file_hash(source/'validation_protocol.json'),'incompatible_policy':'Reject comparison; never select across incompatible metric/head/pool/label protocols'}


def recover_autonomous(source,output,client=None,propose_revision=False,saved_response_file=None,llm_overrides=None):
    started=monotonic();source=Path(source).resolve();output=Path(output).resolve()
    original=json.loads((source/'run.json').read_text());request=Request.model_validate(original['request'])
    from .llm_config import settings_for,recorded_calls
    original_llm_settings={'planner':settings_for(request,'planner'),'reviewer':settings_for(request,'reviewer')}
    for role in original_llm_settings:
        raw_effort=original['request'].get('reviewer_reasoning_effort') if role=='reviewer' else None
        raw_effort=raw_effort if raw_effort is not None else original['request'].get('reasoning_effort')
        original_llm_settings[role]['requested_reasoning_effort']=raw_effort
        original_llm_settings[role]['reasoning_effort']=None if raw_effort is None else original_llm_settings[role]['reasoning_effort']
    if llm_overrides:
        allowed={'model','reviewer_model','reasoning_effort','reviewer_reasoning_effort','llm_max_output_tokens','llm_timeout_seconds'}
        if set(llm_overrides)-allowed:raise ValueError('Reviewer replay may override only LLM execution settings')
        request=Request.model_validate({**request.model_dump(),**llm_overrides})
    if output==source or source in output.parents:raise ValueError('Recovery must preserve the original source')
    if request.evaluation_mode!='validation' or original['test_evaluations']!=0:raise ValueError('Validation-only recovery required')
    for raw in [request.data_path,request.processed_path]:
        if raw and (output==Path(raw).resolve() or Path(raw).resolve() in output.parents):raise ValueError('Recovery cannot write datasets')
    attempts=json.loads((source/'attempts.json').read_text());completed=[a for a in attempts if a['status']=='complete']
    if not completed:raise ValueError('No completed attempt')
    selection=compare_saved_attempts(source,completed,request.objective)
    chosen=max(completed,key=lambda a:(a['selection_score'],-a['index']));latest=max(completed,key=lambda a:a['index'])
    consumed=max(a['index'] for a in attempts);remaining=max(0,request.max_revisions-consumed)
    directory=output/('recovery_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]);directory.mkdir(parents=True,exist_ok=False)
    hashes={str(p):file_hash(p) for p in source.rglob('*') if p.is_file()}
    request.output=str(directory/'linked_runs');request.device='cpu';request.cache_policy='auto'
    # Newly authorized stage budget is explicit; previous training remains spent, not reset or rerun.
    additional=5400. if request.dataset=='ptbxl' else 28800.
    record={'status':'running','source_run':str(source),'source_hashes':hashes,'seed':request.seed,'test_evaluations':0,
        'training_repeated':False,'source_llm_settings':original_llm_settings,'llm_settings':{'planner':settings_for(request,'planner'),'reviewer':settings_for(request,'reviewer')},'revisions_consumed':consumed,'revisions_remaining':remaining,'maximum_revisions':request.max_revisions,
        'selected_attempt':chosen['index'],'reviewed_attempt':latest['index'],'selection_audit':selection,
        'additional_authorized_budget_seconds':additional,'budget_reason':'User authorized reviewer recovery and only scientifically justified remaining linked revisions; historical fitting is not repeated',
        'stages':{'training':'preserved','validation':'preserved','review':'pending','revision':'not_requested'}}
    checkpoint=torch.load(source/latest['directory']/'checkpoint.pt',map_location='cpu',weights_only=False)
    record['checkpoint_resume']={'keys':list(checkpoint),'exact_trajectory_resume_supported':False,'reason':'Best-checkpoint artifact lacks complete optimizer/scheduler/RNG/batch progress; any new fit is a separate linked attempt'}
    del checkpoint
    save_json(directory/'recovery.json',record);save_json(directory/'selection_audit.json',selection)
    save_json(directory/'request.json',request.model_dump());save_json(directory/'report_source.json',{'source_run':str(source),'recovery':str(directory)})
    if saved_response_file:
        saved=Path(saved_response_file).resolve();origin=saved.parent.parent
        prior=json.loads((origin/'recovery.json').read_text())
        if Path(prior['source_run']).resolve()!=source or prior['reviewed_attempt']!=latest['index']:raise ValueError('Saved live review belongs to a different source or attempt')
        calls=[json.loads(line) for line in (origin/'api_calls.jsonl').read_text().splitlines()]
        if not any(c.get('response_id') and c.get('role')=='reviewer' and (origin/c.get('decision_artifact','')).resolve()==saved for c in calls):raise ValueError('Saved response lacks genuine recorded live Reviewer provenance')
    summary=json.loads((source/'dataset_summary.json').read_text());reviews=json.loads((source/'reviews.json').read_text()) if (source/'reviews.json').exists() else []
    token=audit_path.set(directory/'api_calls.jsonl')
    try:
        plan=Plan.model_validate(latest['plan']);diagnostics=dict(latest['diagnostics'])
        diagnostics['previous_attempts']=[{'attempt':a['index'],'strategy':a['plan']['strategy'],'validation_score':a['selection_score'],'criterion':a['selection_criterion'],
            'validation':{k:v for k,v in a['validation'].items() if k!='publication_sensitivity'}} for a in completed if a['index']!=latest['index']]
        diagnostics['workflow_context']={'retained_attempt':chosen['index'],'current_attempt':latest['index'],'revisions_consumed':consumed,'remaining':remaining,'common_selection_protocol':selection,'historical_elapsed_seconds':original.get('elapsed_seconds'),'new_stage_budget_seconds':additional}
        clean={k:v for k,v in latest['validation'].items() if k!='publication_sensitivity'}
        review_started=monotonic()
        assessment,payload=review(plan,summary,diagnostics,clean,request,remaining,additional,client=client,
            **({'saved_response':json.loads(Path(saved_response_file).read_text())} if saved_response_file else {}))
        record['reviewer_seconds']=monotonic()-review_started
        if saved_response_file:record['review_source']={'mechanism':'saved live response revalidated against identical saved scientific evidence','path':str(Path(saved_response_file).resolve()),'sha256':file_hash(saved_response_file),'new_reviewer_api_calls':0}
        save_json(directory/'review.json',assessment.model_dump());save_json(directory/'review_input.json',payload)
        reviews.append({'attempt':latest['index'],'mode':'live_recovered','assessment':assessment.model_dump(),'review_audit':payload.get('review_audit',{})})
        record['stages']['review']='complete';record['decision']=assessment.decision
        record['status']='complete';record['workflow_state']='completed_with_limitations';record['stop_reason']='recovered_review_complete'
        if assessment.decision=='revise':
            if remaining==0:record['workflow_state']='revision_budget_exhausted';record['stop_reason']='revision_budget_exhausted'
            else:
                record['status']='revision_pending';record['workflow_state']='revision_pending';record['stages']['revision']='pending'
                if propose_revision:
                    try:
                        revised,p=make_plan(summary,request,budget_for(request),feedback={'review':assessment.model_dump(),'validation_metrics':clean,'previous_attempts':diagnostics['previous_attempts'],'selection_audit':selection},previous=plan,client=client)
                        from .agent import signature
                        if signature(revised) in {signature(Plan.model_validate(a['plan'])) for a in attempts}:
                            record.update(status='complete',workflow_state='no_distinct_feasible_revision',stop_reason='unchanged_revision_rejected');record['stages']['revision']='not_executed_duplicate'
                        else:
                            save_json(directory/'proposed_revision.json',revised.model_dump());save_json(directory/'revision_planner_input.json',p)
                            record['proposed_revision_changed']=True
                    except Exception as exc:
                        from .validation import InvalidPlan
                        record['revision_planning_error']={'type':type(exc).__name__,'message':str(exc),'feedback':getattr(exc,'feedback',None)}
                        record.update(status='complete' if isinstance(exc,InvalidPlan) else 'partial',workflow_state='revision_infeasible' if isinstance(exc,InvalidPlan) else 'revision_blocked')
        record['reviewer_accepted_retained']=assessment.decision=='accept' and latest['index']==chosen['index']
    except Exception as exc:
        record.update(status='partial',workflow_state='review_unresolved',stop_reason='review_unresolved',error_type=type(exc).__name__,error=str(exc));record['stages']['review']='unresolved'
    finally:
        record['llm_calls']=recorded_calls(directory/'api_calls.jsonl')
        record['source_files_unchanged']=all(file_hash(p)==h for p,h in hashes.items());record['elapsed_seconds']=monotonic()-started
        record['source_code_hashes']={p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')}
        report_attempts=[{**a,'directory':str(source/a['directory']),'diagnostics':{**a.get('diagnostics',{}),**({'reviewer_seconds':record['reviewer_seconds']} if a['index']==latest['index'] and 'reviewer_seconds' in record else {})}} for a in attempts]
        save_json(directory/'attempts.json',report_attempts);save_json(directory/'reviews.json',reviews)
        manifest={**original,'status':record['status'],'workflow_state':record['workflow_state'],'stop_reason':record.get('stop_reason',record['workflow_state']),'selected_attempt':chosen['index'],'reviewer_accepted_retained':record.get('reviewer_accepted_retained',False),'recovery':record,'request':request.model_dump(),'llm_settings':record['llm_settings'],'llm_calls':record['llm_calls']}
        save_json(directory/'run.json',manifest);save_json(directory/'recovery.json',record)
        try:
            from .reporting import write_report
            write_report(directory,request,summary,report_attempts,chosen['index'],None,reviews,status=record['workflow_state'])
            record['stages']['reporting']='complete'
        except Exception as exc:record['stages']['reporting']='failed';record['report_error']=str(exc)
        save_json(directory/'recovery.json',record);audit_path.reset(token)
    return directory


def load_autonomous_continuation(request,record,recovery):
    """Only a genuinely planned remaining revision; never a replacement initial decision."""
    recovery=Path(recovery).resolve();source=Path(record['source_run'])
    if request.evaluation_mode!='validation' or request.execution_policy!='autonomous':raise ValueError('Linked autonomous revisions are validation-only')
    if record['status']!='revision_pending' or record.get('decision')!='revise' or not record.get('proposed_revision_changed'):raise ValueError('No genuine executable revision authorized by recovered live review/planning')
    if request.max_revisions!=record['maximum_revisions'] or record['revisions_remaining']<=0:raise ValueError('Revision limit cannot be reset during recovery')
    for path,digest in record['source_hashes'].items():
        if file_hash(path)!=digest:raise ValueError('Preserved source artifact changed: '+path)
    if not request.plan_file or file_hash(request.plan_file)!=file_hash(recovery/'proposed_revision.json'):raise ValueError('Linked plan differs from recovered live Planner proposal')
    if not request.protocol_file or Path(request.protocol_file).resolve()!=source/'validation_protocol.json':raise ValueError('Original validation protocol is required')
    original=json.loads((source/'request.json').read_text())
    for field in ['dataset','seed','instructions','data_path','processed_path','objective']:
        if getattr(request,field)!=original[field]:raise ValueError('Linked revision changes original scientific scope')
    if budget_for(request)['total_seconds']>record['additional_authorized_budget_seconds']:raise ValueError('Linked revision exceeds newly authorized budget')
    attempts=json.loads((recovery/'attempts.json').read_text());reviews=json.loads((recovery/'reviews.json').read_text())
    latest=next(a for a in attempts if a['index']==record['reviewed_attempt']);review=json.loads((recovery/'review.json').read_text())
    return {'autonomous':True,'source_run':str(source),'recovery':str(recovery),'source_hashes':record['source_hashes'],
        'review_sha256':file_hash(recovery/'review.json'),'plan_sha256':file_hash(recovery/'proposed_revision.json'),
        'review':review,'original_plan':latest['plan'],'original_training':latest['diagnostics'],
        'original_validation':{k:v for k,v in latest['validation'].items() if k!='publication_sensitivity'},
        'attempt_index':record['revisions_consumed']+1,'parent_attempts':attempts,'parent_reviews':reviews,
        'selected_attempt':record['selected_attempt'],'mechanism':'New linked training attempt, fresh initialization; not exact interrupted-trajectory continuation',
        'additional_budget_seconds':budget_for(request)['total_seconds'],'maximum_revisions_global':request.max_revisions}
