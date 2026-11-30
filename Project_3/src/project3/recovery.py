"""Artifact-only Reviewer recovery. Never invokes training or held-out evaluation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4
import torch
from .api_audit import audit_path
from .io_utils import save_json, file_hash
from .llm import validate_evidence, review, make_plan
from .schemas import Request, Plan, ScientificReview, budget_for
from .validation import validate_plan


def recover_review(source, output, client=None, propose_revision=False,llm_overrides=None):
    source=Path(source).resolve(); output=Path(output).resolve()
    if output==source or source in output.parents:
        raise ValueError('Recovery output must be outside original run')
    original=json.loads((source/'run.json').read_text())
    if original.get('execution_policy')=='autonomous':
        from .workflow_recovery import recover_autonomous
        return recover_autonomous(source,output,client=client,propose_revision=propose_revision,llm_overrides=llm_overrides)
    request=Request.model_validate(original['request'])
    if llm_overrides:
        allowed={'model','reviewer_model','reasoning_effort','reviewer_reasoning_effort','llm_max_output_tokens','llm_timeout_seconds'}
        if set(llm_overrides)-allowed:raise ValueError('Recovery may override only LLM execution settings')
        request=Request.model_validate({**request.model_dump(),**llm_overrides})
    if any(output==Path(p).resolve() or Path(p).resolve() in output.parents
           for p in [request.data_path,request.processed_path] if p):
        raise ValueError('Recovery output must be outside dataset directories')
    if request.evaluation_mode!='validation' or original['test_evaluations']!=0:
        raise ValueError('Only validation-only runs can use this recovery mechanism')
    attempts=json.loads((source/'attempts.json').read_text())
    candidates=[a for a in attempts if a['status']=='complete']
    if not candidates: raise ValueError('No completed training/validation attempt to recover')
    chosen=max(candidates,key=lambda a:a['selection_score'])
    attempt=source/chosen['directory']
    required=[source/'run.json',source/'attempts.json',source/'validation_protocol.json',
        attempt/'checkpoint.pt',attempt/'plan.json',attempt/'training.json',attempt/'history.json',
        attempt/'validation_metrics.json',attempt/'subset_indices.json',attempt/'preprocessing.json']
    hashes={str(p):file_hash(p) for p in required}
    protocol=json.loads((source/'validation_protocol.json').read_text())
    subsets=json.loads((attempt/'subset_indices.json').read_text())
    if subsets!=protocol['indices']: raise ValueError('Saved observation pools disagree')
    checkpoint=torch.load(attempt/'checkpoint.pt',map_location='cpu',weights_only=False)
    plan=Plan.model_validate(json.loads((attempt/'plan.json').read_text()))
    diagnostics=json.loads((attempt/'training.json').read_text())
    metrics=json.loads((attempt/'validation_metrics.json').read_text())
    history=json.loads((attempt/'history.json').read_text())
    if checkpoint['seed']!=request.seed or checkpoint['plan']!=plan.model_dump():
        raise ValueError('Checkpoint plan/seed does not match original run')
    best=min(history,key=lambda row:row['validation_loss'])
    if checkpoint['epoch']!=diagnostics['best_epoch'] or checkpoint['epoch']!=best['epoch']:
        raise ValueError('Checkpoint is not the best saved validation epoch')
    if metrics!=chosen['validation']: raise ValueError('Saved validation metrics disagree')
    directory=output/('recovery_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8])
    directory.mkdir(parents=True,exist_ok=False)
    record={'status':'running','source_run':str(source),'source_hashes':hashes,
        'recovery_source_hashes':{p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')},
        'stages':{'training':'complete','validation':'complete','review':'pending','revision':'not_requested'},
        'seed':request.seed,'test_evaluations':0,'training_repeated':False,'checkpoint_epoch':checkpoint['epoch'],
        'validation_protocol':protocol,'checkpoint_path':str(attempt/'checkpoint.pt')}
    token=audit_path.set(directory/'api_calls.jsonl')
    save_json(directory/'recovery.json',record)
    summary=json.loads((source/'dataset_summary.json').read_text())
    clean_metrics={k:v for k,v in metrics.items() if k!='publication_sensitivity'}
    try:
        inputs=list((source/'api_decisions').glob('reviewer_input_*.json'))
        responses=list((source/'api_decisions').glob('reviewer_[a-f0-9]*.json'))
        recovered=False
        if not llm_overrides and len(inputs)==1 and len(responses)==1:
            payload=json.loads(inputs[0].read_text()); raw=json.loads(responses[0].read_text())
            save_json(directory/'original_reviewer_response.json',raw)
            save_json(directory/'original_reviewer_input.json',payload)
            record['source_hashes'].update({str(p):file_hash(p) for p in inputs+responses})
            if payload['validation']!=clean_metrics or payload['training']!=chosen['diagnostics']:
                raise ValueError('Reviewer payload does not match completed attempt')
            try:
                assessment=validate_evidence(ScientificReview.model_validate(raw),payload)
                recovered=True
            except (ValueError,TypeError):
                record['original_review_validation']='invalid; fresh bounded review requested'
        if not recovered:
            assessment,payload=review(plan,summary,chosen['diagnostics'],clean_metrics,request,
                request.max_revisions-chosen['index'],budget_for(request)['total_seconds'],client=client)
        record['review_source']='saved_response_normalized' if recovered else 'fresh_bounded_review'
        record['stages']['review']='complete'
        save_json(directory/'review.json',assessment.model_dump())
        save_json(directory/'review_input.json',payload)
        if assessment.decision=='revise':
            record['stages']['revision']='pending'
            if propose_revision:
                try:
                    revised,planner_input=make_plan(summary,request,budget_for(request),
                        feedback={'review':assessment.model_dump(),'validation_metrics':clean_metrics},
                        previous=plan,client=client)
                    save_json(directory/'proposed_revision.json',revised.model_dump())
                    save_json(directory/'revision_planner_input.json',planner_input)
                    from .agent import signature
                    record['proposed_revision_changed']=signature(revised)!=signature(plan)
                except Exception as exc:
                    record['revision_planning_error_type']=type(exc).__name__
        record['status']='revision_pending' if assessment.decision=='revise' else 'complete'
        # Original attempt directory is referenced for plots/checkpoints, never copied or written.
        report_attempt={**chosen,'directory':str(attempt)}
        from .reporting import write_report
        stage='reporting'
        try:
            write_report(directory,request,summary,[report_attempt],chosen['index'],None,
                [{'attempt':chosen['index'],'mode':'live_recovered','assessment':assessment.model_dump()}],
                status=record['status'])
            record['stages']['reporting']='complete'
        except Exception as exc:
            record['stages']['reporting']='unresolved';record['report_error_type']=type(exc).__name__
    except BaseException as exc:
        record['status']='revision_pending' if record['stages']['review']=='complete' else 'review_unresolved'
        if record['stages']['review']!='complete':record['stages']['review']='unresolved'
        record['error_type']=type(exc).__name__
        if not isinstance(exc,Exception):raise
    finally:
        record['source_files_unchanged']=all(file_hash(Path(p))==h for p,h in record['source_hashes'].items())
        save_json(directory/'recovery.json',record)
        audit_path.reset(token)
    return directory
