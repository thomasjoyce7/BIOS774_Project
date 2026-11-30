"""Lock a reviewed analysis using prespecified validation and scientific adequacy."""
import json
from pathlib import Path
from .contracts import AnalysisPlan,ExecutionResult
from .io import save_json,file_hash


def select_final(directory,history,state):
    candidates=[]
    for entry in history:
        plan=AnalysisPlan.model_validate(entry['plan']);criterion=plan.selection_metric
        if criterion is None:continue
        results=[ExecutionResult.model_validate(r) for r in json.loads((directory/'history'/f'round_{entry["round"]:02d}'/'results.json').read_text())]
        values=[m for r in results if r.task_id==criterion.task_id for m in r.metrics if m.name==criterion.metric_name and m.split==criterion.split]
        score=values[0].value if len(values)==1 else None
        review=entry['review'];complete=all(r.status=='succeeded' and all(Path(a.path).is_file() and file_hash(a.path)==a.sha256 for a in r.artifacts) for r in results)
        critical=sum(d['severity']=='critical' for d in review['deficiencies']);major=sum(d['severity']=='major' for d in review['deficiencies'])
        primary=next((r for r in results if r.task_id==criterion.task_id),None)
        core_valid=bool(primary and primary.status=='succeeded' and score is not None and all(Path(a.path).is_file() and file_hash(a.path)==a.sha256 for a in primary.artifacts))
        review_accepted=core_valid and review['decision'] in ('accept','accept_with_limitations') and not critical
        acceptable=complete and review_accepted
        # Scientific review and execution completeness are separate dimensions.
        # A failed supplementary control remains visible but cannot erase valid
        # comparisons or invalidate an unchanged, successfully fitted model.
        adequacy=2 if review_accepted else 1 if core_valid else 0
        signed=score if score is not None else -float('inf')
        if score is not None and criterion.direction=='minimize':signed=-score
        successful=sum(r.status=='succeeded' for r in results)
        fingerprint=sorted(a.sha256 for a in primary.artifacts if a.kind in ('checkpoint','processed_features','predictions')) if primary else []
        candidates.append({'entry':entry,'plan':plan,'results':results,'score':score,'n':values[0].n if len(values)==1 else None,
                           'key':(adequacy,-critical,-major,signed,successful,int(complete),-entry['round']),'acceptable':acceptable,
                           'review_accepted':review_accepted,'complete':complete,'core_valid':core_valid,'fingerprint':fingerprint})
    if not candidates:
        save_json(directory/'final_selection.json',{'locked':False,'reason':'No deterministically validated scientific review/selection metric available; test evaluation deferred'})
        return None
    chosen=max(candidates,key=lambda c:c['key']);round_number=chosen['entry']['round']
    model_round=min(c['entry']['round'] for c in candidates if c['fingerprint']==chosen['fingerprint'] and c['core_valid']) if chosen['core_valid'] and chosen['fingerprint'] else round_number
    reason='Prefer valid primary-model evidence and accepted scientific review, then fewer critical/major deficiencies, the frozen primary metric, and valid evidence coverage. Track workflow completeness separately; a supplementary failure never becomes a successful task.'
    retained=[];seen=set();selected_signatures={(r.task_id,tuple(a.sha256 for a in r.artifacts),r.status) for r in chosen['results']}
    for c in candidates:
        for result in c['results']:
            signature=(result.task_id,tuple(a.sha256 for a in result.artifacts),result.status)
            if signature in seen:continue
            seen.add(signature)
            valid=result.status=='succeeded' and all(Path(a.path).is_file() and file_hash(a.path)==a.sha256 for a in result.artifacts)
            retained.append({'round':c['entry']['round'],'task_id':result.task_id,'status':result.status,'valid_artifacts':valid,
                'relation':'selected_workflow' if signature in selected_signatures else 'historical_comparison_not_automatically_final_model_evidence',
                'error_code':result.error_code,'metrics':[m.model_dump() for m in result.metrics] if valid else [],
                'artifacts':[a.model_dump() for a in result.artifacts]})
    save_json(directory/'supplementary_evidence.json',{'policy':'Retain valid evidence with round/model provenance; never merge incompatible or failed tasks into final-model claims.','evidence':retained})
    save_json(directory/'final_selection.json',{'locked':True,'selected_round':round_number,'scientifically_accepted':chosen['acceptable'],
        'selected_model_round':model_round,'selected_workflow_round':round_number,'review_accepted':chosen['review_accepted'],'execution_complete':chosen['complete'],
        'reason':reason,'test_evaluation':'deferred; no test outcomes or metrics accessed',
        'candidates':[{'round':c['entry']['round'],'review_decision':c['entry']['review']['decision'],'criterion':c['plan'].selection_metric.model_dump(),
                       'value':c['score'],'n':c['n'],'scientifically_accepted':c['acceptable'],'review_accepted':c['review_accepted'],
                       'execution_complete':c['complete'],'primary_evidence_valid':c['core_valid']} for c in candidates]})
    state.update(selected_round=round_number,scientific_review=chosen['entry']['review']['decision'],
                 selected_model_round=model_round,selected_workflow_round=round_number,
                 execution_complete=chosen['complete'],review_accepted=chosen['review_accepted'],
                 status='succeeded' if chosen['acceptable'] else 'partial',test_evaluation='deferred')
    if not chosen['acceptable']:state['unresolved_deficiencies']='Final analysis locked with unresolved scientific/evidence deficiencies; no third iteration permitted.'
    save_json(directory/'plan.json',chosen['plan']);save_json(directory/'results.json',[r.model_dump() for r in chosen['results']])
    return chosen['plan'],chosen['results']
