"""Deterministic training facts, including read-only interpretation of legacy artifacts."""
import re


def training_facts(diagnostics, plan, history=None):
    values=plan if isinstance(plan,dict) else plan.model_dump()
    if 'training' not in values:return {**diagnostics,'facts_source':'unavailable_in_legacy_payload'}
    t=values['training']
    history=history or []
    d=dict(diagnostics)
    evaluated=d.get('epochs_evaluated',len(history) or d.get('epochs_completed',0))
    full=sum(r.get('epoch_complete',r.get('training_rows')==d.get('train_observations')) for r in history) if history else d.get('epochs_completed',0)
    cap=d.get('fitting_time_limit_seconds',t['max_seconds'])
    elapsed=d.get('training_seconds',0.)
    reached=d.get('time_limit_reached',elapsed>=cap)
    reason=d.get('stopping_reason') or ('time_budget' if reached else 'epoch_budget' if full>=t['epochs'] else 'early_stopping' if evaluated else 'not_started')
    return {**d,'planned_epochs':t['epochs'],'epochs_completed':int(full),'epochs_evaluated':evaluated,
            'best_epoch':d.get('best_epoch'),'final_evaluated_epoch':history[-1]['epoch'] if history and 'epoch' in history[-1] else evaluated,
            'early_stopping_trigger_epoch':(history[-1]['epoch'] if history and 'epoch' in history[-1] else evaluated) if reason=='early_stopping' else None,'early_stopping_patience':t['patience'],
            'stopping_reason':reason,'fitting_time_limit_seconds':cap,'training_seconds':elapsed,
            'time_limit_reached':bool(reached),'time_limit_exceeded':bool(elapsed>cap),
            'training_completed_successfully':d.get('training_completed_successfully',bool(evaluated and d.get('best_epoch'))),
            'all_planned_epochs_completed':bool(full>=t['epochs']),
            'facts_source':'recorded' if 'stopping_reason' in d else 'derived_from_saved_plan_history_and_diagnostics'}


def validate_training_facts(d):
    if 'planned_epochs' not in d:return
    if d.get('best_epoch') is not None and not 1<=d['best_epoch']<=d['epochs_evaluated']:
        raise ValueError('Best checkpoint epoch lies outside evaluated history')
    if d.get('early_stopping_trigger_epoch') is not None and d['early_stopping_trigger_epoch']!=d['epochs_evaluated']:
        raise ValueError('Early-stopping trigger must be the final evaluated epoch')
    if d['epochs_completed']>d['planned_epochs'] or d['epochs_completed']>d['epochs_evaluated']:
        raise ValueError('Contradictory completed epoch counts')
    if d['all_planned_epochs_completed']!=(d['epochs_completed']==d['planned_epochs']):
        raise ValueError('Contradictory epoch completion flag')
    if d['stopping_reason']=='epoch_budget' and not d['all_planned_epochs_completed']:
        raise ValueError('Epoch budget cannot be complete with unfinished epochs')
    if d['stopping_reason']=='time_budget' and not d['time_limit_reached']:
        raise ValueError('Time-budget stop must record time limit reached')
    if d['time_limit_exceeded'] and not d['time_limit_reached']:
        raise ValueError('Exceeded time limit cannot be recorded as unreached')


def reviewer_contradictions(result, facts):
    """Bounded checks for known factual completion claims, not a semantic truth oracle."""
    validate_training_facts(facts)
    data=result.model_dump() if hasattr(result,'model_dump') else result
    def sentences(value):
        if isinstance(value,dict):return [s for v in value.values() for s in sentences(v)]
        if isinstance(value,list):return [s for v in value for s in sentences(v)]
        return [value] if isinstance(value,str) else []
    issues=[]
    for text in sentences(data):
        trigger=facts.get('early_stopping_trigger_epoch')
        if trigger is not None:
            for claim in re.finditer(r'(?:early stopping (?:was )?(?:triggered |occurred )?(?:at|after|on)|training (?:stopped|ended) at)\s*(?:epoch\s*)?(\d+)',text,re.I):
                if int(claim.group(1))!=trigger:issues.append('Early stopping trigger confused with best checkpoint epoch')
        # Reject affirmative claims only; negative qualifications are not contradictions.
        affirmative=re.search(r'(?:all (?:the )?(?:planned |scheduled )?epochs (?:were |have been )?completed|completed (?:all|every) (?:the )?(?:planned |scheduled )?epochs)',text,re.I)
        if affirmative and 'all_planned_epochs_completed' in facts and not facts['all_planned_epochs_completed']:
            directly_negated=re.search(r'(?:not|no|never|neither|incomplete)\b[^.!?;]{0,25}'+re.escape(affirmative.group()),text,re.I)
            prefix=text[:affirmative.start()]
            coordinated_negation=re.search(r'\b(?:not because|neither)\b[^.!?;]*\b(?:or|nor)\s*$',prefix,re.I)
            if not directly_negated and not coordinated_negation:
                issues.append('Claim that all planned epochs completed contradicts training facts')
        if facts.get('time_limit_reached') and re.search(r'(?:without (?:exceeding|reaching).{0,15}time|without.{0,12}time limit.{0,8}exceeded|no time.{0,15}(?:exceeded|reached)|time limit (?:was )?not (?:exceeded|reached))',text,re.I):
            issues.append('Claim that fitting was not time-limited contradicts training facts')
    return sorted(set(issues))
