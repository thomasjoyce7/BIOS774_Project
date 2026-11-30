"""Reasoning request compatibility, scoped overrides and truthful execution receipts."""
import json
from types import SimpleNamespace
import pytest
from project3.schemas import Request,Review
from project3.api_audit import audit_path
from project3.llm import request_structured
from project3.llm_config import configured_request,settings_for,api_options


def result():return Review(decision='accept',reasons=['A software fixture only.'],recommendations=['Interpret cautiously.'],evidence=['validation.score'])


def test_default_and_alternative_model_settings():
    req=Request(dataset='rocov2',data_path='unused',objective='retrieval')
    assert req.model=='gpt-5.6-sol' and settings_for(req,'planner')['reasoning_effort']=='medium'
    assert settings_for(req,'reviewer')['model']=='gpt-5.6-sol'
    req.model='gpt-4.1-mini';assert settings_for(req,'planner')['reasoning_effort'] is None
    req.reviewer_model='gpt-5.6-sol';req.reviewer_reasoning_effort='high'
    assert settings_for(req,'reviewer')['reasoning_effort']=='high'
    req.reasoning_effort=None;req.reviewer_reasoning_effort=None;assert settings_for(req,'reviewer')['reasoning_effort'] is None


@pytest.mark.parametrize('model,effort',[('gpt-5.6-sol','medium'),('gpt-4.1-mini',None)])
def test_structured_adapter_options_receipts_and_no_hidden_content(model,effort,tmp_path):
    req=Request(dataset='rocov2',data_path='unused',objective='retrieval',model=model,llm_max_output_tokens=18000,llm_timeout_seconds=180.)
    seen=[]
    def parse(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(output_parsed=result(),usage=SimpleNamespace(model_dump=lambda:{'output_tokens':100,'output_tokens_details':{'reasoning_tokens':50}}),
            id='receipt',model=model,status='completed',reasoning=SimpleNamespace(effort=effort),_request_id='request-fixture')
    token=audit_path.set(tmp_path/'api.jsonl')
    try:
        parsed=configured_request(Review,'Fixture',{'validation':{'score':.5}},model,req,SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    finally:audit_path.reset(token)
    assert parsed.decision=='accept' and seen[0]['store'] is False and seen[0]['max_output_tokens']==18000
    assert (seen[0].get('reasoning')=={'effort':effort}) if effort else 'reasoning' not in seen[0]
    receipt=json.loads((tmp_path/'api.jsonl').read_text())
    assert receipt['returned_model']==model and receipt['reasoning_effort']==effort
    assert receipt['returned_reasoning_effort']==effort and receipt['timeout_seconds']==180.
    assert 'reasoning_content' not in receipt and api_options.get() is None


def test_incomplete_response_is_never_accepted(tmp_path):
    reply=SimpleNamespace(output_parsed=result(),usage=None,id='partial',model='gpt-5.6-sol',status='incomplete',reasoning=None)
    with pytest.raises(ValueError,match='Incomplete'):request_structured(Review,'Fixture',{},'gpt-5.6-sol',SimpleNamespace(responses=SimpleNamespace(parse=lambda **kw:reply)))


def test_scope_restored_on_api_failure():
    req=Request(dataset='rocov2',data_path='unused',objective='retrieval')
    def fail(**kw):raise ConnectionError('fixture')
    with pytest.raises(ConnectionError):configured_request(Review,'Fixture',{},req.model,req,SimpleNamespace(responses=SimpleNamespace(parse=fail)))
    assert api_options.get() is None


def test_invalid_reasoning_and_budgets_rejected():
    for changes in [{'reasoning_effort':'unbounded'},{'llm_max_output_tokens':0},{'llm_timeout_seconds':0}]:
        with pytest.raises(ValueError):Request(dataset='rocov2',data_path='unused',objective='retrieval',**changes)


@pytest.mark.parametrize('statement,contradiction',[
    ('The run stopped because its fitting budget was reached, not because early stopping fired or all planned epochs completed.',False),
    ('Neither early stopping nor all planned epochs completed caused termination.',False),
    ('All planned epochs completed.',True),
    ('It did not meet the time goal. All planned epochs completed.',True),
])
def test_real_reasoning_response_negation_keeps_affirmative_checks(statement,contradiction):
    from project3.training_status import reviewer_contradictions
    facts={'planned_epochs':30,'epochs_completed':7,'epochs_evaluated':8,'best_epoch':8,'all_planned_epochs_completed':False,
        'time_limit_reached':True,'time_limit_exceeded':True,'stopping_reason':'time_budget'}
    assert bool(reviewer_contradictions({'statement':statement},facts)) is contradiction


def test_legacy_artifact_recovery_honors_explicit_model_override(ptb_request,tmp_path,monkeypatch):
    import project3.agent as agent
    import project3.recovery as recovery
    from project3.schemas import ScientificReview
    monkeypatch.setattr(agent.platform,'node',lambda:'compute-fixture')
    req=ptb_request.model_copy(update={'evaluation_mode':'validation','model':'gpt-4.1-mini'})
    source=agent.run(req)
    seen=[]
    def reviewer(plan,summary,diagnostics,metrics,request,remaining,seconds_left,client=None):
        seen.append(settings_for(request,'reviewer'))
        a={'verdict':'uncertain','explanation':'A mock recovery fixture cannot establish scientific validity.'}
        return ScientificReview(**result().model_dump(),execution_validity=a,useful_learning=a,experimental_adequacy=a),{'fixture':True}
    monkeypatch.setattr(recovery,'review',reviewer)
    recovered=recovery.recover_review(source,tmp_path/'recovered',llm_overrides={'model':'gpt-5.6-sol','reasoning_effort':'medium'})
    assert seen[0]['model']=='gpt-5.6-sol' and seen[0]['reasoning_effort']=='medium'
    assert json.loads((recovered/'recovery.json').read_text())['source_files_unchanged']
