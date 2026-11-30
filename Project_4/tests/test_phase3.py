"""Controlled review tests are injected decisions, not demonstrations of live behavior."""
import json
from types import SimpleNamespace
import pytest
from project4.contracts import AnalysisPlan, ScientificReview, LLMSettings
from project4.llm import CallBudget, structured_call
from project4.orchestrator import run
from project4.reviewer import validate_review


def read(path):
    return json.loads(path.read_text())


def review(decision='revise'):
    return ScientificReview(decision=decision, objective_coverage='Prediction executes but an appropriate reference comparison is missing.',
        strengths=['Training and validation are separate.'], evidence_refs=['protocol'],
        deficiencies=[{'description':'No mean-only predictive baseline was evaluated.', 'severity':'major',
            'evidence_refs':['plan'], 'recommended_revision':'Add a train-fitted mean baseline on identical validation IDs.',
            'expected_benefit':'Measure whether the model improves on a feature-free reference.'}] if decision=='revise' else [],
        quantitative_claims=[], interpretation='Performance describes this validation sample; no causal inference.',
        remaining_limitations=['One split and no independent confirmation.'])


def test_review_rejects_nonexistent_evidence_and_fabricated_values():
    package={'evidence':{'protocol':{},'plan':{},'metric:x:0':{'value':.5}}}
    value=review('accept_with_limitations')
    value.evidence_refs=['imaginary']
    with pytest.raises(ValueError,match='nonexistent'):
        validate_review(value,package)
    value.evidence_refs=['protocol'];value.quantitative_claims=[{'evidence_ref':'metric:x:0','value':.9}]
    value=ScientificReview.model_validate(value.model_dump())
    with pytest.raises(ValueError,match='differs'):
        validate_review(value,package)


def test_shared_budget_counts_failed_transports_before_nested_calls(tmp_path, monkeypatch):
    shared=tmp_path/'shared.json'; monkeypatch.setenv('PROJECT4_API_LIMIT','2')
    a=CallBudget(tmp_path/'a.json',3,shared); b=CallBudget(tmp_path/'b.json',3,shared)
    def fail(**kwargs):
        raise TimeoutError('private transport detail')
    client=SimpleNamespace(responses=SimpleNamespace(parse=fail))
    for budget in [a,b]:
        with pytest.raises(TimeoutError):
            structured_call(LLMSettings(),AnalysisPlan,'instructions',{},client=client,budget=budget)
    with pytest.raises(RuntimeError,match='Budget'):
        a.reserve('reviewer')
    ledger=read(shared)
    assert len(ledger['attempts'])==2
    assert all(x['status']=='failed' and x['error_code']=='TimeoutError' for x in ledger['attempts'])
    assert 'private' not in shared.read_text()


@pytest.mark.parametrize('change_upstream',[False,True])
def test_controlled_baseline_revision_reuses_or_invalidates(fixture_data,prediction_plan,change_upstream):
    request,_=fixture_data
    request.resources.wall_seconds=180
    request.dataset.target.kind='continuous'
    initial=prediction_plan.model_copy(deep=True)
    initial.tasks[1].module_id='regression';initial.tasks[1].parameters.method='ridge'
    revised=initial.model_copy(deep=True)
    baseline=revised.tasks[1].model_copy(deep=True)
    baseline.task_id='baseline';baseline.parameters.method='mean_baseline'
    revised.tasks.append(baseline)
    if change_upstream:
        revised.tasks[0].parameters.normalization='none'
    plans=iter([initial,revised]); reviews=iter([review(),review('accept_with_limitations')])
    directory=run(request,planner=lambda _:next(plans),reviewer=lambda _:next(reviews))
    state=read(directory/'state.json')
    assert state['status']=='succeeded',state
    assert state['revision_count']==1 and state['scientific_review']=='accept_with_limitations'
    assert len(read(directory/'review_history.json'))==2
    reused=read(directory/'history/round_01/reuse.json')['reused_task_ids']
    assert reused==([] if change_upstream else ['prepare','predict'])
    assert (directory/'tasks/prepare/result.json').is_file()
    assert (directory/'history/round_00/plan.json').is_file()
    assert (directory/'history/round_01/tasks/baseline/result.json').is_file()
    computed=[{'task_id':r['task_id'],**m} for r in read(directory/'results.json') for m in r['metrics']]
    assert read(directory/'report_values.json')==computed


def test_zero_revisions_keeps_unresolved_deficiency(fixture_data,prediction_plan):
    request,_=fixture_data;request.max_revisions=0
    directory=run(request,planner=lambda _:prediction_plan,reviewer=lambda _:review())
    state=read(directory/'state.json')
    assert state['status']=='partial'
    assert state['revision_count']==0
    assert state['unresolved_deficiencies']=='Revision budget exhausted'


def test_unsafe_report_filename_rejected(fixture_data):
    request,_=fixture_data
    with pytest.raises(ValueError):
        type(request).model_validate({**request.model_dump(),'report_stem':'../escape'})


@pytest.mark.parametrize('sparse_storage',[False,True])
def test_h5ad_preserves_permuted_ids_and_features(fixture_data,tmp_path,sparse_storage):
    ad=pytest.importorskip('anndata')
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from project4.contracts import ModalitySpec
    from project4.loading import LoaderRegistry
    request,path=fixture_data;table=pd.read_csv(path)
    values=np.arange(120,dtype=float).reshape(40,3)
    order=np.arange(39,-1,-1)
    x=sparse.csr_matrix(values[order]) if sparse_storage else values[order]
    data=ad.AnnData(x,obs=pd.DataFrame(index=table.sample_id.to_numpy()[order]))
    data.var_names=['a','b','c'];dest=tmp_path/'permuted.h5ad';data.write_h5ad(dest)
    request.dataset.modalities=[ModalitySpec(name='omics',kind='numerical',format='h5ad',path=str(dest),feature_columns=['c','a'])]
    loaded=LoaderRegistry().load(request.dataset,42,inspection_limit=8)
    expected=values[:8][:,[2,0]]
    assert np.array_equal(loaded.features['omics'].to_numpy(),expected)


def test_dependency_task_id_selects_default_features(fixture_data,prediction_plan):
    request,_=fixture_data
    prediction_plan.tasks[1].parameters.input_artifact='prepare'
    directory=run(request,planner=lambda _:prediction_plan)
    assert read(directory/'state.json')['status']=='succeeded'


def test_missing_gpu_allocation_is_rejected(monkeypatch):
    from project4.runtime import validate_allocation
    from project4.contracts import Resources
    monkeypatch.delenv('SLURM_JOB_ID',raising=False)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    with pytest.raises(ValueError,match='GPU'):
        validate_allocation(Resources(gpu_count=1))


def test_invalid_review_stays_unvalidated(fixture_data,prediction_plan):
    request,_=fixture_data
    value=review('accept_with_limitations');value.evidence_refs=['invented-evidence']
    directory=run(request,planner=lambda _:prediction_plan,reviewer=lambda _:value)
    state=read(directory/'state.json')
    assert state['status']=='failed'
    assert state['scientific_review']=='unvalidated_final_review'
    assert read(directory/'review_history.json')==[]
    assert 'not reviewed' in (directory/'report.md').read_text()


def test_one_revision_ceiling_stops_even_if_reviewer_keeps_requesting(fixture_data,prediction_plan):
    request,_=fixture_data;request.max_revisions=1;request.resources.wall_seconds=180
    directory=run(request,planner=lambda _:prediction_plan,reviewer=lambda _:review())
    state=read(directory/'state.json')
    assert state['status']=='partial' and state['revision_count']==1
    assert len(read(directory/'review_history.json'))==2
    assert read(directory/'history/round_01/reuse.json')['reused_task_ids']==['prepare','predict']


def test_earlier_review_is_not_applied_to_unreviewed_final_round(fixture_data,prediction_plan,tmp_path):
    from project4.reporting import write_report
    request,_=fixture_data
    history=[{'round':0,'review':review('accept_with_limitations').model_dump(),'source':'injected'}]
    write_report(tmp_path,request,None,prediction_plan,[],'injected_mock',
        history=history,state={'revision_count':1,'status':'failed'})
    text=(tmp_path/'report.md').read_text()
    assert 'Scientific decision:** not reviewed' in text
    assert 'Reviewer interpretation (model-authored)' not in text


def test_structured_candidate_is_retained_before_evidence_validation(tmp_path):
    budget=CallBudget(tmp_path/'api.json',1)
    value=review('accept_with_limitations');value.evidence_refs=['invented']
    client=SimpleNamespace(responses=SimpleNamespace(parse=lambda **_:SimpleNamespace(output_parsed=value,usage=None,status='completed')))
    returned,_=structured_call(LLMSettings(),ScientificReview,'instructions',{},client=client,budget=budget,role='reviewer')
    with pytest.raises(ValueError):validate_review(returned,{'evidence':{'protocol':{}}})
    assert read(tmp_path/'llm_candidate_01.json')['evidence_refs']==['invented']
    assert budget.remaining==0


def test_compact_evidence_omits_private_provenance_paths(fixture_data,prediction_plan):
    from project4.reviewer import build_evidence
    from project4.loading import LoaderRegistry
    from project4.inspection import inspect_dataset
    from project4.contracts import ExecutionResult,ScientificProvenance
    request,_=fixture_data
    profile=inspect_dataset(LoaderRegistry().load(request.dataset,42))
    result=ExecutionResult(task_id='fit',module_id='classification',status='succeeded',
        provenance=ScientificProvenance(mode='fresh_fit',source_hashes={'/private/patientfile.py':'hash'},input_hashes={'/private/person.csv':'hash'}))
    evidence=build_evidence(request,profile,prediction_plan,[result],{},[])
    assert '/private' not in json.dumps(evidence)
    assert evidence['evidence']['task:fit']['provenance']['input_files_hashed']==1


def test_concise_report_keeps_complete_machine_values(fixture_data,prediction_plan,tmp_path):
    from project4.reporting import write_report
    from project4.contracts import ExecutionResult,ScientificProvenance,Metric
    request,_=fixture_data
    result=ExecutionResult(task_id='a_very_long_descriptive_task_name',module_id='classification',status='succeeded',
        provenance=ScientificProvenance(mode='fresh_fit'),metrics=[Metric(name=f'metric_{i}',value=i/30,split='validation',n=12,definition='A common metric definition.') for i in range(30)])
    write_report(tmp_path,request,None,prediction_plan,[result],'injected_mock')
    text=(tmp_path/'report.md').read_text()
    assert len(read(tmp_path/'report_values.json'))==30
    assert text.count('| validation |')==12
    assert text.count('A common metric definition.')==1


def test_invalid_live_boundary_plan_gets_one_bounded_correction(fixture_data,prediction_plan):
    from project4.planner import OpenAIPlanner
    request,_=fixture_data;request.max_api_calls=2
    invalid=prediction_plan.model_copy(deep=True);invalid.tasks[1].depends_on=['missing']
    choices=iter([invalid,prediction_plan]);calls=[]
    def parse(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_parsed=next(choices),id='stub',model='stub',usage=None,status='completed')
    planner=OpenAIPlanner(LLMSettings(),client=SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    directory=run(request,planner=planner)
    assert read(directory/'state.json')['status']=='succeeded'
    assert len(calls)==2 and 'correction' in json.loads(calls[1]['input'])
    assert len(read(directory/'api_calls.json')['attempts'])==2
    assert (directory/'history/round_00/candidate_0.json').exists()
