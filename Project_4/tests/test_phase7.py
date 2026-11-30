"""Phase7 offline contracts, integration, budgets and scientific presentation."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from project4.contracts import AnalysisPlan,TokenPolicy,OrchestrationSettings,TaskParameters,ExecutionResult,ScientificProvenance
from project4.context import planning_context,review_context,compact_plan_schema,parameter_schema
from project4.hierarchy import HierarchicalPlanner,CentralStrategy,SpecialistPlanner,native_guidance
from project4.llm import CallBudget,APICallBudgetExhausted,structured_call
from project4.io import artifact,save_json,file_hash
from project4.runtime import RuntimeConfig
from project4.registry import CapabilityRegistry,validate_plan
from project4.inspection import inspect_dataset
from project4.loading import LoaderRegistry


def payload(request):
    profile=inspect_dataset(LoaderRegistry().load(request.dataset,42));registry=CapabilityRegistry(RuntimeConfig())
    return {'scientific_objective':request.scientific_objective,'dataset_profile':profile.model_dump(),
        'capabilities':[c.model_dump() for c in registry.compatible(profile,request)],'module_catalog':[c.model_dump() for c in registry.modules.values()],
        'constraints':{'resources':request.resources.model_dump(),'test_outcomes_allowed':False}},profile,registry


def strategy(plan):
    v=plan.model_dump();v['general_tasks']=v.pop('tasks');v['delegations']=[]
    return v


def delegated(task,name):
    return {'task_id':task.task_id,'module_id':name,'objective':'Explore geometry without outcome leakage','input_modalities':task.input_modalities,
        'depends_on':task.depends_on,'allowed_methods':['pca'],'required_outputs':['representation'],'evaluation_criteria':['reconstruction'],
        'resources':task.resources.model_dump(),'preprocessing_requirements':'Training-only exploratory numeric inputs'}


def test_general_only_hierarchy_executes_complete_offline_path(fixture_data,prediction_plan,tmp_path):
    from project4.orchestrator import run
    request,_=fixture_data;request.orchestration.mode='hierarchical';request.max_revisions=0
    budget=CallBudget(tmp_path/'ledger.json',0)
    hp=HierarchicalPlanner(request.llm,request.orchestration,RuntimeConfig(),budget,tmp_path,central=lambda p:strategy(prediction_plan))
    out=run(request,planner=hp,reviewer=False)
    state=json.loads((out/'state.json').read_text())
    assert state['status']=='succeeded' and state['orchestration_mode']=='hierarchical'
    assert json.loads((out/'hierarchy_round_00.json').read_text())['specialists']==[]


def test_selected_specialist_and_cross_module_workflow(fixture_data,prediction_plan,exploration_plan,tmp_path):
    request,_=fixture_data;request.resources.wall_seconds=300;p,profile,registry=payload(request)
    eda=exploration_plan.tasks[0].model_copy(deep=True);eda.task_id='view';eda.module_id='project1_eda'
    s=strategy(prediction_plan);s['delegations']=[delegated(eda,'project1_eda')]
    calls=[]
    def specialist(p):
        calls.append(p);return {'parameters':{'method':'pca','n_components':2},'rationale':'Inspect dominant training geometry','alternatives':['SVD: feasible but uncentered'],'limitations':['Exploratory only']}
    hp=HierarchicalPlanner(request.llm,request.orchestration,RuntimeConfig(),CallBudget(tmp_path/'calls.json',0),tmp_path,central=lambda p:s,specialists={'project1':specialist})
    a=hp(p);b=hp(p)
    assert len(calls)==1 and a==b and a.tasks[-1].parameters.method=='pca'
    assert validate_plan(a,registry,profile,request)
    assert json.loads((tmp_path/'hierarchy_round_01.json').read_text())['specialists'][0]['reused']


@pytest.mark.parametrize('name',['project1','project2','project3'])
def test_all_specialist_adapters_reuse_native_guidance_meter_transport(name,tmp_path):
    from project4.contracts import LLMSettings
    guidance,source=native_guidance(RuntimeConfig(),name)
    assert len(guidance)>100 and Path(source['source_path']).is_file()
    method={'project1':'pca','project2':'tabular_vae','project3':'contrastive'}[name]
    def parse(**kwargs):
        assert guidance in kwargs['instructions']
        params={'method':method}
        result={'parameters':params,'input_modalities':['table'],'rationale':'Select supported method for this objective','alternatives':[],'limitations':[]}
        parsed=kwargs['text_format'].model_validate(result)
        return SimpleNamespace(status='completed',output_parsed=parsed,usage=None,id='offline',model='offline')
    planner=SpecialistPlanner(name,RuntimeConfig(),LLMSettings(),CallBudget(tmp_path/'calls.json',1),client=SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    result=planner({'delegation':{'allowed_methods':[method]}})
    assert result['parameters']['method']==method and len(planner.budget.receipts)==1
    assert planner.provenance['reuse'].startswith('native method instructions')


@pytest.mark.parametrize('bad',['disabled','unsupported','duplicate','wrong_method'])
def test_hierarchy_rejects_invalid_delegations(fixture_data,prediction_plan,exploration_plan,tmp_path,bad):
    request,_=fixture_data;p,_,_=payload(request);s=strategy(prediction_plan)
    d=delegated(exploration_plan.tasks[0],'project1_eda');d['task_id']='view';s['delegations']=[d]
    config=OrchestrationSettings()
    if bad=='disabled':config.specialist_planners['project1']=False
    if bad=='unsupported':d['allowed_methods']=['bogus']
    if bad=='duplicate':d['task_id']=prediction_plan.tasks[0].task_id
    hp=HierarchicalPlanner(request.llm,config,RuntimeConfig(),CallBudget(tmp_path/'calls.json',0),tmp_path,central=lambda p:s,
        specialists={'project1':lambda p:{'parameters':{'method':'ridge'},'rationale':'Incompatible method'}})
    with pytest.raises(ValueError):hp(p)


def test_multi_specialist_assembly_and_objective_changes(fixture_data,prediction_plan,exploration_plan,tmp_path):
    request,_=fixture_data;p,_,_=payload(request);s=strategy(prediction_plan);s['general_tasks']=[]
    d=delegated(exploration_plan.tasks[0],'project1_eda');d['task_id']='eda'
    g={**d,'task_id':'generated','module_id':'project2_generation','allowed_methods':['tabular_vae']}
    s['delegations']=[d,g];calls=[]
    def sp(x):
        calls.append(x['delegation']['module_id']);return {'parameters':{'method':x['delegation']['allowed_methods'][0]},'rationale':'Selected for the delegated scientific objective'}
    hp=HierarchicalPlanner(request.llm,request.orchestration,RuntimeConfig(),CallBudget(tmp_path/'calls.json',0),tmp_path,
        central=lambda x:s if 'explore' in x['scientific_objective'] else strategy(prediction_plan),specialists={'project1':sp,'project2':sp})
    p['scientific_objective']='explore geometry and generative fidelity';a=hp(p)
    assert len(calls)==2 and {t.module_id for t in a.tasks}=={'project1_eda','project2_generation'}
    p['scientific_objective']='predict a binary outcome';b=hp(p)
    assert all(not t.module_id.startswith('project') for t in b.tasks) and len(calls)==2


def test_actual_token_ceiling_and_unknown_usage_reservations(tmp_path):
    policy=TokenPolicy(max_total_tokens=1000)
    budget=CallBudget(tmp_path/'calls.json',10,token_policy=policy)
    n=budget.reserve('planner',200,500);budget.finish(n,{'usage':{'input_tokens':300,'output_tokens':400,'total_tokens':700}})
    with pytest.raises(APICallBudgetExhausted):budget.reserve('planner',100,300)
    budget.reserve('specialist_project1',20,100)
    with pytest.raises(APICallBudgetExhausted):budget.reserve('reviewer',50,200)


def test_role_limits_fail_before_transport(tmp_path):
    from project4.contracts import LLMSettings
    policy=TokenPolicy();policy.planner.max_context_chars=4000
    budget=CallBudget(tmp_path/'calls.json',3,token_policy=policy)
    with pytest.raises(APICallBudgetExhausted):structured_call(LLMSettings(),AnalysisPlan,'test',{'huge':'x'*4001},budget=budget)
    assert budget.receipts==[]


def test_compact_context_preserves_primary_and_reports_omissions(fixture_data,prediction_plan):
    request,_=fixture_data;p,profile,_=payload(request)
    compact=planning_context(p)
    assert 'feature_names' not in compact['dataset_profile']['modalities'][0]
    from project4.reviewer import build_evidence
    package=build_evidence(request,profile,prediction_plan,[],{},[])
    package['evidence']['metric:a:0']={'name':'bidirectional_recall_at_1','value':.02,'n':10,'split':'validation','definition':'exact pairs'}
    package['evidence']['metric:a:1']={'name':'cluster_0/fraction','value':.5,'n':10,'split':'train'}
    small=review_context(package)
    assert small['evidence']['metric:a:0']['value']==.02 and small['context_omissions']['count']==1


def test_compact_response_restores_defaults_without_generating_unused_fields(fixture_data):
    request,_=fixture_data;p,_,_=payload(request);schema=parameter_schema(['logistic_regression'])
    params=schema.model_validate({'method':'logistic_regression','class_weight':None})
    assert 'epochs' not in params.model_dump()
    assert TaskParameters.model_validate(params.model_dump()).epochs==2


def test_retention_requires_matching_inputs_upstream_and_hashes(prediction_plan,tmp_path):
    from project4.evidence_reuse import retain_previous
    path=tmp_path/'x.json';path.write_text('{}');a=artifact(path,'native_metrics','validation')
    result=ExecutionResult(task_id='old',module_id='clustering',status='succeeded',artifacts=[a],provenance=ScientificProvenance(mode='fresh_fit',input_hashes={'data':'abc'}))
    task=prediction_plan.tasks[1].model_copy(update={'task_id':'old'})
    record={'task':task,'result':result,'signature':'s','upstream':{'prep':'v'},'round':0}
    assert retain_previous([record],[],{'prep':'v'},{'data':'abc'})[0]['relation']=='retained_supplementary'
    assert retain_previous([record],[],{'prep':'changed'},{'data':'abc'})[0]['relation']=='historical_not_comparable'
    path.write_text('changed');assert not retain_previous([record],[],{'prep':'v'},{'data':'abc'})[0]['hash_valid']


def test_per_class_recall_is_not_paired_retrieval(tmp_path):
    from project4.annotation_diagnostics import probe_diagnostics
    import pandas as pd
    probe_diagnostics(['a','b','c'],['T','T','B'],['T','B','B'],tmp_path)
    rows=pd.read_csv(tmp_path/'annotation_per_class.csv').set_index('cell_type')
    assert rows.loc['T','recall']==.5 and rows.loc['B','recall']==1
    assert rows.loc['T','precision']==1 and rows.loc['B','support']==1


def test_grid16_is_executed_exactly(fixture_data,prediction_plan,tmp_path):
    from project4.modules.clustering import execute
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42)
    data.features['table']=data.features['table'].fillna(0)
    t=prediction_plan.tasks[0].model_copy(deep=True);t.parameters.method='kmeans';t.parameters.n_clusters=3;t.parameters.sensitivity_cluster_counts=[8,12,16];t.parameters.stability_seeds=[11,29]
    execute(t,data,tmp_path,[],42)
    summary=json.loads((tmp_path/'cluster_summary.json').read_text())
    assert [r['n_clusters'] for r in summary['resolution_sensitivity']]==[8,12,16]
    assert [r['seed'] for r in summary['stability']]==[11,29]


def test_no_specialist_review_or_extra_iterations():
    with pytest.raises(ValueError):OrchestrationSettings(specialist_reviewers=True)
    with pytest.raises(ValueError):OrchestrationSettings(specialist_max_revisions=1)
    with pytest.raises(ValueError):OrchestrationSettings(central_max_iterations=3)


def test_hierarchy_runs_specialist_general_review_and_targeted_revision(fixture_data,prediction_plan,exploration_plan,tmp_path):
    from project4.orchestrator import run
    from project4.contracts import ScientificReview
    request,_=fixture_data;request.orchestration.mode='hierarchical';request.resources.wall_seconds=300
    s=strategy(prediction_plan);d=delegated(exploration_plan.tasks[0],'project1_eda');d['task_id']='view';s['delegations']=[d]
    calls=[];reviews=[]
    def sp(p):
        calls.append(p);return {'parameters':{'method':'pca','n_components':2},'rationale':'Inspect training feature geometry independently of prediction'}
    def review(package):
        reviews.append(package)
        return ScientificReview(decision='revise' if len(reviews)==1 else 'accept_with_limitations',objective_coverage='Offline injected scientific review fixture',
            strengths=['Completed numerical evidence'],evidence_refs=['objective'],
            deficiencies=[{'description':'Fixture requests a targeted review of unchanged evidence','severity':'minor','evidence_refs':['objective'],'recommended_revision':'Retain exact parameters and compare recorded evidence','expected_benefit':'Verify revision provenance'}] if len(reviews)==1 else [],
            quantitative_claims=[],interpretation='Offline fixture verifies orchestration, not biological adequacy',remaining_limitations=['Synthetic dataset'])
    hp=HierarchicalPlanner(request.llm,request.orchestration,RuntimeConfig(),CallBudget(tmp_path/'calls.json',0),tmp_path,
        central=lambda p:s,specialists={'project1':sp})
    out=run(request,planner=hp,reviewer=review)
    state=json.loads((out/'state.json').read_text())
    assert state['status']=='succeeded' and state['revision_count']==1 and len(calls)==1 and len(reviews)==2
    assert 'view' in json.loads((out/'history/round_01/reuse.json').read_text())['reused_task_ids']
    assert (out/'report.md').is_file()


def test_revision_primary_metric_never_removed_from_compact_evidence(fixture_data,prediction_plan):
    from project4.reviewer import build_evidence
    request,_=fixture_data;p,profile,_=payload(request)
    prediction_plan.selection_metric={'task_id':'cluster','metric_name':'cluster_0/fraction','split':'train','direction':'maximize'}
    # Use canonical model conversion to reject illegal shape changes elsewhere.
    prediction_plan=AnalysisPlan.model_validate(prediction_plan.model_dump())
    evidence=build_evidence(request,profile,prediction_plan,[],{},[])
    evidence['evidence']['metric:cluster:0']={'name':'cluster_0/fraction','value':.9,'split':'train','n':10}
    assert 'metric:cluster:0' in review_context(evidence)['evidence']


def test_reviewer_image_deduplication_records_actual_pixels(tmp_path):
    from PIL import Image
    from project4.review_images import prepare_images
    path=tmp_path/'loss.png';Image.new('RGB',(400,300),'white').save(path)
    a=artifact(path,'visualization','train');first=prepare_images([('artifact:a:0',a)],tmp_path)
    assert len(first)==1 and first[0]['detail']=='high'
    assert not prepare_images([('artifact:a:0',a)],tmp_path,exclude_hashes={a.sha256})


def test_incompatible_cross_module_dependency_is_rejected(fixture_data,prediction_plan):
    request,_=fixture_data;p,profile,registry=payload(request)
    wrong=prediction_plan.model_copy(deep=True);wrong.tasks[0].depends_on=[wrong.tasks[1].task_id]
    with pytest.raises(ValueError):validate_plan(wrong,registry,profile,request)


def test_incomplete_structured_output_does_not_repeat_same_cap(fixture_data,prediction_plan):
    from project4.planner import OpenAIPlanner
    from project4.orchestrator import run
    calls=[]
    def parse(**kwargs):
        calls.append(kwargs);return SimpleNamespace(status='incomplete',output_parsed=None,usage=None,id='offline',model='offline')
    request,_=fixture_data
    out=run(request,planner=OpenAIPlanner(request.llm,client=SimpleNamespace(responses=SimpleNamespace(parse=parse))),reviewer=False)
    assert len(calls)==1 and json.loads((out/'state.json').read_text())['error_code']=='IncompleteStructuredResponse'


def test_specialist_selects_permitted_input_representation(fixture_data,prediction_plan,exploration_plan,tmp_path):
    request,_=fixture_data;p,_,_=payload(request);s=strategy(prediction_plan);s['general_tasks']=[]
    p['dataset_profile']['modalities'].append({**p['dataset_profile']['modalities'][0],'name':'alternative'})
    d=delegated(exploration_plan.tasks[0],'project1_eda');d['task_id']='view';d['input_modalities']=['table','alternative'];s['delegations']=[d]
    def specialist(p):return {'parameters':{'method':'pca'},'input_modalities':['alternative'],'rationale':'Select the permitted alternative representation for geometric exploration'}
    hp=HierarchicalPlanner(request.llm,request.orchestration,RuntimeConfig(),CallBudget(tmp_path/'calls.json',0),tmp_path,central=lambda p:s,specialists={'project1':specialist})
    assert hp(p).tasks[0].input_modalities==['alternative']


def test_scientific_report_keeps_primary_and_joint_probe_protocols_distinct(fixture_data,prediction_plan,tmp_path):
    from project4.reporting import write_report
    from project4.contracts import Metric
    request,_=fixture_data
    result=ExecutionResult(task_id='model',module_id='project3_representation',status='succeeded',provenance=ScientificProvenance(mode='fresh_fit'),metrics=[
        Metric(name='macro_auroc',value=.7,split='validation',n=12,definition='Primary direct-head protocol'),
        Metric(name='joint_probe/macro_auroc',value=.9,split='validation',n=12,definition='Separate secondary probe protocol')])
    write_report(tmp_path,request,None,prediction_plan,[result],'offline_fixture')
    text=(tmp_path/'report.md').read_text()
    assert '| 0.7000 |' in text and '| 0.9000 |' not in text
    assert len(json.loads((tmp_path/'report_values.json').read_text()))==2
