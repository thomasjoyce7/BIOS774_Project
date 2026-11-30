import json
import pytest
from project4.orchestrator import run
from project4.runtime import PROJECT_ROOT,RuntimeConfig
from project4.contracts import AnalysisPlan
from project4.loading import LoaderRegistry
from project4.inspection import inspect_dataset
from project4.registry import CapabilityRegistry,validate_plan
from test_phase2_modules import task


def test_prediction_statistical_comparison_end_to_end(fixture_data):
    request,_=fixture_data;request.resources.wall_seconds=180
    plan=AnalysisPlan.model_validate_json((PROJECT_ROOT/'examples/phase2_comparison_plan.json').read_text())
    for t in plan.tasks:t.resources.memory_mb=512;t.resources.wall_seconds=30
    directory=run(request,planner=lambda _:plan)
    assert json.loads((directory/'state.json').read_text())['status']=='succeeded'
    metrics=json.loads((directory/'tasks/compare/result.json').read_text())['metrics']
    assert {m['name'] for m in metrics}=={'mean_loss_difference','ci_lower','ci_upper'}
    assert all(m['n']==6 for m in metrics)


def test_exploratory_pipeline_cluster_characterization(fixture_data,exploration_plan):
    request,_=fixture_data
    learn=task('reduce','project1_eda','pca',pipeline=['pca','tsne'])
    cluster=task('cluster','clustering','kmeans',parents=['reduce'],input_artifact='tsne')
    describe=task('describe','statistics','descriptive',parents=['cluster'])
    exploration_plan.tasks=[learn,cluster,describe]
    directory=run(request,planner=lambda _:exploration_plan)
    assert json.loads((directory/'state.json').read_text())['status']=='succeeded'
    statistics=json.loads((directory/'tasks/describe/statistics.json').read_text())
    assert statistics['cluster_counts'] and statistics['cluster_means']


def test_neural_budgets_and_owner_conflict(fixture_data,exploration_plan):
    request,_=fixture_data;profile=inspect_dataset(LoaderRegistry().load(request.dataset,42));registry=CapabilityRegistry(RuntimeConfig())
    t=task('generation','project2_generation','tabular_vae',fitting_seconds=30.)
    exploration_plan.tasks=[t]
    with pytest.raises(ValueError,match='leave time'):validate_plan(exploration_plan,registry,profile,request)
    t.parameters.fitting_seconds=3.;t.decision_owner='specialist'
    with pytest.raises(ValueError,match='native_auto'):validate_plan(exploration_plan,registry,profile,request)


def test_gpu_validation(fixture_data,exploration_plan):
    request,_=fixture_data;profile=inspect_dataset(LoaderRegistry().load(request.dataset,42));registry=CapabilityRegistry(RuntimeConfig())
    t=task('wrong_gpu','project1_eda','pca');t.resources.gpu_count=1;request.resources.gpu_count=1
    exploration_plan.tasks=[t]
    with pytest.raises(ValueError,match='Only neural'):validate_plan(exploration_plan,registry,profile,request)


def test_current_allocation_limits(monkeypatch):
    from project4.contracts import Resources
    from project4.runtime import validate_allocation
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','1')
    with pytest.raises(ValueError,match='CPUs'):validate_allocation(Resources(cpus=2))
    monkeypatch.setenv('SLURM_MEM_PER_NODE','128')
    with pytest.raises(ValueError,match='RAM'):validate_allocation(Resources())


def test_git_metadata_is_protected():
    with pytest.raises(ValueError,match='Git metadata'):RuntimeConfig().output_path(PROJECT_ROOT/'.git/outputs')
