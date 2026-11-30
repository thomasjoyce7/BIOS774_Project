"""Contract checks run locally; neural fits require a real existing compute allocation."""
from pathlib import Path
import json
import os
import platform
import sys
import numpy as np
import pandas as pd
import pytest
from project4.runtime import RuntimeConfig,PROJECT_ROOT
from project4.loading import LoaderRegistry
from project4.orchestrator import run
from project4.contracts import AnalysisPlan
from project4.registry import CapabilityRegistry,validate_plan
from project4.inspection import inspect_dataset
from project4.adapters.project1 import execute_native
from test_phase2_modules import task


def legacy_paths():
    runtime=RuntimeConfig()
    for root in [runtime.project2_root,runtime.project3_root]:
        path=str(Path(root)/'src')
        if path not in sys.path:sys.path.insert(0,path)


def test_native_generic_plans_and_explicit_constraints():
    legacy_paths()
    from Project2.integration import plan_table
    from Project2.constraints import constrain,bounds_for
    from project3.integration import plan_numeric
    plan=plan_table({'age_at_admission':'continuous','kind':'categorical'},'synthetic_generation')
    assert plan.dataset=='generic' and bounds_for(plan)=={}
    legacy=plan.model_copy(deep=True);legacy.generation.constraints='nonnegative_age_los'
    frame=pd.DataFrame({'age_at_admission':[-3.,4.]})
    constrain(frame,bounds_for(plan));assert frame.iloc[0,0]==-3
    constrain(frame,bounds_for(legacy));assert frame.iloc[0,0]==0
    with pytest.raises(ValueError):plan_table({'x':'continuous'},'imputation',method='tabular_gan')
    for strategy in ['supervised_fusion','contrastive','cross_prediction']:
        selected=plan_numeric(['rna','atac'],'classification' if strategy=='supervised_fusion' else 'retrieval',strategy=strategy)
        assert selected.strategy==strategy and selected.encoders[0].architecture=='mlp'


@pytest.mark.parametrize('method',['pca','svd','sparse_pca','tsne','mds','lle','laplacian','diffusion'])
def test_project1_expanded_native_execution(fixture_data,tmp_path,method):
    # Each test uses its own source-module namespace so no TSNE shim leaks between calls.
    for name in list(sys.modules):
        if name=='src' or name.startswith('src.'):sys.modules.pop(name)
    request,path=fixture_data;table=pd.read_csv(path)
    values=np.random.default_rng(42).normal(size=(40,3))
    table[['x1','x2','x3']]=values;table.to_csv(path,index=False)
    data=LoaderRegistry().load(request.dataset,42);out=tmp_path/'native';out.mkdir()
    t=task('native','project1_eda',method)
    measured,artifacts,warnings=execute_native(t,data,out,[],RuntimeConfig(),42)
    assert any(a.kind=='representation' and a.fit_scope=='exploratory' for a in artifacts)
    with np.load(out/'representation.npz',allow_pickle=False) as a:assert a['X'].shape==(28,2)


def test_specialist_native_offline_owner(fixture_data,tmp_path):
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42);out=tmp_path/'auto';out.mkdir()
    t=task('auto','project1_eda','native_auto');t.decision_owner='specialist'
    measured,artifacts,warnings=execute_native(t,data,out,[],RuntimeConfig(),42)
    decision=json.loads((out/'specialist_decision.json').read_text())
    assert decision['source']=='deterministic' and not decision['live_llm']


def test_pipeline_and_eda_leakage_rejection(fixture_data,prediction_plan,exploration_plan):
    request,_=fixture_data;profile=inspect_dataset(LoaderRegistry().load(request.dataset,42));registry=CapabilityRegistry(RuntimeConfig())
    prediction_plan.tasks[0]=exploration_plan.tasks[0]
    prediction_plan.tasks[-1].depends_on=['explore']
    with pytest.raises(ValueError,match='preprocessing dependency'):validate_plan(prediction_plan,registry,profile,request)
    t=exploration_plan.tasks[0];t.parameters.pipeline=['pca','umap']
    if 'umap' not in registry.modules['project1_eda'].methods:
        with pytest.raises(ValueError,match='Unsupported pipeline'):validate_plan(exploration_plan,registry,profile,request)


@pytest.fixture
def compute():
    if 'login' in platform.node().lower() and not os.environ.get('SLURM_JOB_ID'):
        pytest.skip('Actual neural fitting deferred: no compute allocation; never fake SLURM_JOB_ID')
    pytest.importorskip('torch',reason='Optional neural worker dependency unavailable')
    legacy_paths()


@pytest.mark.compute
@pytest.mark.parametrize('method',['tabular_vae','tabular_gan'])
def test_project2_fresh_generation(compute,fixture_data,tmp_path,method):
    from Project2.integration import plan_table,run_table
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42)
    train=data.matrix(['table'],'train');valid=data.matrix(['table'],'validation')
    plan=plan_table({c:'continuous' for c in train},'synthetic_generation',method=method,epochs=1,seconds=5.)
    output=run_table(train,valid,{c:'continuous' for c in train},tmp_path/'generic',plan=plan)
    assert len(output['generated'])==32 and (tmp_path/'generic/model_checkpoint.pt').exists()


@pytest.mark.compute
def test_project2_imputation_to_classification_workflow(compute,fixture_data,prediction_plan):
    request,_=fixture_data
    impute=task('impute','project2_imputation','tabular_vae',epochs=1,fitting_seconds=5.)
    prediction_plan.tasks[0].depends_on=['impute'];prediction_plan.tasks.insert(0,impute)
    for t in prediction_plan.tasks:t.resources.wall_seconds=35
    directory=run(request,planner=lambda _:prediction_plan)
    assert json.loads((directory/'state.json').read_text())['status']=='succeeded'
    assert (directory/'tasks/impute/native/artificial_masks.npz').exists()


@pytest.mark.compute
@pytest.mark.parametrize('strategy',['supervised_fusion','contrastive','cross_prediction'])
def test_project3_fresh_representation_workflow(compute,fixture_data,exploration_plan,strategy,tmp_path):
    from project4.contracts import ModalitySpec
    request,path=fixture_data;table=pd.read_csv(path)
    ids=tmp_path/'ids.csv';table[['sample_id']].to_csv(ids,index=False)
    arrays=tmp_path/'paired.npy';np.save(arrays,table[['x2','x3']].to_numpy(dtype='float32'))
    request.dataset.modalities.append(ModalitySpec(name='paired',kind='numerical',format='npy',path=str(arrays),ids_path=str(ids)))
    t=task('learn','project3_representation',strategy,modalities=['table','paired'],epochs=1,fitting_seconds=5.,objective='classification' if strategy=='supervised_fusion' else 'retrieval')
    cluster=task('cluster','clustering','kmeans',modalities=['table','paired'],parents=['learn'])
    eda=task('view','project1_eda','pca',modalities=['table','paired'],parents=['learn'])
    exploration_plan.tasks=[t,cluster,eda]
    directory=run(request,planner=lambda _:exploration_plan)
    assert json.loads((directory/'state.json').read_text())['status']=='succeeded'
    assert (directory/'tasks/learn/native/checkpoint.pt').exists()
    if strategy != 'supervised_fusion':
        measured=json.loads((directory/'tasks/learn/native/evaluation.json').read_text())
        assert 'untrained_baseline' in measured and 'random_baseline' in measured
        assert (directory/'tasks/learn/native/validation_untrained_embeddings.npz').exists()
    with np.load(directory/'tasks/learn/processed.npz',allow_pickle=False) as a:assert len(a['validation_X'])==12


@pytest.mark.compute
@pytest.mark.parametrize('method',['conv_vae','gan'])
def test_project2_compatible_images(compute,fixture_data,tmp_path,method):
    from project4.contracts import ModalitySpec
    from project4.adapters.project2 import execute_native
    request,path=fixture_data;table=pd.read_csv(path)
    ids=tmp_path/'image_ids.csv';table[['sample_id']].to_csv(ids,index=False)
    images=tmp_path/'images.npy';np.save(images,np.random.default_rng(42).integers(0,256,(40,28,28,3),dtype='uint8'))
    request.dataset.modalities=[ModalitySpec(name='image',kind='image',format='npy',path=str(images),ids_path=str(ids))]
    data=LoaderRegistry().load(request.dataset,42);out=tmp_path/'image_fit';out.mkdir()
    t=task('image_fit','project2_images',method,modalities=['image'],epochs=1,fitting_seconds=5.,n_samples=8)
    measured,artifacts,warnings=execute_native(t,data,out,[],RuntimeConfig(),42)
    assert any(a.kind=='synthetic_samples' for a in artifacts) and (out/'native/model_checkpoint.pt').exists()


def test_compute_guard_without_fitting(fixture_data,tmp_path):
    if 'login' not in platform.node().lower() or os.environ.get('SLURM_JOB_ID'):pytest.skip('Login-node guard applies only outside allocations')
    legacy_paths()
    from Project2.integration import run_table
    from project3.integration import run_numeric
    with pytest.raises(RuntimeError,match='compute allocation'):run_table(None,None,None,tmp_path)
    with pytest.raises(RuntimeError,match='compute allocation'):run_numeric(None,None,None,None,None,tmp_path)
