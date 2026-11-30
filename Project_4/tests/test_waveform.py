"""Waveform identity, leakage, streaming and executable-plan safety regressions."""
import json
import numpy as np
import pandas as pd
import pytest
from project4.contracts import AnalysisRequest,AnalysisPlan,ModalitySpec
from project4.loading import LoaderRegistry
from project4.inspection import inspect_dataset
from project4.registry import CapabilityRegistry,validate_plan
from project4.runtime import RuntimeConfig


@pytest.fixture
def waveform_request(tmp_path):
    source=['extra','test','d','b','c','a']
    values=np.zeros((6,1000,12),dtype=np.float32)
    for i in range(6):values[i]=i+np.linspace(0,1,1000)[:,None]+np.arange(12)[None,:]
    values[1]=np.nan  # Protected test waveforms must never be touched.
    np.save(tmp_path/'waves.npy',values)
    pd.DataFrame({'sample_id':source}).to_csv(tmp_path/'source_ids.csv',index=False)
    ids=['a','b','c','d','test']
    pd.DataFrame({'sample_id':ids,'patient':['p1','p2','p3','p4','p5'],
                  'split':['train','train','train','validation','test'],
                  'outcome':['1','0','1','0','forbidden_test_text']}).to_csv(tmp_path/'meta.csv',index=False)
    pd.DataFrame({'sample_id':ids}).to_csv(tmp_path/'ids.csv',index=False)
    np.save(tmp_path/'demo.npy',np.arange(10,dtype=np.float32).reshape(5,2))
    return AnalysisRequest.model_validate(dict(dataset=dict(dataset_id='raw_fixture',metadata_path=str(tmp_path/'meta.csv'),
        split_column='split',group_column='patient',target=dict(kind='binary',columns=['outcome']),
        modalities=[dict(name='wave',kind='time_series',format='waveform_npy',path=str(tmp_path/'waves.npy'),ids_path=str(tmp_path/'source_ids.csv'),
                        sampling_frequency=100,lead_names=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']),
                    dict(name='demo',kind='numerical',format='npy',path=str(tmp_path/'demo.npy'),ids_path=str(tmp_path/'ids.csv'))]),
        scientific_objective='Verify raw waveform integration.',output_root=str(tmp_path/'run'),resources=dict(cpus=2,memory_mb=8192,wall_seconds=600)))


def task(name='fit',method='supervised_fusion',names=None,parents=None):
    return dict(task_id=name,module_id='project3_representation',input_modalities=names or ['wave','demo'],depends_on=parents or [],
        decision_owner='central',rationale='Exercise supported raw ECG numerical fitting.',
        parameters=dict(method=method,objective='classification',n_components=8,epochs=1,batch_size=32,fitting_seconds=10),
        resources=dict(cpus=2,memory_mb=4096,wall_seconds=100))


def plan(tasks):
    return AnalysisPlan.model_validate(dict(objective_interpretation='Raw waveform test plan.',analytical_challenges=[],
        method_justification='Test supported waveform contracts.',objective_coverage='Verify selected methods.',limitations=[],tasks=tasks))


def test_reference_joins_subset_by_id_and_rejects_test_access(waveform_request):
    data=LoaderRegistry().load(waveform_request.dataset,42)
    ref=data.waveforms['wave']
    assert isinstance(ref.values,np.memmap)
    assert ref.read(['a','b']).shape==(2,1000,12)
    np.testing.assert_array_equal(ref.read(['a'])[0],ref.values[5])
    assert data.targets.index.tolist()==['a','b','c','d']
    with pytest.raises(ValueError,match='permitted'):ref.read(['test'])
    with pytest.raises(ValueError,match='permitted'):ref.read(['extra'])
    with pytest.raises(ValueError,match='flattening'):data.matrix(['wave'],'train')


def test_training_normalization_ignores_validation_and_test(waveform_request):
    from project4.adapters.waveform import fit_lead_normalization,validate_waveforms
    data=LoaderRegistry().load(waveform_request.dataset,42);ref=data.waveforms['wave']
    mean,scale=fit_lead_normalization(ref,['a','b','c'],chunk_size=2)
    expected=np.asarray(ref.values[[5,3,4]],dtype=np.float64)
    np.testing.assert_allclose(mean,expected.mean(axis=(0,1)),rtol=1e-6)
    np.testing.assert_allclose(scale,expected.std(axis=(0,1)),rtol=1e-6)
    source=np.load(waveform_request.dataset.modalities[0].path,mmap_mode='r+')
    source[2]=1e6;source.flush()
    new_mean,new_scale=fit_lead_normalization(ref,['a','b','c'])
    np.testing.assert_array_equal(mean,new_mean);np.testing.assert_array_equal(scale,new_scale)
    source[2,999,11]=np.inf;source.flush()
    with pytest.raises(ValueError,match='Nonfinite validation'):validate_waveforms(ref,['d'])


def test_inspection_describes_raw_layout_and_streaming_memory(waveform_request):
    data=LoaderRegistry().load(waveform_request.dataset,42,inspection_limit=2)
    profile=inspect_dataset(data);m=profile.modalities[0]
    assert m.original_shape==[5,1000,12] and m.content_summary['sampling_frequency_hz']==100
    assert m.inspected_rows==2 and not m.inspection_exact
    assert m.feature_names==waveform_request.dataset.modalities[0].lead_names
    assert profile.estimated_dense_bytes<5*12000*8


def test_waveform_contract_rejects_wrong_frequency_leads_and_shape(waveform_request):
    spec=waveform_request.dataset.modalities[0].model_dump();spec['sampling_frequency']=500
    with pytest.raises(ValueError,match='100 Hz'):ModalitySpec.model_validate(spec)
    spec['sampling_frequency']=100;spec['lead_names']=spec['lead_names'][::-1]
    with pytest.raises(ValueError,match='12-lead'):ModalitySpec.model_validate(spec)
    np.save(waveform_request.dataset.modalities[0].path,np.zeros((6,12,1000),dtype=np.float32))
    with pytest.raises(ValueError,match='1000 x 12'):LoaderRegistry().load(waveform_request.dataset,42)


def test_waveform_methods_and_no_generic_flattening(waveform_request):
    data=LoaderRegistry().load(waveform_request.dataset,42);profile=inspect_dataset(data);registry=CapabilityRegistry(RuntimeConfig())
    cap=next(c for c in registry.compatible(profile,waveform_request) if c.module_id=='project3_representation')
    assert 'ecg_cnn' in cap.methods and 'waveform_npy' in cap.formats
    for method in ['supervised_fusion','contrastive','cross_prediction']:
        validate_plan(plan([task(method=method)]),registry,profile,waveform_request)
    validate_plan(plan([task(method='ecg_cnn',names=['wave'])]),registry,profile,waveform_request)
    bad=task();bad['module_id']='preprocessing';bad['parameters']['method']='median_standard'
    with pytest.raises(ValueError,match='CNN-only'):validate_plan(plan([bad]),registry,profile,waveform_request)
    bad=task();bad['parameters']['n_components']=2
    with pytest.raises(ValueError,match='n_components'):validate_plan(plan([bad]),registry,profile,waveform_request)
    bad=task(method='ecg_cnn')
    with pytest.raises(ValueError,match='exactly one raw'):validate_plan(plan([bad]),registry,profile,waveform_request)
    bad=task();bad['parameters']['objective']='retrieval'
    with pytest.raises(ValueError,match='classification objective'):validate_plan(plan([bad]),registry,profile,waveform_request)


def test_matched_independent_cnn_comparison_required(waveform_request):
    data=LoaderRegistry().load(waveform_request.dataset,42);profile=inspect_dataset(data);registry=CapabilityRegistry(RuntimeConfig())
    tasks=[task('fusion'),task('baseline','ecg_cnn',['wave'])]
    comparison=task('compare',names=['wave','demo'],parents=['fusion','baseline']);comparison['module_id']='statistics';comparison['parameters']['method']='prediction_comparison'
    validate_plan(plan(tasks+[comparison]),registry,profile,waveform_request)
    tasks[1]['parameters']['epochs']=2
    with pytest.raises(ValueError,match='matched neural epochs'):validate_plan(plan(tasks+[comparison]),registry,profile,waveform_request)


def test_learned_waveform_embeddings_can_feed_numeric_tasks(waveform_request,tmp_path):
    from project4.modules.common import save_features,features
    from project4.contracts import TaskSpec,ExecutionResult,ScientificProvenance
    data=LoaderRegistry().load(waveform_request.dataset,42)
    artifact=save_features(tmp_path,np.ones((3,8)),np.zeros((1,8)),['a','b','c'],['d'])
    parent=ExecutionResult(task_id='fit',module_id='project3_representation',status='succeeded',artifacts=[artifact],provenance=ScientificProvenance(mode='fresh_fit'))
    t=TaskSpec.model_validate(task('downstream',names=['wave','demo'],parents=['fit']))
    a,b=features(t,data,[parent]);assert a.shape==(3,8) and b.index.tolist()==['d']


def test_achieved_training_facts_are_addressable_reviewer_evidence(waveform_request):
    from project4.adapters.waveform import training_metrics
    from project4.contracts import ExecutionResult,ScientificProvenance
    from project4.reviewer import build_evidence
    facts=dict(epochs_completed=0,epochs_started=1,best_epoch=1,training_seconds=12.,train_observations=3,time_limit_reached=True)
    result=ExecutionResult(task_id='fit',module_id='project3_representation',status='succeeded',metrics=training_metrics(facts),provenance=ScientificProvenance(mode='fresh_fit'))
    data=LoaderRegistry().load(waveform_request.dataset,42)
    evidence=build_evidence(waveform_request,inspect_dataset(data),plan([task()]),[result],{},[])['evidence']
    measured={m['name']:m['value'] for key,m in evidence.items() if key.startswith('metric:')}
    assert measured['training/epochs_completed']==0 and measured['training/epochs_started']==1
    assert measured['training/time_limit_reached']==1


def test_preparation_rejects_previously_fitted_waveform_cache(tmp_path):
    import importlib.util
    from project4.runtime import PROJECT_ROOT
    spec=importlib.util.spec_from_file_location('waveform_preparation',PROJECT_ROOT/'scripts/data/prepare_waveform_option.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    metadata=dict(version='1.0.3',sampling_frequency=100,units='mV',normalization='none',transformations_fitted=[],
                  leads=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6'])
    (tmp_path/'dataset.json').write_text(json.dumps(metadata));(tmp_path/'COMPLETE.json').write_text('{"status":"PASS"}')
    module.validate_cache_metadata(tmp_path)
    metadata['transformations_fitted']=['population_scaling']
    (tmp_path/'dataset.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='no fitted transformations'):module.validate_cache_metadata(tmp_path)


def test_report_wraps_waveform_provenance_digest_without_losing_digits():
    from project4.reporting import plain
    digest='abcdef0123456789'*4
    rendered=plain('SHA256: '+digest+'; same initialization')
    assert digest not in rendered
    assert ' '.join([digest[i:i+16] for i in range(0,64,16)]) in rendered
