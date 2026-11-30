"""Sparse count identity, training-only fitting, memory guards and planning integration."""
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from project4.contracts import AnalysisRequest,AnalysisPlan,CountTransform
from project4.loading import LoaderRegistry
from project4.inspection import inspect_dataset
from project4.runtime import RuntimeConfig
from project4.registry import CapabilityRegistry,validate_plan


@pytest.fixture
def count_request(tmp_path):
    rng=np.random.default_rng(42);values=rng.poisson(1.,size=(25,100)).astype(np.float32)
    ids=[f'cell{i}' for i in range(25)];x=sparse.csr_matrix(values)
    string=h5py.string_dtype('utf-8');path=tmp_path/'counts.h5'
    with h5py.File(path,'w') as f:
        m=f.create_group('matrix')
        for k,v in dict(data=x.data,indices=x.indices,indptr=x.indptr,shape=[100,25]).items():m.create_dataset(k,data=v)
        m.create_dataset('barcodes',data=np.array(ids,dtype=object),dtype=string)
        feats=m.create_group('features')
        for k,v in dict(id=[f'feature{i}' for i in range(100)],name=[f'gene{i}' for i in range(40)]+[f'chr1:{i}-{i+10}' for i in range(60)],feature_type=['Gene Expression']*40+['Peaks']*60).items():
            feats.create_dataset(k,data=np.array(v,dtype=object),dtype=string)
    cohort=ids[1:][::-1];splits=['train']*16+['validation']*7+['test']
    pd.DataFrame({'sample_id':cohort,'split':splits}).to_csv(tmp_path/'metadata.csv',index=False)
    pd.DataFrame({'sample_id':cohort}).to_csv(tmp_path/'ids.csv',index=False)
    np.save(tmp_path/'prepared.npy',rng.normal(size=(24,4)).astype(np.float32))
    modalities=[dict(name=assay+'_counts',kind='numerical',stage='raw',format='tenx_counts',path=str(path),ids_path=str(tmp_path/'ids.csv'),
                     count_assay=assay,representation_group=assay) for assay in ['rna','atac']]
    modalities.append(dict(name='rna',kind='numerical',stage='preprocessed',format='npy',path=str(tmp_path/'prepared.npy'),ids_path=str(tmp_path/'ids.csv'),representation_group='rna',preprocessing_history='Previously training-fitted coordinates'))
    return AnalysisRequest.model_validate(dict(dataset=dict(dataset_id='counts_test',metadata_path=str(tmp_path/'metadata.csv'),split_column='split',modalities=modalities),
        scientific_objective='Evaluate paired modalities with explicit input choices.',output_root=str(tmp_path/'runs'),resources=dict(cpus=2,memory_mb=8192,wall_seconds=600)))


def transform(name='rna_counts',**kw):
    return CountTransform(modality=name,normalization='library_log1p' if name=='rna_counts' else 'tfidf',feature_selection='variance',n_features=20,reduction='svd',n_components=3,**kw)


def task(name='prep',module='preprocessing',method='sparse_counts',parents=None,names=None,options=None):
    return dict(task_id=name,module_id=module,depends_on=parents or [],input_modalities=names or ['rna_counts','atac_counts'],decision_owner='central',
        rationale='Select original counts for explicit sparse transformations.',parameters=dict(method=method,count_transforms=options if options is not None else [transform().model_dump(),transform('atac_counts').model_dump()]),
        resources=dict(cpus=2,memory_mb=8192,wall_seconds=100))


def plan(tasks):
    return AnalysisPlan.model_validate(dict(objective_interpretation='Choose input representations explicitly.',analytical_challenges=[],method_justification='Exercise supported count preprocessing.',objective_coverage='Verify count contracts.',limitations=[],tasks=tasks))


def test_sparse_reference_reorders_cells_and_protects_test(count_request):
    data=LoaderRegistry().load(count_request.dataset,42,inspection_limit=5);ref=data.counts['rna_counts']
    actual=ref.read(['cell24','cell3'])
    assert sparse.isspmatrix_csr(actual) and actual.shape==(2,40)
    with h5py.File(ref.path,'r') as f:
        m=f['matrix'];full=sparse.csr_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=(25,100))
    np.testing.assert_array_equal(actual.toarray(),full[[24,3],:40].toarray())
    assert ref.sparse_upper_bound(['cell24','cell3'])>=actual.data.nbytes+actual.indices.nbytes+actual.indptr.nbytes
    with pytest.raises(ValueError,match='permitted'):ref.read(['cell1'])
    with pytest.raises(ValueError,match='permitted'):ref.read(['cell0'])
    with pytest.raises(ValueError,match='prohibited'):data.matrix(['rna_counts'],'train')


@pytest.mark.parametrize('assay,norm,selection,reduction',[('rna','library_log1p','dispersion','pca'),('rna','none','variance','none'),
    ('atac','tfidf','detection','svd'),('atac','binary','none','svd'),('atac','none','variance','svd')])
def test_count_transforms_fit_only_training_under_validation_changes(count_request,assay,norm,selection,reduction):
    from project4.modules.sparse_counts import transform_counts
    data=LoaderRegistry().load(count_request.dataset,42);ref=data.counts[assay+'_counts']
    ids=list(data.splits.index[data.splits.eq('train')])+list(data.splits.index[data.splits.eq('validation')]);n=16
    opt=CountTransform(modality=assay+'_counts',normalization=norm,feature_selection=selection,reduction=reduction,n_features=20,n_components=3,min_cells=1)
    before,state,detail,_=transform_counts(ref,ids,n,opt,42)
    with h5py.File(ref.path,'r+') as f:
        m=f['matrix'];start,stop=m['indptr'][2:4];m['data'][int(start):int(stop)]=10000
    after,new,_,_=transform_counts(ref,ids,n,opt,42)
    np.testing.assert_allclose(before[:n],after[:n],atol=1e-6)
    assert set(state)==set(new)
    for key in state:np.testing.assert_array_equal(state[key],new[key])
    assert detail['fit_split']=='train'


def test_full_width_counts_never_densified_and_pca_guard():
    from types import SimpleNamespace
    from project4.modules.sparse_counts import transform_counts
    width=12001;x=sparse.csr_matrix(np.arange(20,dtype=np.float32)[:,None]*np.ones((1,width),dtype=np.float32))
    reference=SimpleNamespace(read=lambda ids:x,columns=np.arange(width),feature_names=np.array([f'g{i}' for i in range(width)]),feature_ids=np.array([f'id{i}' for i in range(width)]))
    original=sparse.csr_matrix.toarray
    def bounded(self,*args,**kwargs):
        assert self.shape[1]<=5000,'Full-width matrix was densified'
        return original(self,*args,**kwargs)
    from unittest.mock import patch
    opt=CountTransform(modality='rna',normalization='none',feature_selection='none',min_cells=1,reduction='svd',n_components=2)
    with patch.object(sparse.csr_matrix,'toarray',bounded):
        values,*_=transform_counts(reference,[str(i) for i in range(20)],16,opt,42)
        assert values.shape==(20,2)
        opt.reduction='pca'
        with pytest.raises(ValueError,match='<=5000'):transform_counts(reference,[str(i) for i in range(20)],16,opt,42)


def test_plan_allows_count_preprocessing_parent_and_rejects_unsafe_routes(count_request):
    data=LoaderRegistry().load(count_request.dataset,42);profile=inspect_dataset(data);registry=CapabilityRegistry(RuntimeConfig())
    prep=task();learn=task('learn','project3_representation','contrastive',['prep'],options=[])
    validate_plan(plan([prep,learn]),registry,profile,count_request)
    branch=task('rna_cluster','clustering','kmeans',['prep'],options=[])
    branch['parameters']['input_artifact']='rna_counts'
    validate_plan(plan([prep,branch]),registry,profile,count_request)
    learn['depends_on']=[]
    with pytest.raises(ValueError,match='sparse_counts'):validate_plan(plan([learn]),registry,profile,count_request)
    bad=task(names=['rna_counts','rna'],options=[transform().model_dump()])
    with pytest.raises(ValueError,match='one input representation'):validate_plan(plan([bad]),registry,profile,count_request)
    bad=task();bad['parameters']['count_transforms'][1]['reduction']='pca';bad['parameters']['count_transforms'][1]['feature_selection']='none'
    # Synthetic width is small, so test the actual profile boundary explicitly.
    profile.modalities[1].feature_count=111743
    with pytest.raises(ValueError,match='bounded feature selection'):validate_plan(plan([bad]),registry,profile,count_request)


def test_sparse_branch_export_alignment_and_mixed_precomputed_input(count_request,tmp_path):
    from project4.modules.sparse_counts import execute
    from project4.contracts import TaskSpec
    data=LoaderRegistry().load(count_request.dataset,42)
    t=TaskSpec.model_validate(task(names=['rna','atac_counts'],options=[transform('atac_counts').model_dump()]))
    measured,artifacts,_=execute(t,data,tmp_path,[],42)
    output=next(a for a in artifacts if a.kind=='processed_features')
    with np.load(output.path,allow_pickle=False) as saved:
        assert saved['train_X'].shape==(16,7) and saved['validation_X'].shape==(7,7)
        assert saved['train_atac_counts'].shape==(16,3)
        np.testing.assert_array_equal(saved['train_rna'],data.features['rna'].loc[data.splits.eq('train')].to_numpy())
        assert saved['train_ids'].tolist()==data.splits.index[data.splits.eq('train')].tolist()
    from project4.modules.common import features
    from project4.contracts import ExecutionResult,ScientificProvenance
    parent=ExecutionResult(task_id='prep',module_id='preprocessing',status='succeeded',artifacts=[output],provenance=ScientificProvenance(mode='fresh_transform'))
    t.parameters.input_artifact='atac_counts'
    a,b=features(t,data,[parent]);assert a.shape==(16,3) and b.shape==(7,3)


def test_report_discloses_actual_selected_sources_and_workflow(count_request,tmp_path):
    from project4.reporting import write_report
    from project4.contracts import ExecutionResult,ScientificProvenance
    data=LoaderRegistry().load(count_request.dataset,42);p=plan([task()])
    result=ExecutionResult(task_id='prep',module_id='preprocessing',status='succeeded',provenance=ScientificProvenance(mode='fresh_transform'))
    write_report(tmp_path,count_request,inspect_dataset(data),p,[result],'offline_fixture')
    selected=json.loads((tmp_path/'input_representation_choices.json').read_text())
    assert selected['planner_source']=='offline_fixture'
    assert [m['name'] for m in selected['choices'][0]['inputs']]==['rna_counts','atac_counts']
    assert selected['choices'][0]['count_transforms'][1]['normalization']=='tfidf'
    report=(tmp_path/'report.md').read_text()
    assert 'Input representation decisions' in report and 'not observed live Planner decisions' in report and 'reduction svd' in report


def test_unreduced_output_memory_guard_precedes_dense_allocation(count_request,monkeypatch):
    from project4.modules.sparse_counts import transform_counts
    data=LoaderRegistry().load(count_request.dataset,42);ref=data.counts['rna_counts']
    ids=list(data.splits.index[data.splits.ne('test')])
    opt=CountTransform(modality='rna_counts',normalization='none',feature_selection='variance',n_features=20,reduction='none')
    def no_dense(*args,**kwargs):raise AssertionError('Allocated dense output before checking allowance')
    monkeypatch.setattr(sparse.csr_matrix,'toarray',no_dense)
    with pytest.raises(ValueError,match='before dense allocation'):transform_counts(ref,ids,16,opt,42,max_output_bytes=1)
