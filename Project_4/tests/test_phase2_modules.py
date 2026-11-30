import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from project4.contracts import ExecutionResult,ScientificProvenance,TaskSpec,ModalitySpec
from project4.loading import LoaderRegistry
from project4.modules import preprocessing,classification,regression,clustering,statistics


def task(name,module,method,modalities=None,parents=None,**parameters):
    return TaskSpec(task_id=name,module_id=module,depends_on=parents or [],input_modalities=modalities or ['table'],
        decision_owner='central',rationale='Small synthetic integration check with explicit populations.',
        parameters={'method':method,**parameters},resources={'wall_seconds':30,'memory_mb':512})


def result(t,output):
    metrics,artifacts,warnings=output
    return ExecutionResult(task_id=t.task_id,module_id=t.module_id,status='succeeded',metrics=metrics,artifacts=artifacts,warnings=warnings,
        provenance=ScientificProvenance(mode='fresh_fit',fit_split='train'))


def prepare(data,tmp_path):
    directory=tmp_path/'prepare';directory.mkdir()
    t=task('prepare','preprocessing','mixed_standard')
    return result(t,preprocessing.execute(t,data,directory,[],42))


@pytest.mark.parametrize('method',['logistic_regression','random_forest'])
def test_multiclass_prediction(fixture_data,tmp_path,method):
    request,path=fixture_data;table=pd.read_csv(path);table['multiclass']=[f'c{i%3}' for i in range(len(table))];table.to_csv(path,index=False)
    request.dataset.target.kind='multiclass';request.dataset.target.columns=['multiclass']
    data=LoaderRegistry().load(request.dataset,42);parent=prepare(data,tmp_path)
    output=tmp_path/'classify';output.mkdir()
    t=task('classify','classification',method,n_estimators=10)
    measured,artifacts,warnings=classification.execute(t,data,output,[parent],42)
    with np.load(output/'validation_predictions.npz',allow_pickle=False) as a:
        assert a['probabilities'].shape==(12,3)
        assert np.allclose(a['probabilities'].sum(1),1)
    assert {'accuracy','balanced_accuracy','macro_auroc','macro_auprc','macro_f1'}<={m.name for m in measured}
    assert json.loads((output/'confusion_matrices.json').read_text())['matrix']


@pytest.mark.parametrize('method',['linear','ridge','random_forest','mean_baseline'])
def test_regression_with_baseline(fixture_data,tmp_path,method):
    request,path=fixture_data;table=pd.read_csv(path);table['outcome']=table.x2*2+table.x3;table.to_csv(path,index=False)
    request.dataset.target.kind='continuous';request.dataset.target.columns=['outcome']
    data=LoaderRegistry().load(request.dataset,42);parent=prepare(data,tmp_path)
    output=tmp_path/'regress';output.mkdir();t=task('regress','regression',method,n_estimators=10)
    measured,artifacts,warnings=regression.execute(t,data,output,[parent],42)
    assert len(measured)==6 and all(m.split=='validation' for m in measured)
    with np.load(output/'validation_predictions.npz',allow_pickle=False) as a: assert len(a['predictions'])==12


@pytest.mark.parametrize('method',['kmeans','agglomerative','dbscan'])
def test_clustering_assignment_contract(fixture_data,tmp_path,method):
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42);parent=prepare(data,tmp_path)
    output=tmp_path/'cluster';output.mkdir();t=task('cluster','clustering',method,eps=.001)
    measured,artifacts,warnings=clustering.execute(t,data,output,[parent],42)
    summary=json.loads((output/'cluster_summary.json').read_text())
    assert summary['native_out_of_sample_assignment']==(method=='kmeans')
    if method=='dbscan': assert summary['noise_points']==28 and measured[0].value is None


def test_mixed_preprocessing_and_predictive_reduction(fixture_data,tmp_path):
    request,path=fixture_data;table=pd.read_csv(path);table['category']=['a' if i%2 else 'b' for i in range(len(table))];table.loc[29,'category']='unseen';table.to_csv(path,index=False)
    request.dataset.modalities[0].feature_columns.append('category')
    data=LoaderRegistry().load(request.dataset,42);out=tmp_path/'mixed';out.mkdir()
    t=task('mixed','preprocessing','mixed_standard',reduction='pca',n_components=2,add_indicators=True)
    measured,artifacts,warnings=preprocessing.execute(t,data,out,[],42)
    state=json.loads((out/'preprocessing_state.json').read_text())
    assert 'unseen' not in state['categorical']['categories'][0]
    with np.load(out/'processed.npz',allow_pickle=False) as a: assert a['train_X'].shape==(28,2) and a['validation_X'].shape==(12,2)


def test_statistics_and_group_bootstrap(fixture_data,tmp_path):
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42)
    for method in ['descriptive','correlation','group_comparison']:
        out=tmp_path/method;out.mkdir()
        t=task(method,'statistics',method,variable='table:x2',comparison_variable='batch',test='paired_t')
        measured,artifacts,warnings=statistics.execute(t,data,out,[],42)
        assert (out/'statistics.json').exists()
    adjusted=statistics.bh_adjust([.01,.04,.2])
    assert np.allclose(adjusted,[.03,.06,.2])
    mean,low,high,n=statistics.bootstrap_mean([0,0,10],['a','a','b'],100,42)
    assert mean==5 and n==2 and low<=mean<=high


def test_sparse_and_timeseries_inspection(fixture_data,tmp_path):
    from scipy import sparse
    from project4.inspection import inspect_dataset
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42)
    ids=tmp_path/'ids.csv';pd.DataFrame({'sample_id':data.metadata.index}).to_csv(ids,index=False)
    arrays=tmp_path/'sparse.npz';sparse.save_npz(arrays,sparse.eye(40,6,format='csr'))
    request.dataset.modalities=[ModalitySpec(name='omics',kind='numerical',format='sparse_npz',path=str(arrays),ids_path=str(ids))]
    limited=LoaderRegistry().load(request.dataset,42,inspection_limit=8);profile=inspect_dataset(limited)
    assert profile.modalities[0].sample_count==40 and profile.modalities[0].inspected_rows==8
    assert not profile.modalities[0].inspection_exact and profile.modalities[0].sparsity>0
    waves=tmp_path/'waves.npy';np.save(waves,np.ones((40,10,2),dtype='float32'))
    request.dataset.modalities=[ModalitySpec(name='wave',kind='time_series',format='npy',path=str(waves),ids_path=str(ids))]
    profile=inspect_dataset(LoaderRegistry().load(request.dataset,42,inspection_limit=8))
    assert profile.modalities[0].original_shape==[40,10,2] and profile.modalities[0].feature_count==20


def test_text_image_loading_and_train_fitted_views(fixture_data,tmp_path):
    from PIL import Image
    request,path=fixture_data;table=pd.read_csv(path)
    manifest=tmp_path/'views.csv'
    paths=[]
    for i in range(len(table)):
        image=tmp_path/f'image{i}.png';Image.fromarray(np.full((16,16,3),i,dtype='uint8')).save(image);paths.append(image.name)
    pd.DataFrame({'sample_id':table.sample_id,'image_path':paths,'caption':['training words' if i<28 else 'validation_only_token' for i in range(40)]}).to_csv(manifest,index=False)
    request.dataset.modalities=[ModalitySpec(name='image',kind='image',format='image_manifest',path=str(manifest),feature_columns=['image_path']),
        ModalitySpec(name='text',kind='text',format='text_csv',path=str(manifest),feature_columns=['caption'])]
    data=LoaderRegistry().load(request.dataset,42)
    out=tmp_path/'views';out.mkdir();t=task('views','preprocessing','mixed_standard',modalities=['image','text'])
    measured,artifacts,warnings=preprocessing.execute(t,data,out,[],42)
    state=json.loads((out/'preprocessing_state.json').read_text())
    assert 'validation_only_token' not in state['modality_preprocessing']['text']['vocabulary']
    with np.load(out/'processed.npz',allow_pickle=False) as a: assert a['train_X'].shape[1]==194


def test_exploratory_artifact_cannot_feed_prediction(fixture_data,tmp_path):
    from project4.modules.common import features
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42);parent=prepare(data,tmp_path)
    next(a for a in parent.artifacts if a.kind=='processed_features').fit_scope='exploratory'
    with pytest.raises(ValueError,match='Exploratory representation'):
        features(task('predict','classification','logistic_regression'),data,[parent])


def test_prediction_comparison_rejects_misaligned_ids(fixture_data,tmp_path):
    request,_=fixture_data;data=LoaderRegistry().load(request.dataset,42);parent=prepare(data,tmp_path);results=[]
    for name in ['first','second']:
        out=tmp_path/name;out.mkdir();t=task(name,'classification','logistic_regression')
        results.append(result(t,classification.execute(t,data,out,[parent],42)))
    item=next(a for a in results[1].artifacts if a.kind=='predictions')
    with np.load(item.path,allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
    arrays['ids']=arrays['ids'][::-1];np.savez_compressed(item.path,**arrays)
    from project4.io import file_hash
    item.sha256=file_hash(item.path)
    out=tmp_path/'compare';out.mkdir()
    with pytest.raises(ValueError,match='populations'):
        statistics.execute(task('compare','statistics','prediction_comparison'),data,out,results,42)


def test_random_forest_multilabel_constant_label(fixture_data,tmp_path):
    request,_=fixture_data;request.dataset.target.kind='multilabel';request.dataset.target.columns=['y','constant']
    data=LoaderRegistry().load(request.dataset,42);parent=prepare(data,tmp_path);out=tmp_path/'rf';out.mkdir()
    measured,artifacts,warnings=classification.execute(task('rf','classification','random_forest',n_estimators=10),data,out,[parent],42)
    assert next(m for m in measured if m.name=='constant/auroc').value is None
    assert next(m for m in measured if m.name=='constant/balanced_accuracy').value is None
    assert any('constant' in w for w in warnings)


def test_optional_h5ad_loader(fixture_data,tmp_path):
    anndata=pytest.importorskip('anndata',reason='Optional anndata dependency unavailable; H5AD execution deferred')
    request,path=fixture_data;table=pd.read_csv(path)
    adata=anndata.AnnData(np.ones((40,3)),obs=pd.DataFrame(index=table.sample_id))
    adata.var_names=['a','b','c'];array=tmp_path/'matrix.h5ad';adata.write_h5ad(array)
    request.dataset.modalities=[ModalitySpec(name='omics',kind='numerical',format='h5ad',path=str(array))]
    data=LoaderRegistry().load(request.dataset,42,inspection_limit=8)
    assert data.features['omics'].shape==(8,3)


def test_multiline_csv_inspection_and_sealed_outcomes(fixture_data):
    request,path=fixture_data;table=pd.read_csv(path)
    table['caption']=['line one\nline two']*len(table)
    table.loc[36:,'split']='test';table['y']=table.y.astype(object);table.loc[36:,'y']='SEALED'
    table.to_csv(path,index=False)
    data=LoaderRegistry().load(request.dataset,42,inspection_limit=8)
    assert len(data.features['table'])==8 and len(data.targets)==36
    assert data.targets.y.dtype.kind in 'iu' and data.features['table'].index.tolist()==[f's{i:02}' for i in range(8)]
