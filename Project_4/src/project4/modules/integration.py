"""Training-only ridge-regularized linear CCA on bounded paired numerical views."""
from pathlib import Path
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from ..io import save_json,artifact
from .common import features,save_features
from .preprocessing import modality_frames
from ..adapters.project2 import native_metrics


def execute(task,data,directory,parents,seed,runtime):
    names=task.input_modalities
    if len(names)!=2:raise ValueError('CCA requires exactly two aligned numerical views')
    train=[];valid=[];scalers=[]
    for name in names:
        if parents:
            selected=task.model_copy(deep=True);selected.parameters.input_artifact=name
            a,b=features(selected,data,parents)
        else:a,b,_=modality_frames(data,name)
        if a.shape[1]>512:raise ValueError('CCA supports at most 512 bounded features per view; reduce counts first')
        if not np.isfinite(a.to_numpy(dtype=float)).all() or not np.isfinite(b.to_numpy(dtype=float)).all():raise ValueError('CCA inputs must be finite')
        scale=StandardScaler().fit(a);train.append(scale.transform(a));valid.append(scale.transform(b));scalers.append(scale)
    n=len(train[0]);k=task.parameters.n_components
    if k>min(train[0].shape[1],train[1].shape[1],n-1):raise ValueError('CCA dimensions exceed training rank')
    ridge=task.parameters.cca_regularization
    cov=[x.T@x/(n-1)+ridge*np.eye(x.shape[1]) for x in train]
    def inverse_root(c):
        values,vectors=np.linalg.eigh(c);return (vectors/np.sqrt(values))@vectors.T
    left,right=map(inverse_root,cov);u,s,v=np.linalg.svd(left@(train[0].T@train[1]/(n-1))@right,full_matrices=False)
    maps=[left@u[:,:k],right@v.T[:,:k]]
    transformed={split:[x@w for x,w in zip(values,maps)] for split,values in [('train',train),('validation',valid)]}
    ids={s:np.asarray(data.splits.index[data.splits.eq(s)],dtype=str) for s in transformed}
    branches={s+'_'+name:z.astype(np.float32) for s,values in transformed.items() for name,z in zip(names,values)}
    output=save_features(directory,np.concatenate(transformed['train'],axis=1).astype(np.float32),np.concatenate(transformed['validation'],axis=1).astype(np.float32),ids['train'],ids['validation'],**branches)
    state=directory/'cca_state.npz';np.savez_compressed(state,first_mean=scalers[0].mean_,second_mean=scalers[1].mean_,first_scale=scalers[0].scale_,second_scale=scalers[1].scale_,first_map=maps[0],second_map=maps[1],train_ids=ids['train'])
    sys.path.insert(0,str(Path(runtime.project3_root)/'src'))
    from project3.evaluation import retrieval_metrics
    groups=data.metadata.loc[ids['validation'],data.spec.group_column].astype(str).to_numpy() if data.spec.group_column else ids['validation']
    measured=retrieval_metrics(*transformed['validation'],groups)
    path=directory/'cca_evaluation.json';save_json(path,{'method':'ridge_regularized_cca','regularization':ridge,'components':k,'fit_split':'train','retrieval':measured})
    return native_metrics(measured,len(ids['validation'])),[output,artifact(state,'integration_model','train'),artifact(path,'integration_evaluation','validation')],[
        'CCA fits feature scaling and regularized covariance projections on training pairs only; validation is transformed without refitting.',
        'Cross-modal correlation/retrieval assesses shared correspondence, not independent biological validity or complementary-information preservation.']
