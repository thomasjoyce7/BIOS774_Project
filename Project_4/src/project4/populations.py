"""Common training-fitted population transforms and fixed-cluster diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd
from .io import artifact,save_json
from .modules.common import checked


def frozen_transform(state,frame):
    parts=[]
    if state.get('numeric'):
        z=state['imputer'].transform(frame[state['numeric']])
        if state['normalization']=='standard':z=state['scaler'].transform(z)
        parts.append(z)
    if state.get('categorical'):
        x=frame[state['categorical']].astype(object).where(frame[state['categorical']].notna(),np.nan)
        parts.append(state['encode'].transform(state['fill'].transform(x).astype(str)))
    x=np.concatenate(parts,axis=1)
    for key in ['normalizer','selector','reducer']:
        if key in state:x=state[key].transform(x)
    return x


def save_projection(directory,model,train,train_ids,comparison):
    import joblib
    payload={'train':model.transform(train),'train_ids':np.asarray(train_ids,dtype=str)}
    for name in ['validation','synthetic']:
        if name+'_X' in comparison:
            payload[name]=model.transform(comparison[name+'_X']);payload[name+'_ids']=comparison[name+'_ids']
    path=directory/'common_projection.npz';np.savez_compressed(path,**payload)
    joblib.dump(model,directory/'fitted_projection.joblib')
    items=[artifact(path,'common_projection','train_validation_synthetic'),artifact(directory/'fitted_projection.joblib','frozen_projection','train')]
    for item in items:item.fit_scope='train_only'
    return tuple(items)


def cluster_comparison(model,archive,directory,records=None):
    """The caller fits once on real train; every other population is predict-only."""
    from .contracts import Metric
    import matplotlib.pyplot as plt
    labels={p:model.predict(archive[p]) for p in ['train','validation','synthetic'] if p in archive}
    rows={};metrics=[];fig,ax=plt.subplots(figsize=(7,3.5));k=len(model.cluster_centers_)
    reference=np.bincount(labels['train'],minlength=k)/len(labels['train'])
    for i,(name,y) in enumerate(labels.items()):
        proportions=np.bincount(y,minlength=k)/len(y);rows[name]={'n':len(y),'counts':np.bincount(y,minlength=k).tolist(),'proportions':proportions.tolist(),'allocation_total_variation_vs_train':float(.5*abs(proportions-reference).sum())}
        ax.bar(np.arange(k)+(i-1)*.25,proportions,width=.25,label=name)
        if name!='train':metrics.append(Metric(name=name+'_allocation_total_variation',value=rows[name]['allocation_total_variation_vs_train'],n=len(y),split=name,unit='fraction',definition='Fixed real-training KMeans centers; half L1 allocation difference. No fit on validation/synthetic records.'))
    if 'synthetic' in labels and 'validation' in labels:
        value=.5*np.abs(np.asarray(rows['synthetic']['proportions'])-np.asarray(rows['validation']['proportions'])).sum()
        metrics.append(Metric(name='synthetic_vs_validation_allocation_total_variation',value=float(value),n=len(labels['validation']),split='validation',unit='fraction',definition='Fixed training centers; generated versus held-out real cluster proportions; n is real validation, generated count separately recorded.'))
    ax.set(xlabel='Fixed training cluster',ylabel='Population fraction');ax.legend();fig.tight_layout();fig.savefig(directory/'population_allocations.png');plt.close(fig)
    np.savez_compressed(directory/'population_assignments.npz',**{p+'_labels':v for p,v in labels.items()},**{p+'_ids':archive[p+'_ids'] for p in labels})
    if records is not None:
        frame=pd.read_csv(checked(records),keep_default_na=False,na_values=['']);details={}
        for population,y in labels.items():
            selected=frame.loc[frame.population.eq(population)].copy()
            if selected.analysis_id.astype(str).tolist()!=archive[population+'_ids'].astype(str).tolist():raise ValueError('Population-record/assignment IDs differ')
            selected['cluster']=y
            columns=[c for c in selected if c not in ['population','analysis_id','cluster']]
            details[population]={}
            for cluster,group in selected.groupby('cluster'):
                details[population][str(cluster)]={c:({'mean':float(group[c].mean()) if group[c].notna().any() else None,'n_observed':int(group[c].notna().sum())} if pd.api.types.is_numeric_dtype(group[c]) else {'counts':{str(a):int(b) for a,b in group[c].value_counts(dropna=False).items()}}) for c in columns}
        rows['within_cluster_feature_distributions']=details
    save_json(directory/'population_comparison.json',{'fit_scope':'real_train_only','populations':rows,'limitations':'Allocation and within-cluster distributions are descriptive on repeated small populations, not validated patient phenotypes.'})
    return metrics,[artifact(directory/'population_comparison.json','population_comparison','train_validation_synthetic'),artifact(directory/'population_assignments.npz','population_assignments','train_validation_synthetic'),artifact(directory/'population_allocations.png','visualization','train_validation_synthetic')]
