"""Exploratory or train-fitted clustering with explicit assignment semantics."""
import numpy as np
from sklearn.cluster import KMeans,AgglomerativeClustering,DBSCAN
from sklearn.metrics import silhouette_score,davies_bouldin_score,adjusted_rand_score,normalized_mutual_info_score
from ..contracts import Metric
from ..io import artifact,save_json
from .common import checked,features


def execute(task,data,directory,parents,seed):
    explorations=[a for parent in parents for a in parent.artifacts if a.kind=='representation']
    common=[a for p in parents for a in p.artifacts if a.kind=='common_projection']
    common_values=None
    if len(common)>1:raise ValueError('Select one common fitted projection')
    if common and task.parameters.method=='kmeans':
        with np.load(checked(common[0]),allow_pickle=False) as archive:common_values={k:archive[k] for k in archive.files}
        x=common_values['train'];ids=common_values['train_ids'].astype(str);split='train'
        import pandas as pd
        valid=pd.DataFrame(common_values['validation'],index=common_values['validation_ids'].astype(str))
    elif explorations:
        if task.parameters.input_artifact:explorations=[a for a in explorations if a.artifact_id==task.parameters.input_artifact]
        if len(explorations)!=1: raise ValueError('Ambiguous exploratory representation')
        with np.load(checked(explorations[0]),allow_pickle=False) as archive:
            x=archive['X'];ids=archive['ids'].astype(str)
        if not set(ids)<=set(data.splits.index[data.splits.eq('train')]): raise ValueError('EDA IDs are outside training population')
        split='train';valid=None
    else:
        train,valid=features(task,data,parents,predictive=False)
        x=train.to_numpy(dtype=float);ids=np.asarray(train.index,dtype=str);split='train'
    if not np.isfinite(x).all(): raise ValueError('Clustering requires finite preprocessed features')
    if len(x)>3000 and task.parameters.method in ('agglomerative','dbscan'): raise ValueError('Pairwise clustering capped at 3000 samples')
    if task.parameters.n_clusters>=len(x) and task.parameters.method!='dbscan': raise ValueError('Clusters must be fewer than samples')
    if task.parameters.method=='kmeans':
        model=KMeans(n_clusters=task.parameters.n_clusters,n_init=10,random_state=seed).fit(x)
        labels=model.labels_
    elif task.parameters.method=='agglomerative':
        model=AgglomerativeClustering(n_clusters=task.parameters.n_clusters).fit(x);labels=model.labels_
    else:
        model=DBSCAN(eps=task.parameters.eps,min_samples=task.parameters.min_samples).fit(x);labels=model.labels_
    noise=int((labels==-1).sum());use=labels!=-1
    metrics=[];warnings=['Clustering was fitted in an exploratory representation space, not the original feature space; no predictive or biological validity follows.'] if explorations else []
    defined=1<len(set(labels[use]))<int(use.sum())
    # Preserve the prespecified random sample; do not resample until a favorable
    # metric becomes defined. Rare clusters may legitimately be missed.
    sample=np.random.RandomState(seed).permutation(int(use.sum()))[:512]
    sampled_labels=labels[use][sample]
    sample_defined=1<len(set(sampled_labels))<len(sampled_labels)
    silhouette=float(silhouette_score(x[use][sample],sampled_labels)) if sample_defined else None
    for name,value,n,reason in [('silhouette',silhouette,len(sample),'Prespecified evaluation sample has fewer than two nondegenerate clusters'),
                               ('davies_bouldin',float(davies_bouldin_score(x[use],labels[use])) if defined else None,int(use.sum()),'Full population has fewer than two nondegenerate clusters')]:
        metrics.append(Metric(name=name,value=value,split=split,n=n,unit='unitless',definition='Exploratory training metric excluding DBSCAN noise; silhouette uses a fixed random sample of at most 512 cells',undefined_reason=reason if value is None else None))
    sizes=[int((labels==k).sum()) for k in set(labels) if k!=-1]
    for name,value in {'n_clusters_found':len(sizes),'noise_fraction':noise/len(labels),
                       'minimum_cluster_size':min(sizes) if sizes else None,'maximum_cluster_size':max(sizes) if sizes else None}.items():
        metrics.append(Metric(name=name,value=value,split=split,n=len(labels),unit='fraction' if name=='noise_fraction' else 'count',
            definition='Training cluster-size/degeneracy diagnostic; DBSCAN noise is excluded from cluster counts',
            undefined_reason='No non-noise clusters' if value is None else None))
    targets=data.targets.reindex(ids)
    if data.spec.target.kind in ('binary','multiclass'):
        metrics.append(Metric(name='adjusted_rand_index',value=float(adjusted_rand_score(targets.iloc[:,0],labels)),split=split,n=len(ids),unit='unitless',definition='External label comparison only; labels not used in clustering'))
    elif data.spec.target.kind=='multilabel': warnings.append('ARI omitted: multilabel outcomes are not an arbitrary single reference class.')
    path=directory/'clusters.npz';payload={'ids':ids,'labels':labels}
    if task.parameters.method=='kmeans' and valid is not None:
        payload.update(validation_ids=np.asarray(valid.index,dtype=str),validation_labels=model.predict(valid.to_numpy(dtype=float)))
    else: warnings.append('Exploratory clustering has no validation assignment in this workflow.')
    np.savez_compressed(path,**payload)
    population_artifacts=[];population_metrics=[]
    if common_values is not None:
        from ..populations import cluster_comparison
        records=next((a for p in parents for a in p.artifacts if a.kind=='population_records'),None)
        population_metrics,population_artifacts=cluster_comparison(model,common_values,directory,records)
    state=directory/'cluster_summary.json'
    counts={str(k):int((labels==k).sum()) for k in sorted(set(labels))}
    summary={'method':task.parameters.method,'cluster_sizes':counts,'noise_points':noise,'native_out_of_sample_assignment':task.parameters.method=='kmeans' and valid is not None,
             'silhouette_sample_ids':ids[use][sample].tolist(),'silhouette_sample_clusters':len(set(sampled_labels)),
             'requested_stability_seeds':task.parameters.stability_seeds,'requested_resolution_counts':task.parameters.sensitivity_cluster_counts,'stability':[],'resolution_sensitivity':[],'selection_policy':'Requested seed/resolution remains fixed; no best-seed/resolution selection.'}
    for k,count in counts.items():metrics.append(Metric(name='cluster_'+k+'/fraction',value=count/len(labels),split='train',n=len(labels),definition='Complete training cluster allocation; -1 is DBSCAN noise'))
    metrics.append(Metric(name='largest_cluster_fraction',value=max(counts.values())/len(labels),split='train',n=len(labels),definition='Largest training cluster allocation, including noise'))
    if 'validation_labels' in payload:
        vlabels=payload['validation_labels'];vcounts={str(k):int((vlabels==int(k)).sum()) for k in counts}
        shift=.5*sum(abs(counts[k]/len(labels)-vcounts[k]/len(vlabels)) for k in counts)
        summary.update(validation_cluster_sizes=vcounts,allocation_total_variation=shift,assignment_policy='Frozen training-fitted KMeans centers; no validation refit')
        metrics.append(Metric(name='allocation_total_variation',value=shift,split='validation',n=len(vlabels),definition='Half L1 distance of train/validation cluster proportions using frozen centers'))
        for k,count in vcounts.items():metrics.append(Metric(name='cluster_'+k+'/fraction',value=count/len(vlabels),split='validation',n=len(vlabels),definition='Frozen-center validation allocation'))
        np.savez_compressed(directory/'fitted_kmeans.npz',centers=model.cluster_centers_,seed=seed)
    if task.parameters.stability_seeds or task.parameters.sensitivity_cluster_counts:
        if task.parameters.method!='kmeans':raise ValueError('Seed/resolution stability currently supports KMeans only')
        for trial in task.parameters.stability_seeds:
            other=KMeans(n_clusters=task.parameters.n_clusters,n_init=10,random_state=trial).fit_predict(x)
            row={'seed':trial,'ari':float(adjusted_rand_score(labels,other)),'nmi':float(normalized_mutual_info_score(labels,other))};summary['stability'].append(row)
        for k in task.parameters.sensitivity_cluster_counts:
            if k>=len(x):raise ValueError('Sensitivity resolution exceeds population')
            other=KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(x)
            summary['resolution_sensitivity'].append({'n_clusters':k,'ari':float(adjusted_rand_score(labels,other)),'nmi':float(normalized_mutual_info_score(labels,other))})
        if summary['stability']:metrics.append(Metric(name='seed_stability_mean_ari',value=float(np.mean([r['ari'] for r in summary['stability']])),split='train',n=len(labels),definition='Mean ARI to fixed requested partition over every prespecified seed; no seed selection'))
    if [r['seed'] for r in summary['stability']]!=task.parameters.stability_seeds or [r['n_clusters'] for r in summary['resolution_sensitivity']]!=task.parameters.sensitivity_cluster_counts:
        raise ValueError('Requested clustering diagnostics were not completed')
    save_json(state,summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    view=PCA(n_components=2,random_state=seed).fit_transform(x) if x.shape[1]>2 else np.column_stack([x[:,0],np.zeros(len(x))]) if x.shape[1]==1 else x
    fig,ax=plt.subplots();ax.scatter(view[:,0],view[:,1],c=labels,s=10);ax.set(title='Training clusters (diagnostic projection)',xlabel='View 1',ylabel='View 2')
    plot=directory/'clusters.png';fig.savefig(plot);plt.close(fig)
    coordinates=directory/'cluster_coordinates.npz';np.savez_compressed(coordinates,ids=ids,coordinates=view)
    fig,ax=plt.subplots(figsize=(7,3));ax.bar(list(counts),list(counts.values()));ax.set(title='Complete training cluster sizes',xlabel='Cluster',ylabel='Cells');fig.tight_layout();fig.savefig(directory/'cluster_sizes.png',dpi=140);plt.close(fig)
    artifacts=[artifact(path,'clusters','train'),artifact(state,'cluster_summary','train'),artifact(plot,'visualization','train'),artifact(directory/'cluster_sizes.png','visualization','train')]
    artifacts.append(artifact(coordinates,'diagnostic_coordinates','train'))
    if (directory/'fitted_kmeans.npz').exists():artifacts.append(artifact(directory/'fitted_kmeans.npz','clustering_model','train'))
    if silhouette is None:warnings.append('Silhouette is undefined for the fixed evaluation sample; this does not invalidate the saved full-population fit/assignments.')
    metrics+=population_metrics
    return metrics,population_artifacts+artifacts,warnings
