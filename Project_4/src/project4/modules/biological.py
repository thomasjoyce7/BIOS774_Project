"""Evaluation-only annotation agreement/probes and descriptive sparse cluster profiles."""
from pathlib import Path
import colorsys,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,accuracy_score,balanced_accuracy_score,f1_score
from ..contracts import Metric
from ..io import artifact,save_json
from .common import checked,features


def color(label):
    hue=int(hashlib.sha256(str(label).encode()).hexdigest()[:8],16)/2**32
    return colorsys.hsv_to_rgb(hue,.65,.78)


def annotated_plot(coordinates,labels,path,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    labels=np.asarray(labels,dtype=str)
    for label in sorted(set(labels)):
        use=labels==label;ax.scatter(coordinates[use,0],coordinates[use,1],s=8,alpha=.65,color=color(label),label=label)
    ax.set(title=title,xlabel='Coordinate 1',ylabel='Coordinate 2');ax.legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=6)
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def cluster_source(parents):
    files=[a for p in parents for a in p.artifacts if a.kind=='clusters']
    if len(files)!=1:raise ValueError('Select exactly one current-run cluster assignment artifact')
    return files[0]


def execute(task,data,directory,parents,seed):
    import matplotlib
    matplotlib.use('Agg')
    method=task.parameters.method;metrics=[];artifacts=[]
    warnings=['Annotations are biological evaluation metadata, never encoder inputs or unsupervised loss targets. RNA-derived labels are not independent biological validation.']
    if method=='annotation_probe':
        if data.annotations is None:raise ValueError('No biological evaluation annotations available')
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        train,valid=features(task,data,parents)
        a=data.annotations.reindex(train.index).label;b=data.annotations.reindex(valid.index).label
        supported=set(a.value_counts()[lambda x:x>=task.parameters.min_support].index)
        fit=a.isin(supported);score=b.isin(supported)
        if fit.sum()<task.parameters.min_support or len(supported)<2 or not score.any():raise ValueError('Insufficient supported training/validation labels for an annotation probe')
        scaler=StandardScaler().fit(train.loc[fit]);model=LogisticRegression(max_iter=500,random_state=seed).fit(scaler.transform(train.loc[fit]),a[fit])
        prediction=model.predict(scaler.transform(valid.loc[score]));truth=b[score]
        for name,value in [('accuracy',accuracy_score(truth,prediction)),('balanced_accuracy',balanced_accuracy_score(truth,prediction)),('macro_f1',f1_score(truth,prediction,average='macro',zero_division=0))]:
            metrics.append(Metric(name='annotation_probe_'+name,value=float(value),split='validation',n=int(score.sum()),definition='Secondary train-fitted annotation probe; validation restricted to classes with prespecified training support; circular for RNA-derived annotations'))
        path=directory/'annotation_probe_predictions.npz';np.savez_compressed(path,ids=np.asarray(valid.index[score],dtype=str),labels=truth.to_numpy(dtype=str),predictions=prediction.astype(str))
        artifacts.append(artifact(path,'annotation_predictions','validation'))
        from ..annotation_diagnostics import probe_diagnostics
        artifacts.extend(probe_diagnostics(valid.index[score],truth,prediction,directory))
        detail={'fit_split':'train','training_labeled':int(fit.sum()),'validation_scorable':int(score.sum()),'validation_total':len(valid),'training_supported_classes':sorted(supported),'annotation_provenance':data.annotation_summary}
    else:
        source=cluster_source(parents)
        with np.load(checked(source),allow_pickle=False) as saved:assignments={k:saved[k] for k in saved.files}
        if method=='annotation_agreement':
            if data.annotations is None:raise ValueError('No biological evaluation annotations available')
            detail={'annotation_provenance':data.annotation_summary,'partitions':{}}
            for split,id_key,label_key in [('train','ids','labels'),('validation','validation_ids','validation_labels')]:
                if id_key not in assignments:continue
                ids=assignments[id_key].astype(str);labels=assignments[label_key]
                if not set(ids)<=set(data.splits.index[data.splits.eq(split)]):raise ValueError('Annotation evaluation IDs cross declared partitions')
                ann=data.annotations.reindex(ids).label;use=ann.notna().to_numpy();truth=ann[use].astype(str).to_numpy();cluster=labels[use]
                enough=len(truth)>=task.parameters.min_support and len(set(truth))>1 and len(set(cluster))>1
                for name,value in [('annotation_ari',adjusted_rand_score(truth,cluster) if enough else None),('annotation_nmi',normalized_mutual_info_score(truth,cluster) if enough else None)]:
                    metrics.append(Metric(name=name,value=float(value) if value is not None else None,split=split,n=len(truth),definition='Unsupervised partition agreement on labeled cells; DBSCAN noise remains an explicit group; RNA-derived labels are circular',undefined_reason='Insufficient support or a degenerate partition/annotation' if value is None else None))
                table=pd.crosstab(pd.Series(cluster,name='cluster'),pd.Series(truth,name='annotation'))
                csv=directory/(split+'_cluster_annotation.csv');table.to_csv(csv);artifacts.append(artifact(csv,'annotation_contingency',split))
                detail['partitions'][split]={'population':len(ids),'labeled':len(truth),'unlabeled':int((~use).sum()),'annotation_counts':ann.value_counts().to_dict(),'cluster_annotation_proportions':table.div(table.sum(axis=1),axis=0).fillna(0).to_dict()}
                import matplotlib.pyplot as plt
                if table.size:
                    fig,ax=plt.subplots(figsize=(9,5));image=ax.imshow(table.div(table.sum(axis=1),axis=0).fillna(0),aspect='auto',cmap='Blues',vmin=0,vmax=1)
                    ax.set(xticks=np.arange(len(table.columns)),xticklabels=table.columns,yticks=np.arange(len(table.index)),yticklabels=table.index,title=split+' cluster / annotation proportions (evaluation only)',ylabel='Discovered cluster')
                    ax.tick_params(axis='x',rotation=75,labelsize=6);fig.colorbar(image,ax=ax,label='Within-cluster fraction');fig.tight_layout()
                    png=directory/(split+'_annotation_contingency.png');fig.savefig(png,dpi=150);plt.close(fig);artifacts.append(artifact(png,'visualization',split))
            coordinates=[a for p in parents for a in p.artifacts if a.kind=='diagnostic_coordinates']
            if coordinates:
                with np.load(checked(coordinates[0]),allow_pickle=False) as saved:
                    ids=saved['ids'].astype(str);z=saved['coordinates'];labels=data.annotations.reindex(ids).label.fillna('Unlabeled').astype(str)
                from ..annotation_diagnostics import population_diagnostics
                if np.array_equal(ids,assignments['ids'].astype(str)):
                    artifacts.extend(population_diagnostics(ids,z,assignments['labels'],data.annotations,directory))
                png=directory/'annotation_coordinates.png';annotated_plot(z,labels,png,'Training coordinates colored by evaluation annotations; '+str(data.annotation_summary['derived_from']));artifacts.append(artifact(png,'visualization','train'))
        elif method=='cluster_characterization':
            ids=assignments['ids'].astype(str);labels=assignments['labels']
            if not set(ids)<=set(data.splits.index[data.splits.eq('train')]):raise ValueError('Cluster characterization is training-only')
            detail={'scope':'Descriptive single-donor cluster profiles; cells are not independent donor replicates','assays':{}}
            for name in task.parameters.count_sources:
                if name not in (data.counts or {}):raise ValueError('Characterization requires an explicitly named original count source')
                ref=data.counts[name]
                if 8*ref.sparse_upper_bound(ids)>task.resources.memory_mb*1024**2:raise ValueError('Characterization sparse memory bound exceeds task RAM')
                x=ref.read(ids);depth=np.asarray(x.sum(axis=1)).ravel();normal=x.multiply((1e4/np.maximum(depth,1))[:,None]).tocsr();np.log1p(normal.data,out=normal.data)
                wanted=task.parameters.marker_genes
                if wanted:columns=np.flatnonzero(np.isin(ref.feature_names,wanted)|np.isin(ref.feature_ids,wanted))[:40]
                else:
                    mean=np.asarray(normal.mean(axis=0)).ravel();variance=np.asarray(normal.power(2).mean(axis=0)).ravel()-mean**2;columns=np.argsort(-variance,kind='stable')[:20]
                if not len(columns):raise ValueError('None of the requested markers matched the selected assay')
                rows=[];means=[]
                for cluster in sorted(set(labels)):
                    use=labels==cluster;average=np.asarray(normal[use][:,columns].mean(axis=0)).ravel();pseudobulk=np.asarray(x[use][:,columns].sum(axis=0)).ravel();means.append(average)
                    for i,column in enumerate(columns):rows.append({'cluster':str(cluster),'feature_id':ref.feature_ids[column],'feature_name':ref.feature_names[column],'cells':int(use.sum()),'mean_log_normalized':float(average[i]),'pseudobulk_count':float(pseudobulk[i]),'pseudobulk_cpm':float(pseudobulk[i]/max(depth[use].sum(),1)*1e6),'median_cell_depth':float(np.median(depth[use]))})
                csv=directory/(name+'_cluster_profiles.csv');pd.DataFrame(rows).to_csv(csv,index=False);artifacts.append(artifact(csv,'cluster_profiles','train'))
                detail['assays'][name]={'profiled_cells':len(ids),'features':len(columns),'feature_selection':'User-prespecified markers' if wanted else 'Training-population variance, descriptive only','cluster_median_depth':{str(k):float(np.median(depth[labels==k])) for k in sorted(set(labels))}}
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(10,4));image=ax.imshow(np.asarray(means),aspect='auto',cmap='viridis');ax.set(xticks=np.arange(len(columns)),xticklabels=ref.feature_names[columns],yticks=np.arange(len(means)),yticklabels=sorted(set(labels)),title=name+' training descriptive cluster profiles',ylabel='Cluster');ax.tick_params(axis='x',rotation=75,labelsize=6);fig.colorbar(image,ax=ax,label='Mean log1p per-cell library-normalized value');fig.tight_layout()
                png=directory/(name+'_marker_profiles.png');fig.savefig(png,dpi=150);plt.close(fig);artifacts.append(artifact(png,'visualization','train'))
            if not detail['assays']:raise ValueError('Select at least one original count source for characterization')
            warnings.append('Pseudobulk/count profiles are descriptive, not differential-expression tests; no cell-type identities are assigned from this analysis.')
        else:raise ValueError('Unsupported biological evaluation method')
    path=directory/'biological_evaluation.json';save_json(path,detail);artifacts.append(artifact(path,'biological_evaluation','train_validation'))
    return metrics,artifacts,warnings
