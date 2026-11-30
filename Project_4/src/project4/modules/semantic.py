"""Evaluation-only multilabel concept characterization; no supervised encoder fitting."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import normalized_mutual_info_score
from ..io import artifact,save_json
from .common import checked
from ..contracts import Metric

def execute(task,data,directory,parents,seed):
    annotation=data.semantic_annotations
    if annotation is None:raise ValueError('No registered evaluation-only concepts')
    items=[a for p in parents for a in p.artifacts if a.kind in ('processed_features','representation','clusters')]
    if len(items)!=1:raise ValueError('Choose one semantic characterization source')
    a=items[0];split='train';clusters=None
    with np.load(checked(a),allow_pickle=False) as z:
        if a.kind=='processed_features':
            branch=task.parameters.input_artifact or 'joint';key='X' if branch in ('joint','processed_features') else branch
            ids=z['validation_ids'].astype(str);x=z['validation_'+key];split='validation'
        elif a.kind=='clusters':
            ids=z['ids'].astype(str);clusters=z['labels'];coords=next(v for p in parents for v in p.artifacts if v.kind=='diagnostic_coordinates')
            with np.load(checked(coords),allow_pickle=False) as coord:
                if not np.array_equal(coord['ids'].astype(str),ids):raise ValueError('Concept coordinate identities differ')
                x=coord['coordinates']
        else:ids=z['ids'].astype(str);x=z['X']
    if not np.isin(ids,annotation.index).all():raise ValueError('Concept/representation observation identities differ')
    source=task.parameters.annotation_source;train=data.splits.index[data.splits.eq('train')]
    counts=Counter(c for value in annotation.loc[train,source] for c in str(value).split(';') if c)
    concepts=[c for c,n in counts.most_common(12) if n>=task.parameters.min_support]
    names=__import__('pandas').read_csv(data.spec.auxiliary_mapping_path).set_index('CUI')['Canonical name'].to_dict()
    sets=[set(str(v).split(';')) for v in annotation.loc[ids,source]];details={};metrics=[]
    for concept in concepts:
        y=np.asarray([concept in v for v in sets]);n=int(y.sum());value=None
        if n and n<len(y):
            total=np.var(x,axis=0).sum();value=float(y.mean()*(1-y.mean())*np.square(x[y].mean(axis=0)-x[~y].mean(axis=0)).sum()/total) if total>0 else None
        item={'name':names.get(concept,concept),'positive_count':n,'observations':len(y),'multilabel_binary_geometry_eta_squared':value}
        if clusters is not None:
            item['cluster_nmi']=float(normalized_mutual_info_score(y,clusters))
            metrics.append(Metric(name=concept+'/cluster_nmi',value=item['cluster_nmi'],n=len(y),split=split,unit='NMI',definition='Cluster agreement with evaluation-only binary concept; multilabel concepts scored separately; not clinical validation.'))
        details[concept]=item
        metrics.append(Metric(name=concept+'/geometry_eta_squared',value=value,n=len(y),split=split,unit='fraction',definition='Binary concept association with supplied representation variance; evaluation only; not clinical validation.',undefined_reason='Constant concept or representation' if value is None else None))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(8,6),squeeze=False);sample=np.random.default_rng(seed).choice(len(ids),min(3000,len(ids)),replace=False)
    for ax,c in zip(axes.flat,concepts[:4]):
        y=np.asarray([c in v for v in sets]);ax.scatter(x[sample,0],(x[sample,1] if x.shape[1]>1 else np.zeros(len(sample))),c=np.where(y[sample],'#b66321','#bbbbbb'),s=5,alpha=.6);ax.set_title(names.get(c,c),fontsize=9);ax.set(xlabel='Supplied coordinate 1',ylabel='Supplied coordinate 2')
    for ax in list(axes.flat)[len(concepts[:4]):]:ax.set_visible(False)
    if not concepts:axes[0,0].set_visible(True);axes[0,0].text(.05,.5,'No training concepts meet the registered support threshold.');axes[0,0].axis('off')
    fig.suptitle('Evaluation-only concepts: orange present; grey absent');fig.tight_layout();fig.savefig(directory/'semantic_annotations.png',dpi=160);plt.close(fig)
    save_json(directory/'semantic_evaluation.json',{'source':source,'provenance':data.spec.auxiliary_annotation_provenance,'selection':'Up to 12 most frequent training concepts meeting support; no validation-driven selection','multilabel_preserved':True,'evaluation_split':split,'concepts':details,'plot_population':len(sample),'limitations':'Manual concepts describe modality/anatomy/direction, not clinical outcomes. General concepts may be caption-derived and circular for text/joint; geometry is descriptive.'})
    return metrics,[artifact(directory/'semantic_annotations.png','visualization',split),artifact(directory/'semantic_evaluation.json','semantic_evaluation',split)],['Evaluation-only multilabel annotations never entered representation training or supervised targets.']
