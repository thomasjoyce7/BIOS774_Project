"""Evaluation-only diagnostics from saved predictions/coordinates; never fit an encoder."""
from pathlib import Path
import numpy as np
import pandas as pd
from .io import save_json, artifact


def probe_diagnostics(ids,truth,prediction,directory,split='validation'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);truth=np.asarray(truth,dtype=str);prediction=np.asarray(prediction,dtype=str)
    ids=np.asarray(ids,dtype=str)
    if len(ids)!=len(set(ids)) or not(len(ids)==len(truth)==len(prediction)):raise ValueError('Probe IDs must be unique and populations aligned')
    classes=sorted(set(truth)|set(prediction));rows=[]
    for label in classes:
        support=int((truth==label).sum());predicted=int((prediction==label).sum());tp=int(((truth==label)&(prediction==label)).sum())
        precision=tp/predicted if predicted else None;recall=tp/support if support else None
        f1=2*tp/(support+predicted) if support+predicted else None
        rows.append({'cell_type':label,'support':support,'predicted_support':predicted,'precision':precision,'recall':recall,'f1':f1})
    csv=directory/'annotation_per_class.csv';pd.DataFrame(rows).to_csv(csv,index=False)
    table=pd.crosstab(pd.Categorical(truth,categories=classes),pd.Categorical(prediction,categories=classes),dropna=False)
    matrix=directory/'annotation_confusion.csv';table.to_csv(matrix)
    order=np.argsort([-r['support'] for r in rows])[:20];labels=[classes[i] for i in order]
    # Display each class's recall and precision directly; full confusion remains CSV.
    fig,axes=plt.subplots(1,2,figsize=(11,6),sharey=True)
    for ax,key in zip(axes,['precision','recall']):
        values=[rows[i][key] if rows[i][key] is not None else np.nan for i in order]
        ax.barh(np.arange(len(order)),values,color='#3683a0');ax.set(xlim=(0,1),xlabel=key.capitalize(),yticks=np.arange(len(order)),yticklabels=labels)
    axes[0].invert_yaxis();fig.suptitle('Validation annotation probe: largest supported classes\nRNA-derived reference predictions; evaluation only');fig.tight_layout()
    png=directory/'annotation_per_class.png';fig.savefig(png,dpi=140);plt.close(fig)
    receipt=directory/'annotation_diagnostics.json';save_json(receipt,{'population':len(ids),'class_count':len(classes),'displayed_classes':labels,'undefined_policy':'Precision undefined without predicted positives; recall undefined without true support. F1=2TP/(true+predicted support).','source':'saved validation predictions, no new fitting'})
    return [artifact(csv,'annotation_class_metrics',split),artifact(matrix,'annotation_confusion',split),artifact(png,'visualization',split),artifact(receipt,'annotation_diagnostics',split)]


def population_diagnostics(ids,coordinates,clusters,annotations,directory,split='train'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);ids=np.asarray(ids,dtype=str);coordinates=np.asarray(coordinates);clusters=np.asarray(clusters)
    if len(set(ids))!=len(ids) or len(ids)!=len(coordinates) or len(ids)!=len(clusters) or coordinates.shape[1]!=2:raise ValueError('Coordinates, clusters and IDs must align')
    labels=annotations.reindex(ids).label.fillna('Unlabeled').astype(str)
    counts=labels.value_counts();top=set(counts.head(12).index)
    shown=labels.where(labels.isin(top),'Other annotated classes')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].scatter(coordinates[:,0],coordinates[:,1],c=clusters,s=3,cmap='tab20',alpha=.6);axes[0].set_title('Unsupervised cluster assignment')
    for label in sorted(set(shown)):
        mask=shown.to_numpy()==label;axes[1].scatter(coordinates[mask,0],coordinates[mask,1],s=3,alpha=.6,label=label)
    axes[1].set_title('Provisional reference cell types');axes[1].legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=7,markerscale=3)
    for ax in axes:ax.set(xlabel='Diagnostic coordinate 1',ylabel='Diagnostic coordinate 2')
    fig.suptitle('Identical saved training coordinates; RNA-derived labels are evaluation metadata');fig.tight_layout()
    png=directory/'annotation_and_clusters.png';fig.savefig(png,dpi=140);plt.close(fig)
    table=pd.crosstab(pd.Series(clusters,name='cluster'),pd.Series(labels.to_numpy(),name='annotation'))
    csv=directory/'cluster_cell_type_composition.csv';table.to_csv(csv)
    selected=counts.head(20).index
    display=table.reindex(columns=selected,fill_value=0).div(table.sum(axis=1),axis=0).fillna(0)
    fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(display,aspect='auto',vmin=0,vmax=1,cmap='Blues')
    ax.set(xticks=np.arange(len(selected)),xticklabels=selected,yticks=np.arange(len(table)),yticklabels=table.index,ylabel='Unsupervised cluster',title='Cluster composition: 20 most common provisional cell types')
    ax.tick_params(axis='x',rotation=75,labelsize=7);fig.colorbar(im,ax=ax,label='Fraction of all cells in cluster');fig.tight_layout()
    heat=directory/'cluster_cell_type_composition.png';fig.savefig(heat,dpi=140);plt.close(fig)
    coverage=directory/'annotation_coverage.json';save_json(coverage,{'population':len(ids),'labeled':int((labels!='Unlabeled').sum()),'class_distribution':{str(k):int(v) for k,v in counts.items()},'display_policy':'Top12 named in scatter, remainder explicitly grouped; heatmap top20 with full-cluster denominator; complete classes in CSV.'})
    return [artifact(png,'visualization',split),artifact(csv,'annotation_contingency',split),artifact(heat,'visualization',split),artifact(coverage,'annotation_coverage',split)]
