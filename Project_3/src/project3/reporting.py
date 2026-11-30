"""Markdown/PDF reports and train-fitted PCA plots, adapted from Project 2's artifact reports."""
import json
import textwrap
import numpy as np
from sklearn.decomposition import PCA
from .io_utils import save_json


def plot_representation(directory,train,validation,test=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n=min(512,len(train['joint']))
    pca=PCA(n_components=2,random_state=0).fit(train['joint'][:n])
    fig,ax=plt.subplots(figsize=(7,5))
    for label,values in [('train',train),('validation',validation),('test',test)]:
        if values is not None:
            z=pca.transform(values['joint'][:512]); ax.scatter(z[:,0],z[:,1],s=13,alpha=.6,label=label)
    ax.set(xlabel='PC 1',ylabel='PC 2',title='Joint representations (PCA fitted on training only)')
    ax.legend(); fig.tight_layout(); fig.savefig(directory/'embedding_pca.png',dpi=130); plt.close(fig)
    save_json(directory/'pca.json',{'fit_partition':'train','fit_observations':n,
                                  'explained_variance_ratio':[float(x) if np.isfinite(x) else None for x in pca.explained_variance_ratio_]})


def table(headers,rows):
    def cell(value):
        if value is None: return 'N/A'
        if isinstance(value,float): return f'{value:.4f}'
        return str(value).replace('|','/').replace('\n',' ')
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+[
        '| '+' | '.join(cell(v) for v in row)+' |' for row in rows]


def attempt_figures(directory,chosen):
    import matplotlib.pyplot as plt
    source=directory/chosen['directory']; files=[]
    history_path=source/'history.json'
    if history_path.exists():
        history=json.loads(history_path.read_text()); fig,ax=plt.subplots(figsize=(7,4))
        for key,title in [('train_loss','Training'),('validation_loss','Validation')]:
            ax.plot([r['epoch'] for r in history],[r[key] for r in history],label=title)
        ax.set(xlabel='Epoch',ylabel='Selected objective loss',title='Multimodal learning curve'); ax.legend()
        fig.tight_layout(); fig.savefig(directory/'loss_curves.png',dpi=120); plt.close(fig); files.append('loss_curves.png')
    metrics=chosen.get('validation',{})
    if 'macro_auroc' in metrics:
        items=[('Joint probe',metrics.get('macro_auroc')),
            ('Fusion head',metrics.get('trained_fusion_head',{}).get('macro_auroc')),
            ('ECG head',metrics.get('ecg_only_neural_baseline',{}).get('macro_auroc')),
            ('ECG probe',metrics.get('ecg_only_neural_baseline',{}).get('linear_probe',{}).get('macro_auroc')),
            ('Demographics',metrics.get('demographics_only_baseline',{}).get('macro_auroc'))]
        items=[(k,v) for k,v in items if v is not None]
        if items:
            fig,ax=plt.subplots(figsize=(8,4)); ax.bar([k for k,v in items],[v for k,v in items]); ax.set_ylim(0,1)
            ax.set(ylabel='Validation macro AUROC',title='Protocols shown separately: direct heads versus fitted probes')
            ax.tick_params(axis='x',rotation=20); fig.tight_layout(); fig.savefig(directory/'auroc_comparison.png',dpi=120)
            plt.close(fig); files.append('auroc_comparison.png')
    return files


def write_report(directory,request,summary,attempts,selected,final_metrics,reviews,status='complete',error=None):
    from .report_document import write_scientific_report
    return write_scientific_report(directory,request,summary,attempts,selected,final_metrics,reviews,status,error)
