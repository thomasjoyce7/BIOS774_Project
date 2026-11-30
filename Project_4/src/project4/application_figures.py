"""Application-specific figures from executed metrics/records; no report-writing API."""
from pathlib import Path
import numpy as np
import pandas as pd
from .io import save_json,artifact


def tabular_figures(directory,train,valid,generated,types,metrics):
    import matplotlib.pyplot as plt
    captions={};plt.rcParams.update({'font.size':11})
    numeric=[c for c,k in types.items() if k=='continuous'];cats=[c for c,k in types.items() if k=='categorical']
    fig,axes=plt.subplots(2,2,figsize=(8,6))
    for ax,c in zip(axes.flat,numeric[:2]):
        arrays=[f[c].dropna() for f in [train,valid,generated]];bins=np.histogram_bin_edges(np.concatenate(arrays),bins=12)
        for a,label in zip(arrays,['Real train','Real validation','Completed' if metrics.get('pooled_imputation') else 'Generated']):ax.hist(a,bins=bins,density=True,histtype='step',linewidth=1.4,label=label)
        ax.set(xlabel=c.split(':')[-1].replace('_',' '),ylabel='Density');ax.legend(fontsize=8)
    ax=axes[1,0]
    for c in cats:
        a=valid[c].value_counts(normalize=True);b=generated[c].value_counts(normalize=True);levels=sorted(set(a.index)|set(b.index))
        ax.scatter([a.get(k,0) for k in levels],[b.get(k,0) for k in levels],s=18,label=c.split(':')[-1].replace('_',' '))
    ax.plot([0,1],[0,1],'k:',lw=1);ax.set(xlabel='Real validation category frequency',ylabel='Generated category frequency',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=6)
    cols=list(types);x=np.arange(len(cols));ax=axes[1,1]
    ax.bar(x-.18,valid.isna().mean(),width=.36,label='Real validation');ax.bar(x+.18,generated.isna().mean(),width=.36,label='Generated');ax.set_xticks(x,[c.split(':')[-1].replace('_',' ') for c in cols],rotation=55,ha='right',fontsize=7);ax.set(ylabel='Missing fraction',ylim=(0,1));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(directory/'scientific_distributions.png',dpi=170);plt.close(fig)
    captions['scientific_distributions.png']='Real training, real validation and generated numerical distributions use shared bins. Categorical points compare identically mapped observed-level frequencies; diagonal is equality. Missingness fidelity is separate: complete-record generation does not reproduce natural missingness.'
    associations=metrics.get('associations',[])
    if associations:
        matrices=[np.eye(len(cols)),np.eye(len(cols))]
        for item in associations:
            i,j=cols.index(item['feature_a']),cols.index(item['feature_b'])
            for matrix,key in zip(matrices,['real','synthetic']):matrix[i,j]=matrix[j,i]=item[key] if item[key] is not None else np.nan
        fig,axes=plt.subplots(1,2,figsize=(7,3.7));short=[c.split(':')[-1][:9] for c in cols]
        for ax,matrix,title in zip(axes,matrices,['Real validation','Generated']):
            im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm');ax.set_title(title);ax.set_xticks(range(len(cols)),short,rotation=60,ha='right',fontsize=7);ax.set_yticks(range(len(cols)),short,fontsize=7)
        fig.subplots_adjust(bottom=.3,left=.15,right=.85,wspace=.55);cax=fig.add_axes([.90,.30,.025,.57]);fig.colorbar(im,cax=cax);fig.savefig(directory/'association_heatmap.png',dpi=170);plt.close(fig)
        captions['association_heatmap.png']='Mixed-feature association matrices from the executed evaluator: signed Pearson for numerical pairs, Cramers V for categorical pairs and correlation-ratio eta for mixed pairs. Common color range [-1,1]; V/eta are nonnegative. These different measures and sparse category supports are descriptive, not directly interchangeable effect sizes.'
    pool=metrics.get('pooled_imputation',{}).get('per_variable',{})
    if pool:
        fig,axes=plt.subplots(2,2,figsize=(8,6))
        for ax,columns,key in [(axes[0,0],numeric,'normalized_rmse'),(axes[0,1],cats,'accuracy')]:
            x=np.arange(len(columns))
            for offset,label in enumerate(['vae','baseline']):ax.bar(x+(offset-.5)*.35,[pool[c].get(label+'_'+key) if pool[c].get(label+'_'+key) is not None else np.nan for c in columns],width=.35,label=label)
            ax.set_xticks(x,[c.split(':')[-1].replace('_',' ') for c in columns],rotation=40,ha='right',fontsize=7);ax.set_ylabel(key.replace('_',' '));ax.legend(fontsize=8)
        repeats=metrics.get('repeated_masks',{})
        for ax,c in zip(axes[1],numeric[:2]):
            vals=[r['per_variable'][c] for r in repeats.values()];delta=[v['vae_mae']-v['baseline_mae'] if v['vae_mae'] is not None else np.nan for v in vals]
            ax.plot(range(1,len(vals)+1),delta,'o-');ax.axhline(0,color='grey');ax.set(title=c.split(':')[-1].replace('_',' '),xlabel='Mask repetition',ylabel='VAE minus reference MAE')
        fig.tight_layout();fig.savefig(directory/'imputation_summary.png',dpi=170);plt.close(fig)
        captions['imputation_summary.png']='Pooled imputation scores recomputed from concatenated masked predictions/truths, with training-SD-normalized RMSE and separate categorical accuracy. Lower panels show paired MAE differences across masks. Repetitions reuse patients; their ranges are descriptive, not independent confidence intervals.'
    history=directory/'training_history.csv'
    if history.exists():
        h=pd.read_csv(history);fig,ax=plt.subplots(figsize=(7,3));ax.plot(h.epoch,h.train_total,label='Train objective');ax.plot(h.epoch,h.validation_total,label='Validation objective');ax.legend();ax.set(xlabel='Epoch',ylabel='Recorded objective');fig.tight_layout();fig.savefig(directory/'generative_loss.png');plt.close(fig)
        captions['generative_loss.png']='Native generative training/validation objectives. Model-specific loss scales are not cross-model fidelity measures; checkpoint selection uses development validation.'
    save_json(directory/'figure_captions.json',captions)


def combined_projections(directory,plan,results):
    """Common observation subset of saved coordinates; no fitted projection is created."""
    from .modules.common import checked
    import matplotlib.pyplot as plt
    candidates=[]
    for task in plan.tasks:
        if task.module_id!='project1_eda':continue
        result=next((r for r in results if r.task_id==task.task_id and r.status=='succeeded'),None)
        if not result:continue
        populations=[a for a in result.artifacts if a.kind=='common_projection']
        if populations:
            with np.load(checked(populations[0]),allow_pickle=False) as p:
                if 'synthetic' in p.files:continue
        items=[a for a in result.artifacts if a.kind=='representation']
        if len(items)!=1:continue
        with np.load(checked(items[0]),allow_pickle=False) as a:candidates.append((task,result,a['ids'].astype(str),a['X']))
    if len(candidates)<2:return None
    common=set(candidates[0][2]);
    for c in candidates[1:]:common&=set(c[2])
    if not common:return None
    chosen=np.asarray(sorted(common));chosen=np.random.default_rng(42).choice(chosen,min(3000,len(chosen)),replace=False)
    fig,axes=plt.subplots(1,len(candidates),figsize=(7,3.2),squeeze=False)
    for ax,(task,result,ids,x) in zip(axes.flat,candidates):
        positions=pd.Index(ids).get_indexer(chosen);z=x[positions];ax.scatter(z[:,0],z[:,1],s=3,alpha=.4);ax.set_title((task.parameters.input_artifact or task.task_id).replace('_',' '),fontsize=9);ax.set(xlabel='Coordinate 1',ylabel='Coordinate 2')
    fig.tight_layout();path=directory/'representation_comparison.png';fig.savefig(path,dpi=170);plt.close(fig)
    save_json(directory/'representation_comparison_source.json',{'tasks':[c[0].task_id for c in candidates],'observation_ids':chosen.tolist(),'fit':'No new fit; existing saved coordinates, independently fitted spaces, axes not comparable'})
    return candidates[0][1],artifact(path,'visualization','train')
