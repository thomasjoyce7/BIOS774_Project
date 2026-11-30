"""Redraw scientific figures from saved values/coordinates only.

No model, projection, metric or bootstrap is fitted/re-evaluated here.
"""
import io
import json
import textwrap
import zipfile
import hashlib
from pathlib import Path
import numpy as np
from .publication_support import COLORS, DIAGNOSES, METRICS, readable, task_name, plot_style, wrapped


def prediction_figures(e):
    plt=plot_style();models=[]
    for t in e.plan.tasks:
        r=e.by_id[t.task_id];values={m.name:m.value for m in r.metrics}
        if all(k in values for k in ('macro_auroc','macro_auprc','macro_f1')):models.append((t,r,values))
    if not models:return
    palette=['#0072B2','#009E73','#E69F00','#CC79A7']
    fig,axes=plt.subplots(1,3,figsize=(8.6,3.6),sharey=True)
    for ax,metric in zip(axes,['macro_auroc','macro_auprc','macro_f1']):
        ax.bar(np.arange(len(models)),[v[metric] for _,_,v in models],color=palette[:len(models)])
        ax.set(title=METRICS[metric]+(' (primary)' if metric=='macro_auprc' else ''),ylim=(0,1),xticks=[])
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Validation performance (proportion)')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=palette[i],label=task_name(t,e.tasks)) for i,(t,_,_) in enumerate(models)],loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.21,1,.96))
    e.save_figure('predictive_performance',fig,'Four-model internal validation comparison. Macro AUPRC (average precision) is the prespecified primary endpoint; AUROC and F1 are secondary. F1 uses the recorded fixed threshold. All models use the same validation recordings; values are proportions.',
                  {'models':[{'task':t.task_id,'label':task_name(t,e.tasks),'metrics':{k:v[k] for k in ('macro_auroc','macro_auprc','macro_f1')}} for t,_,v in models]})
    for t in e.plan.tasks:
        if t.parameters.method!='prediction_bootstrap':continue
        r=e.by_id[t.task_id];a=e.artifact(r,'prediction_evaluation');saved=e.json(a.path)
        rows=[v for v in saved['rows'] if v['source']=='first_minus_second']
        sources=[e.tasks[s] for s in saved['sources']]
        first,second=[task_name(s,e.tasks) for s in sources]
        if sources[0].parameters.method!='supervised_fusion':raise ValueError('Bootstrap direction must be read from recorded source order')
        reference='ECG only' if sources[1].parameters.method=='ecg_cnn' else 'demographics only'
        fig,axes=plt.subplots(2,2,figsize=(8.6,6.4));groups=[('macro', ['macro_auroc','macro_auprc','macro_f1'])]+[(k,[f'{d}/{k}' for d in DIAGNOSES]) for k in ('auroc','auprc','f1')]
        for ax,(group,keys) in zip(axes.flat,groups):
            selected=[next(v for v in rows if v['metric']==k) for k in keys]
            for i,v in enumerate(selected):
                primary=v['metric']=='macro_auprc';color='#D55E00' if primary else '#0072B2'
                if v['ci_lower'] is not None and v['ci_upper'] is not None:
                    ax.plot([v['ci_lower'],v['ci_upper']],[i,i],color=color,lw=2)
                if v['estimate'] is not None:ax.scatter(v['estimate'],i,color=color,marker='D' if primary else 'o',s=42,zorder=3)
            labels=[METRICS[k]+(' (primary)' if k=='macro_auprc' else '') if group=='macro' else wrapped(DIAGNOSES[k.split('/')[0]],19) for k in keys]
            ax.set_yticks(range(len(keys)),labels);ax.invert_yaxis();ax.axvline(0,color='#333333',ls='--',lw=1.2)
            ax.set_title('Aggregate metrics' if group=='macro' else METRICS[group]+' by diagnosis');ax.grid(axis='x',alpha=.15)
            endpoints=[z for v in selected for z in [v['ci_lower'],v['ci_upper'],v['estimate']] if z is not None]+[0]
            lo,hi=min(endpoints),max(endpoints);pad=max(.003,(hi-lo)*.12);ax.set_xlim(lo-pad,hi+pad)
            ax.set_xlabel('Difference in predictive performance',fontsize=10)
        fig.suptitle('ECG + Demographics vs. '+('ECG Only' if sources[1].parameters.method=='ecg_cnn' else 'Demographics Only'),fontsize=14,y=.99)
        fig.text(.5,.936,f"Paired patient-cluster bootstrap · {saved['replicates']:,} replicates · 95% intervals",ha='center',fontsize=10)
        fig.text(.5,.024,'Fusion minus reference: negative favors reference; positive favors fusion. Zero = no difference.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.055,1,.91),h_pad=1.5,w_pad=1.4)
        e.save_figure('bootstrap_'+('ecg' if sources[1].parameters.method=='ecg_cnn' else 'demographics'),fig,
                      f"Fusion minus {reference}; paired patient-cluster bootstrap using {saved['replicates']:,} saved replicates. Points are observed differences; horizontal intervals are 95% bootstrap confidence intervals. The dashed zero line denotes no performance difference. Macro AUPRC is highlighted. Patients were resampled with replacement; every recording belonging to a sampled patient was retained, and both models used the identical resampled patients. No new bootstrap was run.",
                      {'sources':saved['sources'],'reference':second,'recordings':saved['recordings'],'patients':saved['patients'],'replicates':saved['replicates'],'rows':rows})
    loss_figure(e,[(r,task_name(t,e.tasks)) for t,r,_ in models if t.module_id=='project3_representation'],'classification_loss','Binary cross-entropy')


def loss_figure(e,models,name,ylabel):
    if not models:return
    plt=plot_style();fig,axes=plt.subplots(1,len(models),figsize=(8.4,3.4),squeeze=False);payload=[]
    for ax,(r,label) in zip(axes.flat,models):
        a=e.artifact(r,name='history.json');history=e.json(a.path);fact=e.json(e.artifact(r,name='training.json').path)
        ax.plot([v['epoch'] for v in history],[v['train_loss'] for v in history],color=COLORS['training'],label='Training')
        ax.plot([v['epoch'] for v in history],[v['validation_loss'] for v in history],color=COLORS['validation'],label='Validation')
        if fact.get('best_epoch') is not None:ax.axvline(fact['best_epoch'],color='#D55E00',ls=':',label=f"Selected epoch {fact['best_epoch']}")
        ax.set(title=label,xlabel='Epoch',ylabel=ylabel);ax.legend(fontsize=9);ax.grid(alpha=.12)
        payload.append({'task':r.task_id,'history':history,'best_epoch':fact.get('best_epoch')})
    fig.tight_layout()
    e.save_figure(name,fig,'Recorded training and validation loss. Dotted lines mark the selected minimum-validation-loss checkpoints; validation also informed model development, so these curves do not provide independent confirmation.',{'models':payload})


def retrieval_figures(e,request):
    plt=plot_style();r=e.result('pretrained_contrastive');saved=e.json(e.artifact(r,name='evaluation.json').path)
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.6),sharey=True);ks=[1,5,10];width=.24
    for ax,direction,title in zip(axes,['first_to_second','second_to_first'],['Image-to-Text','Text-to-Image']):
        for j,(label,key,color) in enumerate([('Trained','trained',COLORS['vae']),('Untrained','untrained',COLORS['validation']),('Uniform random','random','#777777')]):
            values=saved['strict'][direction] if key=='trained' else saved['untrained_baseline']['strict'][direction] if key=='untrained' else saved['random_baseline']
            ax.bar(np.arange(3)+(j-1)*width,[values['recall_at_'+str(k)] for k in ks],width=width,label=label,color=color)
        ax.set(title=title,xticks=range(3),xticklabels=['R@1','R@5','R@10'],ylabel='Exact-pair recall (proportion)');ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
    axes[1].legend(fontsize=9);fig.tight_layout()
    n=saved['strict']['first_to_second']['candidate_count']
    e.save_figure('retrieval_comparison',fig,f'Exact-pair retrieval on {n:,} validation queries and {n:,} candidates per direction. The untrained reference uses the same pretrained backbones with initialized projection heads; uniform random ranking is an analytical reference. The trained model exceeds both references but absolute recall remains limited.',{'strict':saved['strict'],'untrained':saved['untrained_baseline']['strict'],'random':saved['random_baseline']})
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.7),sharey=True)
    for ax,key,title in zip(axes,['strict','equivalent_caption_or_patient'],['Exact paired observation','Normalized-caption equivalence']):
        for direction,label,color in [('first_to_second','Image-to-Text',COLORS['image']),('second_to_first','Text-to-Image',COLORS['text'])]:
            curve=saved[key][direction]['recall_curve'];ax.plot(curve['k'],curve['recall'],color=color,label=label,lw=1.8)
        baseline=saved['random_baseline' if key=='strict' else 'equivalent_random_baseline']['recall_curve'];ax.plot(baseline['k'],baseline['recall'],'--',color='#555555',label='Uniform random')
        ax.set(title=title,xlabel='Number of retrieved candidates, K',ylabel='Recall@K (proportion)',ylim=(0,1));ax.legend(fontsize=9);ax.grid(alpha=.12)
    fig.tight_layout()
    e.save_figure('recall_curves',fig,f'Saved full-pool validation Recall@K curves, with {n:,} queries/candidates in each direction. Caption-equivalent positives are a sensitivity analysis for repeated normalized captions; they are not independent clinical relevance labels. Curves and random references are original saved values, not new rank calculations.',{'strict':{k:v['recall_curve'] for k,v in saved['strict'].items()},'equivalent':{k:v['recall_curve'] for k,v in saved['equivalent_caption_or_patient'].items()}})
    qualitative_figure(e,request,r)
    loss_figure(e,[(r,'Contrastive image–text projections')],'retrieval_loss','Contrastive objective')
    representation_figure(e,request)
    semantic_comparison(e)


def semantic_comparison(e):
    """Display all preselected concepts, without recomputing associations."""
    plt=plot_style();saved={t.parameters.input_artifact:e.json(e.artifact(e.by_id[t.task_id],'semantic_evaluation').path) for t in e.plan.tasks if t.parameters.method=='semantic_characterization'}
    branches=['image','text','joint'];concepts=list(saved['image']['concepts'])
    values=[[saved[b]['concepts'][c]['multilabel_binary_geometry_eta_squared'] for b in branches] for c in concepts]
    names=[saved['image']['concepts'][c]['name'] for c in concepts]
    fig,ax=plt.subplots(figsize=(8.0,4.8));matrix=np.asarray(values,dtype=float)
    im=ax.imshow(matrix,aspect='auto',vmin=0,cmap='YlGnBu')
    ax.set(xticks=range(3),xticklabels=['Image embedding','Text embedding','Joint embedding'],yticks=range(len(names)),yticklabels=names,title='Matched validation concept–embedding associations')
    ax.tick_params(labelsize=11,length=0)
    for row in range(len(names)):
        for col in range(3):
            ax.text(col,row,f'{matrix[row,col]:.3f}',ha='center',va='center',fontsize=10,color='white' if matrix[row,col]>.60*np.nanmax(matrix) else '#222222')
    fig.colorbar(im,ax=ax,label='Binary concept association (η²)',fraction=.045,pad=.04);fig.tight_layout()
    e.save_figure('semantic_comparison',fig,'Saved binary concept–embedding η² on the same validation observations for image, text and joint branches. Concepts were prespecified by training frequency and all eligible retained concepts are shown. η² describes the fraction of embedding variation associated with binary concept presence; it does not establish clinical relevance or a statistically significant difference between branches.',{'concepts':concepts,'labels':names,'branches':branches,'eta_squared':values,'observations':saved['image']['concepts'][concepts[0]]['observations']})


def qualitative_figure(e,request,result):
    plt=plot_style();saved=e.json(e.artifact(result,name='qualitative_examples.json').path)
    from PIL import Image
    root=Path(request.dataset.paired_image_text_root);archive=root/'valid_images.zip'
    # Only the validation archive is opened; never instantiate a loader for all folds.
    images=[];members=[]
    with zipfile.ZipFile(archive) as z:
        mapping={Path(n).stem:n for n in z.namelist() if not n.endswith('/')}
        for example in saved['examples']:
            member=mapping[example['query_id']];raw=z.read(member);images.append(Image.open(io.BytesIO(raw)).convert('RGB').copy())
            members.append({'archive':str(archive),'member':member,'image_sha256':hashlib.sha256(raw).hexdigest()})
    fig,axes=plt.subplots(len(images),2,figsize=(8.5,8.4),squeeze=False,gridspec_kw={'width_ratios':[1,2.6]})
    for row,(image,example) in enumerate(zip(images,saved['examples'])):
        axes[row,0].imshow(image);axes[row,0].axis('off')
        success=example['top3'][0]['strict_pair'];axes[row,0].set_title('Exact-pair success' if success else 'Exact-pair failure',fontsize=12)
        lines=['REFERENCE: '+example['reference_caption'][:290]+('…' if len(example['reference_caption'])>290 else '')]
        for rank,item in enumerate(example['top3'],1):
            caption=item['caption'];caption=caption[:160]+('…' if len(caption)>160 else '')
            lines.append(f"Rank {rank} · cosine {item['similarity']:.3f} · exact pair: {'yes' if item['strict_pair'] else 'no'}\n"+caption)
        text='\n\n'.join(textwrap.fill(v,width=70,replace_whitespace=True) for v in lines)
        axes[row,1].axis('off');axes[row,1].text(0,1,text,va='top',fontsize=11.2,linespacing=1.25,transform=axes[row,1].transAxes)
    fig.subplots_adjust(hspace=.18,wspace=.10,top=.96,bottom=.02,left=.02,right=.99)
    e.save_figure('retrieval_examples',fig,f"Validation image-to-text examples selected by the recorded rule: the lexicographically first exact-pair top-1 success and failure, when available. Rankings use all {saved['candidate_count']:,} candidates. Reference and retrieved captions are abbreviated for display; complete original captions and cosine scores are preserved in the supplement. Images and examples are unchanged, and no new retrieval calculation was performed.",{'examples':saved['examples'],'selection_policy':saved['policy'],'validation_images':members})


def representation_figure(e,request):
    plt=plot_style();tasks=[t for t in e.plan.tasks if t.parameters.method=='kmeans' and t.parameters.input_artifact in ('image','text','joint')]
    if not tasks:return
    # Producer source establishes what the already-saved diagnostic coordinates mean.
    runtime=e.json(e.directory/'runtime.json');source=Path(runtime['project4_root'])/'src/project4/modules/clustering.py'
    text=e.check(source).read_text()
    if 'view=PCA(n_components=2' not in text:raise ValueError('Projection method cannot be established from executed source')
    semantic=[e.json(e.artifact(r,'semantic_evaluation').path) for r in e.results if any(a.kind=='semantic_evaluation' for a in r.artifacts)]
    if not semantic:return
    cui=next(iter(semantic[0]['concepts']));concept=semantic[0]['concepts'][cui]['name']
    import pandas as pd
    annotation=pd.read_csv(e.check(request.dataset.auxiliary_annotations_path),dtype={'sample_id':str},keep_default_na=False).set_index('sample_id')
    fig,axes=plt.subplots(2,len(tasks),figsize=(8.7,6.0),squeeze=False);payload=[];chosen=None
    cmap=plt.get_cmap('tab20',max(t.parameters.n_clusters for t in tasks))
    for col,t in enumerate(tasks):
        r=e.by_id[t.task_id];coord=e.arrays(e.artifact(r,'diagnostic_coordinates').path);labels=e.arrays(e.artifact(r,'clusters').path)
        if not np.array_equal(coord['ids'],labels['ids']):raise ValueError('Coordinate/cluster identities differ')
        if chosen is None:chosen=np.random.default_rng(42).choice(len(coord['ids']),min(3000,len(coord['ids'])),replace=False)
        if payload and not np.array_equal(coord['ids'],np.asarray(payload[0]['all_ids'])):raise ValueError('Branch plot populations differ')
        x=coord['coordinates'][chosen];ids=coord['ids'][chosen].astype(str);y=np.array([cui in set(v.split(';')) for v in annotation.loc[ids,semantic[0]['source']]])
        axes[0,col].scatter(x[:,0],x[:,1],c=labels['labels'][chosen],cmap=cmap,vmin=0,vmax=cmap.N-1,s=5,alpha=.65,rasterized=True)
        axes[1,col].scatter(x[:,0],x[:,1],c=np.where(y,'#D55E00','#aab9c2'),s=5,alpha=.65,rasterized=True)
        axes[0,col].set_title(t.parameters.input_artifact.capitalize()+' embedding')
        for ax in axes[:,col]:ax.set(xlabel='PC1 (saved training projection)',ylabel='PC2');ax.tick_params(labelsize=9)
        payload.append({'branch':t.parameters.input_artifact,'all_ids':coord['ids'].astype(str).tolist(),'sample_ids':ids.tolist(),'coordinates':x.tolist(),'clusters':labels['labels'][chosen].tolist(),'concept_present':y.tolist(),'projection':'PCA, fitted during original execution; saved coordinates only'})
    from matplotlib.patches import Patch
    cluster_legend=[Patch(color=cmap(i),label=str(i+1)) for i in range(cmap.N)]
    fig.legend(handles=cluster_legend,loc='lower center',bbox_to_anchor=(.5,.04),ncol=12,title='Cluster index (branch-specific)',fontsize=9,handlelength=.7,columnspacing=.7,frameon=False)
    fig.legend(handles=[Patch(color='#D55E00',label=concept+' present'),Patch(color='#aab9c2',label='Concept absent')],loc='lower center',ncol=2,frameon=False)
    fig.suptitle('Training representations: clusters (top) and manual concept (bottom)',fontsize=12)
    fig.tight_layout(rect=(0,.16,1,.94))
    e.save_figure('representation_panels',fig,f'Saved training PCA coordinates for image, text and joint embeddings; an identical reproducible subset of up to 3,000 training observations is shown. Top: KMeans cluster indices (arbitrary within each branch; colors do not align clusters across branches). Bottom: the most frequent eligible training concept, {concept}, shown consistently across branches. PCA axes were fitted separately and cannot be compared numerically across panels. Quantitative clustering used the full representations, not these two-dimensional views. No projection was refitted.',{'concept':cui,'concept_name':concept,'branches':payload})


def mixed_figures(e):
    plt=plot_style();generation=[t for t in e.plan.tasks if t.module_id=='project2_generation']
    vae=next((t for t in generation if t.parameters.method=='tabular_vae'),None)
    if not vae:return
    evaluation={t.task_id:e.json(e.artifact(e.by_id[t.task_id],name='evaluation.json').path) for t in generation}
    mixed_associations(e,generation,evaluation)
    distributions(e,generation,evaluation)
    common_population(e)
    imputation(e)


def mixed_associations(e,generation,evaluation):
    plt=plot_style();base=evaluation[generation[0].task_id];columns=list(base['continuous'])+list(base['categorical'])
    # Preserve original feature order when possible, without changing associations.
    source=next(a for a in e.by_id[generation[0].task_id].artifacts if a.kind=='synthetic_samples')
    import pandas as pd
    columns=list(pd.read_csv(e.check(source.path),nrows=0));matrices=[];names=[]
    for key,t in [('real',generation[0])]+[('synthetic',t) for t in generation]:
        matrix=np.eye(len(columns));items=evaluation[t.task_id]['associations']
        for item in items:
            i,j=columns.index(item['feature_a']),columns.index(item['feature_b']);v=item[key];matrix[i,j]=matrix[j,i]=v if v is not None else np.nan
        matrices.append(matrix);names.append('Real validation (n='+str(base['n_reference'])+')' if key=='real' else ('VAE synthetic' if t.parameters.method=='tabular_vae' else 'Marginal synthetic')+' (n='+str(evaluation[t.task_id]['n_synthetic'])+')')
    fig,axes=plt.subplots(2,2,figsize=(8.5,6.9));short={'Age at admission':'Age','Admission type':'Admission','Marital status':'Marital','Discharge location':'Discharge','Length of stay':'LOS'};labels=[short.get(readable(c),readable(c)) for c in columns]
    cmap=plt.get_cmap('coolwarm').copy();cmap.set_bad('#dddddd')
    for ax,matrix,title in zip(axes.flat,matrices,names):
        im=ax.imshow(matrix,vmin=-1,vmax=1,cmap=cmap);ax.set_title(title,fontsize=11);ax.set_xticks(range(len(columns)),labels,rotation=40,ha='right');ax.set_yticks(range(len(columns)),labels);ax.tick_params(labelsize=10)
    axes[1,1].axis('off');axes[1,1].text(.03,.92,'Association measures\n\nNumerical pairs: Pearson r\nCategorical pairs: Cramér’s V\nMixed pairs: correlation ratio η\n\nCommon color scale: −1 to 1\nV and η are nonnegative.\nGrey: undefined.\nLOS: length of stay (days).',va='top',fontsize=11,linespacing=1.45)
    fig.subplots_adjust(left=.10,right=.88,bottom=.10,top=.94,hspace=.65,wspace=.70);cax=fig.add_axes([.92,.23,.022,.53]);fig.colorbar(im,cax=cax,label='Recorded association')
    e.save_figure('mixed_associations',fig,'Recorded real-validation and synthetic mixed-feature associations, using identical training-fitted categorical meanings. Pearson correlations are signed; Cramér’s V and η are nonnegative, so their scales are descriptive and not interchangeable effect sizes. Missingness is evaluated separately. Abbreviations: Admission, admission type; Marital, marital status; Discharge, discharge location; LOS, length of stay.',{'columns':columns,'matrices':[m.tolist() for m in matrices],'populations':names})


def distributions(e,generation,evaluation):
    plt=plot_style();import pandas as pd
    projection=next(r for r in e.results if any(a.kind=='population_records' for a in r.artifacts));records=pd.read_csv(e.check(e.artifact(projection,'population_records').path),keep_default_na=False,na_values=[''])
    numeric=list(evaluation[generation[0].task_id]['continuous']);categorical=list(evaluation[generation[0].task_id]['categorical']);fig,axes=plt.subplots(2,2,figsize=(8.6,6.5));lines=[]
    samples={t.task_id:pd.read_csv(e.check(e.artifact(e.by_id[t.task_id],'synthetic_samples').path),keep_default_na=False,na_values=['']) for t in generation}
    for ax,c in zip(axes[0],numeric[:2]):
        frames=[(records.loc[records.population.eq('train'),c],'Real training',COLORS['training']), (records.loc[records.population.eq('validation'),c],'Real validation',COLORS['validation'])]
        frames +=[(f[c], 'VAE synthetic' if t.parameters.method=='tabular_vae' else 'Marginal synthetic',COLORS['vae'] if t.parameters.method=='tabular_vae' else COLORS['reference']) for t in generation for f in [samples[t.task_id]]]
        bins=np.histogram_bin_edges(np.concatenate([f.dropna().to_numpy() for f,_,_ in frames]),bins=12)
        for f,label,color in frames:ax.hist(f.dropna(),bins=bins,density=True,histtype='step',lw=1.6,color=color,label=label)
        ax.set(xlabel=readable(c)+(' (years)' if 'age' in c else ' (days)'),ylabel='Density');ax.grid(alpha=.12)
        lines.append({'variable':c,'shared_bin_edges':bins.tolist(),'populations':[{'name':label,'values':f.dropna().tolist()} for f,label,_ in frames]})
    colors=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9']
    for ax,t in zip(axes[1],generation):
        ev=evaluation[t.task_id]
        for c,color in zip(categorical,colors):
            d=ev['categorical'][c];a=d['real_frequencies'];b=d['synthetic_frequencies'];levels=sorted(set(a)|set(b));ax.scatter([a.get(k,0) for k in levels],[b.get(k,0) for k in levels],s=28,color=color,label=readable(c),alpha=.85)
        ax.plot([0,1],[0,1],'--',color='#555555',lw=1);ax.set(title='VAE synthetic' if t.parameters.method=='tabular_vae' else 'Marginal synthetic',xlabel='Real validation proportion',ylabel='Synthetic proportion',xlim=(0,1),ylim=(0,1));ax.grid(alpha=.1)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,fontsize=10,frameon=False)
    handles,labels=axes[1,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=10,frameon=False)
    fig.tight_layout(rect=(0,.11,1,.92),h_pad=2.)
    e.save_figure('synthetic_distributions',fig,'Top: numerical distributions of real training, real validation and both synthetic populations, with shared histogram bins and original units. Bottom: observed-category proportions for each generator versus the same validation reference; the diagonal is equality. Colors identify variables, not patients. Rare race levels use the same training-fitted grouping. VAE records are complete; observed missingness is not reproduced.',{'numeric_histograms':lines,'categorical':{t.task_id:evaluation[t.task_id]['categorical'] for t in generation}})


def common_population(e):
    plt=plot_style();r=next(r for r in e.results if any(a.kind=='common_projection' for a in r.artifacts));a=e.artifact(r,'common_projection');z=e.arrays(a.path)
    import joblib
    model=joblib.load(e.check(e.artifact(r,'frozen_projection').path))
    if type(model).__name__!='PCA':raise ValueError('Common axes are not established as PCA')
    variance=model.explained_variance_ratio_.tolist();cluster=next(r for r in e.results if any(a.kind=='population_comparison' for a in r.artifacts));summary=e.json(e.artifact(cluster,'population_comparison').path)['populations']
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.8));markers={'train':'o','validation':'D','synthetic':'^'};names={'train':'Real training','validation':'Real validation','synthetic':'VAE synthetic'};colors={'train':COLORS['training'],'validation':COLORS['validation'],'synthetic':COLORS['synthetic']}
    for population in ['train','validation','synthetic']:
        axes[0].scatter(z[population][:,0],z[population][:,1],s=28 if population=='train' else 45,marker=markers[population],c=colors[population],alpha=.65,label=names[population]+f" (n={len(z[population])})",edgecolors='white',linewidths=.3)
    axes[0].set(xlabel=f'PC1 ({variance[0]*100:.1f}% training variance)',ylabel=f'PC2 ({variance[1]*100:.1f}%)',title='One training-fitted PCA space');axes[0].legend(fontsize=8.5)
    count=len(summary['train']['proportions']);xs=np.arange(count)
    for i,p in enumerate(['train','validation','synthetic']):axes[1].bar(xs+(i-1)*.25,summary[p]['proportions'],width=.25,color=colors[p],label=names[p])
    axes[1].set(xticks=xs,xticklabels=['Cluster '+str(i+1) for i in range(count)],ylabel='Population proportion',title='Assignments to fixed training centers',ylim=(0,1));axes[1].legend(fontsize=9);axes[1].grid(axis='y',alpha=.12);fig.tight_layout(w_pad=2)
    e.save_figure('common_population_structure',fig,'Real training, validation and VAE-synthetic records in the same saved PCA space, followed by allocation to the same saved training-derived KMeans centers. Preprocessing, PCA and cluster centers were fitted on real training observations and applied unchanged to the other populations. Cluster numbers are descriptive geometric partitions, not validated clinical patient subtypes.',{'variance_ratio':variance,'coordinates':{k:v.tolist() for k,v in z.items()},'population_summary':summary})


def imputation(e):
    plt=plot_style();r=e.result('tabular_vae','project2_imputation');ev=e.json(e.artifact(r,name='evaluation.json').path);pool=ev['pooled_imputation']['per_variable'];numeric=[c for c,v in pool.items() if 'vae_mae' in v];cat=[c for c,v in pool.items() if 'vae_accuracy' in v]
    fig=plt.figure(figsize=(8.6,7.4));gs=fig.add_gridspec(3,2,height_ratios=[1,1,1.15]);axes=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)];payload={}
    for col,c in enumerate(numeric[:2]):
        unit='years' if 'age' in c else 'days';v=pool[c];ax=axes[col]
        ax.bar([0,1],[v['vae_mae'],v['baseline_mae']],color=[COLORS['vae'],COLORS['reference']]);ax.set(title=readable(c),xticks=[0,1],xticklabels=['Conditional VAE','Median/mode'],ylabel=f'MAE ({unit})');ax.tick_params(axis='x',labelsize=9)
        ax=axes[2+col];items=list(ev['repeated_masks'].values());delta=[row['per_variable'][c]['vae_mae']-row['per_variable'][c]['baseline_mae'] if row['per_variable'][c]['vae_mae'] is not None else np.nan for row in items]
        ax.plot(range(1,len(items)+1),delta,'o-',color=COLORS['validation']);ax.axhline(0,color='#333333',ls='--');ax.set(title=readable(c)+': variation across masks',xlabel='Mask repetition',ylabel=f'VAE − reference\nMAE ({unit})',xticks=range(1,len(items)+1));ax.grid(alpha=.12);payload[c]={'pooled':v,'mask_differences':delta}
    ax=fig.add_subplot(gs[2,:]);xs=np.arange(len(cat));ax.bar(xs-.18,[pool[c]['vae_accuracy'] for c in cat],width=.36,color=COLORS['vae'],label='Conditional VAE');ax.bar(xs+.18,[pool[c]['baseline_accuracy'] for c in cat],width=.36,color=COLORS['reference'],label='Median/mode reference');ax.set(xticks=xs,xticklabels=[wrapped(readable(c),15) for c in cat],ylabel='Categorical accuracy\n(higher is better)',ylim=(0,1));ax.legend(fontsize=10);ax.grid(axis='y',alpha=.12)
    protocol=e.tasks[r.task_id].parameters
    fig.suptitle(f'Imputation on {protocol.mask_repeats} repeated {protocol.mask_rate:.0%} MCAR validation masks',fontsize=13)
    fig.tight_layout(rect=(0,.01,1,.95),h_pad=1.6)
    e.save_figure('imputation_performance',fig,'Pooled numerical MAE (top; lower is better), paired MAE differences for each artificial mask (middle), and pooled categorical accuracy (bottom; higher is better). Negative paired differences favor the VAE; zero denotes no difference. A gap denotes no evaluable entries for that mask. Both methods use identical masks on originally observed validation entries; naturally missing entries have unknown truth and are not scored. The same small patient cohort is reused across masks, so these are not independent replications. Values come from saved pooled and per-mask endpoints.',{'numeric':payload,'categorical':{c:pool[c] for c in cat},'mask_protocol':e.json(e.artifact(r,name='mask_protocol.json').path)})
