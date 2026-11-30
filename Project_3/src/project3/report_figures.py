"""Publication-style figures from saved arrays and metrics; never fit or call an LLM."""
import io,json,textwrap,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from .io_utils import save_json

COLORS=['#246092','#b66321','#49815a','#925087','#666666']

def figures(directory,source,chosen,summary,context,request):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.facecolor':'white','figure.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    output=[];metrics=chosen.get('validation',{});attempt=source/chosen['directory']
    def save(fig,name,caption):
        fig.tight_layout();fig.savefig(directory/name,bbox_inches='tight');plt.close(fig);output.append((name,caption))
    history_path=attempt/'history.json'
    if history_path.exists():
        h=json.loads(history_path.read_text());fig,ax=plt.subplots(figsize=(7,2.7))
        for key,label,color in [('train_loss','Training',COLORS[0]),('validation_loss','Validation',COLORS[1])]:
            ax.plot([r['epoch'] for r in h],[r[key] for r in h],label=label,color=color,marker='o',markersize=3)
        ax.set(xlabel='Epoch evaluated (last may be partial)',ylabel='Objective loss');ax.legend()
        save(fig,'loss_curves.png','Training and validation loss. Partial epochs, when present, use only the recorded training rows; checkpoints minimize validation loss.')
    if request.objective=='classification':
        comparisons=[('Joint probe',metrics),('Fusion head',metrics.get('trained_fusion_head',{})),
            ('ECG head',metrics.get('ecg_only_neural_baseline',{})),
            ('ECG probe',metrics.get('ecg_only_neural_baseline',{}).get('linear_probe',{})),
            ('Demographics',metrics.get('demographics_only_baseline',{}))]
        comparisons=[(n,m) for n,m in comparisons if m.get('macro_auroc') is not None]
        if comparisons:
            fig,axes=plt.subplots(1,2,figsize=(8,3.1),gridspec_kw={'width_ratios':[1,1.35]})
            axes[0].barh([n for n,m in comparisons],[m['macro_auroc'] for n,m in comparisons],color=COLORS[:len(comparisons)])
            axes[0].set(xlim=(0,1),xlabel='Validation macro AUROC')
            for i,(name,m) in enumerate(comparisons):
                values=m.get('auroc_per_label',[])
                if values:axes[1].plot(summary.get('label_names',list(range(len(values)))),values,marker='o',label=name,color=COLORS[i])
            axes[1].set(ylim=(0,1),ylabel='Validation AUROC');axes[1].legend(fontsize=7)
            save(fig,'classification_comparisons.png','Macro and per-label AUROC. Direct neural heads and independently fitted linear probes are distinct evaluation protocols. Small fusion gains require uncertainty assessment.')
        arrays_path=attempt/'validation_embeddings.npz';train_path=attempt/'train_embeddings.npz'
        if arrays_path.exists() and train_path.exists():
            from sklearn.decomposition import PCA
            with np.load(train_path,allow_pickle=False) as t,np.load(arrays_path,allow_pickle=False) as v:
                pca=PCA(n_components=2,random_state=0).fit(t['joint']);z=pca.transform(v['joint']);y=v['targets']
            fig,axes=plt.subplots(1,5,figsize=(8,2.1),sharex=True,sharey=True)
            for i,ax in enumerate(axes):
                ax.scatter(z[:,0],z[:,1],s=5,c=np.where(y[:,i]>0,COLORS[1],'#bbbbbb'),alpha=.6)
                ax.set_title(summary.get('label_names',['NORM','MI','STTC','CD','HYP'])[i]);ax.set_xlabel('PC 1')
            axes[0].set_ylabel('PC 2')
            save(fig,'label_pca.png','Exploratory validation joint embeddings projected using PCA fitted on training embeddings. Each panel independently overlays one binary label (orange: positive; gray: negative); multilabel records may be positive in several panels. Separation is not evidence of clinical utility.')
    if request.objective=='retrieval' and 'strict' in metrics:
        base=context.get('original_validation',{}) if context else {}
        tag='Pretrained' if any(e.get('initialization')=='pretrained' for e in chosen['plan']['encoders']) else 'Lightweight'
        models=[('Original',base),(tag+', initial',metrics.get('untrained_baseline',{})),(tag+', trained',metrics)]
        models=[(n,m) for n,m in models if m.get('strict')]
        fig,axes=plt.subplots(1,2,figsize=(8,2.9),sharey=True);x=np.arange(3);width=.22
        for j,key in enumerate(['first_to_second','second_to_first']):
            for i,(name,m) in enumerate(models):
                axes[j].bar(x+(i-(len(models)-1)/2)*width,[m['strict'][key][f'recall_at_{k}'] for k in [1,5,10]],width,label=name,color=COLORS[i])
            axes[j].plot(x,[metrics['random_baseline'][f'recall_at_{k}'] for k in [1,5,10]],color='black',linestyle='--',label='Uniform random')
            axes[j].set(xticks=x,xticklabels=['R@1','R@5','R@10'],title=['Image to text','Text to image'][j]);axes[j].legend(fontsize=6.5)
        axes[0].set_ylabel('Validation strict-pair recall')
        save(fig,'retrieval_comparisons.png',f"Direction-specific strict-pair retrieval with {metrics['strict']['first_to_second']['query_count']:,} validation queries and {metrics['strict']['first_to_second']['candidate_count']:,} candidates per direction. All displayed model comparisons use this same pool. Dashed lines show expected uniform random ranking.")
        output+=recall_curve_figure(directory,metrics,'validation')
        try:
            example=_qualitative(directory,attempt,request,plt)
            if example:output.append(example)
        except (FileNotFoundError,KeyError) as exc:
            save_json(directory/'qualitative_status.json',{'status':'omitted_missing_artifact','error_type':type(exc).__name__})
    return output


def _qualitative(directory,attempt,request,plt):
    """Saved normalized validation embeddings suffice; no checkpoint inference or test images."""
    from .data import DataBundle
    path=attempt/'validation_embeddings.npz'
    if not path.exists():return None
    with np.load(path,allow_pickle=False) as a:
        ids=a['ids'];first=a['image'].astype('float64');second=a['text'].astype('float64')
    first/=np.maximum(np.linalg.norm(first,axis=1,keepdims=True),1e-12)
    second/=np.maximum(np.linalg.norm(second,axis=1,keepdims=True),1e-12)
    bundle=DataBundle(request);frame=bundle.frames['validation'].set_index('id').loc[ids]
    best=[]
    for start in range(0,len(ids),128):best.extend(np.argmax(first[start:start+128]@second.T,axis=1).tolist())
    success=[i for i,j in enumerate(best) if i==j];failure=[i for i,j in enumerate(best) if i!=j]
    selected=[]
    for candidates in [success,failure]:
        if candidates:selected.append(min(candidates,key=lambda i:str(ids[i])))
    if not selected:return None
    fig,axes=plt.subplots(len(selected),2,figsize=(8,3.0*len(selected)),squeeze=False,gridspec_kw={'width_ratios':[1,2.6]})
    audit=[]
    def short(s,n=165):return s if len(s)<=n else s[:n-3]+'...'
    for row_index,i in enumerate(selected):
        row=frame.iloc[i];scores=first[i]@second.T;order=np.lexsort((np.arange(len(ids)),-scores))[:3]
        with zipfile.ZipFile(row.archive) as z,Image.open(io.BytesIO(z.read(row.member))) as im:axes[row_index,0].imshow(im.convert('RGB'))
        axes[row_index,0].axis('off');axes[row_index,0].set_title('Exact pair first' if best[i]==i else 'Exact pair missed',fontsize=9)
        text=['Reference: '+short(str(row.Caption))]
        for rank,j in enumerate(order,1):text.append(f'{rank}. cosine {scores[j]:.3f}; paired: {"yes" if j==i else "no"}. '+short(str(frame.iloc[j].Caption)))
        axes[row_index,1].axis('off');axes[row_index,1].text(0,1,'\n\n'.join(textwrap.fill(t,76) for t in text),va='top',fontsize=7.8,transform=axes[row_index,1].transAxes)
        audit.append({'query_id':str(ids[i]),'reference_caption':str(row.Caption),'top3':[{'id':str(ids[j]),'caption':str(frame.iloc[j].Caption),'similarity':float(scores[j]),'strict_pair':bool(j==i)} for j in order]})
    fig.tight_layout();fig.savefig(directory/'qualitative_retrieval.png',dpi=160,bbox_inches='tight');plt.close(fig)
    save_json(directory/'qualitative_examples.json',{'split':'validation','policy':'lexicographically smallest observation ID among strict top-1 successes and failures; each shown if available','candidate_count':len(ids),'examples':audit,'source':'saved embeddings; no inference'})
    return ('qualitative_retrieval.png','Reproducible validation image-to-caption examples: the lexicographically first exact-pair success and failure, when available, ranked against the entire saved candidate pool. Captions are truncated for display; full text and cosine scores are saved separately. These examples do not establish clinical relevance.')


def recall_curve_figure(directory,metrics,split):
    """Full 1..500 curves already computed from the entire designated rank pool."""
    import matplotlib.pyplot as plt
    if not metrics.get('strict',{}).get('first_to_second',{}).get('recall_curve'):return []
    fig,axes=plt.subplots(1,2,figsize=(8,3),sharey=True)
    for ax,key,title in zip(axes,['strict','equivalent_caption_or_patient'],['Strict pairs','Repeated-caption-aware']):
        for direction,label in [('first_to_second','Image to text'),('second_to_first','Text to image')]:
            curve=metrics.get(key,{}).get(direction,{}).get('recall_curve')
            if curve:ax.plot(curve['k'],curve['recall'],label=label)
        baseline=metrics.get('random_baseline' if key=='strict' else 'equivalent_random_baseline',{}).get('recall_curve')
        if baseline:ax.plot(baseline['k'],baseline['recall'],'k--',label='Uniform random')
        ax.set(xlabel='K',ylabel='Recall@K',title=title,xlim=(1,500),ylim=(0,1));ax.legend(fontsize=6.5)
    fig.tight_layout();name=split+'_recall_curve.png';fig.savefig(Path(directory)/name,dpi=160,bbox_inches='tight');plt.close(fig)
    n=metrics['strict']['first_to_second']['candidate_count']
    return [(name,f'{split.capitalize()} Recall@K for K=1 through 500 using all {n:,} candidates in each direction. Strict and repeated-caption-aware protocols have separate same-pool uniform random expectations; relative gains do not establish practical retrieval quality.')]
