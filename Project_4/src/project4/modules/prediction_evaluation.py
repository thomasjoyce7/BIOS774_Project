"""Patient-cluster bootstrap of recording-level metrics with paired contrasts."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
from ..contracts import Metric
from ..io import artifact,save_json
from .common import checked


def metric_vector(y,p,labels,requested,fixed_defined=None):
    defined=np.array([len(np.unique(y[:,i]))==2 for i in range(y.shape[1])])
    fixed=defined if fixed_defined is None else fixed_defined
    output={}
    for kind,function in [('auroc',roc_auc_score),('auprc',average_precision_score),('f1',None)]:
        values=[float(f1_score(y[:,i],p[:,i]>=.5,zero_division=0)) if kind=='f1' else float(function(y[:,i],p[:,i])) if defined[i] else None for i in range(y.shape[1])]
        if 'macro_'+kind in requested:
            use=np.arange(len(labels)) if kind=='f1' else np.flatnonzero(fixed)
            output['macro_'+kind]=float(np.mean([values[i] for i in use])) if len(use) and all(values[i] is not None for i in use) else None
        if 'per_label_'+kind in requested:
            output.update({label+'/'+kind:values[i] for i,label in enumerate(labels)})
    return output


def patient_bootstrap(y,predictions,groups,labels,requested,repetitions=1000,seed=42):
    groups=np.asarray(groups,dtype=str);unique=np.unique(groups);members=[np.flatnonzero(groups==g) for g in unique]
    fixed=np.array([len(np.unique(y[:,i]))==2 for i in range(y.shape[1])]);estimates=[metric_vector(y,p,labels,requested,fixed) for p in predictions]
    draws=[{k:[] for k in estimates[0]} for _ in range(len(predictions)+int(len(predictions)==2))]
    rng=np.random.default_rng(seed)
    for _ in range(repetitions):
        rows=np.concatenate([members[i] for i in rng.integers(0,len(unique),len(unique))])
        values=[metric_vector(y[rows],p[rows],labels,requested,fixed) for p in predictions]
        for i,v in enumerate(values):
            for k,score in v.items():
                if score is not None:draws[i][k].append(score)
        if len(values)==2:
            for k in values[0]:
                if values[0][k] is not None and values[1][k] is not None:draws[-1][k].append(values[0][k]-values[1][k])
    rows=[]
    for i,values in enumerate(draws):
        for name,samples in values.items():
            estimate=(estimates[0][name]-estimates[1][name] if estimates[0][name] is not None and estimates[1][name] is not None else None) if i==len(predictions) else estimates[i][name]
            lower,upper=np.quantile(samples,[.025,.975]).tolist() if len(unique)>=2 and len(samples)>=max(10,repetitions//2) else (None,None)
            rows.append({'source':'first_minus_second' if i==len(predictions) else 'model_'+str(i+1),'metric':name,'estimate':estimate,'ci_lower':lower,'ci_upper':upper,'valid_replicates':len(samples)})
    return rows


def execute(task,data,directory,parents,seed):
    import matplotlib
    matplotlib.use('Agg')
    files=[a for p in parents for a in p.artifacts if a.kind=='predictions']
    if len(files) not in (1,2):raise ValueError('Select one model or two paired validation prediction sources')
    values=[]
    for item in files:
        with np.load(checked(item),allow_pickle=False) as saved:
            if 'probabilities' not in saved:raise ValueError('Classification bootstrap requires retained probabilities')
            values.append((saved['ids'].astype(str),saved['targets'],saved['probabilities']))
    ids,y,_=values[0]
    if ids.tolist()!=data.splits.index[data.splits.eq('validation')].tolist():raise ValueError('Bootstrap/subgroup population must equal validation')
    if any(not np.array_equal(ids,v[0]) or not np.array_equal(y,v[1]) for v in values[1:]):raise ValueError('Paired predictions/outcomes are not aligned')
    if not np.array_equal(y,data.targets.loc[ids].to_numpy()) or any(v[2].shape!=y.shape or not np.isfinite(v[2]).all() or (v[2]<0).any() or (v[2]>1).any() for v in values):raise ValueError('Prediction target contract or probability range is invalid')
    if not data.spec.group_column:raise ValueError('Patient-level evaluation requires explicit group IDs')
    groups=data.metadata.loc[ids,data.spec.group_column].astype(str).to_numpy();labels=list(data.targets.columns);metrics=[]
    if task.parameters.method=='prediction_bootstrap':
        rows=patient_bootstrap(y,[v[2] for v in values],groups,labels,task.parameters.bootstrap_metrics,task.parameters.bootstrap_replicates,seed)
        detail={'rows':rows,'recordings':len(ids),'patients':len(set(groups)),'replicates':task.parameters.bootstrap_replicates,'seed':seed,
            'contrast':'first dependency minus second dependency','sources':[p.task_id for p in parents],
            'estimand':'Recording-level metrics with patient-cluster resampling; all recordings of a sampled patient are retained, with replacement. Same resampled rows for paired models.',
            'undefined_policy':'Macro AUROC/AP use the fixed full-population defined label set; draws missing either class for a required label are omitted, never zero-filled.',
            'interpretation':'Percentile 95% intervals. Containing zero is not evidence of equivalence; repeated validation remains adaptive development.'}
        for row in rows:
            for key in ['estimate','ci_lower','ci_upper']:
                metrics.append(Metric(name=row['source']+'/'+row['metric']+'/'+key,value=row[key],split='validation',n=len(set(groups)),definition=detail['estimand']+'; '+detail['contrast'],undefined_reason='Undefined metric or insufficient valid bootstrap draws' if row[key] is None else None))
    else:
        variable=task.parameters.subgroup_variable
        if data.evaluation_metadata is None or variable not in data.evaluation_metadata:raise ValueError('Subgroup variable is not registered evaluation metadata')
        column=data.evaluation_metadata.loc[ids,variable]
        if variable=='age':
            age=pd.to_numeric(column,errors='coerce').where(lambda x:(x>=0)&(x<=89));column=pd.cut(age,[-1,39,59,79,89],labels=['under40','40to59','60to79','80to89']).astype(object).fillna('unknown')
        else:column=column.fillna('unknown').astype(str)
        rows=[]
        for group in sorted(column.unique(),key=str):
            use=column.eq(group).to_numpy();patients=len(set(groups[use]));enough=use.sum()>=task.parameters.min_support and patients>=5
            for i,v in enumerate(values):
                measured=metric_vector(y[use],v[2][use],labels,task.parameters.bootstrap_metrics) if enough else {}
                # Small positive/negative strata cannot support useful label metrics.
                supported=(y[use].sum(axis=0)>=5)&((1-y[use]).sum(axis=0)>=5)
                for name in measured:
                    if name.startswith('macro_') and not supported.all():measured[name]=None
                    elif '/' in name and not supported[labels.index(name.rsplit('/',1)[0])]:measured[name]=None
                rows.append({'group':str(group),'source':i+1,'recordings':int(use.sum()),'patients':patients,'metrics':measured,'support_sufficient':bool(enough)})
        detail={'variable':variable,'rows':rows,'minimum_recordings':task.parameters.min_support,'minimum_patients':5,'minimum_label_positives_and_negatives':5,'scope':'Descriptive optional subgroup evaluation; no causal/equivalence claim and no subgroup-driven tuning.'}
    path=directory/'prediction_evaluation.json';save_json(path,detail)
    import matplotlib.pyplot as plt
    if task.parameters.method=='prediction_bootstrap':
        selected=[r for r in rows if r['source']==('first_minus_second' if len(files)==2 else 'model_1') and r['estimate'] is not None]
        fig,ax=plt.subplots(figsize=(8,max(3,.3*len(selected))))
        for i,row in enumerate(selected):
            ax.scatter(row['estimate'],i,color='tab:blue')
            if row['ci_lower'] is not None:ax.plot([row['ci_lower'],row['ci_upper']],[i,i],color='tab:blue')
        ax.set(yticks=np.arange(len(selected)),yticklabels=[r['metric'] for r in selected],xlabel='First minus second metric' if len(files)==2 else 'Validation metric',title='Patient-cluster bootstrap, percentile 95% intervals');ax.axvline(0,color='gray',lw=.8);fig.tight_layout();fig.savefig(directory/'bootstrap_comparison.png',dpi=150);plt.close(fig)
    artifacts=[artifact(path,'prediction_evaluation','validation')]
    if (directory/'bootstrap_comparison.png').exists():artifacts.append(artifact(directory/'bootstrap_comparison.png','visualization','validation'))
    return metrics,artifacts,[detail.get('interpretation',detail.get('scope',''))]
