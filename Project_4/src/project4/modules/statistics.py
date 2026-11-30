"""Bounded descriptive, association and paired comparison tools; no causal claims."""
import numpy as np
import pandas as pd
from scipy import stats
from ..contracts import Metric
from ..io import artifact,save_json
from .common import checked


def bh_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float);order=np.argsort(p);q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    result=np.empty(len(p));result[order]=np.clip(q,0,1);return result


def bootstrap_mean(values,groups,repetitions,seed):
    table=pd.DataFrame({'value':values,'group':groups})
    if table.value.isna().any(): raise ValueError('Bootstrap values cannot be missing')
    # Equal weighting of independent groups is an explicit group-level estimand.
    units=table.groupby('group',sort=True).value.mean().to_numpy()
    if len(units)<2: return float(units.mean()),None,None,len(units)
    rng=np.random.default_rng(seed)
    sampled=units[rng.integers(0,len(units),size=(repetitions,len(units)))].mean(axis=1)
    low,high=np.quantile(sampled,[.025,.975]);return float(units.mean()),float(low),float(high),len(units)


def execute(task,data,directory,parents,seed):
    if task.parameters.method in ('prediction_bootstrap','subgroup_evaluation'):
        from .prediction_evaluation import execute
        return execute(task,data,directory,parents,seed)
    method=task.parameters.method;metrics=[];details={};warnings=['Associations and differences are descriptive, not causal effects.']
    frame=data.matrix(task.input_modalities,'train').copy() if method!='prediction_comparison' else None
    if method=='prediction_comparison':
        files=[a for p in parents for a in p.artifacts if a.kind=='predictions']
        if len(files)!=2: raise ValueError('Comparison requires exactly two validation prediction sources')
        values=[]
        for item in files:
            with np.load(checked(item),allow_pickle=False) as archive:
                ids=archive['ids'].astype(str);truth=archive['targets']
                estimate=archive['probabilities'] if 'probabilities' in archive and archive['probabilities'].shape==truth.shape else archive['predictions']
                loss=np.abs(estimate-truth).reshape(len(ids),-1).mean(axis=1) if truth.dtype.kind in 'biuf' else (estimate!=truth).reshape(len(ids),-1).mean(axis=1)
                values.append((ids,truth,loss))
        if not np.array_equal(values[0][0],values[1][0]) or not np.array_equal(values[0][1],values[1][1]): raise ValueError('Prediction populations/outcomes differ')
        ids=values[0][0]
        if ids.tolist()!=data.splits.index[data.splits.eq('validation')].tolist(): raise ValueError('Comparison population differs from validation split')
        groups=data.metadata.loc[ids,data.spec.group_column].astype(str).to_numpy() if data.spec.group_column else ids
        effect,low,high,n=bootstrap_mean(values[0][2]-values[1][2],groups,task.parameters.bootstrap_replicates,seed)
        for name,value in [('mean_loss_difference',effect),('ci_lower',low),('ci_upper',high)]:
            metrics.append(Metric(name=name,value=value,split='validation',n=n,unit='loss difference',definition='First minus second paired loss; equal-weight group means and cluster-bootstrap 95% percentile CI',undefined_reason='Fewer than two independent groups' if value is None else None))
        details={'ids':ids.tolist(),'bootstrap_seed':seed,'bootstrap_replicates':task.parameters.bootstrap_replicates}
    elif method=='descriptive':
        details={'summary':frame.describe(include='all').replace([np.inf,-np.inf],np.nan).astype(object).where(lambda x:x.notna(),None).to_dict(),
                 'missingness':frame.isna().sum().to_dict(),'population':'train'}
        clusters=[a for p in parents for a in p.artifacts if a.kind=='clusters']
        if clusters:
            if len(clusters)!=1: raise ValueError('Ambiguous cluster characterization')
            with np.load(checked(clusters[0]),allow_pickle=False) as archive: ids,labels=archive['ids'].astype(str),archive['labels']
            if not set(ids)<=set(frame.index): raise ValueError('Cluster IDs outside statistical population')
            selected=frame.loc[ids].select_dtypes(include=['number']).copy()
            selected['__cluster__']=labels
            details['cluster_means']=selected.groupby('__cluster__').mean().astype(object).where(lambda x:x.notna(),None).to_dict()
            details['cluster_counts']={str(k):int((labels==k).sum()) for k in set(labels)}
    elif method=='correlation':
        numeric=frame.select_dtypes(include=['number']).iloc[:,:50]
        if data.spec.group_column: numeric=numeric.groupby(data.metadata.loc[numeric.index,data.spec.group_column]).mean()
        rows=[]
        for i,a in enumerate(numeric):
            for b in list(numeric)[i+1:]:
                pair=numeric[[a,b]].dropna()
                if len(pair)<3 or pair[a].nunique()<2 or pair[b].nunique()<2: continue
                value,p=(stats.pearsonr if task.parameters.correlation=='pearson' else stats.spearmanr)(pair[a],pair[b])
                rows.append({'first':a,'second':b,'correlation':float(value),'p_value':float(p),'n':len(pair)})
        for row,q in zip(rows,bh_adjust([r['p_value'] for r in rows])): row['q_value']=float(q)
        details={'correlations':rows,'multiple_testing':'Benjamini-Hochberg across reported pairs; first 50 numeric variables','unit':'group means when groups supplied'}
    elif method=='group_comparison':
        variable=task.parameters.variable;condition=task.parameters.comparison_variable
        if variable not in frame or not pd.api.types.is_numeric_dtype(frame[variable]): raise ValueError('Group comparison requires an explicit numeric feature')
        cond=frame[condition] if condition in frame else data.metadata[condition] if condition in data.metadata else None
        if cond is None: raise ValueError('Unknown comparison condition')
        table=pd.DataFrame({'value':frame[variable],'condition':cond.loc[frame.index]})
        table['unit']=data.metadata.loc[frame.index,data.spec.group_column] if data.spec.group_column else frame.index
        table=table.dropna().groupby(['unit','condition'],as_index=False).value.mean()
        levels=sorted(table.condition.unique(),key=str)
        if len(levels)!=2: raise ValueError('This module compares exactly two conditions')
        a,b=[table[table.condition.eq(c)].set_index('unit').value for c in levels]
        if task.parameters.test in ('paired_t','wilcoxon'):
            shared=a.index.intersection(b.index);a,b=a.loc[shared],b.loc[shared]
            if len(shared)<2: raise ValueError('Paired comparisons require >=2 matched groups')
            result=(stats.ttest_rel if task.parameters.test=='paired_t' else stats.wilcoxon)(a,b)
            effect,low,high,n=bootstrap_mean((a-b).to_numpy(),shared,task.parameters.bootstrap_replicates,seed)
        else:
            if set(a.index)&set(b.index): raise ValueError('Repeated units across conditions require a paired test')
            if min(len(a),len(b))<2: raise ValueError('Each independent group requires >=2 units')
            result=stats.ttest_ind(a,b,equal_var=False) if task.parameters.test=='welch' else stats.mannwhitneyu(a,b,alternative='two-sided')
            rng=np.random.default_rng(seed);rep=task.parameters.bootstrap_replicates
            estimates=np.asarray(a)[rng.integers(0,len(a),(rep,len(a)))].mean(1)-np.asarray(b)[rng.integers(0,len(b),(rep,len(b)))].mean(1)
            effect=float(a.mean()-b.mean());low,high=map(float,np.quantile(estimates,[.025,.975]));n=len(a)+len(b)
        for name,value in [('mean_difference',effect),('ci_lower',low),('ci_upper',high),('p_value',float(result.pvalue))]:
            finite=value is not None and np.isfinite(value)
            metrics.append(Metric(name=name,value=float(value) if finite else None,split='train',n=n,unit='feature units' if name!='p_value' else 'probability',definition=f'{task.parameters.test}; first condition minus second, bootstrap percentile CI',undefined_reason='Degenerate comparison' if not finite else None))
        details={'conditions':list(map(str,levels)),'variable':variable,'bootstrap_seed':seed,'group_means_used':bool(data.spec.group_column),'multiple_testing':'One prespecified comparison; no adjustment required'}
    else: raise ValueError('Unsupported statistical method')
    path=directory/'statistics.json';save_json(path,details)
    return metrics,[artifact(path,'statistics','validation' if method=='prediction_comparison' else 'train')],warnings
