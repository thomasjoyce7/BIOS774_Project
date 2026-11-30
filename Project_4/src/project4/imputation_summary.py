"""Pooled scores from held-out predictions, never averages of nonlinear metrics."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score,f1_score

def summarize(truth,completed,baselines,masks,feature_types,train):
    if not masks or not (len(completed)==len(baselines)==len(masks)):raise ValueError('Artificial-mask repetition counts differ')
    if list(truth.columns)!=list(feature_types):raise ValueError('Artificial-mask variable ordering differs')
    for complete,baseline,mask in zip(completed,baselines,masks):
        if mask.shape!=truth.shape or mask.dtype!=bool:raise ValueError('Artificial-mask dimensions/type differ')
        if any(not frame.index.equals(truth.index) or not frame.columns.equals(truth.columns) for frame in (complete,baseline)):raise ValueError('Artificial-mask observation/variable alignment differs')
    variables={}
    for j,(column,kind) in enumerate(feature_types.items()):
        ys=[];preds=[];refs=[];patients=set();per=[]
        for complete,baseline,mask in zip(completed,baselines,masks):
            select=mask[:,j]
            if np.any(select & truth[column].isna().to_numpy()):raise ValueError('Natural missingness cannot be scored')
            observed=~mask[:,j]&truth[column].notna().to_numpy()
            original=truth.loc[observed,column].to_numpy();actual=complete.loc[observed,column].to_numpy()
            unchanged=np.allclose(actual.astype(float),original.astype(float),rtol=0,atol=0) if kind=='continuous' else np.array_equal(actual.astype(str),original.astype(str))
            if not unchanged:raise ValueError('Observed values changed')
            y=truth.loc[select,column].to_numpy();a=complete.loc[select,column].to_numpy();b=baseline.loc[select,column].to_numpy()
            ys.extend(y);preds.extend(a);refs.extend(b);patients.update(truth.index[select])
            if len(y):per.append(float(np.abs(a.astype(float)-y.astype(float)).mean()-np.abs(b.astype(float)-y.astype(float)).mean()) if kind=='continuous' else float(np.mean(a==y)-np.mean(b==y)))
        y=np.asarray(ys);a=np.asarray(preds);b=np.asarray(refs);n=len(y);item={'n_evaluated':n,'unique_patients':len(patients),'repetitions':len(masks)}
        if kind=='continuous':
            scale=float(train[column].std(ddof=0))
            for label,z in [('vae',a),('baseline',b)]:
                error=z.astype(float)-y.astype(float)
                item.update({label+'_mae':float(abs(error).mean()) if n else None,label+'_rmse':float(np.sqrt(np.mean(error**2))) if n else None,
                    label+'_normalized_rmse':float(np.sqrt(np.mean(error**2))/scale) if n and scale>0 else None})
            delta=item['vae_mae']-item['baseline_mae'] if n else None
        else:
            for label,z in [('vae',a),('baseline',b)]:
                item[label+'_accuracy']=float(np.mean(z==y)) if n else None
                item[label+'_balanced_accuracy']=float(balanced_accuracy_score(y.astype(str),z.astype(str))) if n else None
                item[label+'_macro_f1']=float(f1_score(y.astype(str),z.astype(str),average='macro',zero_division=0)) if n else None
            delta=item['vae_accuracy']-item['baseline_accuracy'] if n else None
        item.update(paired_difference=delta,mask_difference_min=min(per) if per else None,mask_difference_max=max(per) if per else None,
            zero_support_masks=sum(int(not m[:,j].any()) for m in masks))
        variables[column]=item
    return {'per_variable':variables,'protocol':'Concatenate scored truths/predictions across masks; errors/accuracy are paired. Difference is VAE minus the selected training reference. RMSE is computed from pooled squared errors; masks reuse patients and supply no independent-sample CI.'}
