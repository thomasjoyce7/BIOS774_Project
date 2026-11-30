"""Narrow extensions around the existing Project 2 mixed-table implementation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import save_json,artifact
from ..modules.common import checked


def types_for(data,train):
    types={c:'continuous' if pd.api.types.is_numeric_dtype(train[c]) else 'categorical' for c in train}
    for m in data.spec.modalities:
        for name,kind in m.feature_types.items():
            if m.name+':'+name in types:types[m.name+':'+name]=kind
    return types


def evaluate_synthetic(task,data,directory,parents,runtime,seed):
    import sys
    sys.path.insert(0,str(Path(runtime.project2_root)/'src'))
    from Project2.integration import plan_table
    from Project2.evaluation import evaluate
    from .project2 import native_metrics
    items=[a for p in parents for a in p.artifacts if a.kind=='synthetic_samples' and a.path.endswith('.csv')]
    if len(items)!=1:raise ValueError('Fidelity requires exactly one synthetic table producer')
    train=data.matrix(task.input_modalities,'train');valid=data.matrix(task.input_modalities,'validation')
    generated=pd.read_csv(checked(items[0]),keep_default_na=False,na_values=[''])
    if list(generated)!=list(train):raise ValueError('Synthetic feature order differs')
    types=types_for(data,train)
    states=[a for p in parents for a in p.artifacts if a.kind=='category_mapping']
    if states:
        from Project2.category_grouping import CategoryGrouper
        grouper=CategoryGrouper.from_dict(json.loads(Path(checked(states[0])).read_text()),types)
        train,valid,generated=[grouper.transform(f) for f in [train,valid,generated]]
    metrics=evaluate(generated,valid,train,{'feature_types':types},plan_table(types,'synthetic_generation').evaluation,reference_name='validation')
    metrics['clinical_range_diagnostics']=clinical_diagnostics(generated)
    path=directory/'fidelity.json';save_json(path,metrics)
    return native_metrics(metrics,len(valid)),[artifact(path,'synthetic_fidelity','validation')],[
        'Fidelity consumes the hashed upstream synthetic records and uses held-out real validation patients; no privacy or clinical guarantee.']


def clinical_diagnostics(generated):
    out={}
    for c in generated:
        name=c.split(':')[-1]
        if name=='length_of_stay_days':out['negative_length_of_stay']=int((generated[c]<0).sum())
        if name=='age_at_admission':out['age_outside_0_120']=int(((generated[c]<0)|(generated[c]>120)).sum())
    return out


def reference_generation(task,train,valid,types,native,seed):
    from Project2.integration import plan_table
    from Project2.evaluation import evaluate
    from Project2.category_grouping import CategoryGrouper
    grouper=CategoryGrouper(types,[v.model_dump() for v in task.parameters.category_grouping]).fit(train)
    train,valid=[grouper.transform(f) for f in [train,valid]]
    save_json(native/'category_grouping.json',grouper.to_dict())
    rng=np.random.default_rng(seed);n=task.parameters.n_samples
    if task.parameters.method=='bootstrap_records':
        generated=train.iloc[rng.integers(len(train),size=n)].reset_index(drop=True)
    else:
        generated=pd.DataFrame({c:train[c].iloc[rng.integers(len(train),size=n)].to_numpy() for c in train})
    generated.to_csv(native/'synthetic_data.csv',index=False)
    plan=plan_table(types,'synthetic_generation')
    metrics=evaluate(generated,valid,train,{'feature_types':types},plan.evaluation,reference_name='validation')
    metrics['clinical_range_diagnostics']=clinical_diagnostics(generated)
    save_json(native/'evaluation.json',metrics)
    save_json(native/'reference.json',{'method':task.parameters.method,'fit_split':'train','seed':seed,
        'limitations':'Bootstrap reproduces original records; marginal sampling destroys associations. Neither supplies a privacy guarantee.'})
    return {'generated':generated,'metrics':metrics,'plan':plan,'grouper':grouper}


def synthetic_features(train,valid,generated,directory):
    """Train-fitted encoding shared by all three populations; never refit on synthetic."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler,OneHotEncoder
    numeric=list(train.select_dtypes(include=['number']).columns);categorical=[c for c in train if c not in numeric]
    transforms=[]
    if numeric:transforms.append(('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric))
    if categorical:
        transforms.append(('categorical',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),categorical))
    prep=ColumnTransformer(transforms).fit(train)
    path=directory/'synthetic_features.npz'
    np.savez_compressed(path,train_X=prep.transform(train),validation_X=prep.transform(valid),synthetic_X=prep.transform(generated),
        train_ids=np.asarray(train.index,dtype=str),validation_ids=np.asarray(valid.index,dtype=str),
        synthetic_ids=np.asarray([f'generated-{i:06d}' for i in range(len(generated))]))
    import joblib
    joblib.dump(prep,directory/'comparison_preprocessing.joblib')
    item=artifact(path,'synthetic_features','train_validation_synthetic');item.fit_scope='train_only'
    return item


def imputation_diagnostics(task,train,valid,types,native,output,seed,device):
    from Project2.imputation import mcar_mask,hide_values,fit_baseline,baseline_complete,evaluate_imputation,load_imputer,conditional_complete
    from Project2.constraints import bounds_for
    from sklearn.metrics import balanced_accuracy_score,f1_score
    model,prep=load_imputer(native,output['plan'],device)
    results=[];masks={};all_details={};completions=[];baselines=[]
    for repeat in range(task.parameters.mask_repeats):
        mask=mcar_mask(valid,task.parameters.mask_rate,seed+101+repeat)
        partial=hide_values(valid,mask)
        completed=conditional_complete(model,prep,partial,device,bounds=bounds_for(output['plan']))
        reference=fit_baseline(train,types)
        if task.parameters.imputation_reference=='median_mode':
            reference.update({c:float(train[c].median()) for c,k in types.items() if k=='continuous'})
        baseline=baseline_complete(partial,reference)
        assert not (mask & valid.isna().to_numpy()).any()
        assert completed.where(partial.notna()).equals(partial)
        measured=evaluate_imputation(valid,completed,baseline,mask,types)
        for j,(c,kind) in enumerate(types.items()):
            select=mask[:,j];truth=valid.loc[select,c]
            if not len(truth):continue
            d=measured['per_variable'][c]
            if kind=='continuous':
                scale=float(train[c].std(ddof=0))
                d['training_sd']=scale
                for name in ['vae','baseline']:
                    d[name+'_normalized_rmse']=d[name+'_rmse']/scale if scale>0 else None
            else:
                for name,pred in [('vae',completed),('baseline',baseline)]:
                    d[name+'_balanced_accuracy']=float(balanced_accuracy_score(truth.astype(str),pred.loc[select,c].astype(str)))
                    d[name+'_macro_f1']=float(f1_score(truth.astype(str),pred.loc[select,c].astype(str),average='macro',zero_division=0))
        completions.append(completed);baselines.append(baseline)
        results.append(measured);masks['mask_'+str(repeat)]=mask
        partial.to_csv(native/f'masked_input_{repeat}.csv',index=True)
        completed.to_csv(native/f'completed_mask_{repeat}.csv',index=True)
        baseline.to_csv(native/f'baseline_mask_{repeat}.csv',index=True)
        all_details['repeat_'+str(repeat)]=measured
    # The native first-mask results remain unchanged; additional values are descriptive repeated-mask evidence.
    # Make the original first-mask summary use the selected reference too.
    output['metrics'].update(results[0])
    output['metrics']['repeated_masks']=all_details
    from ..imputation_summary import summarize
    output['metrics']['pooled_imputation']=summarize(valid,completions,baselines,list(masks.values()),types,train)
    valid.to_csv(native/'validation_ground_truth.csv',index=True)
    np.savez_compressed(native/'scoring_masks.npz',**masks,natural=valid.isna().to_numpy(),ids=np.asarray(valid.index,dtype=str),columns=np.asarray(valid.columns,dtype=str))
    save_json(native/'mask_protocol.json',{'seeds':[seed+101+i for i in range(task.parameters.mask_repeats)],'rate':task.parameters.mask_rate,
        'mechanism':'MCAR on originally observed cells only','shared_methods':['conditional_vae','training_'+task.parameters.imputation_reference],
        'checkpoint_selection':'First mask informs adaptive validation stopping; repetitions are not independent patients or locked confirmation.',
        'bounds':bounds_for(output['plan']),'observed_values_preserved':True})
    save_json(native/'evaluation.json',output['metrics'])
