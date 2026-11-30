"""Planner-selected, train-fitted sparse omics transforms to bounded numerical views."""
import gc
import numpy as np
import pandas as pd
from scipy import sparse,stats
from sklearn.decomposition import IncrementalPCA,TruncatedSVD
from ..contracts import Metric
from ..io import artifact,save_json
from .common import save_features


def moments(x):
    mean=np.asarray(x.mean(axis=0)).ravel().astype(np.float64)
    variance=np.maximum(np.asarray(x.power(2).mean(axis=0)).ravel()-mean**2,0)
    return mean,variance


def transform_counts(reference,ids,training_count,options,seed,max_output_bytes=512*1024**2):
    """No fitting uses validation. Only bounded outputs/PCA batches become dense."""
    x=reference.read(ids);n=training_count
    depth=np.asarray(x.sum(axis=1)).ravel();df=x[:n].getnnz(axis=0)
    minimum=max(options.min_cells,int(np.ceil(options.min_fraction*n)))
    eligible=df>=minimum
    if options.exclude_mitochondrial:eligible&=~np.char.startswith(reference.feature_names.astype(str),'MT-')
    columns=np.flatnonzero(eligible)
    if len(columns)<2:raise ValueError('Insufficient training-detected features after count filtering')
    x=x[:,columns].tocsr();idf=np.ones(len(columns),dtype=np.float32)
    if options.normalization=='library_log1p':
        x=x.multiply((1e4/np.maximum(depth,1))[:,None]).tocsr();np.log1p(x.data,out=x.data)
    elif options.normalization in ('tfidf','binary'):
        if options.binary_accessibility or options.normalization=='binary':x.data[:]=1.
        if options.normalization=='tfidf':
            total=np.asarray(x.sum(axis=1)).ravel()
            idf=np.log1p(n/(1.+df[columns])).astype(np.float32)
            x=x.multiply((1/np.maximum(total,1))[:,None]).multiply(idf).tocsr()
    mean,variance=moments(x[:n])
    if options.feature_selection=='dispersion':
        score=variance/np.maximum(mean,1e-12)
        logmean=np.log1p(mean);bins=np.minimum(np.searchsorted(np.linspace(logmean.min(),logmean.max()+1e-12,21),logmean,side='right')-1,19)
        logdisp=np.log(np.maximum(score,1e-12));score=np.zeros(len(columns))
        for group in np.unique(bins):
            choose=bins==group;v=logdisp[choose];score[choose]=(v-v.mean())/(v.std() if v.std()>1e-12 else 1.)
    elif options.feature_selection=='variance':score=variance
    elif options.feature_selection=='detection':score=df[columns].astype(float)
    else:score=np.zeros(len(columns))
    selected=(np.arange(len(columns)) if options.feature_selection=='none' else
              np.sort(np.lexsort((columns,-score))[:min(options.n_features,len(columns))]))
    columns=columns[selected];x=x[:,selected].tocsr();idf=idf[selected]
    feature_scale=np.sqrt(variance[selected]).astype(np.float32);feature_scale[feature_scale<1e-8]=1.
    if options.feature_scaling=='variance':x=x.multiply(1/feature_scale).tocsr()
    if options.reduction=='pca' and len(columns)>5000:raise ValueError('PCA requires <=5000 training-selected features; use sparse SVD for full width')
    if options.reduction=='none' and len(columns)>2000:raise ValueError('Unreduced dense output requires <=2000 selected features')
    extra=1 if options.depth_policy=='omit_first_if_correlated' else 0
    dimension=options.n_components+extra
    width=dimension if options.reduction!='none' else len(columns)
    if len(ids)*width*4>max_output_bytes:raise ValueError('Bounded numerical output exceeds memory allowance before dense allocation')
    state={'columns':columns,'idf':idf,'feature_scale':feature_scale,'training_feature_mean':mean[selected]}
    if options.reduction=='svd':
        if dimension>=min(n,len(columns)):raise ValueError('SVD components must be smaller than training rows and selected features')
        reducer=TruncatedSVD(n_components=dimension,n_iter=3,random_state=seed).fit(x[:n])
        values=reducer.transform(x).astype(np.float32);state['components']=reducer.components_
    elif options.reduction=='pca':
        if dimension>=min(n,len(columns)):raise ValueError('PCA components must be smaller than training rows and selected features')
        reducer=IncrementalPCA(n_components=dimension,batch_size=512)
        from ..preparation import batches
        for batch in batches(np.arange(n),512,minimum=dimension):reducer.partial_fit(x[batch].toarray())
        values=np.empty((len(ids),dimension),dtype=np.float32)
        for batch in batches(np.arange(len(ids)),512):values[batch]=reducer.transform(x[batch].toarray())
        state.update(components=reducer.components_,pca_mean=reducer.mean_)
    else:
        if extra:raise ValueError('Depth-component omission requires a reduction')
        values=x.toarray().astype(np.float32)
    correlations=[]
    if options.reduction!='none':
        for i in range(values.shape[1]):
            rho=stats.spearmanr(values[:n,i],np.log1p(depth[:n])).statistic
            correlations.append(float(rho) if np.isfinite(rho) else None)
    omitted=bool(extra and correlations[0] is not None and abs(correlations[0])>=.5)
    if extra:values=values[:,1:dimension] if omitted else values[:,:options.n_components]
    center=values[:n].mean(axis=0,dtype=np.float64);scale=values[:n].std(axis=0,dtype=np.float64);scale[scale<1e-8]=1.
    if options.output_scaling=='standard':values=((values-center)/scale).astype(np.float32)
    if not np.isfinite(values).all():raise ValueError('Nonfinite reduced count representation')
    state.update(output_mean=center,output_scale=scale,train_ids=np.asarray(ids[:n],dtype=str),depth_component_omitted=np.asarray(omitted))
    detail={'options':options.model_dump(),'input_features':len(reference.columns),'eligible_features':int(eligible.sum()),
            'selected_features':len(columns),'output_dimensions':values.shape[1],'input_cells':len(ids),'training_cells':n,
            'transformed_nnz':x.nnz,'transformed_sparse_bytes':x.data.nbytes+x.indices.nbytes+x.indptr.nbytes,
            'depth_spearman_training':correlations,'depth_first_component_omitted':omitted,'fit_split':'train',
            'dense_policy':'Sparse loading/normalization/selection/SVD; PCA densifies selected <=5000-column batches only; unreduced output <=2000 columns.',
            'tfidf_definition':'TF over all training-detection-eligible features per cell; IDF=log(1+n_train/(1+training_detections)); frozen for validation.',
            'hvg_definition':'Custom 20-equal-mean-bin normalized log dispersion, not exact Scanpy/Seurat.'}
    features=pd.DataFrame({'feature_id':reference.feature_ids[columns],'feature_name':reference.feature_names[columns],'source_assay_column':columns})
    return values,state,detail,features


def execute(task,data,directory,parents,seed):
    if parents:raise ValueError('Sparse count preprocessing is a source task')
    from .preprocessing import modality_frames
    names=task.input_modalities;options={x.modality:x for x in task.parameters.count_transforms}
    raw={n for n in names if n in (data.counts or {})}
    if not raw or set(options)!=raw or len(options)!=len(task.parameters.count_transforms):raise ValueError('Explicit count transforms required for every selected count modality')
    train_ids=np.asarray(data.splits.index[data.splits.eq('train')],dtype=str);valid_ids=np.asarray(data.splits.index[data.splits.eq('validation')],dtype=str)
    ids=np.concatenate([train_ids,valid_ids]);n=len(train_ids);views={};details={};artifacts=[];metrics=[]
    for name in names:
        if name in raw:
            estimate=8*data.counts[name].sparse_upper_bound(ids)
            if estimate>task.resources.memory_mb*1024**2:raise ValueError('Sparse preprocessing working-memory estimate exceeds task RAM')
            view,state,detail,features=transform_counts(data.counts[name],ids,n,options[name],seed,
                max_output_bytes=min(512*1024**2,task.resources.memory_mb*1024**2/8))
            detail['conservative_working_bytes']=estimate
            path=directory/(name+'_fitted_transform.npz');np.savez_compressed(path,**state)
            selected=directory/(name+'_selected_features.csv');features.to_csv(selected,index=False)
            artifacts.extend([artifact(path,'count_transform','train'),artifact(selected,'selected_features','train')])
            details[name]=detail
            for key in ('selected_features','output_dimensions'):
                metrics.append(Metric(name=name+'/'+key,value=detail[key],split='train',n=n,unit='count',definition='Training-only sparse count preprocessing: '+key))
        else:
            a,b,state=modality_frames(data,name)
            view=np.concatenate([a.to_numpy(dtype=np.float32),b.to_numpy(dtype=np.float32)])
            if view.shape[1]>2000 or not np.isfinite(view).all():raise ValueError('Mixed precomputed views must be finite and <=2000 columns')
            details[name]={'source':'existing precomputed view; not refitted','output_dimensions':view.shape[1]}
        if view.nbytes>min(512*1024**2,task.resources.memory_mb*1024**2/8):raise ValueError('Bounded numerical output exceeds memory allowance')
        views[name]=view;gc.collect()
    train=np.concatenate([views[name][:n] for name in names],axis=1);valid=np.concatenate([views[name][n:] for name in names],axis=1)
    branches={split+'_'+name:views[name][slice(0,n) if split=='train' else slice(n,None)] for split in ('train','validation') for name in names}
    processed=save_features(directory,train,valid,train_ids,valid_ids,**branches)
    path=directory/'count_preprocessing.json';save_json(path,{'modalities':details,'training_ids':train_ids.tolist(),'validation_ids':valid_ids.tolist(),
        'rationale':task.rationale,'seed':seed,'population':'Same fixed QC cohort and partitions; counts are not globally normalized/reduced.'})
    return metrics,artifacts+[processed,artifact(path,'count_preprocessing','train_validation')],[
        'Original sparse count values were loaded by cell ID; high-dimensional normalization, selection and SVD preserve CSR.',
        'Every learned feature/IDF/scaling/reduction parameter fits training cells only; QC cohort and split membership remain fixed.',
        'Only bounded reduced outputs, selected-feature PCA batches or <=2000-feature unreduced outputs become dense.',
        'Depth correlations are training diagnostics, not proof of a purely technical component or validated biological structure.']
