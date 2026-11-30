"""Train-only numerical/categorical/text/image transforms and optional reduction."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, Normalizer
from sklearn.decomposition import PCA, TruncatedSVD
from ..io import artifact, save_json
from .common import features,save_features


def modality_frames(data,name):
    spec=next(m for m in data.spec.modalities if m.name==name)
    if spec.format=='tenx_counts':raise ValueError('Original counts require explicit sparse_counts preprocessing')
    if spec.format=='waveform_npy':
        raise ValueError('Raw waveforms require the CNN adapter; generic feature flattening is prohibited')
    train=data.features[name].loc[data.splits.eq('train')]
    valid=data.features[name].loc[data.splits.eq('validation')]
    state={'kind':spec.kind,'fit_split':'train'}
    if spec.kind=='text':
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer=TfidfVectorizer(max_features=min(spec.max_features,512),token_pattern=r'(?u)\b\w+\b')
        a=vectorizer.fit_transform(train.iloc[:,0].fillna('').astype(str)).toarray()
        b=vectorizer.transform(valid.iloc[:,0].fillna('').astype(str)).toarray()
        state.update(vocabulary={str(k):int(v) for k,v in vectorizer.vocabulary_.items()},idf=vectorizer.idf_.tolist())
        return pd.DataFrame(a,index=train.index),pd.DataFrame(b,index=valid.index),state
    if spec.kind=='image':
        def pixels(frame):
            if spec.format=='image_manifest':
                from PIL import Image
                values=[]
                for path in frame.iloc[:,0]:
                    with Image.open(path) as image: values.append(np.asarray(image.convert('RGB').resize((8,8)),dtype=float).ravel()/255.)
                return np.asarray(values)
            shape=data.source_shapes[name]
            if len(shape)!=4: raise ValueError('Image arrays require NHWC layout')
            from PIL import Image
            values=frame.to_numpy().reshape(len(frame),*shape[1:])
            if values.shape[-1] not in (1,3,4): raise ValueError('Image arrays require 1, 3 or 4 channels in last dimension')
            if values.dtype.kind=='f':
                if not np.isfinite(values).all() or values.min()<0 or values.max()>1: raise ValueError('Float image arrays must be in [0,1]')
                values=(values*255).astype('uint8')
            elif values.dtype!=np.uint8:raise ValueError('Integer image arrays must be uint8')
            return np.asarray([np.asarray(Image.fromarray(x.squeeze(-1) if x.shape[-1]==1 else x).convert('RGB').resize((8,8)),dtype=float).ravel()/255. for x in values])
        state['transform']='Deterministic RGB 8x8 pixels, not a pretrained or clinical image encoder'
        return pd.DataFrame(pixels(train),index=train.index),pd.DataFrame(pixels(valid),index=valid.index),state
    return train,valid,state


def execute(task,data,directory,parents,seed=42):
    if task.parameters.method=='sparse_counts':
        from .sparse_counts import execute
        return execute(task,data,directory,parents,seed)
    details={}; frozen={}
    if parents:
        train,valid=features(task,data,parents)
    else:
        parts=[modality_frames(data,n) for n in task.input_modalities]
        train=pd.concat([a.add_prefix(n+':') for n,(a,b,s) in zip(task.input_modalities,parts)],axis=1)
        valid=pd.concat([b.add_prefix(n+':') for n,(a,b,s) in zip(task.input_modalities,parts)],axis=1)
        details={n:s for n,(a,b,s) in zip(task.input_modalities,parts)}
    if train.isna().all().any(): raise ValueError('Cannot fit imputation on an all-missing training feature')
    numeric=list(train.select_dtypes(include=['number','bool']).columns)
    categorical=[c for c in train.columns if c not in numeric]
    if task.parameters.method=='median_standard' and categorical:
        raise ValueError('median_standard accepts numerical features only; use mixed_standard')
    matrices=[[],[]];numeric_state={'median':[],'mean':[],'scale':[]}
    if numeric:
        a=train[numeric].to_numpy(dtype=float);b=valid[numeric].to_numpy(dtype=float)
        if np.isinf(a).any() or np.isinf(b).any(): raise ValueError('Infinite predictors cannot be silently imputed')
        imputer=SimpleImputer(strategy='median',add_indicator=task.parameters.add_indicators).fit(a)
        a,b=imputer.transform(a),imputer.transform(b)
        scaler=StandardScaler().fit(a)
        if task.parameters.normalization=='standard': a,b=scaler.transform(a),scaler.transform(b)
        numeric_state={'median':imputer.statistics_.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist()}
        frozen.update(numeric=numeric,imputer=imputer,scaler=scaler)
        matrices[0].append(a);matrices[1].append(b)
    category_state={}
    if categorical:
        a=train[categorical].astype(object).where(train[categorical].notna(),np.nan)
        b=valid[categorical].astype(object).where(valid[categorical].notna(),np.nan)
        fill=SimpleImputer(strategy='most_frequent').fit(a)
        a,b=fill.transform(a).astype(str),fill.transform(b).astype(str)
        encode=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(a)
        matrices[0].append(encode.transform(a));matrices[1].append(encode.transform(b))
        category_state={'columns':list(categorical),'modes':fill.statistics_.tolist(),'categories':[v.tolist() for v in encode.categories_]}
        frozen.update(categorical=categorical,fill=fill,encode=encode)
    x_train,x_valid=[np.concatenate(m,axis=1) for m in matrices]
    if task.parameters.normalization=='l2':
        norm=Normalizer().fit(x_train);x_train,x_valid=norm.transform(x_train),norm.transform(x_valid)
        frozen['normalizer']=norm
    reduction_state={}
    if task.parameters.filter_features:
        from sklearn.feature_selection import VarianceThreshold
        select=VarianceThreshold().fit(x_train);x_train,x_valid=select.transform(x_train),select.transform(x_valid)
        reduction_state['retained_indices']=select.get_support(indices=True).tolist()
        frozen['selector']=select
    if task.parameters.reduction!='none':
        if task.parameters.n_components>min(x_train.shape[1],len(x_train)-1): raise ValueError('Predictive reduction dimensions exceed training shape')
        cls=PCA if task.parameters.reduction=='pca' else TruncatedSVD
        model=cls(n_components=task.parameters.n_components,random_state=seed).fit(x_train)
        x_train,x_valid=model.transform(x_train),model.transform(x_valid)
        reduction_state={'method':task.parameters.reduction,'components':model.components_.tolist(),
            'mean':model.mean_.tolist() if hasattr(model,'mean_') else None,'fit_split':'train'}
        frozen['reducer']=model
    if not np.isfinite(x_train).all() or not np.isfinite(x_valid).all(): raise ValueError('Nonfinite transformed predictors')
    state=directory/'preprocessing_state.json'
    save_json(state,{'feature_names':[str(c) for c in train.columns],**numeric_state,'categorical':category_state,
        'modality_preprocessing':details,'reduction':reduction_state,'fit_split':'train',
        'training_ids':list(train.index),'validation_ids':list(valid.index)})
    out=save_features(directory,x_train,x_valid,train.index,valid.index)
    import joblib
    frozen.update(columns=list(train.columns),normalization=task.parameters.normalization,input_modalities=task.input_modalities)
    bundle=directory/'fitted_preprocessing.joblib';joblib.dump(frozen,bundle)
    return [],[artifact(state,'preprocessing_state','train',out.sample_ids_path),artifact(bundle,'frozen_preprocessing','train',out.sample_ids_path),out],[]
