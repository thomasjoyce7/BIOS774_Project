"""Reproducible dataset preparation, separate from objective-dependent agent analysis."""
from pathlib import Path
import ast
import gc
import hashlib
import json
import resource
from time import monotonic
import numpy as np
import pandas as pd
from scipy import sparse, signal, stats
from sklearn.decomposition import IncrementalPCA, TruncatedSVD
from sklearn.model_selection import train_test_split
from .io import file_hash,save_json as _save_json,versions

CLASSES=['NORM','MI','STTC','CD','HYP']
LEADS=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']


def save_json(path,value):
    def native(x):
        if isinstance(x,dict):return {native(k):native(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [native(v) for v in x]
        if isinstance(x,np.generic):return native(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    _save_json(path,native(value))


def sparse_summary(x):
    return {'shape':list(x.shape),'nnz':int(x.nnz),'nonzero_fraction':float(x.nnz/(x.shape[0]*x.shape[1])),
            'sparse_bytes':int(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes),
            'dense_float32_bytes':int(np.prod(x.shape))*4,'dense_float64_bytes':int(np.prod(x.shape))*8}


def batches(indices,size=512,minimum=1):
    indices=np.asarray(indices)
    start=0
    while start<len(indices):
        stop=min(start+size,len(indices))
        if 0<len(indices)-stop<minimum:stop=len(indices)
        yield indices[start:stop];start=stop


def standardized_fit(values,train):
    center=np.mean(values[train],axis=0,dtype=np.float64)
    scale=np.std(values[train],axis=0,dtype=np.float64);scale[scale<1e-8]=1.
    return ((values-center)/scale).astype('float32'),center,scale




def ecg_descriptors(waves,fs=100):
    """Fixed signal summaries, not beat-segmented or clinically validated ECG biomarkers."""
    w=np.asarray(waves,dtype=np.float32);centered=w-w.mean(axis=1,keepdims=True)
    sd=w.std(axis=1);safe=np.maximum(sd,1e-8);diff=np.diff(w,axis=1)
    q=np.quantile(w,[.01,.25,.5,.75,.99],axis=1)
    entries={'mean':w.mean(axis=1),'std':sd,'rms':np.sqrt(np.mean(w*w,axis=1)),'p01':q[0],'median':q[2],'p99':q[4],'iqr':q[3]-q[1],
             'mean_absolute_difference':np.mean(np.abs(diff),axis=1),'difference_std':diff.std(axis=1),
             'skew':np.mean(centered**3,axis=1)/safe**3,'excess_kurtosis':np.where(sd>1e-8,np.mean(centered**4,axis=1)/safe**4-3,0)}
    freq,psd=signal.welch(w,fs=fs,axis=1,nperseg=256,detrend='constant')
    total=np.maximum(np.trapz(psd[:,(freq>=.5)&(freq<=40)],freq[(freq>=.5)&(freq<=40)],axis=1),1e-12)
    for lo,hi in [(.5,4),(4,8),(8,15),(15,25),(25,40)]:
        mask=(freq>=lo)&(freq<hi);entries[f'power_fraction_{lo:g}_{hi:g}_hz']=np.trapz(psd[:,mask],freq[mask],axis=1)/total
    spectrum=np.fft.rfft(centered,n=2048,axis=1);ac=np.fft.irfft(spectrum*np.conj(spectrum),n=2048,axis=1)[:,:1000]
    normalized=ac/np.maximum(ac[:,0:1,:],1e-12);window=normalized[:,30:201,:]
    arg=np.argmax(window,axis=1);entries['autocorrelation_peak']=np.take_along_axis(window,arg[:,None,:],axis=1)[:,0,:]
    entries['autocorrelation_lag_seconds']=(arg+30)/fs
    names=[f'{lead}_{name}' for name in entries for lead in LEADS]
    values=np.concatenate(list(entries.values()),axis=1).astype('float32')
    if not np.isfinite(values).all():raise ValueError('Invalid ECG descriptors')
    return values,names


def prepare_ptbxl(raw,processed,out,seed=42):
    started=monotonic();raw=Path(raw).resolve();processed=Path(processed).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    source_info=json.loads((processed/'dataset.json').read_text());complete=json.loads((processed/'COMPLETE.json').read_text())
    if source_info['version']!='1.0.3' or source_info['normalization']!='none' or source_info['transformations_fitted'] or complete['status']!='PASS':raise ValueError('Cache provenance incompatible with fresh preparation')
    records=pd.read_csv(raw/'ptbxl_database.csv').sort_values('ecg_id').reset_index(drop=True)
    order=np.load(processed/'recording_ids.npy',allow_pickle=False);waves=np.load(processed/'waveforms.npy',mmap_mode='r',allow_pickle=False)
    if not np.array_equal(order,records.ecg_id) or waves.shape!=(len(records),1000,12) or waves.dtype!=np.float32:raise ValueError('Waveform and metadata alignment failed')
    mapping=pd.read_csv(raw/'scp_statements.csv',index_col=0);diagnostic=mapping.loc[mapping.diagnostic.eq(1),'diagnostic_class'].to_dict()
    # Preserve original Project 3's key-presence rule, including likelihood=0 (unknown).
    target=np.asarray([[int(c in {diagnostic[k] for k in ast.literal_eval(value) if k in diagnostic}) for c in CLASSES] for value in records.scp_codes],dtype=np.int8)
    previous=pd.read_csv(processed/'labels.csv')
    if not np.array_equal(previous.ecg_id,order) or not np.array_equal(previous[CLASSES],target):raise ValueError('Superclass labels differ from verified previous implementation')
    split=np.where(records.strat_fold<=8,'train',np.where(records.strat_fold==9,'validation','test'))
    if not records.strat_fold.isin(range(1,11)).all() or pd.DataFrame({'patient':records.patient_id,'split':split}).groupby('patient').split.nunique().max()!=1:raise ValueError('Official fold integrity failed')
    # Verify cache against current raw WFDB digital samples without installing another reader.
    verified=[]
    for i in np.linspace(0,len(records)-1,8,dtype=int):
        stem=raw/records.iloc[i].filename_lr;lines=stem.with_suffix('.hea').read_text().splitlines()
        if lines[0].split()[1:]!=['12','100','1000']:raise ValueError('Unexpected raw waveform header')
        if [x.split()[-1] for x in lines[1:13]]!=LEADS:raise ValueError('Lead order differs')
        digital=np.fromfile(stem.with_suffix('.dat'),dtype='<i2').reshape(1000,12)
        gain=np.asarray([float(x.split()[2].split('(')[0]) for x in lines[1:13]])
        baseline=np.asarray([float(x.split()[2].split('(')[1].split(')')[0]) for x in lines[1:13]])
        physical=((digital-baseline)/gain).astype('float32')
        if not np.array_equal(physical,waves[i]):raise ValueError('Read-only cache differs from raw waveform')
        verified.append(int(order[i]))
    # Fixed descriptors for all rows, no data-dependent fitting or historical model reuse.
    values=np.empty((len(records),216),dtype='float32');features=None
    for ix in batches(np.arange(len(records)),128):
        batch=np.asarray(waves[ix])
        if not np.isfinite(batch).all():raise ValueError('Nonfinite waveform samples')
        values[ix],features=ecg_descriptors(batch)
    eligible=target.any(axis=1);reasons=int((~eligible).sum());records=records.loc[eligible].reset_index(drop=True);target=target[eligible];split=split[eligible];values=values[eligible]
    train=np.flatnonzero(split=='train');values,ec,es=standardized_fit(values,train)
    age=records.age.to_numpy(dtype=float);sex=records.sex.to_numpy(dtype=float)
    age_bad=(~np.isfinite(age))|(age<0)|(age>89);sex_bad=(~np.isfinite(sex))|(~np.isin(sex,[0,1]));age[age_bad]=np.nan;sex[sex_bad]=np.nan
    age_median=float(np.nanmedian(age[train]));sex_mode=float(pd.Series(sex[train]).mode().iloc[0])
    demographics=np.column_stack([np.nan_to_num(age,nan=age_median),np.nan_to_num(sex,nan=sex_mode),age_bad.astype(float),sex_bad.astype(float)])
    demographics,dc,ds=standardized_fit(demographics,train)
    np.save(out/'ecg.npy',values);np.save(out/'demographics.npy',demographics)
    metadata=pd.DataFrame({'sample_id':records.ecg_id.astype(str),'patient_id':records.patient_id,'split':split,'strat_fold':records.strat_fold})
    for j,c in enumerate(CLASSES):metadata[c]=np.where(split=='test',np.nan,target[:,j])
    metadata.to_csv(out/'metadata.csv',index=False);metadata[['sample_id']].to_csv(out/'ids.csv',index=False)
    save_json(out/'feature_names.json',{'ecg':features,'demographics':['age','sex','age_missing_or_deidentified','sex_missing_or_invalid']})
    np.savez_compressed(out/'fitted_preprocessing.npz',seed=seed,train_ids=metadata.sample_id.to_numpy(dtype=str)[train],ecg_mean=ec,ecg_scale=es,age_median=age_median,sex_mode=sex_mode,demographic_mean=dc,demographic_scale=ds)
    manifest={'dataset_id':'ptbxl_1_0_3','source':'Existing read-only Project 3 links to BIOS784 raw and deterministic processed data','raw_root':str(raw),'cache_root':str(processed),
        'source_hashes':{str(p):file_hash(p) for p in [raw/'ptbxl_database.csv',raw/'scp_statements.csv',raw/'SHA256SUMS.txt',processed/'dataset.json',processed/'COMPLETE.json',processed/'waveforms.npy',processed/'recording_ids.npy',processed/'labels.csv']},
        'original_recordings':len(order),'original_patients':int(pd.read_csv(raw/'ptbxl_database.csv').patient_id.nunique()),'waveform_shape':list(waves.shape),'sampling_frequency':100,'other_available_sampling_frequency':500,'leads':LEADS,
        'retained_recordings':len(metadata),'retained_patients':int(records.patient_id.nunique()),'excluded_without_recognized_diagnostic_label':reasons,'raw_round_trip_record_ids':verified,
        'prepared_shapes':{'ecg':list(values.shape),'demographics':list(demographics.shape)},'split_counts':dict(pd.Series(split).value_counts()),'patient_overlap':False,
        'labels':CLASSES,'label_rule':'Union of diagnostic_class for all diagnostic SCP keys present, irrespective of confidence value, exactly matching Project 3; multilabel, no argmax. Exclude rows without any recognized diagnostic label for diagnostic prediction.',
        'training_label_counts':{c:int(target[train,j].sum()) for j,c in enumerate(CLASSES)},'validation_label_counts':{c:int(target[split=='validation',j].sum()) for j,c in enumerate(CLASSES)},
        'raw_demographic_missingness':pd.read_csv(raw/'ptbxl_database.csv')[['age','sex']].isna().sum().to_dict(),'age_invalid_or_deidentified':int(age_bad.sum()),'sex_invalid_or_missing':int(sex_bad.sum()),
        'preprocessing':{'ecg':'216 deterministic lead-wise amplitude, increment, Welch spectral fraction and autocorrelation summaries; no beat segmentation, pretrained encoder or historical learned embedding; training-only feature scaling.',
                         'demographics':'Age>89 treated as deidentified/unknown; invalid age/sex -> missing. Training median age/mode sex; missingness flags; training-only scaling.'},
        'evaluation_protocol':'Official folds1-8 train,9 validation,10 test; patient disjoint; test outcome fields blank in agent metadata. No test outcomes used for model selection or revision.',
        'limitations':['Descriptor baseline loses waveform morphology and is not a clinically validated feature extractor or the original raw ECG CNN.','Sex is the supplied binary recorded variable, not an inferred biological or gender measure. Age censoring and missingness flags may encode acquisition/deidentification patterns.','Key-presence label policy reproduces prior experiments; SCP likelihood zero means unknown, not confirmed absence.'],
        'seed':seed,'preparation_source_sha256':file_hash(__file__),'software_versions':versions(),'runtime_seconds':monotonic()-started,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'file_sizes':{p.name:p.stat().st_size for p in out.iterdir() if p.is_file()}}
    save_json(out/'manifest.json',manifest);print('PTB-XL prepared',manifest['prepared_shapes'],flush=True)
    return manifest
