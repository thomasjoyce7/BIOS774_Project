"""Training-only aggregate inspection; unknown is distinct from verified absent."""
import numpy as np
from .contracts import DatasetProfile, ModalityProfile


def inspect_dataset(data):
    train_ids = data.splits.index[data.splits.eq("train")]
    profiles = []
    challenges = []
    unmeasured = ["Causal batch effects, biological relevance, and near-duplicate content were not measured."]
    estimated = 0
    for spec in data.spec.modalities:
        frame = data.features[spec.name]
        if spec.format=='tenx_counts':
            shape=data.source_shapes[spec.name];n=len(frame);width=shape[1]
            content={'representation_group':spec.representation_group,'assay':spec.count_assay,'storage':'10x HDF5 counts, loaded as cell-by-feature CSR',
                     'preprocessing_history':spec.preprocessing_history,'dense_float32_bytes':len(data.metadata)*width*4,
                     'sample_sparse_bytes':int(frame.attrs['count_sample_sparse_bytes']),
                     'execution':'sparse_counts preprocessing required; no full-width dense neural/EDA input',
                     'training_feature_fit':'detection/selection/IDF/scaling/reduction fitted on training only'}
            profiles.append(ModalityProfile(name=spec.name,kind=spec.kind,format=spec.format,stage=spec.stage,sample_count=len(data.metadata),
                feature_count=width,numeric_features=width,categorical_features=0,training_missing_values=0,training_infinite_values=0,
                training_all_missing_features=[],original_shape=shape,inspected_rows=n,inspection_exact=n==len(train_ids),
                sparsity=1-frame.attrs['count_sample_nnz']/(max(n,1)*width),content_summary=content,
                feature_names=data.counts[spec.name].feature_ids[:50].tolist()))
            estimated+=int(frame.attrs['count_sample_sparse_bytes']*len(data.metadata)/max(n,1))
            challenges.append(f'{spec.name}: original sparse counts ({width} features); choose explicit training-only count transforms before dense modules.')
            if n<len(train_ids):unmeasured.append(f'{spec.name}: bounded training inspection; executor validates every selected sparse count value.')
            continue
        observed_ids=train_ids.intersection(frame.index,sort=False)
        train = frame.loc[observed_ids].iloc[:,:512]
        numeric = train.select_dtypes(include=["number", "bool"])
        missing = int(train.isna().sum().sum())
        infinite = int(np.isinf(numeric.to_numpy(dtype=float)).sum())
        all_missing = [str(c) for c in train if train[c].isna().all()]
        shape=(data.source_shapes or {}).get(spec.name,list(frame.shape))
        width=int(np.prod(shape[1:]))
        content={}
        if spec.representation_group:
            content.update(representation_group=spec.representation_group,preprocessing_history=spec.preprocessing_history,
                           dense_float32_bytes=len(data.metadata)*width*4)
        if spec.kind=='tabular' and len(numeric.columns)!=len(train.columns):
            import json
            content['training_missingness_by_feature']=json.dumps({str(c):int(train[c].isna().sum()) for c in train},sort_keys=True)
            content['training_categories']=json.dumps({str(c):{str(k):int(v) for k,v in train[c].value_counts(dropna=False).head(20).items()} for c in train if c not in numeric},sort_keys=True)
            content['training_numeric_ranges']=json.dumps({str(c):[float(numeric[c].min()),float(numeric[c].max())] for c in numeric if numeric[c].notna().any()},sort_keys=True)
        if spec.format=='waveform_npy':
            content={'time_points':1000,'channels':12,'sampling_frequency_hz':spec.sampling_frequency,
                     'layout':'N,time,lead; streamed CNN batches, never flattened',
                     'inspection':'All timepoints/leads of bounded training records; full selected partitions validated by executor',
                     'lead_order':','.join(spec.lead_names)}
        if spec.format=='image_manifest':
            from PIL import Image
            sizes=[]
            for path in train.iloc[:16,0]:
                with Image.open(path) as image: sizes.append((image.height,image.width,len(image.getbands())))
            if sizes and len(set(sizes))==1: shape=[len(data.metadata),*sizes[0]]
            content={'header_samples':len(sizes),'uniform_sampled_dimensions':len(set(sizes))==1,'remaining_images':'unmeasured; executor validates selected files'}
            width=192  # Explicit streaming 8x8 RGB view used by generic preprocessing.
        if spec.kind=='text':
            lengths=train.iloc[:,0].fillna('').astype(str).str.len()
            content={'median_training_characters':float(lengths.median()),'empty_training_texts':int(lengths.eq(0).sum())}
        if spec.kind=='time_series' and len(shape)==3 and spec.format!='waveform_npy':
            content={'time_points':shape[1],'channels':shape[2],'sample_rate':'unmeasured unless externally specified'}
        special=spec.kind in ('image','text')
        sparse_values=bool(any(isinstance(dtype,__import__('pandas').SparseDtype) for dtype in frame.dtypes))
        profiles.append(ModalityProfile(name=spec.name, kind=spec.kind, format=spec.format, stage=spec.stage,
            sample_count=len(data.metadata), feature_count=width, numeric_features=width if len(numeric.columns)==len(train.columns) else len(numeric.columns),
            categorical_features=0 if special else len(train.columns)-len(numeric.columns), training_missing_values=missing,
            training_infinite_values=infinite, training_all_missing_features=all_missing,original_shape=shape,
            inspected_rows=len(train),sparsity=float((numeric.to_numpy(dtype=float)==0).mean()) if numeric.size else None,
            inspection_exact=len(train)==len(train_ids) and (len(train.columns)==width or spec.format=='waveform_npy'),content_summary=content,
            feature_names=list(spec.lead_names) if spec.format=='waveform_npy' else [spec.name+':'+str(c) for c in list(train.columns)[:50]],
            categorical_columns=[] if special else [spec.name+':'+str(c) for c in train if c not in numeric.columns][:50]))
        # Memory-mapped waveforms are bounded by inspection/training batches.
        estimated += (min(512,len(train_ids))*width*4 if spec.format=='waveform_npy' else len(data.metadata)*width*8)
        if missing:
            challenges.append(f"{spec.name}: training predictors contain missing values; explicit imputation needed.")
        if infinite:
            challenges.append(f"{spec.name}: infinite values must be corrected before fitting.")
        if all_missing:
            challenges.append(f"{spec.name}: all-missing training predictors are unsupported in Phase 1.")
        if not special and len(numeric.columns) != len(train.columns):
            challenges.append(f"{spec.name}: categorical predictors require train-fitted encoding.")
        if len(train)<len(train_ids) or (len(train.columns)<width and spec.format!='waveform_npy'):
            unmeasured.append(f'{spec.name}: bounded training inspection; unsampled missingness/nonfinite values remain unknown.')
        if sparse_values:
            challenges.append(f'{spec.name}: sparse storage; dense execution requires an explicit memory preflight.')
    summary = {}
    for name in data.targets.columns:
        y = data.targets.loc[train_ids, name]
        if data.spec.target.kind in ("binary", "multilabel"):
            summary[name] = {"positive": int(y.eq(1).sum()), "negative": int(y.eq(0).sum())}
        else:
            summary[name] = {"observed": int(y.notna().sum()),"distinct_values":int(y.nunique())}
    group = {"measured": data.spec.group_column is not None, "cross_split_overlap": None,
             "column":data.spec.group_column,
             "training_group_count": None, "policy": "seeded row split or explicit splits"}
    if data.spec.group_column:
        group.update(cross_split_overlap=False,
                     training_group_count=int(data.metadata.loc[train_ids, data.spec.group_column].nunique()),
                     policy="explicit group-disjoint splits or seeded GroupShuffleSplit")
        challenges.append("Dependent observations require group-disjoint splitting; verified by IDs.")
    else:
        unmeasured.append("No grouping field supplied; observation independence is unverified.")
    batch = {"measured": data.spec.batch_column is not None, "training_levels": None,
             "column":data.spec.batch_column,
             "effect_tested": False, "missing_training_values": None}
    if data.spec.batch_column:
        values = data.metadata.loc[train_ids, data.spec.batch_column]
        batch.update(training_levels=int(values.nunique()), missing_training_values=int(values.isna().sum()))
        if values.nunique() > 1:
            challenges.append("Multiple recorded batches: assess confounding before biological interpretation; no effect test performed.")
    if len(profiles) > 1:
        challenges.append("Multiple modalities require verified ID alignment and explicit feature-fusion choices.")
    auxiliary={}
    if data.semantic_annotations is not None:
        from collections import Counter
        auxiliary={'available':True,'role':'evaluation_only_multilabel','provenance':data.spec.auxiliary_annotation_provenance,'training_counts':{}}
        for column in ['manual','concepts']:
            counts=Counter(c for value in data.semantic_annotations.reindex(train_ids)[column].fillna('') for c in str(value).split(';') if c)
            auxiliary['training_counts'][column]=dict(counts.most_common(20))
    return DatasetProfile(dataset_id=data.spec.dataset_id, modalities=profiles,
        split_counts={str(k): int(v) for k, v in data.splits.value_counts().items()},
        target_type=data.spec.target.kind, target_names=list(data.targets.columns),
        training_target_summary=summary, pairing="verified_by_unique_ids", grouping=group, batch=batch,
        estimated_dense_bytes=estimated, challenges=challenges, unmeasured=unmeasured,
        preparation_notes=list(data.spec.analysis_notes),annotation_summary=data.annotation_summary or {},auxiliary_annotation_summary=auxiliary)
