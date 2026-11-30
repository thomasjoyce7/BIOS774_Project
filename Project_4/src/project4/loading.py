"""Extensible loaders, explicit row identity, and independent evaluation splits."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol
import csv
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from .contracts import DatasetSpec


@dataclass
class WaveformReference:
    """Read-only memory-mapped N x 1000 x 12 input, indexed by record identity.

    The source may contain extra records. Only non-test cohort IDs are readable.
    No flattening, full-cohort copy or outcome-dependent row selection occurs.
    """
    values: np.ndarray
    source_ids: pd.Index
    allowed_ids: pd.Index

    def read(self, ids):
        ids = pd.Index(np.asarray(ids, dtype=str))
        if not ids.isin(self.allowed_ids).all():
            raise ValueError('Waveform access outside permitted training/validation IDs')
        positions = self.source_ids.get_indexer(ids)
        if (positions < 0).any():
            raise ValueError('Waveform record ID not found')
        return np.asarray(self.values[positions], dtype=np.float32)


@dataclass
class LoadedDataset:
    spec: DatasetSpec
    metadata: pd.DataFrame
    features: dict[str, pd.DataFrame]
    targets: pd.DataFrame
    splits: pd.Series
    source_shapes: dict | None = None
    inspection_only: bool = False
    waveforms: dict[str, WaveformReference] | None = None
    counts: dict | None = None
    annotations: pd.DataFrame | None = None
    annotation_summary: dict | None = None
    evaluation_metadata: pd.DataFrame | None = None
    semantic_annotations: pd.DataFrame | None = None

    def matrix(self, modalities, split):
        if any(m in (self.counts or {}) for m in modalities):
            raise ValueError('High-dimensional counts require sparse_counts preprocessing; dense conversion is prohibited')
        if any(m in (self.waveforms or {}) for m in modalities):
            raise ValueError('Raw waveforms require the CNN adapter or its learned features; flattening is prohibited')
        ids = self.splits.index[self.splits.eq(split)]
        return pd.concat([self.features[m].loc[ids].add_prefix(m + ":") for m in modalities], axis=1)


class DatasetLoader(Protocol):
    def __call__(self, spec: DatasetSpec, seed: int) -> LoadedDataset: ...


def id_index(frame, column, source):
    if column not in frame or frame[column].isna().any():
        raise ValueError(f"Missing IDs in {source}")
    ids = frame[column].astype(str)
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Empty or duplicate IDs in {source}")
    return pd.Index(ids, name="sample_id")


def load_aligned_numeric(spec, seed, inspection_limit=None):
    roles = [c for c in [spec.id_column, spec.group_column, spec.split_column, spec.batch_column] if c]
    # Outcome columns are deliberately excluded from the metadata read.
    metadata = pd.read_csv(spec.metadata_path, usecols=roles, dtype={spec.id_column: str})
    ids = id_index(metadata, spec.id_column, "metadata")
    metadata.index = ids
    if len(ids) < 4:
        raise ValueError("Require at least four samples")
    if spec.group_column and metadata[spec.group_column].isna().any():
        raise ValueError("Grouping identifiers cannot be missing")
    if spec.split_column:
        splits = metadata[spec.split_column].copy()
        if splits.isna().any() or not splits.isin(["train", "validation", "test"]).all():
            raise ValueError("Splits must be train, validation or test")
    else:
        if spec.group_column:
            splitter = GroupShuffleSplit(n_splits=1, test_size=spec.validation_fraction, random_state=seed)
            train, valid = next(splitter.split(metadata, groups=metadata[spec.group_column]))
        else:
            train, valid = train_test_split(np.arange(len(ids)), test_size=spec.validation_fraction, random_state=seed)
        splits = pd.Series("train", index=ids)
        splits.iloc[valid] = "validation"
    if (splits == "train").sum() < 2 or not (splits == "validation").any():
        raise ValueError("Require >=2 training rows and nonempty validation rows")
    if spec.group_column:
        if pd.DataFrame({"group": metadata[spec.group_column], "split": splits}).groupby("group")["split"].nunique().max() > 1:
            raise ValueError("A group occurs in multiple splits")
    features = {}
    shapes = {};waveforms = {};counts = {}
    selected_ids = ids[splits.eq('train')][:inspection_limit] if inspection_limit else ids
    selected_id_set=set(selected_ids)
    for modality in spec.modalities:
        if modality.format=='tenx_counts':
            from .counts import CountReference
            mapping=pd.read_csv(modality.ids_path,dtype={modality.id_column:str})
            if set(id_index(mapping,modality.id_column,modality.name))!=set(ids):raise ValueError('Count cohort IDs differ from metadata')
            ref=CountReference.open(modality,ids,ids[splits.ne('test')]);counts[modality.name]=ref
            observed=ids[splits.eq('train')][:inspection_limit or 512];sample=ref.read(observed)
            frame=pd.DataFrame({'library_size':np.asarray(sample.sum(axis=1)).ravel(),'detected_features':sample.getnnz(axis=1)},index=observed)
            frame.attrs['count_sample_nnz']=sample.nnz
            frame.attrs['count_sample_sparse_bytes']=sample.data.nbytes+sample.indices.nbytes+sample.indptr.nbytes
            features[modality.name]=frame;shapes[modality.name]=[len(ids),len(ref.columns)]
            continue
        elif modality.format == 'waveform_npy':
            mapping = pd.read_csv(modality.ids_path, dtype={modality.id_column:str})
            index = id_index(mapping, modality.id_column, modality.name)
            values = np.load(modality.path, allow_pickle=False, mmap_mode='r')
            if values.shape != (len(index),1000,12) or values.dtype.kind != 'f' or not ids.isin(index).all():
                raise ValueError('Waveforms require aligned floating N x 1000 x 12 source data')
            reference = WaveformReference(values,index,ids[splits.ne('test')])
            waveforms[modality.name] = reference
            shapes[modality.name] = [len(ids),1000,12]
            # Diagnostic summaries only; raw samples remain in the memory map.
            observed = ids[splits.eq('train')][:inspection_limit or 512]
            chunk = reference.read(observed)
            if not np.isfinite(chunk).all():raise ValueError('Nonfinite training waveform samples')
            frame = pd.DataFrame(np.concatenate([chunk.mean(axis=1),chunk.std(axis=1)],axis=1),index=observed)
            frame.attrs['waveform_inspected_rows'] = len(observed)
            features[modality.name] = frame
            continue
        elif modality.format in ("csv", "text_csv", "image_manifest"):
            if modality.format=='csv' and modality.kind in ('image','text','time_series'):
                raise ValueError(f"No Phase 1 loader for modality kind {modality.kind}; use its explicit format")
            identity = pd.read_csv(modality.path,usecols=[modality.id_column],dtype={modality.id_column:str})
            index=id_index(identity,modality.id_column,modality.name)
            columns=modality.feature_columns[:512] if inspection_limit else modality.feature_columns
            if inspection_limit:
                parts=[];found=set()
                for chunk in pd.read_csv(modality.path,usecols=[modality.id_column]+columns,dtype={modality.id_column:str},keep_default_na=False,na_values=[''],chunksize=2048):
                    selected=chunk.loc[chunk[modality.id_column].isin(selected_id_set)]
                    parts.append(selected);found.update(selected[modality.id_column])
                    if found==selected_id_set:break
                frame=pd.concat(parts,ignore_index=True)
            else:
                frame = pd.read_csv(modality.path, usecols=[modality.id_column] + columns,dtype={modality.id_column: str},keep_default_na=False,na_values=[''])
            frame.index=id_index(frame,modality.id_column,modality.name)
            frame = frame[columns]
            if modality.format=='image_manifest':
                if modality.kind!='image' or len(frame.columns)!=1: raise ValueError('Image manifest requires one path column')
                folder=Path(modality.path).parent
                frame.iloc[:,0]=frame.iloc[:,0].map(lambda x:str((folder/str(x)).resolve()))
            if modality.format=='text_csv' and (modality.kind!='text' or len(frame.columns)!=1):
                raise ValueError('Text format requires exactly one text column')
            shapes[modality.name]=[len(index),len(modality.feature_columns)]
        elif modality.format=='h5ad':
            try: import anndata
            except ImportError as exc: raise ValueError('H5AD loading requires the optional anndata dependency') from exc
            adata=anndata.read_h5ad(modality.path,backed='r')
            try:
                index=pd.Index(adata.obs_names.astype(str),name='sample_id')
                if index.duplicated().any(): raise ValueError('Duplicate H5AD IDs')
                wanted=index.get_indexer(selected_ids)
                if (wanted<0).any(): raise ValueError('H5AD ID mismatch')
                columns=modality.feature_columns or list(adata.var_names)
                if set(columns)&set(spec.target.columns+[spec.id_column]+[c for c in [spec.group_column,spec.split_column,spec.batch_column] if c]):
                    raise ValueError('H5AD feature/target/metadata roles overlap')
                full_width=len(columns)
                columns=columns[:512] if inspection_limit else columns
                positions=adata.var_names.get_indexer(columns)
                if (positions<0).any() or len(set(columns)) != len(columns):
                    raise ValueError('Unknown or duplicate H5AD features')
                # h5py permits only one increasing fancy index. Read requested
                # columns per row, preserving arbitrary barcode/feature order.
                import h5py
                matrix=adata.X
                if isinstance(matrix,h5py.Dataset):
                    order=np.argsort(positions)
                    selected=np.vstack([matrix[int(row),positions[order]][np.argsort(order)] for row in wanted])
                else:
                    selected=matrix[wanted,:][:,positions]
                from scipy import sparse
                frame=pd.DataFrame.sparse.from_spmatrix(selected,index=selected_ids,columns=columns) if sparse.issparse(selected) else pd.DataFrame(selected,index=selected_ids,columns=columns)
                shapes[modality.name]=[len(index),full_width]
            finally: adata.file.close()
        else:
            mapping = pd.read_csv(modality.ids_path, dtype={modality.id_column: str})
            index = id_index(mapping, modality.id_column, modality.name)
            wanted=index.get_indexer(selected_ids)
            if (wanted<0).any(): raise ValueError('Modality pairing mismatch: array IDs')
            if modality.format == "npy":
                values = np.load(modality.path, allow_pickle=False,mmap_mode='r')
            elif modality.format=='sparse_npz':
                from scipy import sparse
                values=sparse.load_npz(modality.path).tocsr()
            else:
                with np.load(modality.path, allow_pickle=False) as archive:
                    values = archive[modality.array_key]
            shapes[modality.name]=list(values.shape)
            if values.ndim not in ((2,3) if modality.kind=='time_series' else (4,) if modality.kind=='image' else (2,)) or values.shape[0] != len(index) or values.dtype.kind not in "biuf":
                raise ValueError("Numerical arrays must be real 2D matrices aligned to explicit IDs")
            from scipy import sparse
            if sparse.issparse(values):
                width=min(values.shape[1],512) if inspection_limit else values.shape[1]
                frame=pd.DataFrame.sparse.from_spmatrix(values[wanted,:width],index=selected_ids,columns=[f'feature_{i}' for i in range(width)])
            else:
                if inspection_limit and values.ndim==2: values=values[wanted,:512]
                else: values=values[wanted].reshape(len(wanted),-1)
                frame = pd.DataFrame(values,index=selected_ids,columns=[f"feature_{i}" for i in range(values.shape[1])])
        if len(frame.columns) == 0 or set(index) != set(ids):
            raise ValueError(f"Modality pairing mismatch: {modality.name}")
        # Reordered rows are joined by ID, never presumed positionally aligned.
        frame=frame.loc[selected_ids]
        for column,kind in modality.feature_types.items():
            if column not in frame:
                if inspection_limit: continue
                raise ValueError('Configured feature type names an unavailable predictor')
            if kind=='categorical': frame[column]=frame[column].astype(object)
            else: frame[column]=pd.to_numeric(frame[column],errors='raise')
        features[modality.name] = frame
    targets = pd.DataFrame(index=ids[splits.ne("test")])
    if spec.target.columns:
        # CSV records may contain quoted newlines. Filter by ID before retaining or
        # type-parsing outcomes; physical-line skiprows is not safe for such files.
        allowed=set(ids[splits.ne('test')]);rows=[]
        with Path(spec.metadata_path).open(newline='',encoding='utf-8-sig') as stream:
            reader=csv.DictReader(stream)
            if not set([spec.id_column]+spec.target.columns)<=set(reader.fieldnames or []):raise ValueError('Missing outcome columns')
            for row in reader:
                if row[spec.id_column] in allowed:
                    rows.append({spec.id_column:row[spec.id_column],**{c:row[c] if row[c]!='' else np.nan for c in spec.target.columns}})
        targets=pd.DataFrame(rows)
        targets.index = id_index(targets, spec.id_column, "outcomes")
        targets = targets[spec.target.columns]
        if spec.target.kind in ('binary','multilabel','continuous'):targets=targets.apply(pd.to_numeric,errors='raise')
        if targets.isna().any().any():
            raise ValueError("Training/validation outcomes cannot be missing")
        if spec.target.kind in ("binary", "multilabel"):
            if not targets.isin([0, 1]).all().all():
                raise ValueError("Binary/multilabel targets must be encoded as 0/1")
            targets = targets.astype(int)
        if spec.target.kind=='continuous':
            targets=targets.apply(pd.to_numeric,errors='raise')
            if not np.isfinite(targets.to_numpy(dtype=float)).all():raise ValueError('Continuous training/validation outcomes must be finite')
    annotations,annotation_summary=None,{}
    if spec.evaluation_annotations:
        from .annotations import align_annotations
        annotations,annotation_summary=align_annotations(spec.evaluation_annotations,ids,splits)
    evaluation_metadata=None
    if spec.evaluation_metadata_path:
        evaluated=pd.read_csv(spec.evaluation_metadata_path,usecols=[spec.evaluation_metadata_id_column]+spec.evaluation_group_columns,dtype={spec.evaluation_metadata_id_column:str})
        evaluated.index=id_index(evaluated,spec.evaluation_metadata_id_column,'evaluation metadata')
        evaluation_metadata=evaluated[spec.evaluation_group_columns].reindex(ids[splits.ne('test')])
    semantic=None
    if spec.auxiliary_annotations_path:
        semantic=pd.read_csv(spec.auxiliary_annotations_path,keep_default_na=False,dtype={spec.id_column:str}).set_index(spec.id_column)
        if not semantic.index.is_unique or not ids[splits.ne('test')].isin(semantic.index).all():raise ValueError('Auxiliary concept identity mismatch')
        semantic=semantic.loc[ids[splits.ne('test')]]
    return LoadedDataset(spec, metadata, features, targets, splits,shapes,bool(inspection_limit),waveforms,counts,annotations,annotation_summary,evaluation_metadata,semantic)


class LoaderRegistry:
    def __init__(self):
        self._loaders: dict[str, Callable] = {"aligned_numeric": load_aligned_numeric}

    def register(self, name, loader: DatasetLoader):
        if name in self._loaders:
            raise ValueError("Loader already registered")
        self._loaders[name] = loader

    def load(self, spec, seed, inspection_limit=None):
        if spec.loader_id not in self._loaders:
            raise ValueError(f"Unsupported loader: {spec.loader_id}")
        return self._loaders[spec.loader_id](spec, seed,inspection_limit=inspection_limit) if inspection_limit else self._loaders[spec.loader_id](spec, seed)
