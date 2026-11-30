"""Current-run feature transfer with explicit population and fitting scope."""
import numpy as np
import pandas as pd
from ..io import file_hash


def checked(artifact):
    if file_hash(artifact.path)!=artifact.sha256: raise ValueError('Upstream artifact hash mismatch')
    return artifact.path


def features(task,data,parents,*,predictive=True):
    selected=[a for parent in parents for a in parent.artifacts if a.kind=='processed_features']
    if selected:
        if len(selected)>1: raise ValueError('Select exactly one upstream feature producer')
        item=selected[0]
        if predictive and item.fit_scope=='exploratory': raise ValueError('Exploratory representation cannot become predictive input')
        with np.load(checked(item),allow_pickle=False) as archive:
            key=task.parameters.input_artifact
            if key in {p.task_id for p in parents} | {'processed_features', 'processed', 'X', 'joint'}:
                key=None
            train_key=f'train_{key}' if key else 'train_X'
            valid_key=f'validation_{key}' if key else 'validation_X'
            train_ids=archive['train_ids'].astype(str);valid_ids=archive['validation_ids'].astype(str)
            train=pd.DataFrame(archive[train_key],index=train_ids)
            valid=pd.DataFrame(archive[valid_key],index=valid_ids)
    elif any(a.kind=='imputed_train' for p in parents for a in p.artifacts):
        def read(kind):
            values=[a for p in parents for a in p.artifacts if a.kind==kind]
            if len(values)!=1: raise ValueError('Ambiguous imputation source')
            return pd.read_csv(checked(values[0]),index_col=0).rename_axis('sample_id')
        train,valid=read('imputed_train'),read('imputed_validation')
        train.index=train.index.astype(str);valid.index=valid.index.astype(str)
    else:
        if parents:
            raise ValueError('Dependencies do not provide a consumable feature artifact; raw-data fallback prohibited')
        train=data.matrix(task.input_modalities,'train');valid=data.matrix(task.input_modalities,'validation')
    for split,frame in [('train',train),('validation',valid)]:
        expected=data.splits.index[data.splits.eq(split)].tolist()
        if frame.index.tolist()!=expected: raise ValueError('Upstream IDs/splits differ from the requested population')
    return train,valid


def save_features(directory,train,valid,train_ids,valid_ids,**branches):
    from ..io import artifact,save_json
    path=directory/'processed.npz';ids=directory/'sample_ids.json'
    np.savez_compressed(path,train_X=train,validation_X=valid,train_ids=np.asarray(train_ids,dtype=str),
                        validation_ids=np.asarray(valid_ids,dtype=str),**branches)
    save_json(ids,{'train':list(train_ids),'validation':list(valid_ids)})
    item=artifact(path,'processed_features','train_validation',ids)
    item.fit_scope='train_only'
    return item
