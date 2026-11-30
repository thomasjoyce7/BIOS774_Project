"""Fresh paired-numerical representation learning using the native training engine.

This extension accepts two named train-preprocessed modalities. It reuses Encoder,
MultimodalModel forward/loss, InfoNCE, checkpoint fitting, export and evaluators.
Original PTB-XL/ROCOv2 interfaces and their scientific protocols are unchanged.
"""
from pathlib import Path
from types import SimpleNamespace
import os
import platform
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from .schemas import Training


class NumericEncoderSpec(BaseModel):
    model_config=ConfigDict(extra='forbid')
    modality: str
    architecture: Literal['mlp']='mlp'
    initialization: Literal['random']='random'
    tuning: Literal['full']='full'


class NumericPlan(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    strategy: Literal['supervised_fusion','contrastive','cross_prediction']
    encoders: list[NumericEncoderSpec] = Field(min_length=2,max_length=2)
    hidden_dim: int = Field(default=16,ge=8,le=64)
    embedding_dim: int = Field(default=8,ge=2,le=64)
    training: Training


def plan_numeric(names, objective, *, strategy=None, epochs=2, seconds=5., dimension=8,hidden_dim=16):
    if len(names)!=2 or len(set(names))!=2 or any(not n.replace('_','').replace('-','').isalnum() or '.' in n for n in names):
        raise ValueError('Exactly two distinct safe modality names required')
    if objective not in ('classification','retrieval','clustering'):
        raise ValueError('Unsupported representation objective')
    # Documented native offline policy; selection is objective-based, never a dataset lookup.
    strategy=strategy or ('supervised_fusion' if objective=='classification' else 'contrastive')
    return NumericPlan(strategy=strategy,encoders=[NumericEncoderSpec(modality=n) for n in names],
        embedding_dim=dimension,hidden_dim=hidden_dim,training=dict(epochs=epochs,patience=2,batch_size=8,learning_rate=.001,
        weight_decay=0.,temperature=.1,alignment_weight=.1,max_seconds=seconds))


def run_numeric(train, validation, ids, groups, targets, directory, *, plan=None, planner=None,
                objective='retrieval', seed=42, device='cpu'):
    if 'login' in platform.node().lower() and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Neural specialist fitting requires a compute allocation')
    if objective not in ('classification','retrieval','clustering'):
        raise ValueError('Unsupported representation objective')
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import Dataset
    from .models import Encoder,MultimodalModel,symmetric_infonce
    from .training import seed_all,fit_model,embeddings,export_embeddings
    from .evaluation import classification_metrics,LinearProbe,retrieval_metrics,representation_diagnostics
    from .io_utils import save_json
    names=list(train)
    summary={'modalities':names,'dimensions':{n:train[n].shape[1] for n in names},
             'training_observations':len(ids['train']),'target_dimensions':targets['train'].shape[1],'objective':objective}
    selected=NumericPlan.model_validate(planner(summary)) if planner else plan or plan_numeric(names,objective)
    if [e.modality for e in selected.encoders]!=names or set(train)!=set(validation):
        raise ValueError('Plan modality order differs from aligned inputs')
    if set(map(str,ids['train']))&set(map(str,ids['validation'])):
        raise ValueError('Training/validation IDs overlap')
    if objective=='classification' and not targets['train'].shape[1]:
        raise ValueError('Classification requires binary/multilabel targets')
    if selected.strategy=='supervised_fusion' and (not targets['train'].shape[1] or objective!='classification'):
        raise ValueError('Supervised fusion requires a classification objective and targets')
    if objective=='classification' and any(not np.isin(targets[s],[0,1]).all() for s in ('train','validation')):
        raise ValueError('Native classification targets must be binary/multilabel 0/1')
    for split,arrays in [('train',train),('validation',validation)]:
        n=len(ids[split])
        if n<2 or len(groups[split])!=n or len(targets[split])!=n:
            raise ValueError('Each aligned partition requires >=2 rows')
        if any(a.ndim!=2 or len(a)!=n or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Finite aligned 2D numerical inputs required')
    if set(map(str,groups['train']))&set(map(str,groups['validation'])):
        raise ValueError('Groups cross representation training/evaluation partitions')
    torch.set_num_threads(1);seed_all(seed)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    save_json(directory/'specialist_decision.json',{'source':'injected_native_planner' if planner else 'central_plan' if plan else 'native_offline_policy',
        'revisions':0,'plan':selected.model_dump(),'initialization':'fresh_random'})
    prep=SimpleNamespace(state={'modality_dims':{n:train[n].shape[1] for n in names}},config={})

    class PairedNumerical(Dataset):
        def __init__(self,values,split): self.values=values;self.split=split
        def __len__(self): return len(ids[self.split])
        def __getitem__(self,i):
            return {**{n:torch.as_tensor(self.values[n][i],dtype=torch.float32) for n in names},
                'id':str(ids[self.split][i]),'group':str(groups[self.split][i]),
                'target':torch.as_tensor(targets[self.split][i],dtype=torch.float32)}

    class NumericalModel(MultimodalModel):
        def __init__(self):
            nn.Module.__init__(self);self.plan=selected;self.modalities=names;self.vocabulary_size=0
            self.encoders=nn.ModuleDict({e.modality:Encoder(e,selected.hidden_dim,selected.embedding_dim,prep) for e in selected.encoders})
            self.fusion=nn.Sequential(nn.Linear(2*selected.embedding_dim,selected.embedding_dim),nn.GELU())
            self.classifier=nn.Linear(selected.embedding_dim,targets['train'].shape[1]) if selected.strategy=='supervised_fusion' else None
            self.predictors=nn.ModuleDict({names[0]:nn.Linear(selected.embedding_dim,train[names[1]].shape[1]),
                names[1]:nn.Linear(selected.embedding_dim,train[names[0]].shape[1])}) if selected.strategy=='cross_prediction' else nn.ModuleDict()
        def loss_components(self,batch,output):
            if selected.strategy!='cross_prediction': return super().loss_components(batch,output)
            a,b=names
            alignment=symmetric_infonce(output['modalities'][a],output['modalities'][b],selected.training.temperature,batch['group'])
            reconstruction=(F.mse_loss(self.predictors[a](output['modalities'][a]),batch[b])+
                            F.mse_loss(self.predictors[b](output['modalities'][b]),batch[a]))/2
            return {'total':reconstruction+selected.training.alignment_weight*alignment,'cross_prediction':reconstruction,'contrastive':alignment}

    model=NumericalModel().to(device)
    datasets={s:PairedNumerical(v,s) for s,v in [('train',train),('validation',validation)]}
    # Snapshot the same randomly initialized encoders before fitting. This is
    # distinct from uniform-random rankings and does not train another model.
    initialized = embeddings(model,datasets['validation'],torch.device(device),selected.training.batch_size) if objective=='retrieval' else None
    if initialized is not None:
        export_embeddings(directory/'validation_untrained_embeddings.npz',initialized,selected)
    diagnostics=fit_model(model,datasets['train'],datasets['validation'],selected,torch.device(device),directory,
                          seed,selected.training.max_seconds,{'state':prep.state})
    values={s:embeddings(model,datasets[s],torch.device(device),selected.training.batch_size) for s in datasets}
    for s in values: export_embeddings(directory/f'{s}_embeddings.npz',values[s],selected)
    metrics={'representation':representation_diagnostics(values['validation']['joint'])}
    if objective=='classification':
        probe=LinearProbe().fit(values['train']['joint'],targets['train'])
        probabilities=probe.predict(values['validation']['joint'])
        metrics.update(classification_metrics(targets['validation'],probabilities))
        metrics['independent_raw_modality_probes']={n:classification_metrics(targets['validation'],
            LinearProbe().fit(train[n],targets['train']).predict(validation[n])) for n in names}
        metrics['jointly_trained_branch_probes']={n:classification_metrics(targets['validation'],
            LinearProbe().fit(values['train']['modalities'][n],targets['train']).predict(values['validation']['modalities'][n])) for n in names}
        np.savez_compressed(directory/'validation_predictions.npz',ids=ids['validation'],targets=targets['validation'],probabilities=probabilities)
    elif objective=='retrieval':
        metrics.update(retrieval_metrics(values['validation']['modalities'][names[0]],values['validation']['modalities'][names[1]],groups['validation']))
        metrics['untrained_baseline']=retrieval_metrics(initialized['modalities'][names[0]],initialized['modalities'][names[1]],groups['validation'])
    else:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        k=min(3,len(ids['train'])-1)
        cluster=KMeans(n_clusters=k,random_state=seed,n_init=10).fit(values['train']['joint'])
        assignments=cluster.predict(values['validation']['joint'])
        metrics['silhouette']=float(silhouette_score(values['validation']['joint'],assignments)) if 1<len(set(assignments))<len(assignments) else None
    save_json(directory/'evaluation.json',metrics)
    return {'values':values,'metrics':metrics,'diagnostics':diagnostics,'plan':selected}
