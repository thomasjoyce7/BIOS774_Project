"""Optional atomic, identity-checked caches of deterministic frozen backbone features."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import monotonic
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from .io_utils import file_hash,save_json


def compatible(plan):
    if plan.strategy!='contrastive' or plan.preprocessing.image_augmentation!='none':
        return False
    return all(e.initialization=='pretrained' and e.tuning=='frozen' for e in plan.encoders) and {e.architecture for e in plan.encoders}=={'resnet18','distilbert'}


class FeatureDataset(Dataset):
    def __init__(self,arrays,metadata):
        self.arrays=arrays;self.metadata=metadata;self.training=False
    def __len__(self):return len(self.arrays['ids'])
    def __getitem__(self,i):
        return {'id':str(self.arrays['ids'][i]),'group':str(self.arrays['groups'][i]),
                'target':torch.from_numpy(self.arrays['targets'][i].copy()),
                **{m+'_features':torch.from_numpy(self.arrays[m][i].copy()) for m in self.metadata['modalities']}}
    def close(self):pass


def backbone_digest(model):
    digest=hashlib.sha256()
    for m,encoder in model.encoders.items():
        for name,tensor in encoder.backbone.state_dict().items():
            a=tensor.detach().cpu().contiguous().numpy()
            digest.update(f'{m}/{name}/{a.shape}/{a.dtype}'.encode());digest.update(a.tobytes())
    return digest.hexdigest()


def cache_features(model,dataset,plan,prep,root,dataset_name,partition,provenance,device,batch_size,authorize_test=False,max_seconds=None):
    if not compatible(plan):raise ValueError('Caching requires frozen pretrained contrastive encoders and deterministic preprocessing')
    if partition not in ('train','validation','test'):raise ValueError('Unknown cache partition')
    if any(p.requires_grad for enc in model.encoders.values() for p in enc.backbone.parameters()):
        raise ValueError('A trainable backbone cannot be cached')
    if partition=='test' and not authorize_test:raise ValueError('Test caching requires explicit locked final-evaluation authorization')
    frame=dataset.frame
    identity={'version':1,'dataset':dataset_name,'partition':partition,'ids':frame.id.astype(str).tolist(),
        'groups':frame.group.astype(str).tolist(),'caption_sha256':hashlib.sha256('\n'.join(frame.Caption).encode()).hexdigest(),
        'encoders':[s.model_dump() for s in plan.encoders],'preprocessing':prep.config,'preprocessor_state':prep.state,
        'backbone_sha256':backbone_digest(model),'data_provenance':provenance,
        'code_hashes':{n:file_hash(Path(__file__).parent/n) for n in ['feature_cache.py','models.py','data.py']},
        'dtype':'float32','modalities':model.modalities,'torch':torch.__version__}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    root=Path(root);root.mkdir(parents=True,exist_ok=True);destination=root/key
    # Serialize concurrent seeds. A killed writer leaves no complete destination.
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if destination.exists():
            meta=json.loads((destination/'metadata.json').read_text())
            if meta['identity']!=identity or file_hash(destination/'features.npz')!=meta['features_sha256']:
                raise ValueError('Invalid frozen-feature cache; quarantine explicitly before rebuilding')
            with np.load(destination/'features.npz',allow_pickle=False) as archive:arrays={k:archive[k] for k in archive.files}
            _validate(arrays,meta)
            return FeatureDataset(arrays,meta),{**meta,'cache_hit':True,'directory':str(destination)}
        started=monotonic();model.eval();parts={m:[] for m in model.modalities};ids=[];groups=[];targets=[]
        with torch.inference_mode():
            for batch in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
                if max_seconds is not None and monotonic()-started>=max_seconds:
                    raise TimeoutError('Frozen-feature extraction exhausted the available run budget; no complete cache written')
                moved={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
                for m,enc in model.encoders.items():
                    enc.backbone.eval()
                    features=enc.backbone_features(moved).cpu().float().numpy()
                    if not np.isfinite(features).all():raise FloatingPointError('Nonfinite cached features')
                    parts[m].append(features)
                ids.extend(batch['id']);groups.extend(batch['group']);targets.append(batch['target'].numpy())
        arrays={m:np.concatenate(v) for m,v in parts.items()}
        arrays.update(ids=np.asarray(ids),groups=np.asarray(groups),targets=np.concatenate(targets))
        meta={'identity':identity,'modalities':model.modalities,'rows':len(ids),
              'dimensions':{m:arrays[m].shape[1] for m in model.modalities},'dtype':'float32',
              'extraction_seconds':monotonic()-started,'cache_hit':False}
        _validate(arrays,meta)
        with tempfile.TemporaryDirectory(dir=root,prefix='.incomplete-') as temporary:
            tmp=Path(temporary);np.savez(tmp/'features.npz',**arrays)
            meta['features_sha256']=file_hash(tmp/'features.npz');save_json(tmp/'metadata.json',meta)
            tmp.rename(destination)
            # TemporaryDirectory tolerates its renamed directory being absent.
        return FeatureDataset(arrays,meta),{**meta,'directory':str(destination)}


def _validate(arrays,meta):
    if arrays['ids'].tolist()!=meta['identity']['ids'] or arrays['groups'].tolist()!=meta['identity']['groups']:
        raise ValueError('Cache observation IDs or pairing differ')
    if len(arrays['targets'])!=meta['rows']:raise ValueError('Incomplete cache targets')
    for m in meta['modalities']:
        a=arrays[m]
        if a.shape!=(meta['rows'],meta['dimensions'][m]) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError('Incomplete or incompatible cached features')


def cache_decision(plan,request):
    """Execution optimization; no change to the Planner's scientific model."""
    eligible=compatible(plan) and request.dataset=='rocov2'
    prohibited=request.cache_policy=='disabled'
    automatic=request.execution_policy=='autonomous' or request.cache_policy=='auto'
    enabled=eligible and not prohibited if automatic else (plan.feature_caching if request.cache_policy=='plan' else request.cache_frozen_features)
    reason=('Explicit execution constraint prohibits caching' if prohibited else
        'Compatible deterministic frozen pretrained contrastive backbones' if eligible else
        'Requires both frozen pretrained ResNet18/DistilBERT, deterministic preprocessing and contrastive strategy; trainable/raw-descriptor paths remain uncached')
    return {'eligible':eligible,'enabled':enabled,'policy':'executor_auto' if automatic else request.cache_policy,'reason':reason,
        'partial_modality_caching_supported':False}


def caching_for(plan,request):
    return cache_decision(plan,request)['enabled']
