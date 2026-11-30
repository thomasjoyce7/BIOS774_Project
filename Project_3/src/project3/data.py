"""Read-only pairing audits, train-fitted transforms and lazy multimodal datasets."""
from collections import Counter
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance

CLASSES = ['NORM','MI','STTC','CD','HYP']
MODALITIES = {'ptbxl':['ecg','tabular'], 'rocov2':['image','text']}

def fixed_protocol_indices(bundle, protocol, budget):
    """Reuse exact pools only if bounds, uniqueness, counts and validation identity agree."""
    indices={}
    for split,cap in [('train',budget['train_limit']),('validation',budget['eval_limit'])]:
        raw=protocol['indices'][split]
        if not raw or any(type(i) is not int for i in raw): raise ValueError('Invalid protocol indices')
        values=np.asarray(raw,dtype=np.int64)
        if (len(set(raw))!=len(raw) or min(raw)<0 or max(raw)>=len(bundle.frames[split]) or
                len(raw)!=protocol['counts'][split] or len(raw)>cap):
            raise ValueError('Protocol indices violate observation bounds/counts')
        indices[split]=values
    ids=bundle.frames['validation'].iloc[indices['validation']].id.tolist()
    if hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=protocol['validation_ids_sha256']:
        raise ValueError('Fixed validation pool identity differs from source run')
    return indices

def normalized_caption(text):
    return ' '.join(str(text).casefold().split())

def group_hash(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:24]

def overlaps(sets):
    keys = list(sets)
    return {f'{a}/{b}':len(sets[a]&sets[b]) for i,a in enumerate(keys) for b in keys[i+1:]}

class DataBundle:
    """Local inspection may verify split integrity; only train aggregates go to LLMs."""
    def __init__(self, request):
        self.request = request
        self.root = Path(request.data_path)
        self.frames = {}
        self.access_log = []
        self.warnings = []
        self.members = {}
        if request.dataset == 'ptbxl':
            self._ptbxl()
        else:
            self._rocov2()
        self.modalities = MODALITIES[request.dataset]

    def _ptbxl(self):
        processed = Path(self.request.processed_path) if self.request.processed_path else self.root.parent/'ptbxl_processed'
        self.processed = processed
        pred = pd.read_csv(processed/'predictors.csv')
        labels = pd.read_csv(processed/'labels.csv')
        splits = pd.read_csv(processed/'splits.csv')
        self.waves = np.load(processed/'waveforms.npy', mmap_mode='r', allow_pickle=False)
        ids = np.load(processed/'recording_ids.npy', allow_pickle=False)
        for frame in [pred,labels,splits]:
            if frame.ecg_id.isna().any() or frame.ecg_id.duplicated().any() or not np.array_equal(ids,frame.ecg_id):
                raise ValueError('PTB-XL recording-ID alignment failed')
        if not np.array_equal(pred.patient_id,splits.patient_id) or pred.patient_id.isna().any():
            raise ValueError('Patient identifiers differ between predictors and splits')
        if self.waves.shape != (len(ids),1000,12) or self.waves.dtype != np.float32:
            raise ValueError('Expected complete aligned 100 Hz twelve-lead float32 array')
        raw = pd.read_csv(self.root/'ptbxl_database.csv').sort_values('ecg_id').reset_index(drop=True)
        if not np.array_equal(ids, raw.ecg_id) or not np.array_equal(raw.patient_id,pred.patient_id):
            raise ValueError('Processed rows do not match raw recording/patient identifiers')
        for c in ['age','sex','height','weight']:
            if not np.allclose(raw[c],pred[c],equal_nan=True):
                raise ValueError('Demographic source alignment failed: '+c)
        expected = np.where(splits.strat_fold<=8,'train',np.where(splits.strat_fold==9,'validation','test'))
        if (not splits.strat_fold.isin(range(1,11)).all() or not np.array_equal(expected,splits.partition)
                or not np.array_equal(raw.strat_fold,splits.strat_fold)
                or splits.groupby('patient_id').partition.nunique().max()!=1):
            raise ValueError('Official patient-disjoint folds were changed')
        # Independently reconstruct the targets using the preserved SCP dictionary.
        import ast
        mapping = pd.read_csv(self.root/'scp_statements.csv',index_col=0)
        diag = mapping.loc[mapping.diagnostic.eq(1),'diagnostic_class'].to_dict()
        targets = np.array([[int(c in {diag[k] for k in ast.literal_eval(s) if k in diag}) for c in CLASSES]
                            for s in raw.scp_codes],dtype=np.float32)
        if not np.array_equal(labels[CLASSES].to_numpy(),targets):
            raise ValueError('Diagnostic labels disagree with original SCP statements')
        if not np.array_equal(labels.has_diagnostic_label.to_numpy(),targets.any(axis=1)):
            raise ValueError('Diagnostic eligibility mask is inconsistent')
        if not pred.sex.dropna().isin([0,1]).all():
            raise ValueError('Unexpected sex encoding')
        table = pred[['ecg_id','patient_id','age','sex','height','weight']].copy()
        table['row_index'] = np.arange(len(ids))
        table['id'] = table.ecg_id.astype(str)
        table['group'] = table.patient_id.map(group_hash)
        for c in CLASSES:
            table[c] = labels[c].to_numpy()
        self.excluded = {}
        for split in ['train','validation','test']:
            mask = splits.partition.eq(split)
            eligible = labels.has_diagnostic_label.eq(1) if self.request.objective=='classification' else np.ones(len(table),dtype=bool)
            self.excluded[split] = int((mask & ~eligible).sum())
            self.frames[split] = table.loc[mask & eligible].reset_index(drop=True)
        self.n_labels = 5
        self.label_names = CLASSES
        self.split_overlap = overlaps({s:set(f.patient_id) for s,f in self.frames.items()})
        self.warnings = ['Height/weight have substantial missingness; ages >89 are deidentified.',
            'Only age/sex/height/weight and derived missingness flags are inputs; IDs and diagnostic annotations excluded.',
            'Repeated patients are positive groups for contrastive loss; no patients cross official splits.']

    def _rocov2(self):
        licenses = pd.read_csv(self.root/'license_information.csv',keep_default_na=False)
        if licenses.ID.duplicated().any():
            raise ValueError('Duplicate licensing identifiers')
        self.excluded = {}
        id_sets = {}; article_sets = {}; caption_sets = {}
        for source,split in [('train','train'),('valid','validation'),('test','test')]:
            table = pd.read_csv(self.root/f'{source}_captions.csv',keep_default_na=False)
            if table.ID.duplicated().any() or table.ID.eq('').any():
                raise ValueError('Duplicate or empty caption identifiers')
            with zipfile.ZipFile(self.root/f'{source}_images.zip') as archive:
                entries = [x for x in archive.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}]
                member = {Path(x.filename).stem:x.filename for x in entries}
                if len(member)!=len(entries) or set(member)!=set(table.ID):
                    raise ValueError('ROCOv2 image-caption alignment failed')
            for suffix in ['concepts','concepts_manual']:
                ann = pd.read_csv(self.root/f'{source}_{suffix}.csv',keep_default_na=False)
                if ann.ID.duplicated().any() or set(ann.ID)!=set(table.ID):
                    raise ValueError('Annotation ID alignment failed')
            if not set(table.ID)<=set(licenses.ID):
                raise ValueError('Missing source/license metadata')
            self.members[split] = member
            clean = table.Caption.map(normalized_caption)
            self.excluded[split] = int(clean.eq('').sum())
            table = table.loc[clean.ne('')].copy()
            table['id'] = table.ID
            table['group'] = table.Caption.map(normalized_caption).map(group_hash)
            table['archive'] = str(self.root/f'{source}_images.zip')
            table['member'] = table.ID.map(member)
            table['publication'] = table.ID.map(licenses.set_index('ID').PMCID)
            self.frames[split] = table.reset_index(drop=True)
            id_sets[split] = set(table.ID)
            article_sets[split] = set(licenses.loc[licenses.ID.isin(table.ID),'PMCID'])-{''}
            caption_sets[split] = set(table.group)
        if any(overlaps(id_sets).values()):
            raise ValueError('ROCOv2 observation identifiers cross official splits')
        self.split_overlap = {'articles':overlaps(article_sets),'normalized_captions':overlaps(caption_sets)}
        self.n_labels = 0
        self.label_names = []
        self.warnings = ['Whitespace-only captions excluded through an in-memory eligibility mask; source files unchanged.',
            'No patient identifiers; PMCID is a publication ID. Validation/test article overlap affects independence.',
            'Repeated captions are multi-positive matches; strict and caption-equivalent retrieval both reported.',
            'Near-duplicate images are not screened here; metadata overlaps are recomputed, prior full image audit is a separate snapshot.',
            'Concepts and article/license fields are metadata, never text encoder inputs.']

    def summary(self):
        train = self.frames['train']
        shape = {'ecg':[12,1000], 'tabular':{'continuous':['age','height','weight'], 'categorical':['sex']}} if self.request.dataset=='ptbxl' else {'image':'variable H x W; RGB/grayscale converted to RGB','text':'variable English caption length'}
        train_stats = {'observations':len(train)}
        if self.request.dataset=='ptbxl':
            train_stats['missing'] = {c:int(train[c].isna().sum()) for c in ['age','height','weight','sex']}
            train_stats['deidentified_ages'] = int(train.age.gt(89).sum())
            train_stats['labels'] = {c:int(train[c].sum()) for c in CLASSES}
            train_stats['patients'] = int(train.patient_id.nunique())
        else:
            lengths = train.Caption.str.split().str.len()
            train_stats.update(median_caption_words=float(lengths.median()),max_caption_words=int(lengths.max()),
                repeated_captions=int(train.group.duplicated().sum()))
        capabilities={m:importlib.util.find_spec(m) is not None for m in ['torchvision','transformers']}
        capabilities['pretrained_resnet_cached']=(Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth').is_file()
        capabilities['pretrained_text_cached']=False
        if importlib.util.find_spec('huggingface_hub') is not None:
            from huggingface_hub import try_to_load_from_cache
            paths=[try_to_load_from_cache('distilbert/distilbert-base-uncased',name,revision='12040accade4e8a0f71eabdb258fecc2e7e948be')
                   for name in ['config.json','model.safetensors','pytorch_model.bin','tokenizer_config.json']]
            capabilities['pretrained_text_cached']=bool(isinstance(paths[0],str) and
                any(isinstance(x,str) for x in paths[1:3]) and isinstance(paths[3],str))
        return {'dataset':self.request.dataset,'modalities':self.modalities,'dimensions':shape,
            'n_labels':self.n_labels,'label_names':self.label_names,'training_statistics':train_stats,
            'usable_split_counts':{s:len(f) for s,f in self.frames.items()}, 'excluded_counts':self.excluded,
            'split_overlap':self.split_overlap,'alignment_errors':[],'split_errors':[],
            'split_policy':'official partitions preserved; no target values/statistics from held-out sets are provided to LLMs',
            'warnings':self.warnings,'capabilities':capabilities,
            'computational_considerations':'Lazy ZIP image reads; memory-mapped ECG; budget-capped deterministic subsets and chunked retrieval.'}

    def provenance(self):
        from .io_utils import file_hash
        files=list(self.root.glob('*.csv'))
        if self.request.dataset=='ptbxl':
            files += [self.processed/name for name in ['predictors.csv','labels.csv','splits.csv','recording_ids.npy','dataset.json'] if (self.processed/name).is_file()]
            large=[self.processed/'waveforms.npy']
        else:
            large=list(self.root.glob('*_images.zip'))
        return {'metadata_files':[{'path':str(p.resolve()),'sha256':file_hash(p),'bytes':p.stat().st_size} for p in files],
            'large_files':[{'path':str(p.resolve()),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in large],
            'verification_scope':'Metadata hashed in this run; large signal/image files are not rehashed. Full source checksum audits remain separate dataset-preparation artifacts.'}

    def indices(self, split, limit, seed):
        frame=self.frames[split]; n=len(frame); count=min(n,limit)
        rng=np.random.default_rng(seed)
        if self.request.dataset!='ptbxl' or self.request.subset_selection!='label_aware' or count==n:
            return np.sort(rng.choice(n,count,replace=False))
        # Stratify by exact multilabel signature, with population-proportional allocation.
        # Rare combinations receive one representative when capacity permits.
        signature=(frame[CLASSES].to_numpy(dtype=int)*(2**np.arange(5))).sum(1)
        groups=[np.flatnonzero(signature==v) for v in sorted(set(signature))]
        quota=np.asarray([len(g)*count/n for g in groups]); allocation=np.floor(quota).astype(int)
        if count>=len(groups): allocation=np.maximum(allocation,1)
        while allocation.sum()>count:
            choices=[i for i in range(len(groups)) if allocation[i]>1]
            allocation[max(choices,key=lambda i:allocation[i]-quota[i])]-=1
        while allocation.sum()<count:
            choices=[i for i,g in enumerate(groups) if allocation[i]<len(g)]
            allocation[max(choices,key=lambda i:quota[i]-allocation[i])]+=1
        return np.sort(np.concatenate([rng.choice(g,k,replace=False) for g,k in zip(groups,allocation) if k]))

    def publication_sensitivity_positions(self, validation_indices):
        """Metadata-only validation sensitivity; never uses test outcomes or model selection."""
        frame=self.frames['validation'].iloc[validation_indices]
        forbidden=set(self.frames['train'].publication)|set(self.frames['test'].publication)
        seen=set(); positions=[]
        for position,publication in enumerate(frame.publication):
            if publication and publication not in forbidden and publication not in seen:
                seen.add(publication); positions.append(position)
        return np.asarray(positions,dtype=int)

    def dataset(self, split, indices, prep, training=False):
        self.access_log.append(split)
        return PairedDataset(self,split,indices,prep,training)

class Preprocessor:
    def __init__(self, plan):
        self.config = plan.preprocessing.model_dump()
        self.state = {}
        self.tokenizer = None
        self.pretrained_image = any(e.architecture=='resnet18' and e.initialization=='pretrained' for e in plan.encoders)
        self.text_arch = next((e.architecture for e in plan.encoders if e.modality=='text'),None)

    @staticmethod
    def tabular_values(frame):
        values = frame[['age','height','weight']].to_numpy(dtype=np.float64,copy=True)
        deidentified = values[:,0]>89
        values[deidentified,0] = np.nan
        return values,deidentified

    def fit(self, bundle, indices, allow_downloads=False):
        frame = bundle.frames['train'].iloc[indices]
        self.state['fit_partition'] = 'train'
        self.state['fit_count'] = len(frame)
        self.state['training_ids_sha256'] = hashlib.sha256('\n'.join(frame.id).encode()).hexdigest()
        if bundle.request.dataset=='ptbxl':
            values,_ = self.tabular_values(frame)
            med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in values.T])
            imputed = np.where(np.isfinite(values),values,med)
            self.state.update(median=med.tolist(),mean=imputed.mean(axis=0).tolist(),
                std=np.where(imputed.std(axis=0)<1e-6,1.,imputed.std(axis=0)).tolist(),
                demographics=bundle.request.demographics)
            sums=np.zeros(12); squares=np.zeros(12); count=0
            for start in range(0,len(frame),128):
                x = np.asarray(bundle.waves[frame.row_index.to_numpy()[start:start+128]],dtype=np.float64)
                if not np.isfinite(x).all():
                    raise ValueError('Nonfinite training ECG values')
                sums+=x.sum(axis=(0,1)); squares+=(x*x).sum(axis=(0,1)); count+=x.shape[0]*x.shape[1]
            mean=sums/count; std=np.sqrt(np.maximum(squares/count-mean*mean,0)); std=np.where(std<1e-6,1.,std)
            self.state.update(ecg_mean=mean.tolist(),ecg_std=std.tolist(),
                tabular_dim=6 if bundle.request.demographics=='age_sex' else 10)
        else:
            if self.text_arch=='distilbert':
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased',
                    revision='12040accade4e8a0f71eabdb258fecc2e7e948be',local_files_only=not allow_downloads, trust_remote_code=False)
                self.state['text_model_id']='distilbert/distilbert-base-uncased'
                self.state['text_pooling']='attention_mask_mean_including_special_tokens'
                self.state['text_revision']='12040accade4e8a0f71eabdb258fecc2e7e948be'
                self.state['vocabulary_size']=int(self.tokenizer.vocab_size)
            else:
                counts=Counter(w for text in frame.Caption for w in self.words(text))
                vocab=sorted(counts,key=lambda w:(-counts[w],w))[:self.config['vocabulary_size']-2]
                self.state['vocabulary']={w:i+2 for i,w in enumerate(vocab)}
                self.state['vocabulary_size']=self.config['vocabulary_size']
        if self.pretrained_image:
            self.state['image_weights']='ResNet18_Weights.IMAGENET1K_V1'
            self.state['image_transform']='RGB; bilinear short edge 256; center crop 224; float [0,1]; ImageNet mean/std'
        return self

    @staticmethod
    def words(text):
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",str(text).casefold())

    def tabular(self, frame):
        values,deidentified=self.tabular_values(frame)
        missing=~np.isfinite(values)
        values=np.where(missing,self.state['median'],values)
        scaled=(values-self.state['mean'])/self.state['std']
        sex=frame.sex.to_numpy()
        sex=np.stack([sex==0,sex==1,~np.isin(sex,[0,1])],axis=1)
        if self.state.get('demographics')=='age_sex':
            return np.concatenate([scaled[:,:1],missing[:,:1],deidentified[:,None],sex],axis=1).astype('float32')
        return np.concatenate([scaled,missing,deidentified[:,None],sex],axis=1).astype('float32')

    def text(self,text):
        if self.tokenizer is not None:
            data=self.tokenizer(text,max_length=self.config['max_tokens'],padding='max_length',truncation=True,
                                return_tensors='pt')
            return data['input_ids'][0],data['attention_mask'][0]
        tokens=[self.state['vocabulary'].get(w,1) for w in self.words(text)][:self.config['max_tokens']] or [1]
        mask=[1]*len(tokens)
        padding=self.config['max_tokens']-len(tokens)
        return torch.tensor(tokens+[0]*padding),torch.tensor(mask+[0]*padding)

class PairedDataset(Dataset):
    def __init__(self,bundle,split,indices,prep,training):
        self.bundle=bundle; self.frame=bundle.frames[split].iloc[indices].reset_index(drop=True)
        self.prep=prep; self.training=training; self.handles={}
        self.tab = prep.tabular(self.frame) if bundle.request.dataset=='ptbxl' else None
    def __len__(self): return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        item={'id':str(row.id),'group':str(row.group)}
        if self.tab is not None:
            x=np.array(self.bundle.waves[int(row.row_index)],dtype='float32',copy=True)
            if not np.isfinite(x).all(): raise ValueError('Nonfinite ECG observation')
            if self.prep.config['ecg_normalization']=='train_lead_standard':
                x=(x-np.asarray(self.prep.state['ecg_mean']))/np.asarray(self.prep.state['ecg_std'])
            item.update(ecg=torch.tensor(x.T.copy(),dtype=torch.float32),tabular=torch.from_numpy(self.tab[index]),
                        target=torch.tensor(row[CLASSES].to_numpy(dtype='float32')))
        else:
            if row.archive not in self.handles: self.handles[row.archive]=zipfile.ZipFile(row.archive)
            with Image.open(io.BytesIO(self.handles[row.archive].read(row.member))) as image:
                image=image.convert('RGB')
                if self.prep.pretrained_image:
                    from torchvision.models import ResNet18_Weights
                    # Official deterministic resize(256), center crop(224), rescale and normalization.
                    pixels=ResNet18_Weights.IMAGENET1K_V1.transforms()(image)
                else:
                    image=image.resize((self.prep.config['image_size'],)*2,Image.Resampling.BILINEAR)
                if self.training and self.prep.config['image_augmentation']=='mild_intensity':
                    image=ImageEnhance.Contrast(image).enhance(float(.9+.2*torch.rand(())))
                x=np.array(image,dtype='float32').transpose(2,0,1)/255.
            if self.prep.config['image_normalization']=='imagenet':
                x=(x-np.array([.485,.456,.406])[:,None,None])/np.array([.229,.224,.225])[:,None,None]
            else: x=(x-.5)/.5
            if self.prep.pretrained_image: x=pixels.numpy()
            tokens,mask=self.prep.text(row.Caption)
            item.update(image=torch.tensor(x,dtype=torch.float32),text=tokens,attention_mask=mask,
                        target=torch.empty(0))
        return item
    def close(self):
        for handle in self.handles.values(): handle.close()
        self.handles.clear()
    def __del__(self): self.close()
