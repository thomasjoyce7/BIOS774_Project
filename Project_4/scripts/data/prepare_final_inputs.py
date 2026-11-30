"""Prepare external final inputs using the original deterministic cohort rules.

Explicit invocation only; no fitting, downloads, LLM calls or test evaluation.
ROCOv2 requires existing identity-checked task-independent frozen features.
"""
from pathlib import Path
import argparse, hashlib, json, sys, zipfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT.parent/'Project_2/src')]
from project4.io import file_hash, save_json

def prepare_roco(args,inp):
    raw=args.rocov2
    caches={}
    for p in args.frozen_features.glob('*/metadata.json'):
        m=json.loads(p.read_text());assert file_hash(p.parent/'features.npz')==m['features_sha256']
        assert all(e['initialization']=='pretrained' and e['tuning']=='frozen' for e in m['identity']['encoders'])
        caches[m['identity']['partition']]=(p.parent,m)
    ids=[];parts={m:[] for m in ['image','text']};groups=[];rows=[];counts={};ann={};members={};caption_sets={};articles={}
    licenses=pd.read_csv(raw/'license_information.csv',keep_default_na=False).set_index('ID')
    for source,split in [('train','train'),('valid','validation'),('test','test')]:
        frame=pd.read_csv(raw/f'{source}_captions.csv',keep_default_na=False)
        with zipfile.ZipFile(raw/f'{source}_images.zip') as z:
            names=[v for v in z.infolist() if not v.is_dir() and Path(v.filename).suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}]
            mapping={Path(v.filename).stem:v for v in names}
        assert len(mapping)==len(names) and set(mapping)==set(frame.ID) and frame.ID.is_unique
        clean=frame.Caption.str.lower().str.replace(r'\s+',' ',regex=True).str.strip();good=clean.ne('')
        frame=frame.loc[good];clean=clean.loc[good]
        counts[split]={'raw':len(good),'eligible':int(good.sum()),'empty_captions':int((~good).sum())}
        caption_sets[split]=set(clean);articles[split]=set(licenses.loc[frame.ID,'PMCID'])-{''}
        ann[split]={}
        for suffix in ['concepts','concepts_manual']:
            af=pd.read_csv(raw/f'{source}_{suffix}.csv',keep_default_na=False);assert af.ID.is_unique and set(af.ID)==set(mapping)
            ann[split][suffix]={'columns':list(af),'rows':len(af),'nonempty_cells':{c:int(af[c].ne('').sum()) for c in af if c!='ID'},'sha256':file_hash(raw/f'{source}_{suffix}.csv')}
        members[split]={k:(v.CRC,v.file_size) for k,v in mapping.items()}
        if split=='test':continue
        cache,meta=caches[split]
        with np.load(cache/'features.npz',allow_pickle=False) as a:
            assert np.array_equal(a['ids'].astype(str),frame.ID.to_numpy(dtype=str));assert list(meta['identity']['ids'])==frame.ID.tolist()
            for m in parts:parts[m].append(a[m].copy())
            sourceids=a['ids'].astype(str)
        normalized=clean.to_numpy(); g=[hashlib.sha256(c.encode()).hexdigest() for c in normalized]
        rows.extend({'sample_id':i,'partition':split,'caption_group':g[j]} for j,i in enumerate(sourceids));ids.extend(sourceids)
    pd.DataFrame(rows).to_csv(inp/'roco_metadata.csv',index=False);pd.DataFrame({'sample_id':ids}).to_csv(inp/'roco_ids.csv',index=False)
    for m in parts:np.save(inp/f'roco_{m}.npy',np.concatenate(parts[m]).astype('float32'))
    overlap={f'{a}:{b}':{'normalized_captions':len(caption_sets[a]&caption_sets[b]),'publications':len(articles[a]&articles[b]),
        'same_crc_size_image_candidates':len(set(members[a].values())&set(members[b].values()))} for a,b in [('train','validation'),('train','test'),('validation','test')]}
    roco={'dataset':'ROCOv2 2.0.1','counts':counts,'overlap':overlap,'annotations':ann,'cache_metadata':{s:str(p/'metadata.json') for s,(p,m) in caches.items()},
        'cache_provenance':'Task-independent frozen ImageNet ResNet18/DistilBERT attention-mask mean features; no task-trained projection reused.',
        'raw_input_hashes':{str(p):file_hash(p) for p in raw.iterdir() if p.suffix in ('.csv','.zip')},
        'source_stat':{str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in raw.iterdir() if p.suffix in ('.csv','.zip')},
        'semantic_annotations':'Original concept files are multilabel and preserved; integration deferred because existing annotation contract assumes a single cell-type class. No fabricated labels or clinical outcome claims.',
        'protected_test':'Historically evaluated in Project 3; no preparation test evaluation, test input rows absent from prepared feature arrays.'}
    save_json(inp/'roco_manifest.json',roco)

    # Original multilabel concepts are evaluation-only, joined by sample identity.
    metadata=pd.read_csv(inp/'roco_metadata.csv',dtype=str)
    tables=[]
    for prefix in ['train','valid']:
        frame=pd.read_csv(raw/(prefix+'_concepts.csv'),keep_default_na=False).rename(columns={'ID':'sample_id','CUIs':'concepts'})
        manual=pd.read_csv(raw/(prefix+'_concepts_manual.csv'),keep_default_na=False).rename(columns={'ID':'sample_id','CUIs':'manual'})
        tables.append(frame.merge(manual,on='sample_id',validate='one_to_one'))
    pd.concat(tables).set_index('sample_id').loc[metadata.sample_id].to_csv(inp/'roco_concepts.csv')

def prepare_mimic(args,inp):
    meta=json.loads((args.mimic_processed/'metadata.json').read_text())
    frame=pd.read_csv(args.mimic_processed/'patients.csv',keep_default_na=False,na_values=[''])
    from Project2.mimic import preprocess,read_table,PATIENT_COLUMNS,ADMISSION_COLUMNS
    from Project2.agent import split_patients
    patients=read_table(args.mimic_raw/'patients.csv.gz',PATIENT_COLUMNS)
    admissions=read_table(args.mimic_raw/'admissions.csv.gz',ADMISSION_COLUMNS)
    rebuilt,_=preprocess(patients,admissions)
    for c in frame:
        if meta['feature_types'][c]=='continuous':assert np.allclose(frame[c],rebuilt[c].astype(float),equal_nan=True)
        else:assert frame[c].fillna('').astype(str).equals(rebuilt[c].astype(object).fillna('').astype(str))
    subject=patients.subject_id.sort_values().astype(str).to_numpy();assert len(subject)==len(frame)
    _,indices=split_patients(frame,42);splits=np.full(len(frame),'test',dtype=object)
    for s in ['train','validation']:splits[indices[s]]=s
    frame.insert(0,'sample_id',subject);frame.to_csv(inp/'mimic_patients.csv',index=False)
    pd.DataFrame({'sample_id':subject,'subject_id':subject,'partition':splits}).to_csv(inp/'mimic_metadata.csv',index=False)
    train=frame.loc[splits=='train'];summary={'source_metadata':meta,'unit':'one earliest-usable-admission record per patient',
        'split_counts':{s:int((splits==s).sum()) for s in indices},'patient_identity':'Prepared rows reconstructed against raw earliest-admission selection; sorted numeric subject IDs; identifiers excluded from features.',
        'training_missingness':train.drop(columns='sample_id').isna().sum().to_dict(),
        'training_categories':{c:train[c].value_counts(dropna=False).to_dict() for c,k in meta['feature_types'].items() if k=='categorical'},
        'raw_input_hashes':{str(p):file_hash(p) for p in [args.mimic_processed/'patients.csv',args.mimic_processed/'metadata.json',args.mimic_raw/'patients.csv.gz',args.mimic_raw/'admissions.csv.gz']}}
    # Convert NaN dictionary keys to strings before strict JSON.
    summary['training_categories']={c:{str(k):int(v) for k,v in d.items()} for c,d in summary['training_categories'].items()}
    save_json(inp/'mimic_manifest.json',summary)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['rocov2','mimic','ptbxl'])
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--rocov2',type=Path)
    p.add_argument('--frozen-features',type=Path)
    p.add_argument('--mimic-raw',type=Path)
    p.add_argument('--mimic-processed',type=Path)
    p.add_argument('--ptbxl-raw',type=Path)
    p.add_argument('--ptbxl-processed',type=Path)
    args=p.parse_args()
    required={'rocov2':['rocov2','frozen_features'],'mimic':['mimic_raw','mimic_processed'],'ptbxl':['ptbxl_raw','ptbxl_processed']}[args.dataset]
    for name in required:
        if getattr(args,name) is None: p.error('--'+name.replace('_','-')+' is required')
    if args.dataset=='ptbxl':
        from project4.preparation import prepare_ptbxl
        prepare_ptbxl(args.ptbxl_raw,args.ptbxl_processed,args.data_root/'prepared/ptbxl_v1')
    else:
        inp=args.data_root/'final_inputs';inp.mkdir(parents=True,exist_ok=True)
        targets={'rocov2':['roco_manifest.json','roco_image.npy','roco_text.npy','roco_ids.csv','roco_metadata.csv','roco_concepts.csv'],
                 'mimic':['mimic_manifest.json','mimic_patients.csv','mimic_metadata.csv']}[args.dataset]
        if any((inp/name).exists() for name in targets): raise FileExistsError('Refusing to overwrite existing prepared inputs')
        (prepare_roco if args.dataset=='rocov2' else prepare_mimic)(args,inp)
if __name__=='__main__': main()
