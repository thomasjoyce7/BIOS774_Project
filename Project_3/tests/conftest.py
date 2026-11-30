"""Tiny independent fixtures; never modify the linked datasets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import io
import zipfile
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from project3.schemas import Request
from project3.data import CLASSES

@pytest.fixture
def ptb_request(tmp_path):
    raw=tmp_path/'raw'; raw.mkdir(); processed=tmp_path/'processed'; processed.mkdir()
    n=28; ids=np.arange(1,n+1); fold=np.array([1]*12+[9]*8+[10]*8)
    age=np.arange(n,dtype=float)+35; age[0]=300
    pred=pd.DataFrame({'ecg_id':ids,'patient_id':ids,'age':age,'sex':ids%2,
        'height':np.where(ids%3==0,np.nan,170+ids%9),'weight':60+ids%20,'age_deidentified':age>89})
    pred.to_csv(processed/'predictors.csv',index=False)
    labels=pd.DataFrame({'ecg_id':ids})
    for i,c in enumerate(CLASSES): labels[c]=(ids%5==i).astype(int)
    labels['has_diagnostic_label']=1
    labels.to_csv(processed/'labels.csv',index=False)
    pd.DataFrame({'ecg_id':ids,'patient_id':ids,'strat_fold':fold,
        'partition':np.where(fold<=8,'train',np.where(fold==9,'validation','test'))}).to_csv(processed/'splits.csv',index=False)
    source=pred.copy(); source['strat_fold']=fold
    source['scp_codes']=[str({CLASSES[int(i%5)]:100.}) for i in ids]
    source.to_csv(raw/'ptbxl_database.csv',index=False)
    pd.DataFrame({'diagnostic':[1]*5,'diagnostic_class':CLASSES},index=CLASSES).to_csv(raw/'scp_statements.csv')
    np.save(processed/'recording_ids.npy',ids)
    np.save(processed/'waveforms.npy',np.random.default_rng(3).normal(size=(n,1000,12)).astype('float32'))
    return Request(dataset='ptbxl',data_path=str(raw),processed_path=str(processed),objective='classification',
        output=str(tmp_path/'runs'),llm_mode='mock',smoke=True,max_revisions=0)

@pytest.fixture
def roco_request(tmp_path):
    root=tmp_path/'roco'; root.mkdir(); license_rows=[]
    for s,n in [('train',12),('valid',8),('test',8)]:
        ids=[f'{s}_{i:03}' for i in range(n)]
        caps=[f'{s} image description {i} heart chest' for i in range(n)]
        if s=='valid': caps[0]=' '
        pd.DataFrame({'ID':ids,'Caption':caps}).to_csv(root/f'{s}_captions.csv',index=False)
        for suffix in ['concepts','concepts_manual']:
            pd.DataFrame({'ID':ids,'CUIs':['C001']*n}).to_csv(root/f'{s}_{suffix}.csv',index=False)
        with zipfile.ZipFile(root/f'{s}_images.zip','w') as archive:
            for i,identity in enumerate(ids):
                b=io.BytesIO(); Image.fromarray(np.random.default_rng(i).integers(0,256,(40,32,3),dtype='uint8')).save(b,format='JPEG')
                archive.writestr(f'{s}/{identity}.jpg',b.getvalue())
                license_rows.append({'ID':identity,'PMCID':f'PMC_{s}_{i}','Attribution':'CC BY fixture','Link':'https://example.invalid'})
    pd.DataFrame(license_rows).to_csv(root/'license_information.csv',index=False)
    pd.DataFrame({'CUI':['C001'],'Canonical name':['Fixture concept']}).to_csv(root/'cui_mapping.csv',index=False)
    return Request(dataset='rocov2',data_path=str(root),objective='retrieval',output=str(tmp_path/'runs'),
        llm_mode='mock',smoke=True,max_revisions=0)
