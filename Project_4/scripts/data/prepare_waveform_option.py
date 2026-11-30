"""Expose the existing unnormalized PTB-XL waveform cache without copying signals.

Creates an external waveform identity manifest without copying waveforms.
No fitting, primary run or API call occurs.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from project4.contracts import AnalysisRequest,AnalysisPlan,ModalitySpec
from project4.io import file_hash,save_json


def validate_cache_metadata(cache):
    metadata=json.loads((cache/'dataset.json').read_text())
    complete=json.loads((cache/'COMPLETE.json').read_text())
    if (metadata.get('version')!='1.0.3' or metadata.get('sampling_frequency')!=100 or metadata.get('units')!='mV'
        or metadata.get('normalization')!='none' or metadata.get('transformations_fitted')!=[]
        or metadata.get('leads')!=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6'] or complete.get('status')!='PASS'):
        raise ValueError('Require verified unnormalized 100 Hz twelve-lead PTB-XL v1.0.3 cache, with no fitted transformations')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    args=parser.parse_args();cache=args.cache.resolve();root=args.data_root.resolve()
    validate_cache_metadata(cache)
    destination=root/'prepared/ptbxl_waveform_v1';destination.mkdir(parents=True,exist_ok=False)
    raw_ids=np.load(cache/'recording_ids.npy',allow_pickle=False).astype(str)
    values=np.load(cache/'waveforms.npy',allow_pickle=False,mmap_mode='r')
    if values.shape!=(len(raw_ids),1000,12) or values.dtype!=np.float32:raise ValueError('Unexpected waveform cache shape or dtype')
    ids_path=destination/'source_waveform_ids.csv'
    pd.DataFrame({'sample_id':raw_ids}).to_csv(ids_path,index=False)
    manifest={'dataset_id':'ptbxl_1_0_3_waveform_option','source_cache':str(cache),
        'source_hashes':{str(cache/name):file_hash(cache/name) for name in ['waveforms.npy','recording_ids.npy','dataset.json','COMPLETE.json']},
        'source_waveform_ids_sha256':file_hash(ids_path),'source_shape':list(values.shape),'sampling_frequency_hz':100,
        'cohort_preparation_manifest':str(root/'prepared/ptbxl_v1/manifest.json'),
        'preprocessing':'Unnormalized float32 mV; per-task training-only lead scaling.',
        'selection':'Join eligible cohort by ID; official patient-disjoint folds; no test evaluation.'}
    save_json(destination/'manifest.json',manifest)
if __name__=='__main__':main()
