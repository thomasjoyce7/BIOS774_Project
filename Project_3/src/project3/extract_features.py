"""Prepare train/validation caches with a supplied plan, without training or API calls."""
import json
from pathlib import Path
import torch
from .data import DataBundle,Preprocessor
from .schemas import Plan,budget_for
from .validation import validate_plan
from .models import MultimodalModel
from .feature_cache import cache_features
from .io_utils import save_json


def extract(request,plan_file,output):
    if request.dataset!='rocov2' or request.evaluation_mode!='validation' or not request.cache_frozen_features:
        raise ValueError('Extraction supports frozen ROCOv2 train/validation only')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    bundle=DataBundle(request);budget=budget_for(request)
    plan=validate_plan(Plan.model_validate_json(Path(plan_file).read_text()),bundle.summary(),request,budget)
    indices={s:bundle.indices(s,budget['train_limit'] if s=='train' else budget['eval_limit'],request.seed+i) for i,s in enumerate(['train','validation'])}
    prep=Preprocessor(plan).fit(bundle,indices['train'],False);model=MultimodalModel(plan,prep,0,False).to(request.device)
    records={}
    for split in ['train','validation']:
        data=bundle.dataset(split,indices[split],prep)
        try:
            cached,records[split]=cache_features(model,data,plan,prep,request.feature_cache_root,'rocov2',split,bundle.provenance(),request.device,plan.training.batch_size)
            cached.close()
        finally:data.close()
    save_json(output/'extraction.json',{'partitions':records,'test_evaluations':0,'api_calls':0,'training_runs':0})
    return output
