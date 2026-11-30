"""Recover the final BloodMNIST review and evaluate saved samples; no GPU or retraining."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from .api_audit import audit_path
from .bloodmnist import load_bloodmnist, DEFAULT_PATH
from .io_utils import save_json,file_hash
from .reviewing import review_results
from .resume_imputation_review import eligible_run
from .image_evaluation import evaluate_images
from .image_agent import image_grid
from .schemas import ImagePlan
from .validation import Budget,validate_plan
from .workflow_reporting import training_plot,write_workflow_report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--bloodmnist-path',type=Path,default=DEFAULT_PATH)
    args=parser.parse_args(argv);directory=args.run_dir
    manifest,attempts,reviews,attempt,diagnostics=eligible_run(directory,objective='synthetic_generation')
    raw_plan=json.loads((attempt/'validated_plan.json').read_text())
    if raw_plan['dataset']!='bloodmnist':raise ValueError('BloodMNIST run required.')
    payload=json.loads((attempt/'review_input.json').read_text());assert 'test' not in payload['metrics']
    budget=Budget(**manifest['budget'])
    plan=validate_plan(ImagePlan.model_validate(raw_plan),json.loads((directory/'inspection.json').read_text()),budget)
    if file_hash(args.bloodmnist_path)!=manifest['dataset_sha256']:raise ValueError('Dataset changed since training.')
    checkpoint_hash=file_hash(attempt/'model_checkpoint.pt');sample_hash=file_hash(attempt/'synthetic_images.npy')
    recovery={'started_utc':datetime.now(timezone.utc).isoformat(),'completed':False,'new_training':False,'new_planner_call':False,
        'max_total_reviewer_calls':2,'reason':'Recover rejected first review with schema-constrained exact evidence references.',
        'checkpoint_sha256':checkpoint_hash,'samples_sha256':sample_hash,
        'source_sha256':{str(p):file_hash(p) for p in sorted(Path('src/Project2').glob('*.py'))}}
    save_json(directory/'review_recovery.json',recovery)
    payload['constraints']['revisions_remaining']=0
    payload['recovery_note']='Second and final review of exactly the same saved model and generated samples. No retraining and no test evaluation occurred. Cite only paths in evidence; no revision can be executed after this call.'
    save_json(attempt/'recovery_review_input.json',payload)
    token=audit_path.set(directory/'api_calls.jsonl')
    try:
        review,source,notices=review_results(payload,mode='live',model=manifest['reviewer_model'],constrain_evidence=True)
    finally:audit_path.reset(token)
    record={'round':2,'attempt':0,'source':source,'review':review.model_dump() if review else None,'recovery':True,'notices':notices}
    reviews.append(record);save_json(directory/'reviewer_decisions.json',reviews);save_json(attempt/'recovery_review.json',record)
    if review is None:
        recovery['error']='Final review invalid/unavailable; test remains withheld.';save_json(directory/'review_recovery.json',recovery)
        raise RuntimeError(recovery['error'])
    if review.decision=='revise':
        record['revision_status']='rejected_review_limit'
        attempts[0]['note']='Final Reviewer requested revision after two-call limit; saved model retained with limitations.'
    else:attempts[0]['note']='Second/final live Reviewer accepted with limitations; no retraining.'
    if file_hash(attempt/'model_checkpoint.pt')!=checkpoint_hash or file_hash(attempt/'synthetic_images.npy')!=sample_hash:
        raise ValueError('Saved model or samples changed during review.')
    torch.set_num_threads(1)
    generated=torch.from_numpy(np.load(attempt/'synthetic_images.npy',allow_pickle=False))
    split_record=json.loads((directory/'splits.json').read_text());indices=split_record['archive_indices']
    rng=np.random.default_rng(manifest['seed'])
    train,_=load_bloodmnist(args.bloodmnist_path,split='train');val,_=load_bloodmnist(args.bloodmnist_path,split='val')
    for name,images,limit in [('train',train,budget.train_limit),('val',val,budget.eval_limit)]:
        chosen=np.sort(rng.choice(len(images),min(limit,len(images)),replace=False)).tolist()
        if chosen!=indices[name]:raise ValueError('Saved image subset does not match seeded selection.')
    train_reference=train[indices['train']][split_record['train_reference_subset_positions']]
    # Test is first opened only after the second/final review of the frozen model.
    test,_=load_bloodmnist(args.bloodmnist_path,split='test')
    indices['test']=np.sort(rng.choice(len(test),min(budget.eval_limit,len(test)),replace=False)).tolist()
    metrics=json.loads((attempt/'metrics.json').read_text())
    metrics['test']=evaluate_images(generated,test[indices['test']],train_reference,pairs=plan.evaluation.diversity_pairs,seed=manifest['seed']+303)
    save_json(directory/'splits.json',split_record)
    for name in ['synthetic_images.npy','validated_plan.json','preprocessing.json','training_history.csv','training_config.json','training_diagnostics.json','model_checkpoint.pt']:
        shutil.copyfile(attempt/name,directory/name)
    for pattern in ['prior_epoch_*.npy','validation_reconstructions.npy','posterior_history.json']:
        for artifact in attempt.glob(pattern):shutil.copyfile(artifact,directory/artifact.name)
    shutil.copytree(attempt/'figures',directory/'figures')
    files=training_plot(directory)+['generated.png','nearest_training.png']
    files+=[p.relative_to(directory/'figures').as_posix() for p in sorted((directory/'figures').rglob('*.png')) if p.parent!=directory/'figures']
    image_grid(train_reference,directory/'figures/real_training.png','Real training-reference subset');files+=['real_training.png']
    warnings=list(notices)+['First Reviewer response was schema-parsed but rejected by evidence validation; its explicit body was not retained by the original logger. Final review used exact evidence-reference schema constraints and the same model/samples. No retraining or test-based tuning occurred.']
    save_json(directory/'metrics.json',metrics);save_json(directory/'attempts.json',attempts);save_json(directory/'reviewer_decisions.json',reviews)
    recovery.update(completed=True,finished_utc=datetime.now(timezone.utc).isoformat())
    manifest.update(status='complete',retained_attempt=0,selected_model=plan.model,review_calls=2,
        reviewer_sources=[r['source'] for r in reviews],warnings=warnings,report='generated_report_2.md',review_recovery=recovery)
    save_json(directory/'run.json',manifest);save_json(directory/'review_recovery.json',recovery)
    write_workflow_report(directory,plan,metrics,diagnostics,attempts,reviews,json.loads((directory/'plan.json').read_text()),warnings,
        'generated_report_2',manifest['mode'],files,'BloodMNIST full-training-split generation with recovery of the final live review. Official split separation, frozen validation-selected checkpoint and previously saved samples are preserved. No retraining; first test evaluation follows the final valid review.')
    print('Recovered report:',directory/'generated_report_2.md')


if __name__=='__main__':main()
