"""One bounded recovery review of a stopped imputation run; never retrain or re-plan."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import torch
from .agent import split_patients
from .api_audit import audit_path
from .io_utils import save_json, file_hash
from .mimic import load_processed
from .reviewing import review_results
from .validation import Budget, validate_plan
from .workflow_reporting import training_plot, write_workflow_report
from .imputation import load_imputer, hide_values, conditional_complete, baseline_complete, evaluate_imputation


def eligible_run(directory, objective='imputation'):
    read=lambda name:json.loads((directory/name).read_text())
    manifest=read('run.json'); attempts=read('attempts.json'); reviews=read('reviewer_decisions.json')
    calls=[json.loads(line) for line in (directory/'api_calls.jsonl').read_text().splitlines()]
    if (manifest['status']!='failed' or manifest['evaluation_mode']!='final' or manifest['planner_source']!='openai'
        or manifest['budget']['objective']!=objective or len(attempts)!=1 or attempts[0]['status']!='complete'
        or len(reviews)!=1 or reviews[0]['source']!='unavailable'
        or sum(c['role']=='reviewer' for c in calls)!=1
        or (directory/'metrics.json').exists() or list(directory.glob('test_*'))):
        raise ValueError('Recovery requires one completed attempt, one invalid review, and no final test evaluation.')
    attempt=directory/attempts[0]['directory']; diagnostics=json.loads((attempt/'training_diagnostics.json').read_text())
    if not diagnostics.get('checkpoint_restored'):
        raise ValueError('Recovered attempt must have a restored validation checkpoint.')
    return manifest,attempts,reviews,attempt,diagnostics


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--processed-dir',type=Path,default=Path('data/processed/mimic'))
    args=parser.parse_args(argv);directory=args.run_dir
    manifest,attempts,reviews,attempt,diagnostics=eligible_run(directory)
    recovery={'started_utc':datetime.now(timezone.utc).isoformat(),'completed':False,
        'reason':'First structured Reviewer response failed evidence-reference validation; recover with the second/final review.',
        'new_training':False,'new_planner_call':False,'max_total_reviewer_calls':2,
        'checkpoint_sha256':file_hash(attempt/'model_checkpoint.pt'),
        'source_sha256':{str(p):file_hash(p) for p in sorted(Path('src/Project2').glob('*.py'))}}
    save_json(directory/'review_recovery.json',recovery)
    payload=json.loads((attempt/'review_input.json').read_text())
    assert 'test' not in payload['metrics']
    payload['constraints']['revisions_remaining']=0
    # Explain the validation contract without supplying new or test-derived evidence.
    payload['recovery_note']='This is the second and final review of the same saved checkpoint. No retraining occurred. Cite only exact strings listed in evidence. Do not add or shorten prefixes. No revision can be executed after this call.'
    save_json(attempt/'recovery_review_input.json',payload)
    token=audit_path.set(directory/'api_calls.jsonl')
    try:
        review,source,notices=review_results(payload,mode='live',model=manifest['reviewer_model'])
    finally:
        audit_path.reset(token)
    record={'round':2,'attempt':0,'source':source,'review':review.model_dump() if review else None,
            'recovery':True,'notices':notices}
    reviews.append(record);save_json(directory/'reviewer_decisions.json',reviews)
    save_json(attempt/'recovery_review.json',record)
    if review is None:
        recovery['error']='Final Reviewer response invalid or unavailable; test evaluation remains stopped.'
        save_json(directory/'review_recovery.json',recovery)
        raise RuntimeError(recovery['error'])
    if review.decision=='revise':
        record['revision_status']='rejected_review_limit'
        attempts[0]['note']='Final live Reviewer requested a revision after the two-call limit; saved model retained with limitations.'
    else:
        attempts[0]['note']='Second/final live Reviewer accepted with limitations after invalid first review; no retraining.'
    metadata=json.loads((args.processed_dir/'metadata.json').read_text())
    if file_hash(args.processed_dir/'patients.csv')!=manifest['dataset_sha256'] or file_hash(args.processed_dir/'metadata.json')!=manifest['metadata_sha256']:
        raise ValueError('Input dataset changed since training.')
    frame=load_processed(args.processed_dir/'patients.csv',metadata)
    splits,indices=split_patients(frame,manifest['seed'])
    if indices!=json.loads((directory/'splits.json').read_text())['row_indices']:
        raise ValueError('Patient splits changed since training.')
    plan=validate_plan(json.loads((attempt/'validated_plan.json').read_text()),payload['plan'] | {'modality':'mixed_tabular','n_samples':len(splits['train']),'features':{k:{'type':v} for k,v in metadata['feature_types'].items()}},Budget(**manifest['budget']))
    if file_hash(attempt/'model_checkpoint.pt')!=recovery['checkpoint_sha256']:
        raise ValueError('Checkpoint changed during review.')
    torch.set_num_threads(1)
    trained,prep=load_imputer(attempt,plan,manifest['device'])
    import numpy as np
    with np.load(directory/'missingness_masks.npz',allow_pickle=False) as saved_masks:
        test_mask=saved_masks['test_artificial']
    partial=hide_values(splits['test'],test_mask)
    prediction=conditional_complete(trained,prep,partial,manifest['device'])
    baseline=baseline_complete(partial,json.loads((directory/'baseline.json').read_text()))
    metrics=json.loads((attempt/'metrics.json').read_text())
    # This is the first test scoring, strictly after the final valid review.
    metrics['test']=evaluate_imputation(splits['test'],prediction,baseline,test_mask,metadata['feature_types'])
    for name,data in [('test_imputed_masked',prediction),('test_baseline_masked',baseline),('test_masked_input',partial),('test_ground_truth',splits['test']),('validation_ground_truth',splits['validation'])]:
        data.to_csv(directory/(name+'.csv'),index=False)
    conditional_complete(trained,prep,frame,manifest['device']).to_csv(directory/'imputed_data.csv',index=False)
    for name in ['imputed_validation.csv','validation_imputed_masked.csv','validation_masked_input.csv','model_checkpoint.pt',
                 'training_history.csv','training_config.json','training_diagnostics.json','preprocessing.json','validated_plan.json']:
        shutil.copyfile(attempt/name,directory/name)
    warnings=list(notices)+['First Reviewer response was schema-parsed but rejected by evidence validation; its explicit body was not retained by the original logger. The second and final review used the same checkpoint and validation evidence; no retraining or test-based tuning occurred.']
    save_json(directory/'metrics.json',metrics);save_json(directory/'attempts.json',attempts);save_json(directory/'reviewer_decisions.json',reviews)
    recovery.update(completed=True,finished_utc=datetime.now(timezone.utc).isoformat())
    manifest.update(status='complete',retained_attempt=0,review_calls=2,reviewer_sources=[r['source'] for r in reviews],
        warnings=warnings,report='imputation_report.md',review_recovery=recovery)
    save_json(directory/'run.json',manifest);save_json(directory/'review_recovery.json',recovery)
    files=training_plot(directory)
    write_workflow_report(directory,plan,metrics,diagnostics,attempts,reviews,json.loads((directory/'plan.json').read_text()),warnings,
        'imputation_report',manifest['mode'],files,'MIMIC-IV conditional imputation with a recovered final live review; same train/validation/test split and saved checkpoint, no retraining.')
    print('Recovered report:',directory/'imputation_report.md')


if __name__=='__main__':
    main()
