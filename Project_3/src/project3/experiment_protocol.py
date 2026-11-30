"""Lock validation-established settings, repeat seeds, and gate deferred test inference."""
import json
from pathlib import Path
from .io_utils import save_json,file_hash
from .schemas import Request,Plan


def require_resolved_stop(run,attempts,reviews):
    """Fail closed on pending proposals, execution failures and unresolved review."""
    allowed={'reviewer_accepted','revision_budget_exhausted','runtime_budget_exhausted',
             'budget_exhausted','unchanged_revision_rejected'}
    if run.get('status')!='complete' or run.get('stop_reason') not in allowed:
        raise ValueError('Held-out evaluation blocked: development has no resolved documented stopping point')
    if not attempts or any(a.get('status')!='complete' or a.get('stages',{}).get('review')!='complete' for a in attempts):
        raise ValueError('Held-out evaluation blocked: incomplete execution or unresolved Reviewer validation')
    for a in attempts:
        if not any(r['attempt']==a['index'] and r['assessment']['decision'] in ('accept','revise') for r in reviews):
            raise ValueError('Held-out evaluation blocked: missing resolved assessment')
    if run.get('selected_attempt') not in {a['index'] for a in attempts}:
        raise ValueError('Held-out evaluation blocked: no retained completed model')


def lock_run(source,destination,allow_documented_stop=False):
    source=Path(source).resolve();destination=Path(destination).resolve()
    run=json.loads((source/'run.json').read_text())
    request=json.loads((source/'request.json').read_text())
    if run['status']!='complete' or run.get('test_evaluations')!=0 or request['evaluation_mode']!='validation':
        raise ValueError('Only complete validation-only development can establish a lock')
    attempts=json.loads((source/'attempts.json').read_text())
    selected=next(a for a in attempts if a['index']==run['selected_attempt'])
    reviews=json.loads((source/'reviews.json').read_text())
    accepted=[r for r in reviews if r['attempt']==selected['index'] and r['assessment']['decision']=='accept']
    if allow_documented_stop:
        require_resolved_stop(run,attempts,reviews)
    elif not accepted:raise ValueError('The retained attempt requires an explicit resolved Reviewer acceptance before locking')
    attempt=source/selected['directory']
    plan=Plan.model_validate(selected['plan'])
    destination.mkdir(parents=True,exist_ok=False)
    save_json(destination/'plan.json',plan.model_dump())
    protected=[source/'request.json',source/'validation_protocol.json',source/'data_provenance.json',
               source/'run.json',source/'reviews.json',attempt/'checkpoint.pt',attempt/'plan.json']
    protected.extend(p for p in [source/'attempts.json',source/'selection.json',attempt/'preprocessing.json',attempt/'ecg_only_baseline/checkpoint.pt'] if p.is_file())
    record={'documented_stop_permitted':allow_documented_stop,'development_stop_reason':run.get('stop_reason'),'status':'locked','source_run':str(source),'selected_attempt':selected['index'],'seeds':[request['seed']] if allow_documented_stop else [42,43,44],
        'plan_sha256':file_hash(destination/'plan.json'),'source_hashes':{str(p):file_hash(p) for p in protected},
        'request':request,'protocol':json.loads((source/'validation_protocol.json').read_text()),
        'provenance':json.loads((source/'data_provenance.json').read_text()),
        'selection_uses':'training and validation only','threshold_policy':'fixed 0.5 for multilabel F1/accuracy; continuous AUROC',
        'test_evaluation_authorized':False}
    save_json(destination/'lock.json',record)
    return record


def verified_lock(directory):
    directory=Path(directory);record=json.loads((directory/'lock.json').read_text())
    if record['status']!='locked' or file_hash(directory/'plan.json')!=record['plan_sha256']:raise ValueError('Locked plan changed')
    for p,h in record['source_hashes'].items():
        if file_hash(Path(p))!=h:raise ValueError('Locked source artifact changed')
    for item in record['provenance']['metadata_files']:
        if file_hash(Path(item['path']))!=item['sha256']:raise ValueError('Dataset metadata changed after protocol lock')
    for item in record['provenance']['large_files']:
        stat=Path(item['path']).stat()
        if stat.st_size!=item['bytes'] or stat.st_mtime_ns!=item['mtime_ns']:raise ValueError('Large dataset file changed after lock')
    return record


def repeated_request(lock_directory,seed,output):
    record=verified_lock(lock_directory)
    if seed not in record['seeds']:raise ValueError('Seed not in registered protocol')
    values={**record['request'],'execution_policy':'controlled','seed':seed,'plan_file':str((Path(lock_directory)/'plan.json').resolve()),
        'protocol_file':str(Path(record['source_run'])/'validation_protocol.json'),
        'continuation_recovery':None,'max_revisions':0,'evaluation_mode':'validation','output':str(output)}
    return Request.model_validate(values)


def aggregate_runs(paths,destination,evaluation="validation"):
    import numpy as np
    if not paths:raise ValueError('At least one seed run is required')
    if evaluation not in ('validation','test'):raise ValueError('Choose validation or test aggregation')
    rows=[];seen=set();identity=None
    from .llm import flatten_numbers
    for path in paths:
        p=Path(path)
        if evaluation=='validation':
            run=json.loads((p/'run.json').read_text());req=json.loads((p/'request.json').read_text())
            if run['status']!='complete' or run.get('test_evaluations') or req['evaluation_mode']!='validation':raise ValueError('Aggregate complete validation-only runs')
            seed=req['seed']
            attempt=next(a for a in json.loads((p/'attempts.json').read_text()) if a['index']==run['selected_attempt'])
            signature=json.dumps(attempt['plan'],sort_keys=True)
            pool=json.loads((p/'validation_protocol.json').read_text())['validation_ids_sha256']
            metric=attempt['plan']['evaluation']['primary'];metrics=attempt['validation']
        else:
            final=json.loads((p/'final_evaluation.json').read_text())
            if final['test_evaluations']!=1:raise ValueError('Require explicitly completed final inference')
            seed=final['seed'];signature=final['locked_plan_sha256'];pool=final['test_ids_sha256']
            metrics=json.loads((p/'test_metrics.json').read_text())
            metric='macro_auroc' if 'macro_auroc' in metrics else 'bidirectional_recall_at_1'
        if seed in seen:raise ValueError('Duplicate seeds in aggregate')
        seen.add(seed)
        if identity is None:identity=(signature,pool)
        elif identity!=(signature,pool):raise ValueError('Plans or evaluation candidate pools differ across seeds')
        rows.append({'seed':seed,'metric':metric,'value':metrics[metric],'run':str(p),'metrics':metrics})
    values=[r['value'] for r in rows]
    summary={'seeds':rows,'mean':float(np.mean(values)),'sample_standard_deviation':float(np.std(values,ddof=1)) if len(values)>1 else None,'count':len(values),'test_evaluations':0}
    summary['test_evaluations']=len(rows) if evaluation=='test' else 0
    summary['evaluation']=evaluation
    flattened=[flatten_numbers(r['metrics']) for r in rows]
    keys=sorted(set().union(*(set(m) for m in flattened)))
    summary['all_numeric_metrics']={}
    for key in keys:
        entries=[{'seed':r['seed'],'value':m[key]} for r,m in zip(rows,flattened) if key in m and m[key] is not None]
        vals=[e['value'] for e in entries]
        summary['all_numeric_metrics'][key]={'individual':entries,'mean':float(np.mean(vals)),
            'sample_standard_deviation':float(np.std(vals,ddof=1)) if len(vals)>1 else None,'defined_seeds':len(vals)}
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier aggregate')
    save_json(destination,summary);return summary
