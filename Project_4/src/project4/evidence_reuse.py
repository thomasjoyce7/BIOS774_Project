"""Conservative current-run supplementary evidence compatibility."""
from pathlib import Path
from .io import file_hash


def retain_previous(previous,current_tasks,current_signatures,input_hashes):
    retained=[]
    present={t.task_id for t in current_tasks}
    for record in previous:
        task,result=record['task'],record['result']
        valid=result.status=='succeeded' and bool(result.artifacts) and all(Path(a.path).is_file() and file_hash(a.path)==a.sha256 for a in result.artifacts)
        same_inputs=result.provenance.input_hashes==input_hashes
        upstream=record.get('upstream',{})
        compatible=valid and same_inputs and all(current_signatures.get(k)==v for k,v in upstream.items())
        # An omitted independent analysis remains evidence about its original
        # inputs/configuration; it never becomes evidence about a changed model.
        relation='selected_workflow' if task.task_id in present and current_signatures.get(task.task_id)==record['signature'] else 'retained_supplementary' if task.task_id not in present and compatible else 'historical_not_comparable'
        retained.append({'round':record['round'],'task_id':task.task_id,'relation':relation,'hash_valid':valid,
            'compatible_inputs':same_inputs,'compatible_upstream':compatible,'model_scope':'original recorded task/configuration only',
            'task_contract':{'module_id':task.module_id,'input_modalities':task.input_modalities,'parameters':task.parameters.model_dump(exclude_defaults=True)},
            'upstream_signatures':upstream,
            'metrics':[m.model_dump() for m in result.metrics] if relation=='retained_supplementary' else [],
            'artifacts':[a.model_dump() for a in result.artifacts] if relation=='retained_supplementary' else []})
    return retained


def add_retained_evidence(package,retained):
    for r in retained:
        if r['relation']!='retained_supplementary':continue
        key=f"supplement_round{r['round']}_{r['task_id']}"
        package['evidence']['task:'+key]={'status':'succeeded','relation':r['relation'],'scope':r['model_scope'],'round':r['round'],'task_contract':r['task_contract'],'upstream_signatures':r['upstream_signatures']}
        for i,m in enumerate(r['metrics']):package['evidence'][f'metric:{key}:{i}']=m
    return package
