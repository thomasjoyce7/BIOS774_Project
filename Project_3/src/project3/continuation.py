"""Read-only, hash-checked linkage from a recovered review to a child attempt."""
import json
from pathlib import Path
from .io_utils import file_hash


def load_continuation(request):
    recovery=Path(request.continuation_recovery)
    record=json.loads((recovery/'recovery.json').read_text())
    if 'maximum_revisions' in record:
        from .workflow_recovery import load_autonomous_continuation
        return load_autonomous_continuation(request,record,recovery)
    if request.evaluation_mode!='validation' or request.max_revisions!=0:
        raise ValueError('Linked continuation requires validation only and one new attempt')
    if record['status']!='revision_pending':
        raise ValueError('Source recovery must have a pending revision')
    for path,digest in record['source_hashes'].items():
        if file_hash(Path(path))!=digest:
            raise ValueError('Preserved source artifact changed: '+path)
    source=Path(record['source_run'])
    original=json.loads((source/'request.json').read_text())
    if request.dataset!=original['dataset'] or request.seed!=record['seed']:
        raise ValueError('Continuation must preserve dataset and seed')
    if not request.protocol_file or Path(request.protocol_file).resolve()!=(source/'validation_protocol.json').resolve():
        raise ValueError('Continuation must use original validation protocol')
    review=json.loads((recovery/'review.json').read_text())
    assessment=review.get('assessment',review)
    if assessment['decision']!='revise':
        raise ValueError('Continuation requires a recovered revise decision')
    attempt=source/'attempts/attempt_00'
    metrics=json.loads((attempt/'validation_metrics.json').read_text())
    return {'source_run':str(source),'recovery':str(recovery),'source_job_id':json.loads((source/'run.json').read_text()).get('slurm_job_id'),
            'source_host':json.loads((source/'run.json').read_text()).get('host'),
            'source_hashes':record['source_hashes'],'review_sha256':file_hash(recovery/'review.json'),
            'review':assessment,'original_plan':json.loads((attempt/'plan.json').read_text()),
            'original_training':json.loads((attempt/'training.json').read_text()),
            'original_history':json.loads((attempt/'history.json').read_text()),
            'original_validation':{k:v for k,v in metrics.items() if k!='publication_sensitivity'},
            'attempt_index':1,'mechanism':'linked child run; original artifacts retained in place'}
