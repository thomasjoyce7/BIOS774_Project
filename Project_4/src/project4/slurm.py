"""Submit exactly one allocation; Slurm owns its lifetime and accounting."""
import math
import subprocess
import sys
from pathlib import Path
from uuid import uuid4
from .runtime import PROJECT_ROOT
from .io import save_json


def submit(args, request):
    root = PROJECT_ROOT / 'outputs' / 'submissions' / uuid4().hex[:12]
    root.mkdir(parents=True, exist_ok=False)
    command = ['sbatch', '--parsable', '--job-name=project4-analysis',
        '--partition=' + (args.partition or ('rtx6k_gpu' if request.resources.gpu_count else 'interact')),
        '--cpus-per-task=' + str(request.resources.cpus), '--mem=' + str(request.resources.memory_mb) + 'M',
        '--time=' + str(math.ceil((request.slurm_wall_seconds or request.resources.wall_seconds+120)/60)),
        '--output=' + str(root / 'slurm-%j.log'), '--chdir=' + str(PROJECT_ROOT)]
    if args.account:
        command += ['--account=' + args.account]
    qos = args.qos or ('gpu_rtx6k' if request.resources.gpu_count and (args.partition or 'rtx6k_gpu') == 'rtx6k_gpu' else None)
    if qos:
        command += ['--qos=' + qos]
    if request.resources.gpu_count:
        command += ['--gres=gpu:' + str(request.resources.gpu_count)]
    command += [str(PROJECT_ROOT / 'scripts/run_allocation.sh'), str(Path(args.python).absolute()), str(PROJECT_ROOT / 'main.py'),
                '--request', str(args.request.resolve())]
    for option, value in [('--runtime', args.runtime), ('--plan-file', args.plan_file), ('--replay-plan-from', args.replay_plan_from), ('--api-key-file', args.api_key_file),('--campaign-manifest',getattr(args,'campaign_manifest',None))]:
        if value:
            command += [option, str(value.resolve())]
    if getattr(args,'api_experiment',None):command += ['--api-experiment',args.api_experiment]
    save_json(root / 'submission.json', {'command': command, 'status': 'submitting'})
    response = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if response.returncode:
        save_json(root / 'submission.json', {'command': command, 'status': 'failed', 'error': response.stderr[:1000]})
        raise RuntimeError('SlurmSubmissionFailed')
    job_id = response.stdout.strip().split(';')[0]
    if not job_id.isdigit():
        raise RuntimeError('SlurmReceiptInvalidInspectBeforeResubmitting')
    save_json(root / 'submission.json', {'command': command, 'status': 'submitted', 'job_id': job_id,
        'status_command': ['squeue', '-j', job_id],
        'accounting_command': ['sacct', '-j', job_id, '--format=JobID,State,Elapsed,MaxRSS,AllocTRES']})
    print(f'Submitted Slurm job {job_id}: {root}')
    return 0
