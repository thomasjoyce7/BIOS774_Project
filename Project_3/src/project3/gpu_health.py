"""Fail early on faulty allocated GPU hardware before any API request."""
import os
from pathlib import Path
from .io_utils import save_json

def check_cuda_health(directory):
    """Fail before planning/model loading if this allocation cannot execute CUDA."""
    import platform,subprocess,time,traceback
    import torch
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    record={'status':'checking','host':platform.node(),'job_id':os.getenv('SLURM_JOB_ID'),
        'cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),'excluded_node':'g130901'}
    try:
        if platform.node().split('.')[0]=='g130901':raise RuntimeError('Excluded ECC-failure node was allocated')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one allocated CUDA device is required')
        started=time.monotonic();props=torch.cuda.get_device_properties(0)
        record.update(gpu=props.name,gpu_uuid=str(getattr(props,'uuid','not exposed')),cuda_runtime=torch.version.cuda,
            total_gpu_bytes=props.total_memory)
        # Capture read-only driver/ECC diagnostics without assuming a version-specific XML schema.
        diag=subprocess.run(['nvidia-smi','-q','-x'],capture_output=True,text=True,check=False)
        (directory/'nvidia-smi.xml').write_text(diag.stdout)
        record['nvidia_smi_returncode']=diag.returncode
        x=torch.randn(256,256,device='cuda');y=x@x.T
        if not torch.isfinite(y).all().item():raise FloatingPointError('Nonfinite CUDA allocation/matmul check')
        torch.cuda.synchronize();record.update(status='passed',seconds=time.monotonic()-started,
            gpu_allocated_bytes=torch.cuda.memory_allocated(),gpu_reserved_bytes=torch.cuda.memory_reserved())
        del x,y
        torch.cuda.empty_cache()
        save_json(directory/'hardware_health.json',record)
        return record
    except BaseException as exc:
        record.update(status='failed',error_type=type(exc).__name__,error_message=str(exc)[:1000],
            error_frames=[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(exc.__traceback__)])
        save_json(directory/'hardware_health.json',record)
        raise
