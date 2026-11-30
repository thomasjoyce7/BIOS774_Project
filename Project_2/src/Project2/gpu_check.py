"""Minimal allocated-GPU compatibility check; no dataset or API access."""
import argparse
import json
import os
from pathlib import Path
import platform
import traceback
import numpy as np
import torch
from .image_execution import execute_image_attempt
from .schemas import ImagePlan
from .validation import Budget, validate_plan
from .io_utils import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record = {'status': 'running', 'job_id': os.environ.get('SLURM_JOB_ID'),
        'host': platform.node(), 'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
        'cuda_available': torch.cuda.is_available(), 'device_count': torch.cuda.device_count()}
    try:
        if not record['job_id'] or not record['cuda_available']:
            raise RuntimeError('A Slurm allocation with an available CUDA device is required.')
        torch.set_num_threads(1)
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True)
        properties = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        record.update(gpu_name=properties.name, compute_capability=list(torch.cuda.get_device_capability()),
            gpu_total_bytes=total, gpu_free_bytes_before=free,
            compiled_architectures=torch.cuda.get_arch_list())
        # Exercise actual CUDA math/autograd before checking the model executors.
        probe = torch.randn(512, 512, device='cuda', requires_grad=True)
        value = (probe @ probe.T).square().mean()
        value.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(value) or not torch.isfinite(probe.grad).all():
            raise RuntimeError('Nonfinite CUDA matrix/autograd probe.')
        record['matrix_autograd_passed'] = True
        del probe, value
        images = np.random.default_rng(42).integers(0, 256, (8, 28, 28, 3), dtype=np.uint8)
        root = Path(__file__).resolve().parents[2]
        record['models'] = {}
        for name in ['conv_vae', 'gan']:
            data = json.loads((root/'configs/calibration'/f'{name}.json').read_text())
            data['training'].update(max_epochs=1, max_seconds=30., patience=1, batch_size=4)
            data['generation']['n_samples'] = 4
            plan = validate_plan(ImagePlan.model_validate(data),
                {'dataset': 'bloodmnist', 'modality': 'rgb_image', 'image_shape': [28,28,3]},
                Budget(profile='calibration', max_epochs=1, max_seconds=30., n_samples=4))
            output, _, diagnostics = execute_image_attempt(images[:4], images[4:], {}, plan,
                args.output_dir/name, seed=42, device='cuda')
            torch.cuda.synchronize()
            record['models'][name] = {'finite_outputs': bool(torch.isfinite(output).all()),
                'epochs_completed': diagnostics['epochs_completed'],
                'generator_steps': diagnostics['generator_steps'],
                'discriminator_steps': diagnostics['discriminator_steps'],
                'resource_usage': diagnostics['resource_usage']}
            if not record['models'][name]['finite_outputs']:
                raise RuntimeError(f'Nonfinite {name} outputs.')
        record.update(status='passed', gpu_free_bytes_after=torch.cuda.mem_get_info()[0])
        print(json.dumps(record, indent=2), flush=True)
        return 0
    except Exception as error:
        record.update(status='failed', error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
        return 1
    finally:
        save_json(args.output_dir/'gpu_check.json', record)


if __name__ == '__main__':
    raise SystemExit(main())
