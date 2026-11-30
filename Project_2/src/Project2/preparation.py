"""Single command for Phase 1 preparation and inspection (no training)."""
from pathlib import Path
import platform
import sys

from .bloodmnist import DEFAULT_PATH
from .inspection import inspect_tabular, inspect_images, write_tabular_report, write_image_report
from .io_utils import save_json
from .mimic import prepare_mimic

ROOT = Path(__file__).resolve().parents[2]


def run_preparation(args):
    status = {'phase': 1, 'scope': 'Data preparation/inspection only; no generative models implemented.',
              'python': platform.python_version(), 'objective': args.objective, 'datasets': {}}
    for dataset in (['mimic', 'bloodmnist'] if args.dataset == 'all' else [args.dataset]):
        try:
            if dataset == 'mimic':
                frame, metadata = prepare_mimic(args.raw_dir, args.processed_dir, download=not args.no_download)
                summary = inspect_tabular(frame, metadata)
                write_tabular_report(frame, summary, metadata, args.output_dir / dataset)
            else:
                summary = inspect_images(args.bloodmnist_path)
                write_image_report(summary, args.bloodmnist_path, args.output_dir / dataset)
            status['datasets'][dataset] = {'status': 'complete', 'summary': str(args.output_dir / dataset / 'summary.md')}
            print(f'{dataset}: inspection complete: {args.output_dir / dataset / "summary.md"}')
        except (OSError, ValueError, RuntimeError) as error:
            status['datasets'][dataset] = {'status': 'failed', 'message': str(error)}
            print(f'{dataset}: {error}', file=sys.stderr)
    save_json(args.output_dir / 'preparation_status.json', status)
    return int(any(s['status'] == 'failed' for s in status['datasets'].values()))
