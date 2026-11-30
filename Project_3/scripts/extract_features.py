"""Explicit frozen-feature extraction wrapper; no task training or API calls."""
import argparse
import os
from pathlib import Path
import sys
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--plan-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from project3.schemas import Request
    from project3.extract_features import extract
    request = Request.model_validate(yaml.safe_load(args.config.read_text()))
    for field in ['data_path', 'processed_path', 'feature_cache_root']:
        value = getattr(request, field)
        if value:
            value = os.path.expanduser(os.path.expandvars(value))
            if '$' in value:
                raise ValueError(f'Unset environment variable in {field}')
            path = Path(value)
            setattr(request, field, str(path if path.is_absolute() else ROOT / path))
    request.cache_frozen_features = True
    extract(request, args.plan_file, args.output)


if __name__ == '__main__':
    main()
