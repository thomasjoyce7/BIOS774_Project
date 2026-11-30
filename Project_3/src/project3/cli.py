"""Single-command interface; YAML paths are relative to Project3 unless absolute."""
import argparse
import json
import os
from pathlib import Path
import yaml
from .schemas import Request
ROOT=Path(__file__).resolve().parents[2]

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    for option in ['dataset','data-path','processed-path','objective','instructions','budget','output','device','llm-mode','model','reviewer-model','reasoning-effort','reviewer-reasoning-effort','plan-file','evaluation-mode','demographics','subset-selection','execution-policy','cache-policy','feature-cache-root']:
        parser.add_argument('--'+option)
    for flag in ['train-limit','validation-limit','epochs-cap','image-size-cap','batch-size-cap','llm-max-output-tokens']:
        parser.add_argument('--'+flag,type=int)
    parser.add_argument('--training-seconds',type=float)
    parser.add_argument('--llm-timeout-seconds',type=float)
    for flag in ['lightweight-only','publication-sensitivity','untrained-retrieval-baseline','cache-frozen-features']:
        parser.add_argument('--'+flag,action='store_true',default=None)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--max-revisions',type=int)
    parser.add_argument('--smoke',action='store_true',default=None)
    parser.add_argument('--allow-downloads',action='store_true',default=None)
    args=parser.parse_args(argv)
    values=yaml.safe_load(args.config.read_text()) if args.config else {}
    values=values or {}
    values.update({k:v for k,v in vars(args).items() if k!='config' and v is not None})
    if 'model' not in values and os.getenv('OPENAI_MODEL'): values['model']=os.environ['OPENAI_MODEL']
    try:
        request=Request.model_validate(values)
        for field in ['data_path','processed_path','output','plan_file','protocol_file','continuation_recovery','feature_cache_root']:
            value=getattr(request,field)
            if value:
                value=os.path.expanduser(os.path.expandvars(value))
                if "$" in value: raise ValueError(f"Unset environment variable in {field}")
                setattr(request,field,str(Path(value) if Path(value).is_absolute() else ROOT/value))
        from .agent import run
        run(request)
        return 0
    except Exception as exc:
        # Never echo SDK error messages or credentials.
        print(f'Workflow stopped ({type(exc).__name__}). See run artifacts for structured diagnostics.')
        if isinstance(exc,(ValueError,FileNotFoundError)) and exc.__class__.__module__.startswith(('project3','pydantic')):
            print(str(exc)[:2000])
        return 1
