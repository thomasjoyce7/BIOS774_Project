"""Single-command analysis/inspection; no scheduler submission or implicit live fallback."""
import argparse
import json
import os
import sys
from pathlib import Path
from .contracts import AnalysisRequest
from .runtime import RuntimeConfig
from .planner import FixturePlanner
from .orchestrator import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--plan-file", type=Path, help="Offline structured response fixture; no LLM call")
    parser.add_argument('--replay-plan-from', type=Path, help='Replay an unchanged recorded live plan; distinct from fresh planning')
    parser.add_argument('--inspect-only',action='store_true',help='Bounded deterministic inspection; no planner or model fitting')
    parser.add_argument('--submit', action='store_true', help='Submit one bounded Slurm allocation and return its job ID')
    parser.add_argument('--partition')
    parser.add_argument('--qos')
    parser.add_argument('--account', default='rc_bzou_pi')
    parser.add_argument('--python', default=sys.executable, help='Allocation interpreter (and default worker interpreter)')
    parser.add_argument('--api-key-file', type=Path, help='Optional credential file read only inside the analysis process; never persisted')
    parser.add_argument('--campaign-manifest',type=Path,help='Optional deterministic campaign summary updated on completion')
    parser.add_argument('--api-experiment',help='Stable campaign experiment identifier for cross-recovery API accounting')
    args = parser.parse_args(argv)
    try:
        if args.api_experiment:os.environ['PROJECT4_API_EXPERIMENT']=args.api_experiment
        request = AnalysisRequest.model_validate_json(args.request.read_text())
        if args.submit:
            from .slurm import submit
            return submit(args, request)
        if args.api_key_file and not args.plan_file and not args.inspect_only:
            os.environ['OPENAI_API_KEY'] = args.api_key_file.read_text().strip()
        runtime = RuntimeConfig.model_validate_json(args.runtime.read_text()) if args.runtime else RuntimeConfig()
        if args.inspect_only:
            from .runtime import resolve_request_paths
            from .loading import LoaderRegistry
            from .inspection import inspect_dataset
            from .io import save_json
            from uuid import uuid4
            request=resolve_request_paths(request,args.request.resolve().parent,runtime)
            data=LoaderRegistry().load(request.dataset,request.seed,inspection_limit=runtime.inspection_rows)
            directory=runtime.output_path(request.output_root)/('inspection-'+uuid4().hex[:8]);directory.mkdir(parents=True)
            save_json(directory/'inspection.json',inspect_dataset(data))
            print(f'Inspection complete: {directory}')
            return 0
        if args.replay_plan_from and args.plan_file:
            raise ValueError('Choose one plan source')
        from .planner import RecordedLivePlanner
        planner = RecordedLivePlanner(args.replay_plan_from) if args.replay_plan_from else FixturePlanner(json.loads(args.plan_file.read_text())) if args.plan_file else None
        directory = run(request, runtime=runtime, planner=planner, input_base=args.request.resolve().parent)
        state = json.loads((directory / "state.json").read_text())
        print(f"Run {state['status']}: {directory}")
        return 0 if state["status"] == "succeeded" else 1
    except Exception as exc:
        print(f"Request rejected ({type(exc).__name__}). Check request, runtime paths and input contracts.")
        return 2
    finally:
        if args.campaign_manifest and not args.submit:
            try:
                from .campaign import update_summary
                update_summary(args.campaign_manifest)
            except Exception as exc:print('Campaign summary update failed ('+type(exc).__name__+'); rerun the deterministic summary command.')
