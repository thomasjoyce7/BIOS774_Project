"""CLI: explicit Phase 1 preparation or Phase 2/3 generative and conditional-imputation workflows."""
import argparse
import os
from pathlib import Path
import sys
from .bloodmnist import DEFAULT_PATH
from .preparation import run_preparation

ROOT = Path(__file__).resolve().parents[2]


def check_pdf_tools():
    from shutil import which
    missing = [name for name in ('pandoc', 'xelatex') if which(name) is None]
    if missing:
        raise FileNotFoundError('Automatic PDF reports require these tools on PATH: ' + ', '.join(missing))


def finish_pdf(directory, report_name):
    """Export the final Markdown only; preserve analysis artifacts on export failure."""
    import json
    from .concise_reporting import export_pdf
    from .io_utils import save_json
    directory = Path(directory)
    markdown = directory / (report_name + '.md')
    manifest_path = directory / 'run.json'
    manifest = json.loads(manifest_path.read_text())
    print(f'Generating PDF: {markdown.with_suffix(".pdf")}', flush=True)
    try:
        export_pdf(markdown)
    except Exception as error:
        manifest.update(report_pdf_status='failed', report_pdf_error_type=type(error).__name__)
        save_json(manifest_path, manifest)
        raise ValueError(f'PDF export failed; Markdown and analysis artifacts are preserved in {directory}. {error}') from error
    manifest.update(report_pdf=markdown.with_suffix('.pdf').name, report_pdf_status='complete')
    save_json(manifest_path, manifest)
    print(f'PDF report complete: {markdown.with_suffix(".pdf")}', flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    interactive = not argv or '--interactive' in argv
    if interactive:
        from .interactive import collect
        try:
            argv = collect() + [a for a in argv if a != '--interactive']
        except (KeyboardInterrupt, EOFError):
            print('Cancelled; no workflow launched.')
            return 0
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['all', 'mimic', 'bloodmnist'], default='all')
    parser.add_argument('--objective', default=None, help='Natural-language objective with --task; legacy task name otherwise.')
    parser.add_argument('--task', choices=['synthetic_generation', 'imputation'])
    parser.add_argument('--budget', choices=['small', 'standard', 'extended'])
    parser.add_argument('--planning-mode', choices=['independent', 'experience-informed'], default='independent')
    parser.add_argument('--execution-mode', choices=['live', 'mock'])
    parser.add_argument('--yes', action='store_true', help='Confirm noninteractive execution (resource constraints still apply).')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='Run Phase 1 preparation/inspection without models or APIs.')
    parser.add_argument('--raw_dir', type=Path, default=ROOT / 'data/raw/mimic-iv-demo-2.2')
    parser.add_argument('--processed_dir', type=Path, default=ROOT / 'data/processed/mimic')
    parser.add_argument('--bloodmnist_path', type=Path, default=DEFAULT_PATH)
    parser.add_argument('--output_dir', type=Path, default=None)
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--n_samples', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_epochs', '--max-epochs', type=int, default=None)
    parser.add_argument('--max_seconds', '--max-seconds', type=float, default=None, help='Per-attempt training seconds; profile-specific upper limit.')
    parser.add_argument('--max-patience', '--max_patience', type=int, default=None, help='Maximum Planner/Reviewer early-stopping patience (1..50); selected patience must also fit the epoch cap.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--llm-mode', choices=['live', 'mock'], default='live')
    parser.add_argument('--model', default=os.environ.get('OPENAI_MODEL', 'gpt-5.6-sol'))
    parser.add_argument('--reviewer-model', default=os.environ.get('OPENAI_REVIEWER_MODEL'))
    parser.add_argument('--report-name', default=None)
    parser.add_argument('--mask_rate', type=float, default=0.2)
    parser.add_argument('--image-model', choices=['auto', 'conv_vae', 'gan'], default='auto')
    parser.add_argument('--train-limit', type=int, default=None)
    parser.add_argument('--eval-limit', type=int, default=None)
    parser.add_argument('--profile', choices=['legacy', 'smoke', 'calibration', 'full'], default='legacy')
    parser.add_argument('--evaluation-mode', choices=['validation', 'final'], default=None, help='Calibration defaults to validation only; final explicitly opens test after selection.')
    parser.add_argument('--plan-file', type=Path, help='Validated initial JSON plan; bypasses Planner API only. Use --llm-mode mock for offline review.')
    parser.add_argument('--calibration-context', type=Path, help='Validated train/validation-only calibration evidence for the Planner.')
    parser.add_argument('--require-live-decisions', action='store_true', help='Stop before final evaluation if Planner or Reviewer falls back.')
    args = parser.parse_args(argv)
    request_cli = interactive or args.task is not None or args.budget is not None or args.execution_mode is not None
    args.user_objective = args.objective if args.task else None
    args.objective = args.task or args.objective or 'synthetic_generation'
    if args.objective not in ('synthetic_generation', 'imputation'):
        parser.error('Use --task to specify the task and --objective for natural-language goals.')
    if args.execution_mode:
        args.llm_mode = args.execution_mode
    if args.calibration_context and args.planning_mode != 'experience-informed':
        parser.error('--calibration-context requires --planning-mode experience-informed')
    if args.planning_mode == 'experience-informed' and not args.calibration_context:
        parser.error('Experience-informed mode requires --calibration-context')
    if args.budget:
        # Static resource tiers; not empirical recommendations or model choices.
        tier = {'small': ('smoke', 2, 5.), 'standard': ('full', 50, 120.), 'extended': ('full', 100, 1800.)}[args.budget]
        args.profile = tier[0]
        if args.max_epochs is None: args.max_epochs = tier[1]
        if args.max_seconds is None: args.max_seconds = tier[2]
    if args.objective == 'imputation' and args.dataset != 'mimic':
        parser.error('imputation supports only --dataset mimic')
    if request_cli:
        if args.dataset == 'all':
            parser.error('Select --dataset mimic or bloodmnist for a modeling request.')
        from .experiment_context import planning_context
        try:
            planning_context({'dataset': args.dataset}, args.objective, args.planning_mode, args.calibration_context)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        from .training_profiles import resolve_profile
        from .validation import Budget
        settings = resolve_profile(args.profile, image=args.dataset=='bloodmnist', max_epochs=args.max_epochs,
            max_seconds=args.max_seconds, train_limit=args.train_limit, eval_limit=args.eval_limit, evaluation_mode=args.evaluation_mode)
        try:
            Budget(**settings, profile=args.profile, n_samples=args.n_samples, objective=args.objective, max_patience=args.max_patience)
        except ValueError as error:
            parser.error(str(error))
        print(f'Dataset: {args.dataset}; task: {args.objective}; objective: {args.user_objective or "unspecified"}')
        print(f'Planning: {args.planning_mode}; execution: {args.llm_mode}; device: {args.device}')
        print(f'Budget: {settings}; maximum patience: {args.max_patience if args.max_patience is not None else 50}; output root: {args.output_dir or ROOT/"outputs/runs"}')
        if not args.yes:
            if os.environ.get('SLURM_JOB_ID') or not sys.stdin.isatty():
                parser.error('Noninteractive execution requires --yes; configure interactively before Slurm submission.')
            try:
                confirmed = input('Review configuration and proceed? [y/N] ').strip().lower() in ('y', 'yes')
            except (EOFError, KeyboardInterrupt):
                confirmed = False
            if not confirmed:
                print('Cancelled; no workflow launched.')
                return 0
    preparation = args.prepare_only or args.dataset == 'all'
    if preparation:
        args.output_dir = args.output_dir or ROOT / 'outputs/inspection'
        return run_preparation(args)
    try:
        check_pdf_tools()
        if args.dataset == 'bloodmnist':
            from .image_agent import run_image_agent
            report_name = args.report_name or 'generated_report_2'
            directory = run_image_agent(bloodmnist_path=args.bloodmnist_path, output_dir=args.output_dir or ROOT/'outputs/runs',
                n_samples=args.n_samples, seed=args.seed, max_epochs=args.max_epochs,
                max_seconds=args.max_seconds, max_patience=args.max_patience, device=args.device,
                llm_mode=args.llm_mode, model=args.model, reviewer_model=args.reviewer_model,
                image_model=args.image_model, train_limit=args.train_limit, eval_limit=args.eval_limit,
                profile=args.profile, evaluation_mode=args.evaluation_mode, plan_path=args.plan_file, calibration_context=args.calibration_context, require_live=args.require_live_decisions, planning_mode=args.planning_mode, user_objective=args.user_objective,
                report_name=report_name)
            finish_pdf(directory, report_name)
            return 0
        from .agent import run_agent
        report_name = args.report_name or ('imputation_report' if args.objective == 'imputation' else 'generated_report_1')
        directory = run_agent(raw_dir=args.raw_dir, processed_dir=args.processed_dir,
                  output_dir=args.output_dir or ROOT / 'outputs/runs', n_samples=args.n_samples, seed=args.seed,
                  max_epochs=args.max_epochs, max_seconds=args.max_seconds, max_patience=args.max_patience, device=args.device,
                  llm_mode=args.llm_mode, model=args.model, reviewer_model=args.reviewer_model,
                  report_name=report_name,
                  download=not args.no_download, objective=args.objective, mask_rate=args.mask_rate,
                  profile=args.profile, evaluation_mode=args.evaluation_mode, plan_path=args.plan_file, calibration_context=args.calibration_context, require_live=args.require_live_decisions, planning_mode=args.planning_mode, user_objective=args.user_objective)
        finish_pdf(directory, report_name)
    except Exception as error:
        # API/SDK errors are handled upstream without logging request text or credentials.
        message = str(error) if isinstance(error, (ValueError, FileNotFoundError)) else type(error).__name__
        print(f'Analysis failed: {message}', file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
