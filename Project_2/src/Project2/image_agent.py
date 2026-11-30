"""Image-specific data preparation/finalization using the common bounded agent loop."""
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from uuid import uuid4
import os
import json
import platform
import shutil
import numpy as np
import torch

from .agent import bounded_attempts, ROOT
from .bloodmnist import DEFAULT_PATH, load_bloodmnist
from .image_evaluation import evaluate_images, unit_images
from .image_execution import execute_image_attempt
from .io_utils import file_hash, save_json
from .planning import make_plan
from .validation import Budget
from .training_profiles import resolve_profile
from .workflow_reporting import training_plot, write_workflow_report

IMAGE_EXECUTORS = {'conv_vae': execute_image_attempt, 'gan': execute_image_attempt}


def image_grid(images, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values = unit_images(images).permute(0, 2, 3, 1).numpy()
    n = min(16, len(values))
    rows = (n+3)//4
    fig, axes = plt.subplots(rows, 4, figsize=(8, 2*rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(values[i])
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def nearest_grid(generated, train, indices, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    generated = unit_images(generated).permute(0, 2, 3, 1).numpy()
    train = unit_images(train).permute(0, 2, 3, 1).numpy()
    n = min(8, len(indices))
    columns=min(4,n)
    pairs=(n+columns-1)//columns
    fig, axes = plt.subplots(2*pairs, columns, figsize=(2.3*columns, 4.6*pairs), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for i in range(n):
        row,column=divmod(i,columns)
        axes[2*row,column].imshow(generated[i])
        axes[2*row+1,column].imshow(train[indices[i]])
        axes[2*row,column].set_title(f'Synthetic {i+1}', fontsize=10)
        axes[2*row+1,column].set_title(f'Nearest train ref {indices[i]}', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_image_agent(*, bloodmnist_path=DEFAULT_PATH, output_dir=ROOT/'outputs/runs', n_samples=32,
                    seed=42, max_epochs=None, max_seconds=None, device='cpu', llm_mode='mock',
                    model='gpt-5.6-sol', reviewer_model=None, image_model='auto',
                    train_limit=None, eval_limit=None, report_name='generated_report_2', client=None,
                    profile='legacy', evaluation_mode=None, plan_path=None, calibration_context=None, require_live=False, planning_mode='independent', user_objective=None, max_patience=None):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    settings = resolve_profile(profile, image=True, max_epochs=max_epochs, max_seconds=max_seconds,
        train_limit=train_limit, eval_limit=eval_limit, evaluation_mode=evaluation_mode)
    budget = Budget(**settings, profile=profile, n_samples=n_samples, image_model=image_model, max_patience=max_patience)
    max_epochs, max_seconds, train_limit, eval_limit = budget.max_epochs, budget.max_seconds, budget.train_limit, budget.eval_limit
    evaluate_test = budget.evaluation_mode == 'final'
    if require_live and (llm_mode != 'live' or plan_path is not None):
        raise ValueError('Required live decisions need live mode and no provided plan.')
    if type(seed) is not int or not 0 <= seed < 2**32-2000:
        raise ValueError('Require valid nonnegative seed.')
    if Path(report_name).name != report_name or report_name in ('', '.', '..'):
        raise ValueError('report_name must be a simple filename stem.')
    if device not in ('cpu', 'cuda') or llm_mode not in ('mock', 'live'):
        raise ValueError('Unsupported device or LLM mode.')
    login = 'login' in platform.node().lower()
    if login and not os.environ.get('SLURM_JOB_ID'):
        if device != 'cpu' or train_limit > 128 or eval_limit > 64 or max_epochs > 2 or max_seconds > 10 or n_samples > 128:
            raise ValueError('Login-node image execution is restricted to CPU smoke tests: train<=128, eval<=64, epochs<=2, seconds<=10, samples<=128. Use a verified compute allocation for larger runs.')
    rng = np.random.default_rng(seed)
    splits, indices = {}, {}
    train_class_counts = None
    for name in ['train', 'val']:
        images, labels = load_bloodmnist(bloodmnist_path, split=name)
        limit = train_limit if name == 'train' else eval_limit
        indices[name] = np.sort(rng.choice(len(images), min(limit, len(images)), replace=False)).tolist()
        splits['validation' if name == 'val' else name] = images[indices[name]]
        if name == 'train':
            train_class_counts = {str(i): int(n) for i, n in enumerate(np.bincount(labels[indices[name]].astype(int), minlength=8))}
    train_reference_positions = np.arange(min(eval_limit, len(splits['train'])))
    train_reference = splits['train'][train_reference_positions]
    summary = {'dataset': 'bloodmnist', 'modality': 'rgb_image', 'n_samples': len(splits['train']),
        'image_shape': [28, 28, 3], 'train_class_counts': train_class_counts, 'device': device, 'pixel_range': [int(splits['train'].min()), int(splits['train'].max())],
        'pixel_mean': float(splits['train'].mean()), 'pixel_std': float(splits['train'].std()),
        'subset_policy': 'Seeded independent subsets from official splits; only train inspected for planning.'}
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
    directory = Path(output_dir)/f'bloodmnist_synthetic_generation_{run_id}'
    directory.mkdir(parents=True)
    print(f'Run directory: {directory}', flush=True)
    save_json(directory/'splits.json', {'archive_indices': indices, 'train_reference_subset_positions': train_reference_positions.tolist(),
        'policy': 'Official partitions preserved. Seeded tiny training/validation/test subsets; nearest neighbors use only the bounded train-reference subset.'})
    save_json(directory/'inspection.json', summary)
    manifest = {'status': 'running', 'phase': 4 if profile == 'full' else 3, 'mode': llm_mode, 'seed': seed, 'device': device,
        'budget': vars(budget), 'evaluation_mode': budget.evaluation_mode, 'stage': 'calibration' if profile == 'calibration' else profile, 'max_review_calls': 2, 'planner_model': model, 'reviewer_model': reviewer_model or model,
        'dataset_sha256': file_hash(bloodmnist_path),
        'source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT/'src/Project2').rglob('*.py'))},
        'versions': {name: version(name) for name in ['torch', 'numpy', 'pandas', 'scipy', 'pydantic', 'matplotlib']},
        'python': platform.python_version()}
    attempts, reviews, warnings = [], [], []
    old_threads, old_deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    started = monotonic()
    from .api_audit import audit_path
    audit_token = audit_path.set(directory / 'api_calls.jsonl')
    try:
        print(f'Planning ({llm_mode}, {planning_mode}).', flush=True)
        plan, planning, payload = make_plan(summary, budget, mode=llm_mode, model=model, device=device, client=client, plan_path=plan_path,
            planning_mode=planning_mode, user_objective=user_objective, historical_context=calibration_context)
        manifest.update(planning_mode=planning_mode, user_objective=user_objective)
        manifest['planner_source'] = planning['source']
        warnings.extend(planning['warnings'])
        save_json(directory/'planner_input.json', payload)
        save_json(directory/'plan.json', planning)
        if require_live and planning['source'] != 'openai':
            raise RuntimeError('Live Planner required; fallback retained for diagnosis, final evaluation stopped.')
        def execute(plan, attempt_dir):
            generated, prep, diagnostics = IMAGE_EXECUTORS[plan.model](splits['train'], splits['validation'], {},
                plan, attempt_dir, seed=seed, device=device)
            metrics = {name: evaluate_images(generated, reference, train_reference,
                pairs=plan.evaluation.diversity_pairs, seed=seed+303)
                for name, reference in [('train', train_reference), ('validation', splits['validation'])]}
            figures = attempt_dir/'figures'
            figures.mkdir(exist_ok=True)
            image_grid(generated, figures/'generated.png', f'Prior samples: {profile} profile')
            nearest_grid(generated, train_reference, metrics['train']['nearest_neighbors']['sample_training_indices'], figures/'nearest_training.png')
            artifacts = diagnostics.get('artifacts', []) + ['figures/generated.png', 'figures/nearest_training.png', 'training_history.csv', 'model_checkpoint.pt']
            for artifact in artifacts:
                path = attempt_dir/artifact
                if not path.resolve().is_relative_to(attempt_dir.resolve()) or not path.is_file():
                    raise ValueError('Invalid artifact reference.')
            diagnostics['artifacts'] = artifacts
            diagnostics['warnings'] += metrics['validation']['warnings']
            save_json(attempt_dir/'training_diagnostics.json', diagnostics)
            return generated, prep, diagnostics, metrics
        print('Training and validation starting; final test remains withheld.', flush=True)
        retained, results = bounded_attempts(plan, directory, summary, budget, execute, llm_mode=llm_mode,
            reviewer_model=reviewer_model or model, client=client, attempts=attempts, reviews=reviews, warnings=warnings,
            user_objective=user_objective)
        if require_live and (not reviews or any(r['source'] != 'openai' for r in reviews)):
            raise RuntimeError('Valid live Reviewer required; completed artifacts retained, final evaluation stopped.')
        if retained is None:
            raise RuntimeError('No completed image attempt.')
        generated, _, diagnostics, metrics, selected = results[retained]
        if evaluate_test:
            print('Final selection complete; evaluating held-out test images.', flush=True)
            images, _ = load_bloodmnist(bloodmnist_path, split='test')
            indices['test'] = np.sort(rng.choice(len(images), min(eval_limit, len(images)), replace=False)).tolist()
            metrics['test'] = evaluate_images(generated, images[indices['test']], train_reference,
                                              pairs=selected.evaluation.diversity_pairs, seed=seed+303)
            split_record = json.loads((directory/'splits.json').read_text())
            split_record['archive_indices'] = indices
            save_json(directory/'splits.json', split_record)
        final = directory/attempts[retained]['directory']
        for name in ['synthetic_images.npy', 'validated_plan.json', 'preprocessing.json', 'training_history.csv',
                     'training_config.json', 'training_diagnostics.json', 'model_checkpoint.pt']:
            shutil.copyfile(final/name, directory/name)
        for pattern in ['prior_epoch_*.npy', 'validation_reconstructions.npy', 'posterior_history.json']:
            for artifact in final.glob(pattern):
                shutil.copyfile(artifact, directory/artifact.name)
        shutil.copytree(final/'figures', directory/'figures')
        files = training_plot(directory) + ['generated.png', 'nearest_training.png']
        files += [p.relative_to(directory/'figures').as_posix() for p in sorted((directory/'figures').rglob('*.png')) if p.parent != directory/'figures']
        image_grid(train_reference, directory/'figures/real_training.png', 'Real training-reference subset')
        files += ['real_training.png']
        save_json(directory/'metrics.json', metrics)
        write_workflow_report(directory, selected, metrics, diagnostics, attempts, reviews, planning, warnings,
            report_name, llm_mode, files, 'BloodMNIST RGB image generation on independent official-split subsets. ' +
            ('Validation-only calibration: test partition not loaded or evaluated. ' if not evaluate_test else 'Validation supports checkpoint selection and review; test metrics are computed only afterward. ') +
            'Both generators use the same unit-range output diagnostics and fixed 7x7 pooled RGB descriptor protocol. '
            'Images are saved as NCHW float32 [0,1] arrays in synthetic_images.npy. '
            'Mode-collapse flags are heuristics, and short-run images need visual inspection. '
            'GAN optimization uses BCE-with-logits, separate optimizers, real-label smoothing and gradient clipping. '
            'ConvVAE minimizes pixel MSE plus weighted mean KL. GAN checkpointing uses fixed-prior validation descriptor mean/std mismatch; '
            'neither loss curves nor low descriptor errors alone establish perceptual or clinical quality.')
        manifest.update(status='complete', retained_attempt=retained, selected_model=selected.model,
            review_calls=len(reviews), reviewer_sources=[r['source'] for r in reviews], warnings=warnings,
            runtime_seconds=monotonic()-started, report=report_name+'.md')
        save_json(directory / 'run.json', manifest)
        # The concise renderer reads disk artifacts, unlike the detailed writer.
        save_json(directory/'attempts.json', attempts)
        save_json(directory/'reviewer_decisions.json', reviews)
        from .concise_reporting import render_saved_run
        render_saved_run(directory, directory, report_name, allow_run_output=True)
        print(f'Analysis complete: {directory/(report_name+".md")}', flush=True)
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        audit_path.reset(audit_token)
        save_json(directory/'attempts.json', attempts)
        save_json(directory/'reviewer_decisions.json', reviews)
        for record in reviews:
            save_json(directory/attempts[record['attempt']]['directory']/'review.json', record)
        save_json(directory/'run.json', manifest)
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)
    return directory
