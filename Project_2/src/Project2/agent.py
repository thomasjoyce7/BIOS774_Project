"""Bounded plan → execute → evaluate → review orchestration adapted from Project 1."""
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import json
import os
import platform
import shutil
from time import monotonic
from uuid import uuid4
import numpy as np
import pandas as pd
import torch

from .evaluation import evaluate
from .execution import execute_attempt
from .inspection import inspect_tabular
from .io_utils import file_hash, save_json
from .mimic import load_processed, prepare_mimic
from .planning import make_plan
from .reporting import plot_results, write_report
from .reviewing import review_payload, review_results
from .validation import Budget, validate_plan
from .training_profiles import resolve_profile

from .tabular_gan_execution import execute_tabular_gan

EXECUTORS = {'tabular_vae': execute_attempt, 'tabular_gan': execute_tabular_gan}
ROOT = Path(__file__).resolve().parents[2]


def split_patients(frame, seed):
    if len(frame) < 20:
        raise ValueError('Need at least 20 patients for train/validation/test splitting.')
    indices = np.random.default_rng(seed).permutation(len(frame))
    n_train, n_val = int(.7 * len(frame)), int(.15 * len(frame))
    splits = {'train': sorted(indices[:n_train].tolist()),
              'validation': sorted(indices[n_train:n_train + n_val].tolist()),
              'test': sorted(indices[n_train + n_val:].tolist())}
    return {key: frame.iloc[rows].reset_index(drop=True) for key, rows in splits.items()}, splits


def effective_signature(plan):
    data = plan.model_dump()
    for field in ['rationale', 'downstream_use', 'decision_summary']:
        data.pop(field)
    grouping = data['preprocessing'].get('category_grouping')
    if grouping is not None:
        data['preprocessing']['category_grouping'] = [
            {k:v for k,v in spec.items() if k != 'rationale'}
            for spec in grouping if spec['method'] != 'none']
    if data['model'] == 'tabular_gan':
        data['training'].pop('kl_weight', None)  # Not used by adversarial training.
    return json.dumps(data, sort_keys=True)


def bounded_attempts(plan, directory, summary, budget, execute, *, llm_mode, reviewer_model,
                     client, attempts, reviews, warnings, user_objective=None):
    retained, results = None, {}
    for index in range(2):  # Two reviews maximum; a revision can execute only after the first.
        attempt_dir = directory / 'attempts' / f'attempt_{index:02d}'
        attempt_dir.mkdir(parents=True)
        plan = validate_plan(plan, summary, budget)
        attempt = {'index': index, 'status': 'running', 'plan': plan.model_dump(),
                   'directory': attempt_dir.relative_to(directory).as_posix()}
        attempts.append(attempt)
        save_json(directory / 'attempts.json', attempts)
        print(f'Training attempt {index}: model={plan.model}, latent={plan.architecture.latent_dim}, epochs<={plan.training.max_epochs}.', flush=True)
        try:
            synthetic, prep, diagnostics, metrics = execute(plan, attempt_dir)
            save_json(attempt_dir / 'metrics.json', metrics)
            results[index] = (synthetic, prep, diagnostics, metrics, plan)
            retained = index
            attempt['status'] = 'complete'
        except Exception as error:
            attempt.update(status='failed', error_type=type(error).__name__, failure_kind='gpu_out_of_memory' if isinstance(error, torch.cuda.OutOfMemoryError) else 'execution_failure', note='Training/evaluation failed; previous completed attempt retained if available.')
            save_json(attempt_dir / 'failure.json', attempt)
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            if retained is None:
                raise
            warnings.append(f'Revision failed ({type(error).__name__}); retained attempt {retained}.')
            break
        print('Validation evaluation complete; preparing review.', flush=True)
        payload = review_payload(plan, diagnostics, metrics, budget, index, user_objective=user_objective)
        save_json(attempt_dir / 'review_input.json', payload)
        print(f'Review round {index + 1} ({llm_mode}); test data withheld.', flush=True)
        review, source, notices = review_results(payload, mode=llm_mode, model=reviewer_model, client=client)
        warnings.extend(notices)
        record = {'round': index + 1, 'attempt': index, 'source': source,
                  'downstream_recommendation_scope': 'train_validation_only',
                  'review': review.model_dump() if review else None}
        reviews.append(record)
        save_json(attempt_dir / 'review.json', record)
        if review is None:
            attempt['note'] = 'Review unavailable; completed result retained without acceptance.'
            break
        if review.decision == 'accept':
            attempt['note'] = 'Reviewer accepted with stated limitations.'
            break
        try:
            revised = validate_plan(review.revised_plan, summary, budget)
            if index == 1:
                record['revision_status'] = 'rejected_review_limit'
                warnings.append('Final reviewer requested revision after the two-review cap; completed result retained.')
                break
            if effective_signature(revised) in [effective_signature(validate_plan(a['plan'], summary, budget)) for a in attempts]:
                record['revision_status'] = 'rejected_unchanged'
                warnings.append('Reviewer proposed no new executable configuration; retained result.')
                break
            record['revision_status'] = 'validated_and_scheduled'
            attempt['note'] = 'Validated revision scheduled.'
            plan = revised
        except (ValueError, TypeError):
            record['revision_status'] = 'rejected_invalid'
            warnings.append('Reviewer revision failed validation; completed result retained.')
            break
    return retained, results


def run_agent(*, raw_dir=ROOT / 'data/raw/mimic-iv-demo-2.2', processed_dir=ROOT / 'data/processed/mimic',
              output_dir=ROOT / 'outputs/runs', n_samples=100, seed=42, max_epochs=None,
              max_seconds=None, device='cpu', llm_mode='live', model='gpt-5.6-sol',
              reviewer_model=None, report_name='generated_report_1', download=True, client=None,
              objective='synthetic_generation', mask_rate=0.2, profile='legacy', evaluation_mode=None, plan_path=None, calibration_context=None, require_live=False, planning_mode='independent', user_objective=None, max_patience=None):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    settings = resolve_profile(profile, max_epochs=max_epochs, max_seconds=max_seconds, evaluation_mode=evaluation_mode)
    budget = Budget(**settings, profile=profile, n_samples=n_samples, objective=objective, mask_rate=mask_rate, max_patience=max_patience)
    evaluate_test = budget.evaluation_mode == 'final'
    if require_live and (llm_mode != 'live' or plan_path is not None):
        raise ValueError('Required live decisions need live mode and no provided plan.')
    if type(seed) is not int or not 0 <= seed < 2**32 - 2000:
        raise ValueError('seed must be an integer in 0..2**32-2001.')
    if device not in ('cpu', 'cuda') or llm_mode not in ('live', 'mock'):
        raise ValueError('Require device cpu/cuda and llm_mode live/mock.')
    if device == 'cuda' and not os.environ.get('SLURM_JOB_ID') and 'login' in platform.node().lower():
        raise ValueError('CUDA training on a login node requires a Slurm compute allocation.')
    if Path(report_name).name != report_name or report_name in ('', '.', '..'):
        raise ValueError('report_name must be a simple filename stem.')
    processed_dir = Path(processed_dir)
    if (processed_dir / 'patients.csv').exists() and (processed_dir / 'metadata.json').exists():
        metadata = json.loads((processed_dir / 'metadata.json').read_text())
        frame = load_processed(processed_dir / 'patients.csv', metadata)
    else:
        frame, metadata = prepare_mimic(raw_dir, processed_dir, download=download)
    splits, indices = split_patients(frame, seed)
    summary = inspect_tabular(frame, metadata)
    train_summary = inspect_tabular(splits['train'], metadata)
    # The preparation audit describes all patients; keep it out of LLM decisions.
    train_summary['data_quality'] = {'scope': 'Full-cohort preparation audit retained locally; not supplied to planner.'}
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    directory = Path(output_dir) / f'mimic_{objective}_{run_id}'
    directory.mkdir(parents=True, exist_ok=False)
    print(f'Run directory: {directory}', flush=True)
    manifest = {'status': 'running', 'phase': 4 if profile == 'full' else 3 if objective == 'imputation' else 2, 'seed': seed, 'mode': llm_mode, 'device': device,
                'planner_model': model, 'reviewer_model': reviewer_model or model,
                'budget': vars(budget), 'evaluation_mode': budget.evaluation_mode, 'stage': 'calibration' if profile == 'calibration' else profile, 'max_review_calls': 2, 'python': platform.python_version(),
                'source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT / 'src/Project2').rglob('*.py'))},
                'dataset_sha256': file_hash(processed_dir / 'patients.csv'),
                'metadata_sha256': file_hash(processed_dir / 'metadata.json'),
                'versions': {}}
    for package in ['numpy', 'pandas', 'torch', 'scipy', 'matplotlib', 'pydantic', 'openai']:
        try:
            manifest['versions'][package] = version(package)
        except PackageNotFoundError:
            manifest['versions'][package] = 'not installed'
    save_json(directory / 'run.json', manifest)
    save_json(directory / 'splits.json', {'row_indices': indices, 'policy': 'Seeded patient-level 70/15/15 split before model transforms. Test excluded from planning, review and selection.'})
    save_json(directory / 'inspection.json', summary)
    save_json(directory / 'training_inspection.json', train_summary)
    if objective == 'imputation':
        from .imputation import (mcar_mask, fit_baseline, load_imputer, conditional_complete, hide_values,
                                 baseline_complete, evaluate_imputation)
        masks = {name: mcar_mask(splits[name], mask_rate, seed + offset)
                 for name, offset in ([('validation', 101), ('test', 202)] if evaluate_test else [('validation', 101)])}
        baseline_values = fit_baseline(splits['train'], metadata['feature_types'])
        np.savez_compressed(directory / 'missingness_masks.npz',
                            natural=frame.isna().to_numpy(), **{name+'_artificial': mask for name, mask in masks.items()})
        save_json(directory / 'baseline.json', baseline_values)
        save_json(directory / 'mask_metadata.json', {'columns': list(frame), 'mask_rate': mask_rate,
            'validation_seed': seed+101, 'test_seed': seed+202, 'training_seed': seed,
            'definition': 'Independent Bernoulli masking among originally observed entries; natural masks remain separate.'})
    warnings, attempts, reviews = [], [], []
    retained, results = None, {}
    old_threads, old_deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    started = monotonic()
    from .api_audit import audit_path
    audit_token = audit_path.set(directory / 'api_calls.jsonl')
    try:
        print(f'Planning ({llm_mode}) from {len(splits["train"])} training patients.', flush=True)
        plan, planning, payload = make_plan(train_summary, budget, mode=llm_mode, model=model, device=device, client=client, plan_path=plan_path,
            planning_mode=planning_mode, user_objective=user_objective, historical_context=calibration_context)
        manifest.update(planning_mode=planning_mode, user_objective=user_objective)
        manifest['planner_source'] = planning['source']
        save_json(directory / 'planner_input.json', payload)
        save_json(directory / 'plan.json', planning)
        if require_live and planning['source'] != 'openai':
            raise RuntimeError('Live Planner required; fallback retained for diagnosis, final evaluation stopped.')
        def run_one(plan, attempt_dir):
            extra = {'validation_mask': masks['validation']} if objective == 'imputation' else {}
            synthetic, prep, diagnostics = EXECUTORS[plan.model](splits['train'], splits['validation'], metadata,
                                                plan, attempt_dir, seed=seed, device=device, **extra)
            if objective == 'imputation':
                from .imputation import load_imputer, conditional_complete, hide_values, baseline_complete, evaluate_imputation
                trained, prep = load_imputer(attempt_dir, plan, device)
                partial = hide_values(splits['validation'], masks['validation'])
                prediction = conditional_complete(trained, prep, partial, device)
                baseline = baseline_complete(partial, baseline_values)
                metrics = {'validation': evaluate_imputation(splits['validation'], prediction, baseline,
                    masks['validation'], metadata['feature_types'])}
                prediction.to_csv(attempt_dir / 'validation_imputed_masked.csv', index=False)
                partial.to_csv(attempt_dir / 'validation_masked_input.csv', index=False)
            else:
                metrics = {name: evaluate(synthetic, splits[name], splits['train'], metadata, plan.evaluation, preprocessor=prep, reference_name=name)
                           for name in ['train', 'validation']}
            return synthetic, prep, diagnostics, metrics
        print('Training and validation starting; final test remains withheld.', flush=True)
        retained, results = bounded_attempts(plan, directory, train_summary, budget, run_one,
            llm_mode=llm_mode, reviewer_model=reviewer_model or model, client=client,
            attempts=attempts, reviews=reviews, warnings=warnings, user_objective=user_objective)
        if require_live and (not reviews or any(r['source'] != 'openai' for r in reviews)):
            raise RuntimeError('Valid live Reviewer required; completed artifacts retained, final evaluation stopped.')
        if retained is None:
            raise RuntimeError('No completed attempt.')
        synthetic, prep, diagnostics, metrics, final_plan = results[retained]
        # Untouched test set is opened for metrics only after final attempt selection.
        if evaluate_test:
            print('Final selection complete; evaluating held-out test data.', flush=True)
        if objective == 'imputation' and evaluate_test:
            trained, prep = load_imputer(directory / attempts[retained]['directory'], final_plan, device)
            partial = hide_values(splits['test'], masks['test'])
            prediction = conditional_complete(trained, prep, partial, device)
            baseline = baseline_complete(partial, baseline_values)
            metrics['test'] = evaluate_imputation(splits['test'], prediction, baseline, masks['test'], metadata['feature_types'])
            prediction.to_csv(directory / 'test_imputed_masked.csv', index=False)
            baseline.to_csv(directory / 'test_baseline_masked.csv', index=False)
            partial.to_csv(directory / 'test_masked_input.csv', index=False)
            splits['test'].to_csv(directory / 'test_ground_truth.csv', index=False)
            splits['validation'].to_csv(directory / 'validation_ground_truth.csv', index=False)
            completed = conditional_complete(trained, prep, frame, device)
            completed.to_csv(directory / 'imputed_data.csv', index=False)
        elif objective != 'imputation' and evaluate_test:
            metrics['test'] = evaluate(synthetic, splits['test'], splits['train'], metadata, final_plan.evaluation, preprocessor=prep, reference_name='test')
        if objective == 'imputation' and not evaluate_test:
            trained, prep = load_imputer(directory / attempts[retained]['directory'], final_plan, device)
            conditional_complete(trained, prep, splits['train'], device).to_csv(directory / 'imputed_training_data.csv', index=False)
        final_dir = directory / attempts[retained]['directory']
        if objective == 'imputation':
            splits['validation'].to_csv(directory / 'validation_ground_truth.csv', index=False)
            for name in ['validation_imputed_masked.csv', 'validation_masked_input.csv']:
                shutil.copyfile(final_dir / name, directory / name)
        data_artifact = 'imputed_validation.csv' if objective == 'imputation' else 'synthetic_data.csv'
        for name in [data_artifact, 'model_checkpoint.pt', 'training_history.csv', 'training_config.json',
                     'training_diagnostics.json', 'preprocessing.json', 'validated_plan.json']:
            shutil.copyfile(final_dir / name, directory / name)
        save_json(directory / 'category_grouping.json', prep.grouper.to_dict())
        save_json(directory / 'metrics.json', metrics)
        save_json(directory / 'reviewer_decisions.json', reviews)
        if objective == 'imputation':
            from .workflow_reporting import training_plot, write_workflow_report
            files = training_plot(directory)
            write_workflow_report(directory, final_plan, metrics, diagnostics, attempts, reviews, planning,
                warnings, report_name, llm_mode, files,
                'Mask-aware conditional imputation on a fixed 70/15/15 patient split; preprocessing and mean/mode baseline fit on train only.')
        else:
            files = plot_results(directory, synthetic, prep.group_frame(splits['train']), prep.group_frame(splits['validation']), prep.group_frame(splits['test']) if evaluate_test else None, metadata)
            write_report(directory, summary=summary, plan=final_plan, metrics=metrics, diagnostics=diagnostics,
                         attempts=attempts, reviews=reviews, retained=retained, planning=planning, warnings=warnings,
                         mode=llm_mode, split_counts={k: len(v) for k, v in splits.items()}, report_name=report_name, files=files)
        manifest.update(status='complete', retained_attempt=retained, review_calls=len(reviews),
                        reviewer_sources=[r['source'] for r in reviews], warnings=warnings,
                        report=f'{report_name}.md', runtime_seconds=monotonic() - started)
        save_json(directory / 'run.json', manifest)
        from .concise_reporting import render_saved_run
        render_saved_run(directory, directory, report_name, allow_run_output=True)
        print(f'Analysis complete: {directory / (report_name + ".md")}', flush=True)
    except Exception as error:
        manifest.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        audit_path.reset(audit_token)
        save_json(directory / 'attempts.json', attempts)
        save_json(directory / 'reviewer_decisions.json', reviews)
        for record in reviews:
            save_json(directory / attempts[record['attempt']]['directory'] / 'review.json', record)
        save_json(directory / 'run.json', manifest)
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)
    return directory
