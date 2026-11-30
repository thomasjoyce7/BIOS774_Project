"""Deterministic bounded training and prior sampling; no LLM computations."""
from pathlib import Path
import random
from time import monotonic
import numpy as np
import pandas as pd
import torch

from .io_utils import save_json
from .models.tabular_vae import TabularVAE, reconstruction_loss
from .preprocessing import MixedPreprocessor


class TrainingFailure(RuntimeError):
    """A bounded tool failed; callers retain any earlier completed attempt."""


def tensors(encoded, device):
    return [torch.as_tensor(getattr(encoded, name), device=device) for name in
            ['inputs', 'continuous', 'continuous_mask', 'categorical', 'categorical_mask']]


def build_model(preprocessor, plan):
    architecture = plan.architecture
    return TabularVAE(preprocessor.input_dim, len(preprocessor.continuous),
                      [len(preprocessor.vocabularies[c]) for c in preprocessor.categorical],
                      architecture.latent_dim, architecture.hidden_dims, architecture.dropout)


def generate(model, preprocessor, plan, seed, device='cpu'):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    continuous, categorical = [], []
    with torch.no_grad():
        for start in range(0, plan.generation.n_samples, 512):
            size = min(512, plan.generation.n_samples - start)
            z = torch.randn((size, model.latent_dim), generator=rng, device=device)
            means, logvar, logits = model.decode(z)
            values = means + (0.5 * logvar).exp() * torch.randn(means.shape, generator=rng, device=device)
            cats = []
            for column, head in zip(preprocessor.categorical, logits):
                probabilities = (head / plan.generation.temperature).softmax(-1)
                amount = plan.preprocessing.category_smoothing
                frequencies = torch.tensor(preprocessor.frequencies[column], device=device)
                probabilities = (1 - amount) * probabilities + amount * frequencies
                cats.append(torch.multinomial(probabilities, 1, generator=rng).squeeze(1))
            continuous.append(values.cpu().numpy())
            categorical.append(torch.stack(cats, dim=1).cpu().numpy() if cats else np.empty((size, 0), dtype=int))
    frame = preprocessor.inverse(np.concatenate(continuous), np.concatenate(categorical))
    if not np.isfinite(frame[preprocessor.continuous].to_numpy()).all():
        raise TrainingFailure('Nonfinite generated continuous values; generation aborted.')
    from .constraints import bounds_for, constrain
    corrections = constrain(frame, bounds_for(plan))
    if plan.generation.constraints == 'nonnegative_age_los':
        corrections = {k.replace('_constrained', '_negative_clipped'): v for k, v in corrections.items()}
    for column in preprocessor.categorical:
        if not frame[column].isin(preprocessor.vocabularies[column]).all():
            raise TrainingFailure('Generated category outside training vocabulary.')
    return frame, corrections


def execute_attempt(train, validation, metadata, plan, directory, *, seed, device='cpu', validation_mask=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if device not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise TrainingFailure('CUDA requested but unavailable; use --device cpu or a GPU allocation.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    prep = MixedPreprocessor(metadata['feature_types'], plan.preprocessing.los_transform, plan.preprocessing.category_grouping).fit(train)
    train_encoded, val_encoded = prep.transform(train), prep.transform(validation)
    train_tensors, val_tensors = tensors(train_encoded, device), tensors(val_encoded, device)
    imputation = plan.objective == 'imputation'
    if imputation:
        from .imputation import mcar_mask, masked_inputs
        if validation_mask is None:
            validation_mask = mcar_mask(validation, plan.imputation.mask_rate, seed + 101)
        column_order = [list(metadata['feature_types']).index(c) for c in prep.continuous + prep.categorical]
        val_hide = torch.as_tensor(validation_mask[:, column_order], device=device)
        val_inputs, val_cont_mask, val_cat_mask = masked_inputs(val_tensors[0], val_tensors[2], val_tensors[4],
            [len(prep.vocabularies[c]) for c in prep.categorical], val_hide)
        val_tensors = [val_inputs, val_tensors[1], val_cont_mask, val_tensors[3], val_cat_mask]
        if val_cont_mask.sum() + val_cat_mask.sum() == 0:
            raise TrainingFailure('No scorable validation targets at this mask rate; change seed or rate.')
    model = build_model(prep, plan).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan.training.learning_rate,
                                  weight_decay=plan.training.weight_decay)
    save_json(directory / 'preprocessing.json', prep.to_dict())
    save_json(directory / 'category_grouping.json', prep.grouper.to_dict())
    save_json(directory / 'validated_plan.json', plan.model_dump())
    save_json(directory / 'training_config.json', {'seed': seed, 'device': device, 'plan': plan.model_dump(),
              'parameter_count': sum(p.numel() for p in model.parameters()),
              'training_rows': len(train), 'validation_rows': len(validation)})
    best, bad_epochs, history, checkpoint = float('inf'), 0, [], None
    started, stop_reason = monotonic(), 'max_epochs'
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(plan.training.max_epochs):
        if monotonic() - started >= plan.training.max_seconds:
            stop_reason = 'time_budget'
            break
        model.train()
        order = torch.randperm(len(train), generator=generator)
        totals = {k: 0.0 for k in ['total', 'reconstruction', 'kl']}
        processed = 0
        gradient_sum = 0.
        for indices in order.split(plan.training.batch_size):
            if monotonic() - started >= plan.training.max_seconds:
                stop_reason = 'time_budget'
                break
            indices = indices.to(device)
            batch = [t[indices] for t in train_tensors]
            optimizer.zero_grad(set_to_none=True)
            if imputation:
                eligible = torch.cat([batch[2], batch[4]], dim=1).bool()
                hidden = (torch.rand(eligible.shape, generator=generator).to(device) < plan.imputation.mask_rate) & eligible
                if not hidden.any():
                    positions = eligible.nonzero()
                    if len(positions):
                        hidden[positions[0, 0], positions[0, 1]] = True
                inputs, cont_mask, cat_mask = masked_inputs(batch[0], batch[2], batch[4],
                    [len(prep.vocabularies[c]) for c in prep.categorical], hidden)
                batch = [inputs, batch[1], cont_mask, batch[3], cat_mask]
            losses = reconstruction_loss(model(batch[0]), *batch[1:], plan.training.kl_weight)
            if not torch.isfinite(losses['total']):
                raise TrainingFailure('Nonfinite training loss.')
            losses['total'].backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, error_if_nonfinite=True)
            gradient_sum += gradient_norm.item() * len(indices)
            optimizer.step()
            processed += len(indices)
            for key, value in losses.items():
                totals[key] += value.item() * len(indices)
        if not processed:
            break
        model.eval()
        with torch.no_grad():
            val = reconstruction_loss(model(val_tensors[0], sample=False), *val_tensors[1:], plan.training.kl_weight)
        if not all(torch.isfinite(v) for v in val.values()):
            raise TrainingFailure('Nonfinite validation loss.')
        row = {'epoch': epoch + 1, **{'train_' + k: v / processed for k, v in totals.items()},
               **{'validation_' + k: v.item() for k, v in val.items()},
               'gradient_norm': gradient_sum/processed, 'training_rows_processed': processed,
               'elapsed_seconds': monotonic()-started}
        history.append(row)
        pd.DataFrame(history).to_csv(directory / 'training_history.csv', index=False)
        if row['validation_total'] < best - 1e-5:
            best, bad_epochs = row['validation_total'], 0
            checkpoint = {'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                          'preprocessing': prep.to_dict(), 'plan': plan.model_dump(), 'seed': seed,
                          'best_epoch': epoch + 1, 'validation_loss': best}
            torch.save(checkpoint, directory / 'model_checkpoint.pt')
        else:
            bad_epochs += 1
        if stop_reason == 'time_budget':
            break
        if bad_epochs >= plan.training.patience:
            stop_reason = 'early_stopping'
            break
    if checkpoint is None:
        raise TrainingFailure('Training budget expired before a valid checkpoint was produced.')
    model.load_state_dict(checkpoint['state_dict'])
    if imputation:
        from .imputation import conditional_complete
        from .constraints import bounds_for
        synthetic = conditional_complete(model, prep, validation, device, bounds=bounds_for(plan))
        corrections = {'policy': 'Only missing conditional predictions constrained by the explicit plan; observed values untouched.'}
        synthetic.to_csv(directory / 'imputed_validation.csv', index=False)
    else:
        synthetic, corrections = generate(model, prep, plan, seed + 1000, device)
        synthetic.to_csv(directory / 'synthetic_data.csv', index=False)
    pd.DataFrame(history).to_csv(directory / 'training_history.csv', index=False)
    diagnostics = {'best_epoch': checkpoint['best_epoch'], 'best_validation_loss': best,
                   'checkpoint_metric': 'Balanced observed Gaussian/CE reconstruction plus weighted KL, using train-fitted scales and vocabulary. Changing LOS transform, grouping, or KL weight changes the objective; this is not a GAN distribution score.',
                   'epochs_completed': len(history), 'stop_reason': stop_reason,
                   'training_seconds': monotonic() - started,
                   'checkpoint_restored': True,
                   'loss_trajectory': {'initial_train_reconstruction': history[0]['train_reconstruction'],
                       'last_train_reconstruction': history[-1]['train_reconstruction'],
                       'initial_validation_reconstruction': history[0]['validation_reconstruction'],
                       'last_validation_reconstruction': history[-1]['validation_reconstruction'],
                       'last_minus_best_validation_objective': history[-1]['validation_total'] - best,
                       'interpretation': 'Inspect validation degradation while training improves; stochastic train and fixed validation masks are different estimators.'},
                   'resource_usage': {'device': device, 'cpu_threads': torch.get_num_threads(),
                       'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None},
                   'parameter_count': sum(p.numel() for p in model.parameters()),
                   'unknown_validation_categories': val_encoded.unknown_counts,
                   'generation_corrections': corrections,
                   'warnings': ['Synthetic records are complete; the natural missingness mechanism is not modeled.',
                                'Validation reconstruction excludes unseen categories; counts are recorded separately.']}
    if imputation:
        diagnostics['warnings'] = ['Denoising loss targets artificially hidden observed training cells only; natural missing targets excluded.', 'Conditional encoder-mean inference is a point estimate, not calibrated multiple imputation.']
    if stop_reason == 'time_budget':
        diagnostics['warnings'].append('Training hit the explicit wall-clock cap; inspect completed epochs before interpreting calibration.')
    save_json(directory / 'training_diagnostics.json', diagnostics)
    return synthetic, prep, diagnostics
