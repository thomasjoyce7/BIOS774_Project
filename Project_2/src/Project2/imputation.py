"""Denoising mask-aware VAE inference and independently seeded MCAR experiments."""
import numpy as np
import pandas as pd
import torch

LIMITATIONS = [
    'MCAR masking of observed entries does not establish effectiveness under MAR or MNAR clinical missingness.',
    'Only a small demo cohort is available; per-variable masked evaluation counts can be very small or zero.',
    'Single deterministic conditional predictions do not quantify imputation uncertainty or supply multiple imputation.',
    'Unseen held-out categories cannot be predicted by train-fitted decoder heads; scored as errors, not dropped from accuracy.',
    'Continuous aggregate errors mix original measurement units; prioritize per-variable MAE/RMSE.',
    'No downstream clinical utility, causal validity, or privacy guarantee is established.',
]


def mcar_mask(frame, rate, seed):
    if not 0 < rate < 1:
        raise ValueError('mask rate must be between zero and one')
    # Independent Bernoulli cells, never artificial masks on naturally missing cells.
    return (np.random.default_rng(seed).random(frame.shape) < rate) & frame.notna().to_numpy()


def hide_values(frame, mask):
    if mask.shape != frame.shape or np.any(mask & frame.isna().to_numpy()):
        raise ValueError('Artificial mask must select only originally observed cells.')
    return frame.mask(mask)


def masked_inputs(inputs, continuous_mask, categorical_mask, category_sizes, hide):
    """Erase hidden values AND their encoder indicators; keep no target values in inputs."""
    n_cont = continuous_mask.shape[1]
    result = inputs.clone()
    cont_hide, cat_hide = hide[:, :n_cont], hide[:, n_cont:]
    result[:, :n_cont] *= ~cont_hide
    offset = n_cont
    for i, size in enumerate(category_sizes):
        result[:, offset:offset + size] *= (~cat_hide[:, i:i+1])
        offset += size
    result[:, offset:offset + n_cont] = continuous_mask * ~cont_hide
    result[:, offset + n_cont:] = categorical_mask * ~cat_hide
    return result, continuous_mask * cont_hide, categorical_mask * cat_hide


def conditional_complete(model, preprocessor, partial, device='cpu', bounds=None):
    """Infer q(z|observed values, masks), decode at its mean, fill missing only."""
    encoded = preprocessor.transform(partial)
    model.eval()
    with torch.no_grad():
        means, _, logits, _, _ = model(torch.as_tensor(encoded.inputs, device=device), sample=False)
    cats = np.column_stack([head.argmax(-1).cpu().numpy() for head in logits]) if logits else np.empty((len(partial), 0), dtype=int)
    predictions = preprocessor.inverse(means.cpu().numpy(), cats)
    result = partial.copy()
    for column in preprocessor.categorical:
        result[column] = result[column].astype(object)
    for column in partial:
        missing = partial[column].isna().to_numpy()
        values = predictions[column].to_numpy()
        if column in preprocessor.continuous:
            if not np.isfinite(values).all():
                raise RuntimeError('Nonfinite conditional predictions.')
            if bounds is None and column in ('age_at_admission', 'length_of_stay_days'):
                values = np.maximum(values, 0)
        result.loc[missing, column] = values[missing]
    if bounds is not None:
        from .constraints import constrain
        constrain(result, bounds, partial.isna())
    return result


def fit_baseline(train, feature_types):
    values = {}
    for column, kind in feature_types.items():
        observed = train[column].dropna()
        if observed.empty:
            raise ValueError(f'No training observations for baseline: {column}')
        if kind == 'continuous':
            values[column] = float(observed.mean())
        else:
            counts = observed.astype(str).value_counts()
            values[column] = sorted(counts[counts == counts.max()].index)[0]
    return values


def baseline_complete(partial, values):
    result = partial.copy()
    for column, value in values.items():
        if not pd.api.types.is_numeric_dtype(result[column]):
            result[column] = result[column].astype(object)
        result[column] = result[column].fillna(value)
    return result


def evaluate_imputation(truth, completed, baseline, artificial_mask, feature_types):
    per_variable, continuous_errors, baseline_errors, correct, base_correct = {}, [], [], [], []
    for i, (column, kind) in enumerate(feature_types.items()):
        selected = artificial_mask[:, i]
        count = int(selected.sum())
        item = {'type': kind, 'n_evaluated': count}
        if kind == 'continuous':
            error = completed.loc[selected, column].to_numpy(dtype=float) - truth.loc[selected, column].to_numpy(dtype=float)
            base_error = baseline.loc[selected, column].to_numpy(dtype=float) - truth.loc[selected, column].to_numpy(dtype=float)
            item.update(vae_mae=float(np.abs(error).mean()) if count else None,
                        vae_rmse=float(np.sqrt(np.mean(error**2))) if count else None,
                        baseline_mae=float(np.abs(base_error).mean()) if count else None,
                        baseline_rmse=float(np.sqrt(np.mean(base_error**2))) if count else None)
            continuous_errors.extend(error.tolist())
            baseline_errors.extend(base_error.tolist())
        else:
            a = (completed.loc[selected, column].astype(str).to_numpy() == truth.loc[selected, column].astype(str).to_numpy())
            b = (baseline.loc[selected, column].astype(str).to_numpy() == truth.loc[selected, column].astype(str).to_numpy())
            item.update(vae_accuracy=float(a.mean()) if count else None, baseline_accuracy=float(b.mean()) if count else None)
            correct.extend(a.tolist())
            base_correct.extend(b.tolist())
        per_variable[column] = item
    def errors(values):
        return {'mae_mixed_units': float(np.mean(np.abs(values))) if values else None,
                'rmse_mixed_units': float(np.sqrt(np.mean(np.square(values)))) if values else None}
    return {'per_variable': per_variable, 'aggregate': {
                'continuous': {'n': len(continuous_errors), 'vae': errors(continuous_errors), 'baseline': errors(baseline_errors)},
                'categorical': {'n': len(correct), 'vae_accuracy': float(np.mean(correct)) if correct else None,
                                'baseline_accuracy': float(np.mean(base_correct)) if base_correct else None}},
            'mask_diagnostics': {'natural_missing_cells': int(truth.isna().sum().sum()),
                                 'artificial_masked_cells': int(artificial_mask.sum()),
                                 'observed_eligible_cells': int(truth.notna().sum().sum())},
            'limitations': LIMITATIONS}


def load_imputer(directory, plan, device='cpu'):
    from .execution import build_model
    from .preprocessing import MixedPreprocessor
    checkpoint = torch.load(directory / 'model_checkpoint.pt', map_location='cpu', weights_only=True)
    prep = MixedPreprocessor.from_dict(checkpoint['preprocessing'])
    model = build_model(prep, plan).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model, prep
