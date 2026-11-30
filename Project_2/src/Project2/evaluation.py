"""Transparent descriptive mixed-data metrics, including a basic Gower diagnostic."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance

LIMITATIONS = [
    'Only 100 demo patients: fidelity, associations and held-out estimates are unstable; overfitting is likely.',
    'Nearest-neighbor distances are descriptive memorization diagnostics, not a privacy guarantee.',
    'Synthetic records are for pipeline development or hypothesis exploration, not clinical decisions or validated inference.',
    'Age uses shifted year-level anchors, including the age-91 grouping; exact chronological age is unavailable.',
    'Missingness fidelity is descriptive: the VAE outputs complete records; GAN observed-mask heads do not identify a clinical missingness mechanism.',
    'Discharge location and length of stay are post-admission variables; downstream admission-time prediction must exclude them.',
    'Descriptive association preservation does not establish causal or clinical validity.',
]


def continuous_summary(series):
    values = pd.to_numeric(series, errors='raise').dropna().to_numpy(dtype=float)
    if not len(values):
        return {'n': 0, 'mean': None, 'std': None, 'median': None, 'iqr': None}
    return {'n': len(values), 'mean': float(values.mean()),
            'std': float(values.std(ddof=1)) if len(values) > 1 else None,
            'median': float(np.median(values)), 'iqr': float(np.quantile(values, .75) - np.quantile(values, .25))}


def category_frequencies(series):
    observed = series.dropna().astype(str)
    return {str(k): float(v) for k, v in observed.value_counts(normalize=True).items()}


def association(frame, a, b, feature_types):
    data = frame[[a, b]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 3 or data[a].nunique() < 2 or data[b].nunique() < 2:
        return None
    ca, cb = (feature_types[c] == 'continuous' for c in [a, b])
    if ca and cb:
        value = float(data[a].corr(data[b]))
        return value if np.isfinite(value) else None
    if not ca and not cb:
        table = pd.crosstab(data[a], data[b])
        chi2 = chi2_contingency(table, correction=False)[0]
        return float(np.sqrt(chi2 / (table.to_numpy().sum() * min(table.shape[0] - 1, table.shape[1] - 1))))
    numeric, category = (a, b) if ca else (b, a)
    values = data[numeric].to_numpy(dtype=float)
    denominator = ((values - values.mean())**2).sum()
    between = sum(len(g) * (g[numeric].mean() - values.mean())**2
                  for _, g in data.groupby(category, observed=True))
    return float(np.sqrt(max(0, between / denominator))) if denominator else None


def gower_distances(left, right, feature_types, train):
    numerator = np.zeros((len(left), len(right)))
    denominator = np.zeros_like(numerator)
    for column, kind in feature_types.items():
        valid = left[column].notna().to_numpy()[:, None] & right[column].notna().to_numpy()[None, :]
        if kind == 'continuous':
            span = float(train[column].max() - train[column].min())
            span = span if np.isfinite(span) and span > 0 else 1.0
            delta = abs(left[column].to_numpy(dtype=float)[:, None] - right[column].to_numpy(dtype=float)[None, :]) / span
            delta = np.minimum(delta, 1)
        else:
            delta = (left[column].astype('string').fillna('').to_numpy()[:, None] !=
                     right[column].astype('string').fillna('').to_numpy()[None, :]).astype(float)
        numerator += np.where(valid, delta, 0)
        denominator += valid
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def nearest_neighbors(synthetic, reference, train, feature_types):
    distances = gower_distances(synthetic, reference, feature_types, train)
    train_distances = gower_distances(train, train, feature_types, train)
    np.fill_diagonal(train_distances, np.inf)
    def row_nearest(matrix):
        if matrix.shape[1] == 0:
            return np.full(matrix.shape[0], np.nan)
        values = np.min(np.where(np.isfinite(matrix), matrix, np.inf), axis=1)
        return np.where(np.isfinite(values),values,np.nan)
    real_nearest = row_nearest(train_distances)
    real_finite = real_nearest[np.isfinite(real_nearest)]
    threshold = float(np.quantile(real_finite,.05)) if len(real_finite) else None
    nearest = row_nearest(distances)
    finite = nearest[np.isfinite(nearest)]
    exact = int((finite <= 1e-12).sum())
    close = int((finite <= threshold).sum()) if threshold is not None else 0
    return {'mean': float(finite.mean()) if len(finite) else None,
            'median': float(np.median(finite)) if len(finite) else None,
            'minimum': float(finite.min()) if len(finite) else None,
            'exact_matches': exact, 'exact_match_fraction': exact/len(synthetic) if len(synthetic) else None,
            'close_match_threshold': threshold, 'close_matches': close,
            'close_match_fraction': close/len(synthetic) if len(synthetic) else None,
            'n_synthetic': len(synthetic), 'n_scorable': len(finite),
            'fraction_denominator': 'all synthetic records; unscorable records reported separately',
            'exact_definition': 'Gower <= 1e-12 on jointly observed features; does not require identical full records or missingness masks',
            'unscorable': int(len(nearest) - len(finite)),
            'protocol': 'Equal feature-weight Gower; continuous ranges fit on train, contributions capped at 1; pairwise missing excluded. Close means <= fifth percentile train leave-one-out nearest distance. Exact matches mean distance <= 1e-12 on jointly observed features, not necessarily identical complete records.'}


def evaluate(synthetic, reference, train, metadata, evaluation_plan, *, preprocessor=None, reference_name='unspecified'):
    grouping = {}
    if preprocessor is not None:
        synthetic, reference, train = [preprocessor.group_frame(frame) for frame in (synthetic, reference, train)]
        grouping = preprocessor.grouper.details
    features = metadata['feature_types']
    continuous, categorical = {}, {}
    for column, kind in features.items():
        if kind == 'continuous':
            a, b = reference[column].dropna(), synthetic[column].dropna()
            item = {'real': continuous_summary(a), 'synthetic': continuous_summary(b),
                    'real_missing_fraction':float(reference[column].isna().mean()),
                    'synthetic_missing_fraction':float(synthetic[column].isna().mean())}
            if len(a) and len(b):
                item['ks_statistic'] = float(ks_2samp(a, b).statistic)
                item['wasserstein_distance'] = float(wasserstein_distance(a, b))
            item['primary_metric'] = evaluation_plan.continuous_metric
            continuous[column] = item
        else:
            real, generated = category_frequencies(reference[column]), category_frequencies(synthetic[column])
            categories = sorted(set(real) | set(generated))
            categorical[column] = {'real_frequencies': real, 'synthetic_frequencies': generated,
                'frequency_definition':'proportions among observed values; missingness reported separately',
                'real_counts':{str(k):int(v) for k,v in reference[column].dropna().astype(str).value_counts().items()},
                'synthetic_counts':{str(k):int(v) for k,v in synthetic[column].dropna().astype(str).value_counts().items()},
                'real_n_categories':len(real), 'synthetic_n_categories':len(generated),
                'rare_categories_combined':grouping.get(column,{}).get('combined_original_categories',0),
                'total_variation': float(sum(abs(real.get(k, 0) - generated.get(k, 0)) for k in categories) / 2) if real and generated else None,
                'reference_categories_absent_from_synthetic': sorted(set(real) - set(generated)),
                'reference_categories_underrepresented': [k for k, v in real.items() if generated.get(k, 0) < v / 2],
                'real_missing_fraction': float(reference[column].isna().mean()),
                'synthetic_missing_fraction': float(synthetic[column].isna().mean())}
    associations = []
    for a, b in combinations(features, 2):
        types = [features[a], features[b]]
        if evaluation_plan.associations == 'continuous_only' and types != ['continuous', 'continuous']:
            continue
        real, generated = association(reference, a, b, features), association(synthetic, a, b, features)
        method = 'pearson' if types == ['continuous', 'continuous'] else 'cramers_v' if types == ['categorical', 'categorical'] else 'correlation_ratio'
        associations.append({'feature_a': a, 'feature_b': b, 'method': method,
                             'real': real, 'synthetic': generated,
                             'n_real_pairwise_observed':int(reference[[a,b]].replace([np.inf,-np.inf],np.nan).notna().all(axis=1).sum()),
                             'n_synthetic_pairwise_observed':int(synthetic[[a,b]].replace([np.inf,-np.inf],np.nan).notna().all(axis=1).sum()),
                             'absolute_difference': abs(real - generated) if real is not None and generated is not None else None})
    bad_categories = {c: int((synthetic[c].notna() & ~synthetic[c].isin(train[c].dropna().astype(str).unique())).sum())
                      for c, kind in features.items() if kind == 'categorical'}
    plausibility = {'nonfinite_continuous': int(sum(np.isinf(synthetic[c].to_numpy(dtype=float)).sum() for c, kind in features.items() if kind == 'continuous')),
                    'nonfinite_continuous_definition': 'Infinite continuous predictions; missing values are reported separately.',
                    'invalid_category_counts': bad_categories}
    # Original clinical diagnostics remain available when those variables exist.
    if 'length_of_stay_days' in features:
        plausibility['negative_length_of_stay'] = int((synthetic['length_of_stay_days'] < 0).sum())
    if 'age_at_admission' in features:
        plausibility['age_outside_0_120'] = int(((synthetic['age_at_admission'] < 0) | (synthetic['age_at_admission'] > 120)).sum())
        plausibility['age_check_caveat'] = '0..120 is a broad diagnostic range, not an exact-age validity criterion for deidentified data.'
    differences = [a for a in associations if a['absolute_difference'] is not None]
    neighbors = nearest_neighbors(synthetic, reference, train, features)
    neighbors['reference_partition'] = reference_name
    return {'reference_partition':reference_name, 'representation':'training-fitted grouped categories' if grouping else 'original categories',
            'association_summary':{'mean_absolute_discrepancy':float(np.mean([a['absolute_difference'] for a in differences])) if differences else None,
                'n_comparable_pairs':len(differences), 'largest_discrepancies':sorted(differences,key=lambda a:a['absolute_difference'],reverse=True)[:5],
                'definition':'Absolute difference of same-type associations, using pairwise complete data. Pearson signed [-1,1]; uncorrected Cramers V and correlation ratio eta [0,1]. The mean mixes these scales; high-cardinality V/eta may be upward biased in tiny samples.'},
            'n_reference': len(reference), 'n_synthetic': len(synthetic), 'continuous': continuous,
            'categorical': categorical, 'associations': associations, 'plausibility': plausibility,
            'nearest_neighbors': neighbors, 'limitations': metadata.get('limitations', LIMITATIONS)}
