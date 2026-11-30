"""BloodMNIST presentation from recorded metadata/metrics; no evaluation or models."""
from .report_presentation import table, fmt


def pair(real, synthetic):
    return f'{fmt(real)} / {fmt(synthetic)}'


def dataset_tables(inspection, split=None):
    shape=inspection.get('image_shape')
    counts=inspection.get('train_class_counts') or {}
    rows=[('Image dimensions / channels', ' × '.join(map(str,shape)) if shape else 'Not recorded'),
          ('Training images inspected',inspection.get('n_samples'))]
    if split and 'train_reference_subset_positions' in split:
        rows.append(('Training-reference images for neighbor checks',len(split['train_reference_subset_positions'])))
    if counts:
        rows.append(('Training class counts (class ID: count)', ', '.join(f'{key}: {value}' for key,value in counts.items())))
        rows.append(('Training class imbalance',f'Class counts ranged from {min(counts.values())} to {max(counts.values())}; labels described training composition only.'))
    else:
        rows.append(('Training class composition','Not recorded'))
    return table(['Dataset characteristic','Recorded value'],rows)+['',
        'Training labels described the input composition; unconditional generation did not establish class-specific synthetic coverage.', '']


def planner_details(initial):
    summary=initial.get('decision_summary') or {}
    fields=[('Dataset evidence','dataset_evidence'),('Evaluation rationale','evaluation_rationale'),
            ('Intended use (proposal)','intended_use'),('Unsuitable uses (Planner)','unsuitable_uses')]
    rows=[(label,summary[key]) for label,key in fields if summary.get(key)]
    if rows:
        return table(['Planner assessment','Recorded explanation'],rows)+['']
    return ['The historical plan did not record a structured decision summary. Its explicit rationale and proposed use are preserved; missing explanations are not inferred.', '',
        'Planner-proposed use: '+initial.get('downstream_use','Not recorded'), '']


def configuration_tables(plan):
    training=plan.get('training',{}); architecture=plan.get('architecture',{})
    preprocessing=plan.get('preprocessing',{})
    rows=[('Retained model',plan.get('model')),('Normalization',str(preprocessing.get('normalization','Not recorded')).replace('_',' ')),
        ('Latent dimension',architecture.get('latent_dim')),('Capacity (base channels)',architecture.get('base_channels')),
        ('Learning rate',training.get('learning_rate')),('Batch size',training.get('batch_size')),
        ('Weight decay',training.get('weight_decay')),('Early stopping patience (epochs)',training.get('patience')),
        ('Epoch cap',training.get('max_epochs')),('Time cap per attempt (seconds)',training.get('max_seconds')),
        ('Requested generated images',plan.get('generation',{}).get('n_samples'))]
    if plan.get('model')=='conv_vae':
        rows.append(('KL weight',training.get('kl_weight')))
    else:
        rows.extend((label,training.get(key)) for label,key in [
            ('Discriminator learning rate','discriminator_learning_rate'),('Adam beta1','beta1'),('Real-label smoothing','label_smoothing')])
    return table(['Retained setting','Value'],rows)+['']


def metric_tables(metrics):
    """Display existing validation/test values only; optional fields remain unavailable."""
    references=[(name,metrics[name]) for name in ('validation','test') if name in metrics]
    if not references:
        return ['Image evaluation metrics were not recorded for validation or test.', '']
    lines=table(['Reference','Evaluated real images','Generated images'],[(name,r.get('n_reference'),r.get('n_generated')) for name,r in references])+['', '### Pixel and color fidelity', '',
        'Pixel intensities used the unit interval. R / S denotes real reference / synthetic. Overall SD used the sample definition; per-channel SD used the population definition. Histogram TV compared 16 equal-width bins on [0, 1]; lower values indicate closer marginal color distributions.', '']
    lines+=table(['Reference','Mean R / S','SD R / S','Synthetic min','Synthetic max'],[
        (name,pair(r.get('pixels',{}).get('real_mean'),r.get('pixels',{}).get('synthetic_mean')),
         pair(r.get('pixels',{}).get('real_std'),r.get('pixels',{}).get('synthetic_std')),
         r.get('pixels',{}).get('synthetic_min'),r.get('pixels',{}).get('synthetic_max')) for name,r in references])
    if any(r.get('per_channel_pixels') for _,r in references):
        lines+=['']+table(['Reference','Channel','Mean R / S','SD R / S','Histogram TV'],[
            (name,channel,pair(item.get('real_mean'),item.get('synthetic_mean')),pair(item.get('real_std'),item.get('synthetic_std')),item.get('histogram_total_variation'))
            for name,r in references for channel,item in r.get('per_channel_pixels',{}).items()])+['']
    else:
        lines+=['', 'Per-channel statistics were not recorded.', '']
    lines+=['### Spatial feature fidelity', '',
        'Fixed 4 × 4 average pooling produced 7 × 7 × 3 RGB descriptors. Mean RMSE and SD RMSE compare coordinate-wise feature means and population SDs. Symmetric nearest RMSE averages the two directional mean nearest distances between synthetic and reference descriptors. Lower is closer on these descriptive scales; these are not pretrained, perceptual or clinical quality measures.', '']
    lines+=table(['Reference','Pooled mean RMSE','Pooled SD RMSE','Symmetric nearest RMSE'],[
        (name,*[r.get('features',{}).get(k) for k in ('mean_rmse','std_rmse','symmetric_nearest_rmse')]) for name,r in references])+['']
    lines+=['### Diversity', '',
        'Diversity is the average pooled-feature RMSE across sampled distinct-index image pairs. The ratio is synthetic diversity divided by real-reference diversity; near 1 indicates similar spread on this descriptor, not equivalent morphology or class coverage. Ratios below 1 indicate reduced spread. Pair count is the Monte Carlo budget, not the number of distinct image pairs guaranteed to be sampled.', '']
    lines+=table(['Reference','Real diversity RMSE','Synthetic diversity RMSE','Diversity ratio','Sampled pairs'],[
        (name,*[r.get('features',{}).get(k) for k in ('real_diversity_rmse','synthetic_diversity_rmse','diversity_ratio','diversity_pairs')]) for name,r in references])+['']
    lines+=['### Memorization screening', '',
        'Neighbors were searched in a bounded training-reference subset, not the validation/test reference. Pixel RMSE averages squared differences over all RGB pixels before taking the square root; pooled RMSE uses the 7 × 7 × 3 descriptors. Close pooled matches used the fifth percentile of training-reference leave-one-out nearest RMSE. Exact pixel matches used RMSE ≤ 1e-6; this is a numerical tolerance, not proof of identical source records. Counts are numbers of generated images, rather than percentages. Neighbor rows repeat when the same generated samples and training reference are used. These checks do not establish privacy or rule out memorization.', '']
    lines+=table(['Reference','Pooled minimum RMSE','Close threshold','Close count'],[
        (name,*[r.get('nearest_neighbors',{}).get(k) for k in ('pooled_min_rmse','pooled_close_threshold','pooled_close_matches')]) for name,r in references])+['']
    lines+=table(['Reference','Pixel minimum RMSE','Pixel mean nearest RMSE','Exact count'],[
        (name,*[r.get('nearest_neighbors',{}).get(k) for k in ('pixel_min_rmse','pixel_mean_rmse','exact_pixel_matches')]) for name,r in references])+['']
    warnings=list(dict.fromkeys(w for _,r in references for w in r.get('warnings',[])))
    if warnings:
        lines+=['Recorded evaluation warnings: '+' '.join(warnings), '']
    lines+=['NA means unavailable in the saved artifact; no value was inferred. Validation and held-out test rows are separate; test results followed final model selection.', '']
    return lines
