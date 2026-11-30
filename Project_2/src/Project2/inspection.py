"""Deterministic aggregate inspections and readable Phase 1 reports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .bloodmnist import CLASS_NAMES, load_bloodmnist
from .io_utils import file_hash, save_json


def inspect_tabular(frame, metadata):
    features = {}
    for column in frame:
        series = frame[column]
        values = {'type': metadata['feature_types'][column], 'missing_count': int(series.isna().sum()),
                  'missing_fraction': float(series.isna().mean()), 'observed_count': int(series.notna().sum())}
        if values['type'] == 'continuous':
            values['statistics'] = {str(k): float(v) if pd.notna(v) else None
                                    for k, v in series.describe().items()}
            values['infinite_count'] = int(np.isinf(series.to_numpy(dtype=float)).sum())
        else:
            values['frequencies'] = {str(k): int(v) for k, v in series.value_counts().items()}
            values['n_categories'] = len(values['frequencies'])
            values['categories_with_count_below_3'] = sum(n < 3 for n in values['frequencies'].values())
        features[column] = values
    return {'dataset': 'mimic', 'modality': 'mixed_tabular', 'n_samples': len(frame),
            'n_features': len(frame.columns), 'missing_cells': int(frame.isna().sum().sum()),
            'features': features,
            'missingness_patterns': {str(k): int(v) for k,v in frame.isna().apply(
                lambda row: ', '.join(row.index[row]) or 'fully observed',axis=1).value_counts().items()},
            'data_quality': metadata['data_quality'],
            'small_sample_warning': len(frame) < 500, 'limitations': metadata['limitations']}


def inspect_images(path):
    splits = {}
    for split in ('train', 'val', 'test'):
        images, labels = load_bloodmnist(path, split=split)
        counts = np.bincount(labels.astype(int), minlength=8)
        splits[split] = {'n_samples': len(images), 'shape': list(images.shape), 'dtype': str(images.dtype),
                         'pixel_min': int(images.min()), 'pixel_max': int(images.max()),
                         'pixel_mean': float(images.mean()), 'pixel_std': float(images.std()),
                         'class_counts': {f'{i}: {CLASS_NAMES[i]}': int(n) for i, n in enumerate(counts)}}
    return {'dataset': 'bloodmnist', 'modality': 'rgb_image', 'source': str(path),
            'source_sha256': file_hash(path), 'splits': splits,
            'evaluation_policy': 'Fit on train; tune on val; reserve test for final evaluation. Inspection is descriptive; no learned transforms or split mixing.',
            'tensor_layout': 'NCHW float32; VAE [0,1], GAN [-1,1]',
            'labels_policy': 'Labels retained for diagnostics; excluded from unconditional model inputs.'}


def write_tabular_report(frame, summary, metadata, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'inspection.json', summary)
    missing = pd.DataFrame([{'feature': c, 'type': s['type'], 'missing_count': s['missing_count'],
                             'missing_fraction': s['missing_fraction']} for c, s in summary['features'].items()])
    missing.to_csv(directory / 'missingness.csv', index=False)
    lines = ['# MIMIC-IV demo v2.2: dataset inspection', '',
             f"{len(frame)} patients; {len(frame.columns)} modeling features; {summary['missing_cells']} missing cells.", '',
             metadata['selection'], '', metadata['age_caveat'], '',
             '| Feature | Type | Missing | Missing fraction |', '| --- | --- | ---: | ---: |']
    for c, s in summary['features'].items():
        lines.append(f"| {c} | {s['type']} | {s['missing_count']} | {s['missing_fraction']:.1%} |")
        if s['type'] == 'continuous':
            pd.Series(s['statistics']).to_csv(directory / f'{c}_statistics.csv', header=['value'])
        else:
            pd.Series(s['frequencies'], dtype=int).to_csv(directory / f'{c}_frequencies.csv', header=['count'])
    lines += ['', '## Continuous features', '',
              '| Feature | Mean | SD | Min | Median | Max |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for c, s in summary['features'].items():
        if s['type'] == 'continuous':
            stats = s['statistics']
            values = ['NA' if stats[k] is None else f'{stats[k]:.3f}'
                      for k in ['mean', 'std', 'min', '50%', 'max']]
            lines.append('| ' + c + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '## Data quality', '', '```json', json.dumps(summary['data_quality'], indent=2), '```',
              '', '## Interpretation', '', *metadata['limitations'], '',
              'See the distribution figure, per-feature CSV tables and inspection.json. No encoding, scaling or imputation has been fitted.',
              '', '![Feature distributions](distributions.png)']
    (directory / 'summary.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n_rows = (len(summary['features']) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, n_rows * 4.25), squeeze=False)
    for ax, (column, s) in zip(axes.flat, summary['features'].items()):
        if s['type'] == 'continuous':
            ax.hist(frame[column].dropna(), bins=15)
        else:
            frame[column].value_counts().plot.bar(ax=ax)
            ax.tick_params(axis='x', labelsize=7)
        ax.set_title(column)
    for ax in list(axes.flat)[len(summary['features']):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(directory / 'distributions.png', dpi=130)
    plt.close(fig)


def write_image_report(summary, path, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / 'inspection.json', summary)
    lines = ['# BloodMNIST: dataset inspection', '',
             '| Split | Images | Shape | Pixel range |', '| --- | ---: | --- | --- |']
    for split, s in summary['splits'].items():
        lines.append(f"| {split} | {s['n_samples']} | {s['shape']} | {s['pixel_min']}–{s['pixel_max']} |")
    lines += ['', summary['evaluation_policy'], '', summary['tensor_layout'], '', summary['labels_policy'],
              '', '## Class counts', '', '| Class | Train | Validation | Test |', '| --- | ---: | ---: | ---: |']
    for label in summary['splits']['train']['class_counts']:
        counts = [summary['splits'][s]['class_counts'][label] for s in ('train', 'val', 'test')]
        lines.append(f'| {label} | {counts[0]} | {counts[1]} | {counts[2]} |')
    lines += ['', '![Training examples](training_examples.png)', '', 'Examples are taken only from the training partition.']
    (directory / 'summary.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images, labels = load_bloodmnist(path, split='train')
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i, ax in enumerate(axes.flat):
        matching = np.flatnonzero(labels == i)
        if len(matching):
            ax.imshow(images[matching[0]])
        ax.set_title(CLASS_NAMES[i], fontsize=9)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(directory / 'training_examples.png', dpi=130)
    plt.close(fig)
