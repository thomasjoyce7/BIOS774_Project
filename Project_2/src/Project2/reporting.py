"""Deterministic numerical Markdown reports/plots adapted from Project 1."""
from pathlib import Path
import numpy as np
import pandas as pd


def plot_results(directory, synthetic, train, validation, test, metadata):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    figures = directory / 'figures'
    figures.mkdir(exist_ok=True)
    history = pd.read_csv(directory / 'training_history.csv')
    palette={'Train':'#1f77b4','Validation':'#ff7f0e','Synthetic':'#2ca02c','Test (final only)':'#d62728'}
    fig, ax = plt.subplots(figsize=(7, 4))
    is_gan = 'discriminator_loss' in history
    ax.plot(history.epoch, history.train_total, label='Generator loss' if is_gan else 'Train (sampled latent)', color=palette['Train'])
    if is_gan:
        ax.plot(history.epoch, history.discriminator_loss, label='Discriminator loss', color='#9467bd')
        validation_ax=ax.twinx()
        validation_ax.plot(history.epoch, history.validation_total, color='black', linestyle='--',label='Validation moment RMSE')
        validation_ax.set_ylabel('Validation encoded-moment RMSE (separate scale)')
        validation_ax.legend(loc='upper right',fontsize=7)
    else:
        ax.plot(history.epoch, history.validation_total, label='Validation (latent mean)', color=palette['Validation'])
    ax.set(xlabel='Epoch', ylabel='Adversarial loss' if is_gan else 'Balanced Gaussian/CE + weighted KL', title='Training diagnostics')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'training.png', dpi=140)
    plt.close(fig)
    files = ['training.png']
    for column, kind in metadata['feature_types'].items():
        fig, ax = plt.subplots(figsize=(10, 4))
        sets = [('Train', train), ('Validation', validation), ('Synthetic', synthetic)]
        if test is not None:
            sets.append(('Test (final only)', test))
        if kind == 'continuous':
            all_values = np.concatenate([f[column].dropna().to_numpy(dtype=float) for _, f in sets])
            bins = np.histogram_bin_edges(all_values, bins=15)
            for label, frame in sets:
                ax.hist(frame[column].dropna(), bins=bins, histtype='step', density=True, label=label, color=palette[label])
            ax.set_ylabel('Density among observed values')
        else:
            frequencies = pd.DataFrame({label: f[column].dropna().astype(str).value_counts(normalize=True) for label, f in sets}).fillna(0)
            # Show every category, with horizontal wrapped labels and height scaled
            # to cardinality; plotting never silently groups or drops rare labels.
            import textwrap
            frequencies = frequencies.sort_values('Train',ascending=False,kind='stable')
            fig.set_size_inches(11, max(4, .48*len(frequencies)+1.8))
            frequencies.index = ['\n'.join(textwrap.wrap(str(v),width=34)) for v in frequencies.index]
            frequencies.iloc[::-1].plot.barh(ax=ax, color=[palette[label] for label in frequencies.columns])
            ax.set_xlabel('Proportion among observed values')
            ax.set_ylabel('')
            ax.tick_params(axis='y', labelsize=8)
        ax.set_title(column.replace('_',' ').capitalize())
        ax.legend(fontsize=7)
        fig.tight_layout()
        name = f'{column}.png'
        fig.savefig(figures / name, dpi=130, bbox_inches='tight')
        plt.close(fig)
        files.append(name)
    return files


def write_report(directory, *, summary, plan, metrics, diagnostics, attempts, reviews,
                 retained, planning, warnings, mode, split_counts, report_name, files):
    from .narrative_reporting import write_narrative_report
    directory = Path(directory)
    write_narrative_report(directory, plan, metrics, diagnostics, attempts, reviews,
        planning, warnings, report_name, mode, files,
        'MIMIC-IV demo synthetic patient generation; patient-level splits and training-only preprocessing.',
        summary=summary, split_counts=split_counts, retained=retained)
    # Flat machine-readable summary tables supplement JSON and plots.
    rows = [{'reference': name, **a} for name, result in metrics.items() for a in result['associations']]
    pd.DataFrame(rows).to_csv(directory / 'associations.csv', index=False)
    category_rows = []
    for name, result in metrics.items():
        for column, data in result['categorical'].items():
            for category in sorted(set(data['real_frequencies']) | set(data['synthetic_frequencies'])):
                category_rows.append({'reference': name, 'feature': column, 'category': category,
                    'real_frequency': data['real_frequencies'].get(category, 0),
                    'synthetic_frequency': data['synthetic_frequencies'].get(category, 0),
                    'real_count':data.get('real_counts',{}).get(category),
                    'synthetic_count':data.get('synthetic_counts',{}).get(category),
                    'rare_categories_combined':data.get('rare_categories_combined',0)})
    pd.DataFrame(category_rows).to_csv(directory / 'category_frequencies.csv', index=False)
