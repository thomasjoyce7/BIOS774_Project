"""Objective-specific figures and auditable reports for Phase 3 workflows."""
import pandas as pd


def training_plot(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = pd.read_csv(directory / 'training_history.csv')
    figures = directory / 'figures'
    figures.mkdir(exist_ok=True)
    # Separate reconstruction and KL, and adversarial losses from validation descriptor scores.
    objective = ('Validation pooled score', ['validation_total']) if 'discriminator_loss' in history else ('Objective', ['train_total', 'validation_total'])
    groups = [objective,
              ('Reconstruction', ['train_reconstruction', 'validation_reconstruction']),
              ('KL per latent axis', ['train_kl', 'validation_kl']),
              ('Adversarial losses', ['generator_loss', 'discriminator_loss'])]
    groups = [(label, cols) for label, cols in groups if any(c in history for c in cols)]
    fig, axes = plt.subplots(len(groups), 1, figsize=(8, 3*len(groups)), squeeze=False)
    for ax, (label, columns) in zip(axes.flat, groups):
        for column in columns:
            if column in history:
                ax.plot(history.epoch, history[column], label=column.replace('_',' '), marker='o', markersize=3,
                    color='#ff7f0e' if column.startswith('validation') else '#9467bd' if column=='discriminator_loss' else '#1f77b4')
        ax.set(xlabel='Epoch', ylabel=label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'training.png', dpi=130)
    plt.close(fig)
    return ['training.png']


def write_workflow_report(directory, plan, metrics, diagnostics, attempts, reviews,
                          planning, warnings, report_name, mode, files, overview):
    from .narrative_reporting import write_narrative_report
    write_narrative_report(directory, plan, metrics, diagnostics, attempts, reviews,
        planning, warnings, report_name, mode, files, overview)
