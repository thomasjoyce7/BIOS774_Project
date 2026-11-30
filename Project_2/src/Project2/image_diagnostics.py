"""Batched validation and small diagnostic grids; never consumes test images."""
import numpy as np
import torch
from .models.images import conv_vae_loss
from .image_evaluation import unit_images


def posterior_diagnostics(mean, logvar):
    """Unweighted KL per axis and population variance of posterior means."""
    kl = (-.5 * (1 + logvar - mean.square() - logvar.exp())).mean(0)
    variance = mean.var(0, unbiased=False)
    return {'kl_per_axis': kl.tolist(), 'mean_kl': float(kl.mean()),
            'posterior_mean_variance_per_axis': variance.tolist(),
            'active_axes_variance_gt_0_01': int((variance > .01).sum()),
            'possible_posterior_collapse': bool(kl.mean() < .001 or (variance <= .01).all()),
            'definition': 'Heuristic: mean KL <0.001 or all posterior-mean axis variances <=0.01; not a collapse diagnosis.'}


def validate_vae(model, validation, plan, device):
    model.eval()
    totals = np.zeros(3)
    means, logvars = [], []
    with torch.no_grad():
        for batch in validation.split(plan.training.batch_size):
            target = batch.to(device)
            output = model(target, sample=False)
            losses = conv_vae_loss(output, target, plan.training.kl_weight)
            totals += np.array([v.item() for v in losses]) * len(batch)
            means.append(output[1].cpu()); logvars.append(output[2].cpu())
    totals /= len(validation)
    return dict(zip(['total', 'reconstruction', 'kl'], totals.tolist())), posterior_diagnostics(torch.cat(means), torch.cat(logvars))


def paired_grid(first, second, path, labels=('Real validation', 'Reconstruction')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a, b = [unit_images(x).cpu().permute(0, 2, 3, 1).numpy() for x in (first, second)]
    n = min(8, len(a), len(b))
    path.parent.mkdir(parents=True, exist_ok=True)
    columns=min(4,n)
    pairs=(n+columns-1)//columns
    fig, axes = plt.subplots(2*pairs, columns, figsize=(2.3*columns, 4.6*pairs), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for i in range(n):
        row,column=divmod(i,columns)
        for j,values in enumerate((a,b)):
            axes[2*row+j,column].imshow(values[i])
            axes[2*row+j,column].set_title(f'{labels[j]} {i+1}', fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def save_prior_grid(images, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    values = unit_images(images).cpu().permute(0, 2, 3, 1).numpy()
    n = min(16, len(values))
    fig, axes = plt.subplots((n+3)//4, 4, figsize=(8, 2*((n+3)//4)), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n: ax.imshow(values[i])
        ax.axis('off')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
