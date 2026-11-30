"""Shared cheap diagnostics; low-resolution descriptors are not perceptual metrics."""
import numpy as np
import torch
from torch.nn import functional as F

LIMITATIONS = [
    'Small subsets and short budgets can verify mechanics while leaving biomedical image quality unestablished.',
    '7x7 pooled RGB descriptors and pixel MSE are inexpensive handcrafted diagnostics, not FID or validated perceptual/clinical metrics.',
    'Distribution/diversity estimates are unstable with small subsets and can miss artifacts or subtle mode collapse.',
    'Nearest-neighbor comparisons do not establish a formal privacy guarantee or rule out memorization.',
    'No downstream clinical utility or class-conditional generation has been validated.',
]


def unit_images(array):
    tensor = torch.as_tensor(array)
    if tensor.ndim != 4:
        raise ValueError('Images require a batch dimension.')
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(0, 3, 1, 2)
    if tensor.shape[1:] != (3, 28, 28):
        raise ValueError('Expected 28x28 RGB images.')
    return tensor.float() / 255 if tensor.dtype == torch.uint8 else tensor.float()


def pooled_features(images):
    return F.avg_pool2d(unit_images(images), 4).flatten(1).detach().cpu().numpy()


def squared_distances(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.maximum((a*a).sum(1)[:, None] + (b*b).sum(1)[None, :] - 2*a@b.T, 0) / a.shape[1]


def evaluate_images(generated, reference, train, *, pairs=64, seed=42):
    fake = unit_images(generated)
    real = unit_images(reference)
    training = unit_images(train)
    if not torch.isfinite(fake).all() or fake.min() < 0 or fake.max() > 1:
        raise ValueError('Generated images must be finite in [0,1].')
    f, r, t = (pooled_features(a) for a in (fake, real, training))
    distances = squared_distances(f, r)
    rng = np.random.default_rng(seed)
    def diversity(features):
        if len(features) < 2:
            return None
        a = rng.integers(0, len(features), pairs)
        b = (a + rng.integers(1, len(features), pairs)) % len(features)
        return float(np.mean(np.sqrt(((features[a] - features[b])**2).mean(1))))
    fake_div, real_div = diversity(f), diversity(r)
    train_dist = squared_distances(t, t)
    np.fill_diagonal(train_dist, np.inf)
    threshold = float(np.quantile(np.sqrt(train_dist.min(1)), .05))
    nearest = np.sqrt(squared_distances(f, t).min(1))
    # Pixel-space diagnostics bound memory by evaluating generated batches.
    pixel_train = training.flatten(1).numpy()
    pixel_fake = fake.flatten(1).numpy()
    pixel_nearest, pixel_indices = [], []
    for block in np.array_split(pixel_fake, max(1, (len(fake) + 63) // 64)):
        d = squared_distances(block, pixel_train)
        pixel_nearest.extend(np.sqrt(d.min(1)).tolist())
        pixel_indices.extend(d.argmin(1).tolist())
    warnings = []
    ratio = fake_div / real_div if real_div and real_div > 0 else None
    if ratio is not None and ratio < .1:
        warnings.append('Possible mode collapse/low diversity: generated pooled diversity below 10% of reference. This threshold is heuristic.')
    if len(np.unique(pixel_fake, axis=0)) < len(fake) / 2:
        warnings.append('More than half of generated image arrays are duplicates.')
    channels = {}
    for i, channel in enumerate(['red', 'green', 'blue']):
        edges = torch.linspace(0, 1, 17)
        a, b = fake[:, i].flatten(), real[:, i].flatten()
        fa = torch.histc(a, bins=16, min=0, max=1) / a.numel()
        rb = torch.histc(b, bins=16, min=0, max=1) / b.numel()
        channels[channel] = {'real_mean': float(b.mean()), 'synthetic_mean': float(a.mean()),
            'real_std': float(b.std(unbiased=False)), 'synthetic_std': float(a.std(unbiased=False)),
            'histogram_edges': edges.tolist(), 'real_histogram': rb.tolist(),
            'synthetic_histogram': fa.tolist(), 'histogram_total_variation': float(.5*(fa-rb).abs().sum())}
    return {'per_channel_pixels': channels, 'n_reference': len(real), 'n_generated': len(fake),
            'pixels': {'real_mean': float(real.mean()), 'synthetic_mean': float(fake.mean()),
                'real_std': float(real.std()), 'synthetic_std': float(fake.std()),
                'synthetic_min': float(fake.min()), 'synthetic_max': float(fake.max())},
            'features': {'definition': 'Fixed 4x4 average pooling to 7x7x3 RGB, flattened, no fitted/pretrained representation.',
                'mean_rmse': float(np.sqrt(np.mean((f.mean(0) - r.mean(0))**2))),
                'std_rmse': float(np.sqrt(np.mean((f.std(0) - r.std(0))**2))),
                'symmetric_nearest_rmse': float((np.sqrt(distances.min(1)).mean() + np.sqrt(distances.min(0)).mean()) / 2),
                'real_diversity_rmse': real_div, 'synthetic_diversity_rmse': fake_div,
                'diversity_ratio': ratio, 'diversity_pairs': pairs},
            'nearest_neighbors': {'reference': 'training subset', 'pooled_min_rmse': float(nearest.min()),
                'pooled_close_threshold': threshold, 'pooled_close_matches': int((nearest <= threshold).sum()),
                'pixel_min_rmse': float(min(pixel_nearest)), 'pixel_mean_rmse': float(np.mean(pixel_nearest)),
                'exact_pixel_matches': int(sum(d <= 1e-6 for d in pixel_nearest)),
                'sample_training_indices': pixel_indices[:8]},
            'warnings': warnings, 'limitations': LIMITATIONS}
