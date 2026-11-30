"""Compact mixed-likelihood VAE. Conditional imputation uses the denoising execution/inference tools."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def mlp(input_dim, widths, dropout):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(dropout)])
        input_dim = width
    return nn.Sequential(*layers)


class TabularVAE(nn.Module):
    def __init__(self, input_dim, n_continuous, category_sizes, latent_dim, hidden_dims, dropout=0.0):
        super().__init__()
        self.encoder = mlp(input_dim, hidden_dims, dropout)
        self.latent_mean = nn.Linear(hidden_dims[-1], latent_dim)
        self.latent_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        self.decoder = mlp(latent_dim, list(reversed(hidden_dims)), dropout)
        self.continuous_head = nn.Linear(hidden_dims[0], n_continuous)
        # Feature-wise Gaussian residual variances in standardized coordinates.
        self.continuous_logvar = nn.Parameter(torch.zeros(n_continuous))
        self.category_heads = nn.ModuleList([nn.Linear(hidden_dims[0], k) for k in category_sizes])
        self.latent_dim = latent_dim

    def decode(self, z):
        hidden = self.decoder(z)
        return self.continuous_head(hidden), self.continuous_logvar.clamp(-4, 3), [head(hidden) for head in self.category_heads]

    def forward(self, inputs, *, sample=True):
        hidden = self.encoder(inputs)
        mean = self.latent_mean(hidden)
        logvar = self.latent_logvar(hidden).clamp(-10, 6)
        z = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if sample else mean
        return (*self.decode(z), mean, logvar)


def reconstruction_loss(outputs, continuous, continuous_mask, categorical, categorical_mask, kl_weight):
    """Average each feature over observed entries, then features; KL per latent axis.

    Continuous Gaussian NLL and each categorical CE receive equal feature weight.
    No missing/unknown entry contributes. This balanced objective is a regularized
    composite likelihood, not the unnormalized dataset ELBO.
    """
    predicted, log_noise, logits, mean, logvar = outputs
    gaussian = 0.5 * (math.log(2 * math.pi) + log_noise + (continuous - predicted).square() * (-log_noise).exp())
    terms = []
    for i in range(continuous.shape[1]):
        mask = continuous_mask[:, i]
        if mask.sum() > 0:
            terms.append((gaussian[:, i] * mask).sum() / mask.sum())
    for i, head in enumerate(logits):
        mask = categorical_mask[:, i]
        if mask.sum() > 0:
            ce = F.cross_entropy(head, categorical[:, i], reduction='none')
            terms.append((ce * mask).sum() / mask.sum())
    reconstruction = torch.stack(terms).mean() if terms else predicted.sum() * 0
    kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).mean()
    return {'total': reconstruction + kl_weight * kl, 'reconstruction': reconstruction, 'kl': kl}
