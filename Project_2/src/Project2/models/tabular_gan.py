"""Mixed-type MLP GAN with categorical Gumbel heads and explicit missingness heads.

This is a local mixed-tabular baseline, not the CTGAN algorithm: it does not use
mode-specific mixture normalization, conditional training-by-sampling, or packing.
The differentiable categorical estimator follows Jang et al. (2016),
https://arxiv.org/abs/1611.01144 . No image layers or image losses are used.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .tabular_vae import mlp


def categorical_sample(logits, temperature, generator=None):
    uniform = torch.rand(logits.shape, device=logits.device, dtype=logits.dtype, generator=generator).clamp(1e-6, 1-1e-6)
    soft = ((logits - (-uniform.log()).log()) / temperature).softmax(-1)
    hard = F.one_hot(soft.argmax(-1), logits.shape[-1]).to(soft.dtype)
    return hard - soft.detach() + soft


class MixedTabularGenerator(nn.Module):
    def __init__(self, n_continuous, category_sizes, latent_dim, hidden_dims, dropout=0.):
        super().__init__()
        self.latent_dim, self.n_continuous = latent_dim, n_continuous
        self.body = mlp(latent_dim, hidden_dims, dropout)
        self.continuous = nn.Linear(hidden_dims[-1], n_continuous)
        self.categories = nn.ModuleList(nn.Linear(hidden_dims[-1], size) for size in category_sizes)
        self.observed = nn.Linear(hidden_dims[-1], n_continuous+len(category_sizes))

    def forward(self, noise, *, temperature=0.7, generator=None, logit_temperature=1.):
        hidden = self.body(noise)
        values = self.continuous(hidden)
        cats = [categorical_sample(head(hidden)/logit_temperature, temperature, generator) for head in self.categories]
        mask_logits = self.observed(hidden)
        masks = categorical_sample(torch.stack([torch.zeros_like(mask_logits),mask_logits],-1),temperature,generator)[...,1]
        # Same feature layout as MixedPreprocessor.inputs, including observed masks.
        inputs = torch.cat([values*masks[:,:self.n_continuous],
            *[head*masks[:,self.n_continuous+i:self.n_continuous+i+1] for i,head in enumerate(cats)], masks],1)
        return inputs, values, cats, masks


class MixedTabularDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout=0.):
        super().__init__()
        self.body = mlp(input_dim, list(reversed(hidden_dims)), dropout)
        self.output = nn.Linear(hidden_dims[0],1)

    def forward(self, inputs):
        return self.output(self.body(inputs)).squeeze(-1)


def discriminator_loss(real_logits, fake_logits):
    return (F.binary_cross_entropy_with_logits(real_logits,torch.ones_like(real_logits)) +
            F.binary_cross_entropy_with_logits(fake_logits,torch.zeros_like(fake_logits))) / 2


def generator_loss(fake_logits, fake, real, moment_weight):
    adversarial = F.binary_cross_entropy_with_logits(fake_logits,torch.ones_like(fake_logits))
    moments = (fake.mean(0)-real.mean(0)).square().mean() + (fake.std(0,unbiased=False)-real.std(0,unbiased=False)).square().mean()
    return adversarial + moment_weight*moments, adversarial, moments


def descriptor_score(fake, reference):
    """Fixed-noise checkpoint diagnostic; lower is better, not perceptual utility."""
    return torch.sqrt(((fake.mean(0)-reference.mean(0)).square().mean() +
                       (fake.std(0,unbiased=False)-reference.std(0,unbiased=False)).square().mean())/2)
