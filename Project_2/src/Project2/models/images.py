"""Small convolutional 28x28 RGB generators; no pretrained networks."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvVAE(nn.Module):
    def __init__(self, latent_dim=8, base_channels=8):
        super().__init__()
        c = base_channels
        self.encoder = nn.Sequential(nn.Conv2d(3, c, 4, 2, 1), nn.ReLU(),
                                     nn.Conv2d(c, 2*c, 4, 2, 1), nn.ReLU(), nn.Flatten())
        self.mean = nn.Linear(2*c*7*7, latent_dim)
        self.logvar = nn.Linear(2*c*7*7, latent_dim)
        self.decoder_input = nn.Linear(latent_dim, 2*c*7*7)
        self.decoder = nn.Sequential(nn.ConvTranspose2d(2*c, c, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose2d(c, 3, 4, 2, 1), nn.Sigmoid())
        self.latent_dim, self.channels = latent_dim, c

    def decode(self, z):
        return self.decoder(self.decoder_input(z).reshape(-1, 2*self.channels, 7, 7))

    def forward(self, images, sample=True):
        hidden = self.encoder(images)
        mean, logvar = self.mean(hidden), self.logvar(hidden).clamp(-10, 6)
        z = mean + torch.randn_like(mean) * (0.5*logvar).exp() if sample else mean
        return self.decode(z), mean, logvar


def conv_vae_loss(output, target, kl_weight):
    reconstruction, mean, logvar = output
    mse = F.mse_loss(reconstruction, target)
    kl = -0.5*(1 + logvar - mean.square() - logvar.exp()).mean()
    return mse + kl_weight * kl, mse, kl


class Generator(nn.Module):
    def __init__(self, latent_dim=8, base_channels=8):
        super().__init__()
        c = base_channels
        self.input = nn.Linear(latent_dim, 2*c*7*7)
        self.decoder = nn.Sequential(nn.ConvTranspose2d(2*c, c, 4, 2, 1), nn.ReLU(),
                                     nn.ConvTranspose2d(c, 3, 4, 2, 1), nn.Tanh())
        self.latent_dim, self.channels = latent_dim, c

    def forward(self, z):
        return self.decoder(self.input(z).reshape(-1, 2*self.channels, 7, 7))


class Discriminator(nn.Module):
    def __init__(self, base_channels=8):
        super().__init__()
        c = base_channels
        self.network = nn.Sequential(nn.Conv2d(3, c, 4, 2, 1), nn.LeakyReLU(.2),
            nn.Conv2d(c, 2*c, 4, 2, 1), nn.LeakyReLU(.2), nn.Flatten(), nn.Linear(2*c*7*7, 1))

    def forward(self, images):
        return self.network(images).squeeze(-1)
