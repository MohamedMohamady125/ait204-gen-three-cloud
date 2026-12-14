"""Model definitions shared by training and serving.

The VAE is a small convolutional encoder/decoder. The DDPM follows the
annotated-diffusion reference (Hugging Face, "The Annotated Diffusion
Model"): sinusoidal time embeddings, a compact ResNet-style UNet that
predicts the added noise, a linear beta schedule, and the standard DDPM
ancestral sampler, plus a strided variant so the demo can trade
denoising steps for speed at request time.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 28  # MNIST
T_TRAIN = 200  # diffusion timesteps used at training


# --------------------------------------------------------------------- VAE
class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),   # 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 7x7
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 64 * 7 * 7)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),   # 28x28
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = self.fc_dec(z).view(-1, 64, 7, 7)
        return torch.sigmoid(self.dec(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar):
    """Negative ELBO: BCE reconstruction + analytic KL(q(z|x) || N(0,I)).
    Returned per-batch (sum), so divide by batch size for per-image ELBO."""
    bce = F.binary_cross_entropy(recon, x, reduction="sum")
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return bce + kld, bce, kld


# -------------------------------------------------------------------- DDPM
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.mlp = nn.Linear(time_dim, out_ch)
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_ch), nn.SiLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_ch), nn.SiLU(), nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.block1(x)
        h = h + self.mlp(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.skip(x)


class UNet(nn.Module):
    """Compact annotated-diffusion-style UNet for 28x28 grayscale.
    Channel plan 32 -> 64 -> 128 with two resolutions of down/up sampling."""

    def __init__(self, base: int = 32, time_dim: int = 128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim))
        self.stem = nn.Conv2d(1, base, 3, padding=1)
        self.down1 = ResBlock(base, base, time_dim)
        self.pool1 = nn.Conv2d(base, base, 3, stride=2, padding=1)       # 14
        self.down2 = ResBlock(base, base * 2, time_dim)
        self.pool2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)  # 7
        self.mid = ResBlock(base * 2, base * 4, time_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, stride=2, padding=1)  # 14
        self.upb2 = ResBlock(base * 4, base * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)      # 28
        self.upb1 = ResBlock(base * 2, base, time_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(),
                                 nn.Conv2d(base, 1, 3, padding=1))

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        x0 = self.stem(x)
        d1 = self.down1(x0, t_emb)
        d2 = self.down2(self.pool1(d1), t_emb)
        m = self.mid(self.pool2(d2), t_emb)
        u2 = self.upb2(torch.cat([self.up2(m), d2], dim=1), t_emb)
        u1 = self.upb1(torch.cat([self.up1(u2), d1], dim=1), t_emb)
        return self.out(u1)


class Diffusion:
    """Linear-beta DDPM forward/reverse processes (Ho et al., 2020)."""

    def __init__(self, timesteps: int = T_TRAIN, device: str = "cpu"):
        self.timesteps = timesteps
        self.device = device
        self.betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, noise):
        """Forward: x_t = sqrt(a_bar_t) x0 + sqrt(1 - a_bar_t) eps."""
        a_bar = self.alphas_cumprod[t][:, None, None, None]
        return a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, n: int, steps: int | None = None,
               generator: torch.Generator | None = None,
               trajectory_every: int | None = None):
        """Ancestral sampling. `steps` < timesteps uses a strided subsequence
        of the training schedule (DDPM posterior on the subsequence), the
        standard quality-for-speed trade the UI slider exposes.
        Returns (x0 batch in [0,1], trajectory list of batches or None)."""
        steps = steps or self.timesteps
        ts = torch.linspace(self.timesteps - 1, 0, steps, device=self.device).long()
        x = torch.randn(n, 1, IMG, IMG, device=self.device, generator=generator)
        trajectory = [] if trajectory_every else None
        for i, t in enumerate(ts):
            t_batch = torch.full((n,), int(t), device=self.device, dtype=torch.long)
            eps = model(x, t_batch)
            a_bar_t = self.alphas_cumprod[t]
            a_bar_prev = self.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) \
                else torch.tensor(1.0, device=self.device)
            # Predicted x0, clipped for stability, then DDPM posterior mean.
            x0_hat = ((x - (1 - a_bar_t).sqrt() * eps) / a_bar_t.sqrt()).clamp(-1, 1)
            beta_tilde = (1 - a_bar_prev) / (1 - a_bar_t) * (1 - a_bar_t / a_bar_prev)
            mean = (a_bar_prev.sqrt() * (1 - a_bar_t / a_bar_prev) / (1 - a_bar_t)) * x0_hat \
                + ((a_bar_t / a_bar_prev).sqrt() * (1 - a_bar_prev) / (1 - a_bar_t)) * x
            if i + 1 < len(ts):
                noise = torch.randn(x.shape, device=self.device, generator=generator)
                x = mean + beta_tilde.clamp(min=0).sqrt() * noise
            else:
                x = mean
            if trajectory is not None and (i % trajectory_every == 0 or i == len(ts) - 1):
                trajectory.append(((x0_hat + 1) / 2).clamp(0, 1).cpu())
        return ((x + 1) / 2).clamp(0, 1), trajectory
