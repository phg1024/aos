"""Flow matching and diffusion over the landmark coordinates, from upstream/src/flow_matching.py and diffusion.py.

The objectives and samplers are the source's. Three things change:
- **Seeded noise.** Each sampler takes the starting noise (`noise`) and, for stochastic DDIM, a
  `generator`, so evaluation can draw them per item from a seed.
- **DDIM eta.** The source computed sigma_t = 0 whatever eta was. Now
  `sigma_t = eta * sqrt((1 - a_prev) / (1 - a_t)) * sqrt(1 - a_t / a_prev)` (Song et al., eq. 16), and
  `x_prev = sqrt(a_prev) x0 + sqrt(1 - a_prev - sigma_t^2) eps + sigma_t z`. eta = 0 is the source's
  deterministic update, bit for bit.
- **No silent device.** The device comes from the caller.

Unchanged and left to the agents:
- flow matching's time goes to the model as a long index, t * 1000;
- DDIM's last step goes to timestep 0, not to a_prev = 1.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class FlowMatchingProcess:
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device

    @staticmethod
    def time_index(t):
        return (t * 1000).long()

    def loss(self, x1, t, image_features):
        """Rectified flow: x_t = (1 - t) x0 + t x1, target velocity x1 - x0, x0 ~ N(0, I)."""
        b = x1.shape[0]
        x0 = torch.randn_like(x1)
        tv = t.view(b, 1, 1)
        xt = (1 - tv) * x0 + tv * x1
        return F.mse_loss(self.model(xt, self.time_index(t), image_features), x1 - x0)

    @torch.no_grad()
    def sample(self, image_features, shape, steps=25, noise=None):
        """Euler from noise (t = 0) to data (t = 1)."""
        x = torch.randn(shape, device=self.device) if noise is None else noise.to(self.device)
        dt = 1.0 / steps
        times = torch.linspace(0, 1.0, steps + 1).to(self.device)
        for i in range(steps):
            t = torch.full((shape[0],), times[i].item(), device=self.device)
            x = x + self.model(x, self.time_index(t), image_features) * dt
        return x


def extract(a, t, x_shape):
    return a.gather(-1, t).reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


class DiffusionProcess:
    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02, device="cpu"):
        self.model = model
        self.timesteps = timesteps
        self.device = device
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        noise = torch.randn_like(x_start) if noise is None else noise
        return (extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def p_losses(self, x_start, t, image_features, noise=None):
        noise = torch.randn_like(x_start) if noise is None else noise
        return F.mse_loss(self.model(self.q_sample(x_start, t, noise), t, image_features), noise)

    def ddim_times(self, ddim_steps):
        times = torch.linspace(0, self.timesteps - 1, steps=ddim_steps + 1).long().tolist()
        times = list(reversed(times))
        return list(zip(times[:-1], times[1:]))

    def sigma(self, a_t, a_prev, eta):
        return eta * torch.sqrt((1.0 - a_prev) / (1.0 - a_t)) * torch.sqrt(1.0 - a_t / a_prev)

    @torch.no_grad()
    def ddim_sample(self, image_features, shape, ddim_steps=50, eta=0.0, noise=None, generator=None):
        if eta < 0:
            raise ValueError("eta must be >= 0")
        b = shape[0]
        x = torch.randn(shape, device=self.device) if noise is None else noise.to(self.device)
        for t, t_prev in self.ddim_times(ddim_steps):
            x = self.p_sample_ddim(x, torch.full((b,), t, device=self.device, dtype=torch.long), t_prev,
                                   image_features, eta, generator)
        return x

    @torch.no_grad()
    def p_sample_ddim(self, x, t, t_prev_val, image_features, eta, generator=None):
        a_t = extract(self.alphas_cumprod, t, x.shape)
        if t_prev_val < 0:
            a_prev = torch.ones_like(a_t)
        else:
            a_prev = extract(self.alphas_cumprod, torch.full_like(t, t_prev_val), x.shape)
        eps = self.model(x, t, image_features)
        x0 = (x - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
        if eta == 0:
            # The source's update, unchanged.
            return torch.sqrt(a_prev) * x0 + torch.sqrt(1.0 - a_prev - 0.0 ** 2) * eps
        s = self.sigma(a_t, a_prev, eta)
        z = torch.randn(x.shape, generator=generator, device=generator.device if generator is not None else x.device)
        return torch.sqrt(a_prev) * x0 + torch.sqrt(torch.clamp(1.0 - a_prev - s ** 2, min=0.0)) * eps + s * z.to(x.device)


def build(cfg, num_keypoints: int, feature_dim: int, device):
    """(model, process) for cfg.model.name, as the source's train.py built them."""
    from . import models
    if cfg.model.name == "flow_matching":
        model = models.DiT(num_keypoints=num_keypoints, feature_dim=feature_dim).to(device)
        return model, FlowMatchingProcess(model, device=device)
    model = models.DiffusionTransformer(num_keypoints=num_keypoints, feature_dim=feature_dim).to(device)
    return model, DiffusionProcess(model, timesteps=cfg.model.timesteps, device=device)


def training_loss(cfg, process, keypoints, features, device):
    """One batch's loss, drawing t as the source did."""
    b = keypoints.shape[0]
    if cfg.model.name == "flow_matching":
        return process.loss(keypoints, torch.rand((b,), device=device), features)
    t = torch.randint(0, cfg.model.timesteps, (b,), device=device).long()
    return process.p_losses(keypoints, t, features)


def predict(cfg, process, features, shape, noise, generator=None):
    """Sampled landmarks in [-1, 1]: Euler for flow matching, DDIM for diffusion, as the source evaluated."""
    if cfg.model.name == "flow_matching":
        return process.sample(features, shape, steps=cfg.model.inference_steps, noise=noise)
    return process.ddim_sample(features, shape, ddim_steps=cfg.model.ddim_steps, eta=cfg.model.ddim_eta,
                               noise=noise, generator=generator)
