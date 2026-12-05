"""The frozen DINOv2 encoder, from upstream/src/feature_extractor.py.

Same model (facebook/dinov2-base), same ImageNet normalization, same output: the patch tokens after the
class token as a (B, C, G, G) map. Changed:
- it loads what the config names (a hub name in the offline cache, or a snapshot directory) and fails
  loudly; the source caught any error and silently loaded dinov2-base instead;
- it checks the token layout it assumes: one class token, no register tokens, a square grid;
- the unused image processor is gone (the source normalized by hand and never called it).
"""

from __future__ import annotations

import math

import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DinoEncoder(torch.nn.Module):
    def __init__(self, name_or_path: str, device):
        super().__init__()
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(name_or_path).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        regs = getattr(self.model.config, "num_register_tokens", 0) or 0
        if regs:
            raise ValueError(f"{name_or_path} has {regs} register tokens; the patch grid assumes none")
        self.dim = self.model.config.hidden_size
        self.register_buffer("mean", torch.tensor(MEAN, device=device).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD, device=device).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, images):
        """images: (B, 3, H, W) in [0, 1]. Returns (B, C, G, G)."""
        h = self.model(pixel_values=(images - self.mean) / self.std).last_hidden_state
        patches = h[:, 1:, :]
        b, n, d = patches.shape
        g = int(math.isqrt(n))
        if g * g != n:
            raise ValueError(f"{n} patch tokens do not form a square grid")
        return patches.permute(0, 2, 1).reshape(b, d, g, g)


class StubEncoder(torch.nn.Module):
    """For tests: a fixed random 14-pixel patch conv with DINOv2's output layout. No download."""

    def __init__(self, dim: int = 32, device="cpu", seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.device = device
        self.dim = dim
        with torch.random.fork_rng(devices=[]):  # its default init must not move the global RNG
            self.conv = torch.nn.Conv2d(3, dim, kernel_size=14, stride=14).to(device)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 0.05)
            self.conv.bias.zero_()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images):
        return self.conv(images)


def build(cfg, device):
    if cfg.paths.dino == "stub":
        return StubEncoder(device=device)
    return DinoEncoder(cfg.paths.dino, device)
