"""Lever 1's PyTorch prototype (MEMO-edges.md; decision 21, 2026-11-24: the reference may store density per vertex,
sigma log-linear inside each tet, colour per tet): a renderer and a fit on a frozen mesh, for the edge ball's gate
only. Pure PyTorch, autograd, CPU-sized; not the trainer, not tetref, and nothing here reaches the card.

Density layouts, each a log density (sigma = exp(l), l clamped to [-LOG_MAX, LOG_MAX] as fit.py's "log"):
- "tet": one l per tet (today's layout, rendered by the same code, so the gate compares layouts, not renderers);
- "vertex": one l per mesh vertex; inside a tet l is the barycentric interpolation of its four vertices' l, so the
  field is continuous across faces and a boundary can sit anywhere inside a tet;
- "corner": four l per tet, interpolated the same way but not shared: the sub-tet boundary without the coupling.
Along a segment from entry to exit l is linear, l_in to l_out, so sigma is exp of a linear function and the
segment's optical depth is exact: tau = length exp(l_in) phi(l_out - l_in), phi(x) = expm1(x) / x (1 at 0, its
series near 0). Colour is per tet (degree-1 SH at the view direction to the centroid, tetref's "tet" layout), so a
segment adds T (1 - exp(-tau)) c as today. For "tet" this is tetref's image exactly.

fit_frozen(scene_dir, mesh, layout, ...) trains a layout from scratch on a fixed mesh with fit.py's loss (L1 and
SSIM), view order, jitter, rate decay and holdout; score(...) renders the pixel centres and splits the error with
errsplit on test, the fitted train views and the held-out ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402
import errsplit  # noqa: E402
import tetloop  # noqa: E402

LAYOUTS = ("tet", "vertex", "corner")
LOG_MAX = 30.0
PHI_SERIES = 1e-4  # |x| under this: phi's series


def phi(x):
    """expm1(x) / x, 1 at 0, with its series 1 + x/2 + x^2/6 near 0 so the gradient stays defined."""
    import torch
    small = x.abs() < PHI_SERIES
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1 + x / 2 + x * x / 6, torch.expm1(safe) / safe)


def segment_tau(length, l_in, l_out):
    """The optical depth of a segment whose log density runs linearly from l_in to l_out (float64)."""
    import torch
    l_in = l_in.clamp(-LOG_MAX, LOG_MAX).double()
    l_out = l_out.clamp(-LOG_MAX, LOG_MAX).double()
    return length.double() * torch.exp(l_in) * phi(l_out - l_in)


def end_logs(prepared: dict, layout: str, logd, tet, lam_in, lam_out):
    """(l_in, l_out) of each segment, from its barycentrics at entry and exit."""
    if layout == "tet":
        return logd[tet], logd[tet]
    corners = logd[prepared["tets"][tet]] if layout == "vertex" else logd[tet]  # [M, 4]
    return (lam_in * corners).sum(1), (lam_out * corners).sum(1)


def render(prepared: dict, layout: str, logd, sh, camera: dict, jitter=None, background: float = 1.0):
    """[H, W, 3]: differentiable in logd and sh (the hits chosen without gradient)."""
    import torch
    import trainer
    from tetref import vectorized as tv
    W, H = int(camera["width"]), int(camera["height"])
    dtype = sh.dtype
    if jitter is None:
        origin, dirs, w2c, K = tv.camera_rays(camera, dtype, sh.device)
        boxes = tv.screen_boxes(prepared, w2c, K, W, H)
    else:
        origin, dirs, w2c, K = trainer.jittered_rays(camera, jitter, dtype, sh.device)
        boxes = trainer.widened(tv.screen_boxes(prepared, w2c, K, W, H), W, H)
    rgb = tv.colors(prepared, sh, origin)
    out = []
    for row0 in range(0, H, trainer.BAND_ROWS):
        row1 = min(row0 + trainer.BAND_ROWS, H)
        n_pixels = (row1 - row0) * W
        with torch.no_grad():
            pix, tet, t_in, length = trainer.torch_hits(prepared, origin, dirs, *boxes, row0, row1, W)
            o = trainer.order_key(pix, t_in) if len(pix) else pix
            pix, tet, t_in, length = pix[o], tet[o], t_in[o], length[o]
            starts = trainer.starts_of(pix, n_pixels)
            g = pix + row0 * W
            _, _, _, nd, room = tv.segments(prepared, origin, dirs, g, tet, planes=True)
            lam_in, lam_out = tv.plane_barycentrics(prepared, tet, t_in, length, nd, room)
        l_in, l_out = end_logs(prepared, layout, logd, tet, lam_in.to(logd.dtype), lam_out.to(logd.dtype))
        tau = segment_tau(length, l_in, l_out)
        local, excl, total = trainer._scan(tau, starts, n_pixels)
        w = (torch.exp(-excl) * -torch.expm1(-tau)).to(dtype)
        img = torch.zeros(n_pixels, 3, dtype=dtype, device=sh.device).index_add(0, local, w[:, None] * rgb[tet])
        out.append(img + background * torch.exp(-total).to(dtype)[:, None])
    return torch.cat(out).reshape(H, W, 3)


def initial(layout: str, n_tets: int, n_vertices: int, sigma0: float):
    shape = {"tet": (n_tets,), "vertex": (n_vertices,), "corner": (n_tets, 4)}[layout]
    return np.full(shape, np.log(sigma0), np.float32)


def fit_frozen(scene_dir: Path, mesh, layout: str, size: int, iterations: int, holdout=(), seed: int = 0,
               lr_density: float = 0.05, lr_sh0: float = 0.01, lr_sh1: float = 0.0005, lr_final: float = 0.1,
               sigma0: float = 0.05, ssim_lambda: float = 0.2, jitter: bool = True, log_every: int = 0) -> dict:
    """{"logd", "sh", "losses"}: the layout trained from sigma0 and grey on the fixed mesh."""
    import torch
    import trainer  # noqa: F401 - jittered_rays
    from tetref import vectorized as tv
    if layout not in LAYOUTS:
        raise ValueError(f"layout is one of {LAYOUTS}")
    prepared = tv.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
    train = blender.load_split(scene_dir, "train", size)
    images = torch.as_tensor(train.images).float() / 255.0
    T, V = len(mesh.tets), len(mesh.vertices)
    logd = torch.tensor(initial(layout, T, V, sigma0), requires_grad=True)
    sh0 = torch.zeros((T, 1, 3), requires_grad=True)
    sh1 = torch.zeros((T, 3, 3), requires_grad=True)
    opt = torch.optim.Adam([{"params": [logd], "lr": lr_density}, {"params": [sh0], "lr": lr_sh0},
                            {"params": [sh1], "lr": lr_sh1}], eps=1e-15)
    base = [lr_density, lr_sh0, lr_sh1]
    held = set(holdout)
    fitted = [v for v in range(len(train.names)) if v not in held]
    gen = torch.Generator().manual_seed(seed)
    jgen = torch.Generator().manual_seed(seed + 1)
    order, losses = None, []
    for it in range(iterations):
        if it % len(fitted) == 0:
            order = torch.randperm(len(fitted), generator=gen).tolist()
        i = fitted[order[it % len(fitted)]]
        for group, lr in zip(opt.param_groups, base):
            group["lr"] = lr * lr_final ** (it / iterations)
        cam = tetloop.camera(train, i)
        jit = (torch.rand((train.height, train.width, 2), generator=jgen, dtype=torch.float64) - 0.5) if jitter else None
        img = render(prepared, layout, logd, torch.cat([sh0, sh1], 1), cam, jit)
        gt = images[i]
        loss = (1 - ssim_lambda) * (img - gt).abs().mean() + ssim_lambda * (1 - tetloop.ssim_torch(img, gt))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log_every and (it + 1) % log_every == 0:
            print(f"lindens {layout} {it + 1} loss {np.mean(losses[-log_every:]):.4f}", flush=True)
    return {"logd": logd.detach(), "sh": torch.cat([sh0, sh1], 1).detach(), "losses": losses, "prepared": prepared}


def score(scene_dir: Path, prepared: dict, layout: str, logd, sh, size: int, holdout=()) -> dict:
    """Per part (test, the fitted train views, the held-out ones): errsplit.split of the pixel-centre renders."""
    import torch
    out = {}
    held = set(holdout)
    for part, split_name in (("test", "test"), ("train", "train"), ("heldout", "train")):
        data = blender.load_split(scene_dir, split_name, size)
        idx = list(range(len(data.names)))
        if split_name == "train":
            idx = [i for i in idx if (i in held) == (part == "heldout")]
        if not idx:
            continue
        with torch.no_grad():
            renders = np.stack([render(prepared, layout, logd, sh, tetloop.camera(data, i)).clamp(0, 1).double()
                                .numpy() for i in idx])
        photos = np.stack([data.images[i] for i in idx]).astype(np.float64) / 255.0
        names = [data.names[i] for i in idx]
        amap = errsplit.alphas(scene_dir, split_name, size, names)
        res = errsplit.split(photos, renders, np.stack([amap[n] for n in names]))
        res.pop("per_view")
        out[part] = res
    return out
