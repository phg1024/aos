"""Arm 2's refinement pieces (Book, 2026-11-24; MEMO-capacity.md): a score that counts only error a tet makes
consistently across the train views that see it, and new points placed where the error rays end inside a tet
instead of at random in it. fit.remesh_stage takes them with REFINE "score": "consistent" and "place": "error";
"sum" and "dirichlet" (the defaults) are the study's scoring and placement as they were, untouched.

consistent_score: per score view, one probe render (the model's densities, every colour grey 0.5, as fit.score)
with the loss sum_p (e_p probe_p,R + probe_p,G), e_p the model's per-pixel L1 error: its gradient on the probe's DC
terms is C0 sum_p e_p w_tp (red) and C0 sum_p w_tp (green), w_tp the tet's compositing weight in pixel p. Their
ratio is the tet's mean error over the pixels it reaches in that view, e_v(t); a view that gives the tet less than
SEEN_PX pixels of weight does not see it. The tet's probe score is its total weight times the QUANTILE of e_v(t)
over the views that see it, and 0 when fewer than MIN_VIEWS see it. fit.score's probe is the total weight times
the weight-averaged e_v(t), so this swaps that mean for a quantile: error in one or two views (a highlight, a tet
painted to a handful of rays) no longer outweighs error in every view (an under-resolved edge). The per-view e_v
are kept on the host in float16 ([views, T]: 1.2 GB at 100 views and 6M tets), the quantile taken in tet chunks.

error_points: for each picked tet, every ray segment through it in the score views, each weighted by its pixel's
L1 error times its compositing weight T_k (1 - exp(-tau_k)), and each at its expected termination point inside the
tet (t_in + 1/sigma - l exp(-tau) / (1 - exp(-tau)): the middle for a clear tet, the entry for an opaque one); the
new point is their weighted mean, pulled SHRINK toward the tet's centroid to keep it off the faces (a point on a
face is a flat tet). Radiance Meshes puts it where the two worst rays through the tet pass closest; the weighted
mean of where the error rays end is the same idea, and robust to one bad ray. A picked tet no error ray reaches
takes refine.sample_in_tets' Dirichlet point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import refine  # noqa: E402
import tetloop  # noqa: E402

SEEN_PX = 0.01  # pixels of compositing weight under which a view does not see a tet
QUANTILE = 0.5
MIN_VIEWS = 3
CHUNK = 1 << 20  # tets per quantile chunk
SHRINK = 0.1
TAU_SMALL = 1e-3


def consistent_score(fit, train, images, views: list, quantile: float = QUANTILE, min_views: int = MIN_VIEWS):
    """(probe [T] float64, seen [T] int: the views that see each tet): total weight times the quantile of the
    per-view mean error over the seeing views, 0 under min_views."""
    torch = fit.torch
    from tetref import spec
    T = len(fit.mesh.tets)
    density = fit.density_params()
    per_view = np.empty((len(views), T), np.float16)
    total = torch.zeros(T, dtype=torch.float64, device=fit.device)
    floor = SEEN_PX * spec.SH_C0
    for k, i in enumerate(views):
        cam = tetloop.camera(train, i)
        with torch.no_grad():
            err = (fit.render(cam, fixed=True) - images[i]).abs().mean(-1)
        probe = torch.zeros((T, 4, 3), device=fit.device, requires_grad=True)
        img = fit.render(cam, dict(density, sh=probe), fixed=True)
        ((err * img[..., 0]).sum() + img[..., 1].sum()).backward()
        g = probe.grad[:, 0, :].double().clamp_min(0.0)
        ew, w = g[:, 0], g[:, 1]
        total += w / spec.SH_C0
        ev = torch.where(w > floor, ew / w.clamp_min(1e-30), torch.full_like(w, float("nan")))
        per_view[k] = ev.cpu().numpy().astype(np.float16)
    out = np.zeros(T)
    seen = np.zeros(T, np.int64)
    for a in range(0, T, CHUNK):
        b = min(T, a + CHUNK)
        chunk = torch.as_tensor(per_view[:, a:b].astype(np.float32))
        n = (~torch.isnan(chunk)).sum(0)
        q = torch.nanquantile(chunk, quantile, dim=0) if len(views) else torch.zeros(b - a)
        seen[a:b] = n.numpy()
        out[a:b] = np.where(n.numpy() >= min_views, np.nan_to_num(q.double().numpy()), 0.0)
    return out * total.cpu().numpy(), seen


def termination(sigma_seg, length, tau):
    """The expected depth, from the entry, at which a ray ending in the segment ends: l/2 - l tau / 12 for a clear
    segment, 1/sigma - l exp(-tau) / (1 - exp(-tau)) otherwise, clamped to [0, l]."""
    small = tau < TAU_SMALL
    t = tau.clamp_min(TAU_SMALL)
    exact = 1.0 / sigma_seg.clamp_min(1e-30) - length * (-t).exp() / (-(-t).expm1())
    approx = length * (0.5 - tau / 12.0)
    m = exact.where(~small, approx)
    return m.clamp(min=0).minimum(length)


def band_hits(mesh: dict, origin, dirs, boxes, row0: int, row1: int, W: int, backend: str):
    """The band's (pixel within the band, tet, t_in, length), sorted pixel-major front to back, as Composite."""
    import trainer
    if backend == "cuda":
        x0, width, y0, count = trainer.band_boxes(*boxes, row0, row1)
        import torch
        cand = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
        pix, tet, t_in, length = trainer._ext.find_hits(mesh["normals"], mesh["offsets"], origin, dirs, x0, width, y0,
                                                       cand, row0, W)
        pix, tet = pix.long(), tet.long()
    else:
        pix, tet, t_in, length = trainer.torch_hits(mesh, origin, dirs, *boxes, row0, row1, W)
    o = trainer.order_key(pix, t_in) if len(pix) else pix
    return pix[o], tet[o], t_in[o], length[o]


def error_points(fit, train, images, views: list, picked: np.ndarray, rng, alpha: float = 2.0):
    """(points [k, 3] float64, barycentrics [k, 4], on_error [k] bool): each picked tet's point where its error
    rays end (Dirichlet(alpha) where none reaches it)."""
    torch = fit.torch
    import trainer
    from tetref import vectorized as tv
    mesh = fit.prepared
    backend = "cuda" if fit.recipe["renderer"] == "cuda" else "torch"
    T, k = len(fit.mesh.tets), len(picked)
    slot = torch.full((T,), -1, dtype=torch.long, device=fit.device)
    slot[torch.as_tensor(picked, dtype=torch.long, device=fit.device)] = torch.arange(k, device=fit.device)
    acc = torch.zeros(k, 3, dtype=torch.float64, device=fit.device)
    wsum = torch.zeros(k, dtype=torch.float64, device=fit.device)
    sigma = fit.sigma().detach().float()  # with a per-vertex density, each tet's sigma at its centroid
    for i in views:
        cam = tetloop.camera(train, i)
        W, H = int(cam["width"]), int(cam["height"])
        with torch.no_grad():
            err = (fit.render(cam, fixed=True) - images[i]).abs().mean(-1).reshape(-1)
            origin, dirs, w2c, K = tv.camera_rays(cam, sigma.dtype, sigma.device)
            boxes = tv.screen_boxes(mesh, w2c, K, W, H)
            for row0 in range(0, H, trainer.BAND_ROWS):
                row1 = min(row0 + trainer.BAND_ROWS, H)
                n_pixels = (row1 - row0) * W
                pix, tet, t_in, length = band_hits(mesh, origin, dirs, boxes, row0, row1, W, backend)
                if not len(pix):
                    continue
                starts = trainer.starts_of(pix, n_pixels)
                tau = sigma[tet] * length
                _, excl, _ = trainer._scan(tau, starts, n_pixels)
                s = slot[tet]
                keep = s >= 0
                if not bool(keep.any()):
                    continue
                g = pix[keep] + row0 * W
                wk = torch.exp(-excl[keep]) * (-torch.expm1(-tau[keep].double()))
                c = err[g].double() * wk
                m = termination(sigma[tet[keep]].double(), length[keep].double(), tau[keep].double())
                pts = origin.double() + dirs[g].double() * (t_in[keep].double() + m)[:, None]
                acc.index_add_(0, s[keep], c[:, None] * pts)
                wsum.index_add_(0, s[keep], c)
    on = (wsum > 0).cpu().numpy()
    points = np.empty((k, 3))
    if on.any():
        points[on] = (acc[torch.as_tensor(on, device=fit.device)]
                      / wsum[torch.as_tensor(on, device=fit.device)][:, None]).cpu().numpy()
    if (~on).any():
        points[~on] = refine.sample_in_tets(fit.mesh.vertices, fit.mesh.tets, picked[~on], rng, alpha)
    cent = refine.centroids(fit.mesh.vertices, fit.mesh.tets[picked])
    points[on] = (1 - SHRINK) * points[on] + SHRINK * cent[on]
    lam = refine.barycentric(fit.mesh.vertices, fit.mesh.tets, picked, points) if k else np.zeros((0, 4))
    return points, lam, on
