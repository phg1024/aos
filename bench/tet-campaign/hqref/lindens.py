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

Colour layouts (COLORS): "tet", one SH set per tet as above; "vertex", one SH set per mesh vertex (spec's "vertex"
layout, MEMO-edges.md's next lever 1, Book 2026-11-26): each corner's colour at the direction from the camera to its
vertex, interpolated barycentrically inside the tet, so the colour runs linearly from c_in to c_out along a segment.
A segment then adds T [c_in A + (c_out - c_in) B], A = 1 - exp(-X), B = (1/L) int_0^L exp(-tau(s)) ds - exp(-X)
(integration by parts of int sigma exp(-tau) c). Under log-linear density sigma is affine in tau, sigma = sigma_in +
q tau / L with q = l_out - l_in, so with p = L sigma_in
    (1/L) int_0^L exp(-tau(s)) ds = int_0^X exp(-tau) / (p + q tau) dtau
                                  = [e1s(z1) - exp(-X) e1s(z2)] / q,   z1 = p / q, z2 = z1 exp(q),
e1s(z) = exp(z) E1(z), with E1's real continuation -Ei(-z) for z < 0 (segment_b; exact, no quadrature). Under
|q| < Q_SMALL it is phi(q) sum_n (-expm1(q))^n m_n(X), m_n(X) = int_0^1 v^n exp(-X v) dv, from the same integral
expanded in q. With constant density (q = 0) B is spec's A / X - exp(-X).

fit_frozen(scene_dir, mesh, layout, ...) trains a layout from scratch on a fixed mesh with fit.py's loss (L1 and
SSIM), view order, jitter, rate decay and holdout; score(...) renders the pixel centres and splits the error with
errsplit on test, the fitted train views and the held-out ones.
"""

from __future__ import annotations

import math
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
COLORS = ("tet", "vertex")
LOG_MAX = 30.0
PHI_SERIES = 1e-4  # |x| under this: phi's series
Q_SMALL = 0.05  # |l_out - l_in| under this: segment_b's series in q, to n = 8 (the rest under 1e-11)
E1_ASYMPTOTIC = 50.0  # |z| at or over this: e1s's asymptotic series (13 terms, error under 1e-11)
MOMENT_SERIES = 1.0  # X under this: the moments' Taylor series, else their upward recurrence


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


def e1s_numpy(z) -> np.ndarray:
    """exp(z) E1(z) for real z != 0, E1's real continuation -Ei(-z) for z < 0; float64."""
    from scipy import special
    z = np.asarray(z, np.float64)
    out = np.empty_like(z)
    big = np.abs(z) >= E1_ASYMPTOTIC
    zb = z[big]
    out[big] = sum(math.factorial(n) / (-zb) ** n for n in range(13)) / zb
    pos, neg = (~big) & (z > 0), (~big) & (z < 0)
    out[pos] = np.exp(z[pos]) * special.exp1(z[pos])
    out[neg] = -np.exp(z[neg]) * special.expi(-z[neg])
    return out


_E1S = None


def e1s(z):
    """exp(z) E1(z) of a float64 tensor, differentiable: d/dz = e1s(z) - 1/z (CPU, through scipy)."""
    global _E1S
    import torch
    if _E1S is None:
        class E1S(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                v = torch.as_tensor(e1s_numpy(x.detach().cpu().numpy()), dtype=x.dtype, device=x.device)
                ctx.save_for_backward(x, v)
                return v

            @staticmethod
            def backward(ctx, g):
                x, v = ctx.saved_tensors
                return g * (v - 1.0 / x)
        _E1S = E1S
    return _E1S.apply(z)


def moments(X, n_max: int = 8) -> list:
    """[m_0 .. m_n_max] of float64 X >= 0: m_n = int_0^1 v^n exp(-X v) dv."""
    import torch
    small = X < MOMENT_SERIES
    xs = torch.where(small, X, torch.zeros_like(X))
    xb = torch.where(small, torch.ones_like(X), X)
    series = []
    for n in range(n_max + 1):
        term, acc = torch.ones_like(xs), torch.zeros_like(xs)
        for j in range(21):
            acc = acc + term / (n + j + 1)
            term = term * (-xs) / (j + 1)
        series.append(acc)
    ex = torch.exp(-xb)
    rec = [-torch.expm1(-xb) / xb]
    for n in range(1, n_max + 1):
        rec.append((n * rec[-1] - ex) / xb)
    return [torch.where(small, a, b) for a, b in zip(series, rec)]


def segment_b(length, l_in, l_out):
    """(X, B) in float64 of segments whose log density runs linearly from l_in to l_out (each clamped): the optical
    depth, and B of the linear-colour term, exactly (the module's docstring)."""
    import torch
    a = l_in.clamp(-LOG_MAX, LOG_MAX).double()
    q = l_out.clamp(-LOG_MAX, LOG_MAX).double() - a
    p = length.double() * torch.exp(a)
    X = p * phi(q)
    small = q.abs() < Q_SMALL
    qs = torch.where(small, q, torch.zeros_like(q))
    eps = torch.expm1(qs)
    m = moments(X)
    mean_t = phi(qs) * sum((-eps) ** n * m[n] for n in range(len(m)))
    qe = torch.where(small, torch.ones_like(q), q)
    z1 = torch.where(small, torch.ones_like(q), p / qe)
    z2 = torch.where(small, torch.full_like(q, 2.0), z1 * torch.exp(qe))
    xe = torch.where(small, torch.ones_like(X), X)
    mean_e = (e1s(z1) - torch.exp(-xe) * e1s(z2)) / qe
    return X, torch.where(small, mean_t, mean_e) - torch.exp(-X)


def end_logs(prepared: dict, layout: str, logd, tet, lam_in, lam_out):
    """(l_in, l_out) of each segment, from its barycentrics at entry and exit."""
    if layout == "tet":
        return logd[tet], logd[tet]
    corners = logd[prepared["tets"][tet]] if layout == "vertex" else logd[tet]  # [M, 4]
    return (lam_in * corners).sum(1), (lam_out * corners).sum(1)


def render(prepared: dict, layout: str, logd, sh, camera: dict, jitter=None, background: float = 1.0,
           color: str = "tet", distortion: bool = False):
    """[H, W, 3]: differentiable in logd and sh (the hits chosen without gradient); sh [T, 4, 3] for colour "tet",
    [V, 4, 3] for "vertex". With distortion, ([H, W, 3], [H, W] float64 ray_distortion, t in world units)."""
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
    if color not in COLORS:
        raise ValueError(f"color is one of {COLORS}")
    rgb = (tv.colors(prepared, sh, origin) if color == "tet" else
           tv.corner_colors(prepared, {"vertex_sh": sh}, "vertex", origin))  # [T, 3] or [T, 4, 3]
    out, dist = [], []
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
        if color == "tet":
            tau = segment_tau(length, l_in, l_out)
        else:
            tau, B = segment_b(length, l_in, l_out)
        local, excl, total = trainer._scan(tau, starts, n_pixels)
        if color == "tet":
            w = (torch.exp(-excl) * -torch.expm1(-tau)).to(dtype)
            seg = w[:, None] * rgb[tet]
        else:  # T [c_in (A - B) + c_out B]
            trans = torch.exp(-excl)
            corners = rgb[tet]
            c_in = (lam_in.to(dtype)[:, :, None] * corners).sum(1)
            c_out = (lam_out.to(dtype)[:, :, None] * corners).sum(1)
            A = -torch.expm1(-tau)
            seg = (trans * (A - B)).to(dtype)[:, None] * c_in + (trans * B).to(dtype)[:, None] * c_out
        img = torch.zeros(n_pixels, 3, dtype=dtype, device=sh.device).index_add(0, local, seg)
        out.append(img + background * torch.exp(-total).to(dtype)[:, None])
        if distortion:
            wd = torch.exp(-excl) * -torch.expm1(-tau)
            dist.append(ray_distortion(wd, (t_in + length / 2).double(), length.double(), starts, n_pixels))
    image = torch.cat(out).reshape(H, W, 3)
    return (image, torch.cat(dist).reshape(H, W)) if distortion else image


def ray_distortion(w, mid, length, starts, n_pixels: int):
    """[n_pixels] Mip-NeRF 360's distortion of each ray (MEMO-edges.md's rim candidate 2): sum_ij w_i w_j |m_i - m_j|
    + 1/3 sum_i w_i^2 L_i over its segments, with weights w (T_i (1 - exp(-tau_i))), midpoints m and lengths L, the
    segments pixel-major and front to back (starts as trainer.starts_of; within a pixel the midpoints ascend). The
    pair sum is 2 sum_i w_i (m_i W_i - S_i), W_i and S_i the in-pixel exclusive sums of w and w m."""
    import torch
    counts = starts[1:] - starts[:-1]
    pix = torch.repeat_interleave(torch.arange(n_pixels, device=w.device), counts)

    def excl(x):
        cum = torch.cumsum(x, 0)
        before = torch.cat([cum.new_zeros(1), cum])[starts[:-1]]
        return cum - x - before[pix]

    per = 2 * w * (mid * excl(w) - excl(w * mid)) + w * w * length / 3
    return torch.zeros(n_pixels, dtype=w.dtype, device=w.device).index_add(0, pix, per)


def initial(layout: str, n_tets: int, n_vertices: int, sigma0: float):
    shape = {"tet": (n_tets,), "vertex": (n_vertices,), "corner": (n_tets, 4)}[layout]
    return np.full(shape, np.log(sigma0), np.float32)


def fit_frozen(scene_dir: Path, mesh, layout: str, size: int, iterations: int, holdout=(), seed: int = 0,
               lr_density: float = 0.05, lr_sh0: float = 0.01, lr_sh1: float = 0.0005, lr_final: float = 0.1,
               sigma0: float = 0.05, ssim_lambda: float = 0.2, jitter: bool = True, log_every: int = 0,
               color: str = "tet", distortion: float = 0.0) -> dict:
    """{"logd", "sh", "losses", "distortion"}: the layout trained from sigma0 and grey on the fixed mesh; sh per tet
    or per vertex (color), at the same rates; with distortion > 0 the loss adds that weight times the mean
    ray_distortion over the view's pixels ("distortion" holds that mean per step, unweighted)."""
    import torch
    import trainer  # noqa: F401 - jittered_rays
    from tetref import vectorized as tv
    if layout not in LAYOUTS:
        raise ValueError(f"layout is one of {LAYOUTS}")
    if color not in COLORS:
        raise ValueError(f"color is one of {COLORS}")
    prepared = tv.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
    train = blender.load_split(scene_dir, "train", size)
    images = torch.as_tensor(train.images).float() / 255.0
    T, V = len(mesh.tets), len(mesh.vertices)
    logd = torch.tensor(initial(layout, T, V, sigma0), requires_grad=True)
    N = T if color == "tet" else V
    sh0 = torch.zeros((N, 1, 3), requires_grad=True)
    sh1 = torch.zeros((N, 3, 3), requires_grad=True)
    opt = torch.optim.Adam([{"params": [logd], "lr": lr_density}, {"params": [sh0], "lr": lr_sh0},
                            {"params": [sh1], "lr": lr_sh1}], eps=1e-15)
    base = [lr_density, lr_sh0, lr_sh1]
    held = set(holdout)
    fitted = [v for v in range(len(train.names)) if v not in held]
    gen = torch.Generator().manual_seed(seed)
    jgen = torch.Generator().manual_seed(seed + 1)
    if distortion < 0:
        raise ValueError("distortion is a weight, at least 0")
    order, losses, dists = None, [], []
    for it in range(iterations):
        if it % len(fitted) == 0:
            order = torch.randperm(len(fitted), generator=gen).tolist()
        i = fitted[order[it % len(fitted)]]
        for group, lr in zip(opt.param_groups, base):
            group["lr"] = lr * lr_final ** (it / iterations)
        cam = tetloop.camera(train, i)
        jit = (torch.rand((train.height, train.width, 2), generator=jgen, dtype=torch.float64) - 0.5) if jitter else None
        out = render(prepared, layout, logd, torch.cat([sh0, sh1], 1), cam, jit, color=color,
                     distortion=distortion > 0)
        img, dist = out if distortion > 0 else (out, None)
        gt = images[i]
        loss = (1 - ssim_lambda) * (img - gt).abs().mean() + ssim_lambda * (1 - tetloop.ssim_torch(img, gt))
        if dist is not None:
            d_mean = dist.mean()
            loss = loss + distortion * d_mean.to(loss.dtype)
            dists.append(d_mean.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log_every and (it + 1) % log_every == 0:
            print(f"lindens {layout}/{color} {it + 1} loss {np.mean(losses[-log_every:]):.4f}", flush=True)
    return {"logd": logd.detach(), "sh": torch.cat([sh0, sh1], 1).detach(), "losses": losses, "prepared": prepared,
            "distortion": dists}


edge_parts = errsplit.edge_parts  # the edges class split into rim and interior (errsplit.py)


def score(scene_dir: Path, prepared: dict, layout: str, logd, sh, size: int, holdout=(), color: str = "tet") -> dict:
    """Per part (test, the fitted train views, the held-out ones): errsplit.split of the pixel-centre renders, and
    edge_parts."""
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
            renders = np.stack([render(prepared, layout, logd, sh, tetloop.camera(data, i), color=color)
                                .clamp(0, 1).double()
                                .numpy() for i in idx])
        photos = np.stack([data.images[i] for i in idx]).astype(np.float64) / 255.0
        names = [data.names[i] for i in idx]
        amap = errsplit.alphas(scene_dir, split_name, size, names)
        a = np.stack([amap[n] for n in names])
        res = errsplit.split(photos, renders, a)
        res.pop("per_view")
        res["edge_parts"] = edge_parts(photos, renders, a)
        out[part] = res
    return out


def oracle_render(vertices, tets, vertex_log, vertex_sh, camera: dict, background: float = 1.0) -> np.ndarray:
    """[H, W, 3] float64 of per-vertex density and per-vertex colour, ray by ray and tet by tet (spec's route:
    spec.segment_barycentric), each segment's colour integral int sigma exp(-tau) c ds by adaptive quadrature over
    the segment (scipy.integrate.quad), not segment_b's closed form. For tests on small meshes."""
    from scipy import integrate
    from tetref import spec
    vertices = np.asarray(vertices, np.float64)
    tets = np.asarray(tets)
    vlog = np.clip(np.asarray(vertex_log, np.float64), -LOG_MAX, LOG_MAX)
    origin, dirs = spec.rays(camera)
    view = vertices - origin
    corner_rgb = spec.sh_color(vertex_sh, view / np.linalg.norm(view, axis=1, keepdims=True))  # [V, 3]
    out = np.empty((len(dirs), 3))
    for k, d in enumerate(dirs):
        segs = []
        for t, tet in enumerate(tets):
            seg = spec.segment_barycentric(vertices[tet], origin, d, full=True)
            if seg is not None:
                segs.append((seg[0], seg[1] - seg[0], tet, seg[2], seg[3]))
        segs.sort(key=lambda s: s[0])
        acc, transmittance = np.zeros(3), 1.0
        for _, length, tet, lam_in, lam_out in segs:
            a, b = float(lam_in @ vlog[tet]), float(lam_out @ vlog[tet])
            c_in, c_out = lam_in @ corner_rgb[tet], lam_out @ corner_rgb[tet]
            q = b - a

            def tau(u):
                return length * math.exp(a) * (u if q == 0 else math.expm1(q * u) / q)

            def weight(u, ch):  # sigma exp(-tau) c, per unit u
                c = c_in[ch] + (c_out[ch] - c_in[ch]) * u
                return length * math.exp(a + q * u) * math.exp(-tau(u)) * c

            for ch in range(3):
                acc[ch] += transmittance * integrate.quad(weight, 0.0, 1.0, args=(ch,), epsabs=1e-13, epsrel=1e-11,
                                                          limit=400)[0]
            transmittance *= math.exp(-tau(1.0))
        out[k] = acc + transmittance * background
    return out.reshape(int(camera["height"]), int(camera["width"]), 3)
