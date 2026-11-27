"""Lever 1's PyTorch prototype (MEMO-edges.md; decision 21, 2026-11-24: the reference may store density per vertex,
sigma log-linear inside each tet, colour per tet): a renderer and a fit on a frozen mesh, for the edge ball's gate
only. Pure PyTorch, autograd, CPU-sized; not the trainer, not tetref, and nothing here reaches the card.

Density layouts, each a log density (sigma = exp(l), l clamped to [-LOG_MAX, LOG_MAX] as fit.py's "log"):
- "tet": one l per tet (today's layout, rendered by the same code, so the gate compares layouts, not renderers);
- "vertex": one l per mesh vertex; inside a tet l is the barycentric interpolation of its four vertices' l, so the
  field is continuous across faces and a boundary can sit anywhere inside a tet;
- "corner": four l per tet, interpolated the same way but not shared: the sub-tet boundary without the coupling;
- "p2": l on the P2 nodes, the V vertices then the E edge midpoints (p2_edges), shared, quadratic inside a tet
  (p2_eval), so iso-surfaces curve and l can peak inside a tet; tau is exact through erf, erfcx or Dawson's integral
  (p2_tau), with per-tet colour.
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
e1s(z) = exp(z) E1(z), with E1's real continuation -Ei(-z) for z < 0 (segment_b, which is vdensity.segment_b: exact,
no quadrature, pure torch). Under |q| < vdensity.Q_SMALL it is phi(q) sum_n (-expm1(q))^n m_n(X),
m_n(X) = int_0^1 v^n exp(-X v) dv, from the same integral expanded in q. With constant density (q = 0) B is spec's A / X - exp(-X).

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

LAYOUTS = ("tet", "vertex", "corner", "p2")
COLORS = ("tet", "vertex")
# The linear-colour term B of per-vertex colour (Book, 2026-11-26, lever 1's cheap routes): "exact", segment_b's
# (the slope of the log density in the segment counted, through e1s); "const", spec's linear_segment B of the
# segment's own optical depth, exact when the density is flat in it; "mid", B = A / 2, the colour at the midpoint.
COLOUR_TERMS = ("exact", "const", "mid")
LOG_MAX = 30.0
PHI_SERIES = 1e-4  # |x| under this: phi's series
E1_ASYMPTOTIC = 50.0  # |z| at or over this: e1s_numpy's asymptotic series (13 terms, error under 1e-11)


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


def e1s(z):
    """exp(z) E1(z), differentiable (vdensity.e1s, pure torch; e1s_numpy is scipy's, the tests' reference)."""
    import vdensity
    return vdensity.e1s(z)


def segment_b(length, l_in, l_out):
    """(X, B) in float64 of segments whose log density runs linearly from l_in to l_out (each clamped): the optical
    depth, and B of the linear-colour term, exactly (the module's docstring; vdensity.segment_b)."""
    import vdensity
    return vdensity.segment_b(length, l_in, l_out)


# --- P2: quadratic log density on the 10 nodes of each tet (MEMO-edges.md's rim candidate 1, Book 2026-11-26) -------

P2_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
C2_SMALL = 0.05  # |c2| under this: p2_tau's series in c2 (to c2^4 / 4!; the rest under 1e-9 of the integral)
DAWSON_SERIES_BELOW = 7.0


def p2_edges(tets: np.ndarray) -> tuple[np.ndarray, int]:
    """([T, 6] int64 edge index of each tet's P2_EDGES, E): the mesh's unique edges, shared by the tets around them;
    the P2 nodes are the V vertices then the E edge midpoints."""
    tets = np.asarray(tets, np.int64)
    pairs = np.stack([np.sort(tets[:, [i, j]], axis=1) for i, j in P2_EDGES], axis=1)  # [T, 6, 2]
    uniq, inv = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    return inv.reshape(-1, 6).astype(np.int64), len(uniq)


def p2_eval(prepared: dict, nodes, tet, lam):
    """l at barycentrics lam [M, 4] of tets tet [M]: sum_i l_i lam_i (2 lam_i - 1) + sum_e 4 l_e lam_a lam_b, the node
    values clamped to [-LOG_MAX, LOG_MAX] first."""
    import torch
    V = len(prepared["vertices"])
    n = nodes.clamp(-LOG_MAX, LOG_MAX)
    lv = n[prepared["tets"][tet]]  # [M, 4]
    le = n[V + prepared["p2_edges"][tet]]  # [M, 6]
    lam = lam.to(n.dtype)
    out = (lv * lam * (2 * lam - 1)).sum(1)
    for k, (i, j) in enumerate(P2_EDGES):
        out = out + 4 * le[:, k] * lam[:, i] * lam[:, j]
    return out


def _dawson_forward(x):
    """Dawson's integral D(x) = exp(-x^2) int_0^x exp(t^2) dt (float64): its positive series exp(-x^2) sum x^(2n+1) /
    (n! (2n + 1)) under DAWSON_SERIES_BELOW, the asymptotic (1 / 2x) sum (2n - 1)!! / (2x^2)^n beyond."""
    import torch
    out = torch.empty_like(x)
    big = x.abs() >= DAWSON_SERIES_BELOW
    if big.any():
        xb = x[big]
        acc, term = torch.ones_like(xb), torch.ones_like(xb)
        for n in range(1, 13):
            term = term * (2 * n - 1) / (2 * xb * xb)
            acc = acc + term
        out[big] = acc / (2 * xb)
    if (~big).any():
        xs = x[~big]
        x2 = xs * xs
        term, acc = xs.clone(), torch.zeros_like(xs)
        for n in range(140):
            acc = acc + term / (2 * n + 1)
            term = term * x2 / (n + 1)
        out[~big] = torch.exp(-x2) * acc
    return out


_DAWSON = None


def dawson(x):
    """D(x), differentiable: D'(x) = 1 - 2 x D(x)."""
    global _DAWSON
    import torch
    if _DAWSON is None:
        class Dawson(torch.autograd.Function):
            @staticmethod
            def forward(ctx, z):
                v = _dawson_forward(z)
                ctx.save_for_backward(z, v)
                return v

            @staticmethod
            def backward(ctx, g):
                z, v = ctx.saved_tensors
                return g * (1 - 2 * z * v)
        _DAWSON = Dawson
    return _DAWSON.apply(x)


def p2_tau(length, l0, lm, l1):
    """Optical depth (float64) of segments whose log density is quadratic in u in [0, 1] through l0 (entry), lm (the
    midpoint) and l1 (exit): L int_0^1 exp(c0 + c1 u + c2 u^2) du, exactly:
    - |c2| < C2_SMALL: reversed where c1 > 0 so the linear term falls, L e^c0 sum_k c2^k / k! m_2k(-c1)
      (vdensity.moments);
    - c2 < 0 (concave, a = -c2): completing the square about u* = c1 / 2a, sqrt(pi / a) / 2 times
      e^peak (erf(y1) - erf(y0)) when u* lies inside, else the erfcx difference of the end values;
    - c2 > 0 (convex): (1 / sqrt(c2)) (e^l1 D(y1) - e^l0 D(y0)), D Dawson's integral, y = sqrt(|c2|) (u - u*)."""
    import torch
    import vdensity
    l0, lm, l1 = l0.double(), lm.double(), l1.double()
    c2 = 2 * (l0 + l1 - 2 * lm)
    c1 = l1 - l0 - c2
    one = torch.ones_like(c2)
    small = c2.abs() < C2_SMALL
    rev = c1 > 0
    s0 = torch.where(rev, l1, l0)
    s1 = torch.where(rev, -c1 - 2 * c2, c1)
    c2s = torch.where(small, c2, torch.zeros_like(c2))
    xs = torch.where(small, -s1, torch.zeros_like(s1))
    m = vdensity.moments(xs, 8)
    series = torch.exp(torch.where(small, s0, torch.zeros_like(s0))) * sum(
        c2s ** k / math.factorial(k) * m[2 * k] for k in range(5))
    conc = (~small) & (c2 < 0)
    a = torch.where(conc, -c2, one)
    us = torch.where(conc, c1 / (2 * a), 0.5 * one)
    sa = torch.sqrt(a)
    y0, y1 = -sa * us, sa * (1 - us)
    inside = conc & (y0 < 0) & (y1 > 0)
    before = conc & (y0 >= 0)
    after = conc & (y1 <= 0)
    zero = torch.zeros_like(c2)
    peak = torch.where(inside, l0 + sa * sa * us * us, zero)  # l(u*) = l0 + a u*^2
    v_in = torch.exp(peak) * (torch.erf(torch.where(inside, y1, one)) - torch.erf(torch.where(inside, y0, -one)))
    e0 = torch.exp(torch.where(conc, l0, zero))
    e1 = torch.exp(torch.where(conc, l1, zero))
    v_before = e0 * torch.special.erfcx(torch.where(before, y0, zero)) - e1 * torch.special.erfcx(
        torch.where(before, y1, zero))
    v_after = e1 * torch.special.erfcx(torch.where(after, -y1, zero)) - e0 * torch.special.erfcx(
        torch.where(after, -y0, zero))
    concave = (math.sqrt(math.pi) / 2) / sa * torch.where(inside, v_in, torch.where(before, v_before, v_after))
    conv = (~small) & (c2 > 0)
    b = torch.where(conv, c2, one)
    sb = torch.sqrt(b)
    ub = torch.where(conv, -c1 / (2 * b), 0.5 * one)
    z0, z1 = -sb * ub, sb * (1 - ub)
    convex = (torch.exp(torch.where(conv, l1, zero)) * dawson(torch.where(conv, z1, one))
              - torch.exp(torch.where(conv, l0, zero)) * dawson(torch.where(conv, z0, zero))) / sb
    integral = torch.where(small, series, torch.where(conc, concave, convex))
    return length.double() * integral


def p2_stats(prepared: dict, nodes, steps: int = 6, opaque: float = 0.1) -> dict:
    """Whether the quadratic part is used (Book, 2026-11-26): per tet, the edge nodes' departure from the linear
    (vertex) interpolant, |l_e - (l_a + l_b) / 2|, and the field's maximum over a barycentric grid of the given steps
    against its vertices' maximum. Over all tets and over the "active" ones (1 - exp(-sigma_max h) >= opaque, h the
    tet's scale): the share with max departure over 1 (a strongly curved iso-surface, in log units) and with an
    interior maximum more than 0.5 over every vertex's (a peak inside the tet: a sheet thinner than it)."""
    import torch
    import refine
    V = len(prepared["vertices"])
    tets = prepared["tets"]
    n = nodes.detach().double().clamp(-LOG_MAX, LOG_MAX)
    lv = n[tets]
    le = n[V + prepared["p2_edges"]]
    dev = torch.stack([(le[:, k] - (lv[:, i] + lv[:, j]) / 2).abs() for k, (i, j) in enumerate(P2_EDGES)], 1)
    grid = np.array([(a, b, c, steps - a - b - c) for a in range(steps + 1) for b in range(steps + 1 - a)
                     for c in range(steps + 1 - a - b)], np.float64) / steps
    best = torch.full((len(tets),), -math.inf, dtype=torch.float64)
    T = len(tets)
    for g in grid:
        lam = torch.as_tensor(np.broadcast_to(g, (T, 4)).copy())
        best = torch.maximum(best, p2_eval(prepared, n, torch.arange(T), lam).double())
    vmax = lv.max(1).values
    h = torch.as_tensor(refine.tet_scale(prepared["vertices"].double().cpu().numpy(), tets.cpu().numpy()))
    active = (-torch.expm1(-torch.exp(best) * h)) >= opaque
    curved = dev.max(1).values > 1.0
    peak = best > vmax + 0.5

    def share(m, among):
        k = int(among.sum())
        return float((m & among).sum()) / k if k else 0.0
    allt = torch.ones(T, dtype=torch.bool)
    return {"tets": T, "active": int(active.sum()),
            "curved_share": share(curved, allt), "curved_share_active": share(curved, active),
            "peak_share": share(peak, allt), "peak_share_active": share(peak, active),
            "departure_median_active": float(dev.max(1).values[active].median()) if active.any() else 0.0}


def end_logs(prepared: dict, layout: str, logd, tet, lam_in, lam_out):
    """(l_in, l_out) of each segment, from its barycentrics at entry and exit."""
    if layout == "tet":
        return logd[tet], logd[tet]
    corners = logd[prepared["tets"][tet]] if layout == "vertex" else logd[tet]  # [M, 4]
    return (lam_in * corners).sum(1), (lam_out * corners).sum(1)


def render(prepared: dict, layout: str, logd, sh, camera: dict, jitter=None, background: float = 1.0,
           color: str = "tet", distortion: bool = False, colour_term: str = "exact", geometry_grad: bool = False):
    """[H, W, 3]: differentiable in logd and sh (the hits chosen without gradient); sh [T, 4, 3] for colour "tet",
    [V, 4, 3] for "vertex". With distortion, ([H, W, 3], [H, W] float64 ray_distortion, t in world units)."""
    import torch
    import trainer
    import vdensity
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
    if layout == "p2" and color != "tet":
        raise ValueError("p2 takes the tet colour layout")
    if colour_term not in COLOUR_TERMS:
        raise ValueError(f"colour_term is one of {COLOUR_TERMS}")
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
        if geometry_grad:  # moving vertices: the hits as chosen, their entry, length and barycentrics under autograd
            t_in, length, _, nd, room = tv.segments(prepared, origin, dirs, g, tet, planes=True)
            lam_in, lam_out = tv.plane_barycentrics(prepared, tet, t_in, length, nd, room)
        if layout == "p2":
            mid = (lam_in + lam_out) / 2
            tau = p2_tau(length, p2_eval(prepared, logd, tet, lam_in), p2_eval(prepared, logd, tet, mid),
                         p2_eval(prepared, logd, tet, lam_out))
        else:
            l_in, l_out = end_logs(prepared, layout, logd, tet, lam_in.to(logd.dtype), lam_out.to(logd.dtype))
            if color == "tet":
                tau = segment_tau(length, l_in, l_out)
            else:
                if colour_term == "exact":
                    tau, B = segment_b(length, l_in, l_out)
                else:
                    tau = segment_tau(length, l_in, l_out)
                    B = tv.linear_segment(tau)[1] if colour_term == "const" else -torch.expm1(-tau) / 2
        local, excl, total = trainer._scan(tau, starts, n_pixels)
        if color == "tet":
            w = (torch.exp(-excl) * -torch.expm1(-tau)).to(dtype)
            seg = w[:, None] * rgb[tet]
        else:  # T [c_in (A - B) + c_out B]
            trans = torch.exp(-excl)
            corners = rgb[tet]
            c_in = (vdensity.colour_weights(lam_in).to(dtype)[:, :, None] * corners).sum(1)  # guarded: slivers
            c_out = (vdensity.colour_weights(lam_out).to(dtype)[:, :, None] * corners).sum(1)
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


def initial(layout: str, n_tets: int, n_vertices: int, sigma0: float, n_edges: int = 0):
    shape = {"tet": (n_tets,), "vertex": (n_vertices,), "corner": (n_tets, 4), "p2": (n_vertices + n_edges,)}[layout]
    return np.full(shape, np.log(sigma0), np.float32)


def fit_frozen(scene_dir: Path, mesh, layout: str, size: int, iterations: int, holdout=(), seed: int = 0,
               lr_density: float = 0.05, lr_sh0: float = 0.01, lr_sh1: float = 0.0005, lr_final: float = 0.1,
               sigma0: float = 0.05, ssim_lambda: float = 0.2, jitter: bool = True, log_every: int = 0,
               color: str = "tet", distortion: float = 0.0, colour_term: str = "exact",
               move_lr: float = 0.0, lap_weight: float = 0.0) -> dict:
    """{"logd", "sh", "losses", "distortion"}: the layout trained from sigma0 and grey on the fixed mesh; sh per tet
    or per vertex (color), at the same rates; with distortion > 0 the loss adds that weight times the mean
    ray_distortion over the view's pixels ("distortion" holds that mean per step, unweighted). With move_lr > 0 the
    vertex positions train too (Book, 2026-11-26: moving vertices on the coupled field), at move_lr times the mesh's
    mean edge length, decaying as the other rates, the cube's corners (refine.CORNERS) fixed, the topology kept, and
    move_guard after each step; "prepared" is then the final mesh's and "moves" the guard's record. With lap_weight
    > 0 (item 5, Book 2026-11-27) the loss adds that weight times laplacian_energy of the displacement from the
    start, so neighbours move together. Per-vertex colour's fits count the rows vdensity.colour_weights guards in
    their training renders ("colour_rows_guarded")."""
    import torch
    import trainer  # noqa: F401 - jittered_rays
    from tetref import vectorized as tv
    if layout not in LAYOUTS:
        raise ValueError(f"layout is one of {LAYOUTS}")
    if color not in COLORS:
        raise ValueError(f"color is one of {COLORS}")
    prepared = tv.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
    n_edges = 0
    if layout == "p2":
        edges, n_edges = p2_edges(mesh.tets)
        prepared["p2_edges"] = torch.as_tensor(edges)
    train = blender.load_split(scene_dir, "train", size)
    images = torch.as_tensor(train.images).float() / 255.0
    T, V = len(mesh.tets), len(mesh.vertices)
    logd = torch.tensor(initial(layout, T, V, sigma0, n_edges), requires_grad=True)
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
    moving = move_lr > 0
    if lap_weight < 0 or (lap_weight > 0 and not moving):
        raise ValueError("lap_weight is a weight, at least 0, on moving vertices (move_lr > 0)")
    import vdensity
    guard_rows = torch.zeros((), dtype=torch.int64) if color == "vertex" else None
    laps = []
    if moving:
        import refine
        tets_t = torch.as_tensor(mesh.tets, dtype=torch.long)
        pos = torch.tensor(np.asarray(mesh.vertices, np.float64), requires_grad=True)
        start = pos.detach().clone()
        edge = mean_edge(mesh.vertices, mesh.tets)
        pos_opt = torch.optim.Adam([pos], lr=move_lr * edge, eps=1e-15)
        fixed = torch.zeros(V, dtype=torch.bool)
        fixed[:refine.CORNERS] = True
        vol0 = tetmesh_volumes(mesh.vertices, mesh.tets)
        moves = {"move_lr": move_lr, "mean_edge": edge, "reverted": 0, "guard_passes": 0, "lap_weight": lap_weight}
        lap_edges = torch.as_tensor(mesh_edges(mesh.tets))
        height_rel_start = height_rel_min(tv.prepare(start, tets_t))
    order, losses, dists = None, [], []
    for it in range(iterations):
        if it % len(fitted) == 0:
            order = torch.randperm(len(fitted), generator=gen).tolist()
        i = fitted[order[it % len(fitted)]]
        for group, lr in zip(opt.param_groups, base):
            group["lr"] = lr * lr_final ** (it / iterations)
        cam = tetloop.camera(train, i)
        jit = (torch.rand((train.height, train.width, 2), generator=jgen, dtype=torch.float64) - 0.5) if jitter else None
        if moving:
            pos_opt.param_groups[0]["lr"] = move_lr * edge * lr_final ** (it / iterations)
            edges_kept = prepared.get("p2_edges")
            prepared = tv.prepare(pos, tets_t)
            if edges_kept is not None:
                prepared["p2_edges"] = edges_kept
        vdensity.GUARD_COUNT = guard_rows
        try:
            out = render(prepared, layout, logd, torch.cat([sh0, sh1], 1), cam, jit, color=color,
                         distortion=distortion > 0, colour_term=colour_term, geometry_grad=moving)
        finally:
            vdensity.GUARD_COUNT = None
        img, dist = out if distortion > 0 else (out, None)
        gt = images[i]
        loss = (1 - ssim_lambda) * (img - gt).abs().mean() + ssim_lambda * (1 - tetloop.ssim_torch(img, gt))
        if lap_weight > 0:
            lap = laplacian_energy(pos, start, lap_edges, edge)
            loss = loss + lap_weight * lap.to(loss.dtype)
            laps.append(lap.item())
        if dist is not None:
            d_mean = dist.mean()
            loss = loss + distortion * d_mean.to(loss.dtype)
            dists.append(d_mean.item())
        opt.zero_grad(set_to_none=True)
        if moving:
            pos_opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if moving:
            pos.grad[fixed] = 0.0
            before = pos.detach().clone()
            pos_opt.step()
            r, passes = move_guard(pos, before, mesh.tets, vol0)
            moves["reverted"] += r
            moves["guard_passes"] += passes
        losses.append(loss.item())
        if log_every and (it + 1) % log_every == 0:
            print(f"lindens {layout}/{color} {it + 1} loss {np.mean(losses[-log_every:]):.4f}", flush=True)
    out = {"logd": logd.detach(), "sh": torch.cat([sh0, sh1], 1).detach(), "losses": losses, "prepared": prepared,
           "distortion": dists}
    if guard_rows is not None:
        out["colour_rows_guarded"] = int(guard_rows)
    if moving:
        final = pos.detach()
        edges_kept = prepared.get("p2_edges")
        out["prepared"] = tv.prepare(final, tets_t)
        if edges_kept is not None:
            out["prepared"]["p2_edges"] = edges_kept
        disp = (final - start).norm(dim=1) / edge
        ratio = tetmesh_volumes(final.numpy(), mesh.tets) / vol0
        moves.update(displacement_median=float(disp.median()), displacement_p99=float(disp.quantile(0.99)),
                     displacement_max=float(disp.max()), min_volume_ratio=float(ratio.min()),
                     inverted_tets=int((ratio <= 0).sum()), tets_under_floor=int((ratio < 0.1).sum()),
                     height_rel_min_start=height_rel_start, height_rel_min=height_rel_min(out["prepared"]),
                     lap_energy_end=float(laplacian_energy(final, start, lap_edges, edge)))
        if laps:
            moves.update(lap_energy_first_100=float(np.mean(laps[:100])),
                         lap_energy_last_100=float(np.mean(laps[-100:])))
        out["moves"] = moves
    return out


def mesh_edges(tets) -> np.ndarray:
    """[E, 2] int64: the mesh's unique edges, each (low, high)."""
    tets = np.asarray(tets, np.int64)
    return np.unique(np.concatenate([np.sort(tets[:, [i, j]], axis=1) for i, j in P2_EDGES]), axis=0)


def laplacian_energy(pos, start, edges, edge: float):
    """The graph Laplacian's Dirichlet energy of the displacement d = pos - start, over the mesh's unique edges:
    mean of |d_i - d_j|^2 over mean_edge^2. Zero for any common translation; it penalises neighbours moving
    differently, not the mesh's own shape."""
    d = pos - start
    diff = d[edges[:, 0]] - d[edges[:, 1]]
    return (diff * diff).sum(1).mean() / (edge * edge)


def height_rel_min(prepared: dict) -> float:
    """The smallest tet height over the median of the tets' smallest heights (vcol_nonfinite's height_rel)."""
    h = prepared["heights"].abs().min(1).values.double()
    return float(h.min() / h.median())


def mean_edge(vertices, tets) -> float:
    v = np.asarray(vertices, np.float64)[np.asarray(tets)]
    return float(np.mean([np.linalg.norm(v[:, i] - v[:, j], axis=1).mean() for i, j in P2_EDGES]))


def tetmesh_volumes(vertices, tets) -> np.ndarray:
    import tetmesh
    return tetmesh.signed_volumes(np.asarray(vertices, np.float64), np.asarray(tets))


def move_guard(pos, before, tets, vol0, floor: float = 0.1, passes: int = 3) -> tuple[int, int]:
    """After a step of the vertex positions: every vertex of a tet whose signed volume fell under floor times its
    starting one goes back to before, up to passes times (a revert can shrink a neighbour). (vertices reverted,
    passes taken)."""
    import torch
    tets = np.asarray(tets)
    reverted, taken = 0, 0
    with torch.no_grad():
        for _ in range(passes):
            bad = tetmesh_volumes(pos.numpy(), tets) < floor * vol0
            if not bad.any():
                break
            taken += 1
            vs = torch.as_tensor(np.unique(tets[bad]))
            moved = (pos[vs] != before[vs]).any(1)
            reverted += int(moved.sum())
            pos[vs] = before[vs]
    return reverted, taken


edge_parts = errsplit.edge_parts  # the edges class split into rim and interior (errsplit.py)


def score(scene_dir: Path, prepared: dict, layout: str, logd, sh, size: int, holdout=(), color: str = "tet",
          colour_term: str = "exact") -> dict:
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
            renders = np.stack([render(prepared, layout, logd, sh, tetloop.camera(data, i), color=color,
                                       colour_term=colour_term)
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


def p2_oracle_render(vertices, tets, nodes, sh, camera: dict, background: float = 1.0) -> np.ndarray:
    """[H, W, 3] float64 of P2 log density (nodes [V + E]: the vertices, then p2_edges' edges) with per-tet colour,
    ray by ray and tet by tet (spec.segment_barycentric), each segment's optical depth by adaptive quadrature of
    exp(l) along it, l the P2 interpolant at the segment's barycentrics (not p2_tau's closed form). For tests."""
    from scipy import integrate
    from tetref import spec
    vertices = np.asarray(vertices, np.float64)
    tets = np.asarray(tets)
    edges, _ = p2_edges(tets)
    n = np.clip(np.asarray(nodes, np.float64), -LOG_MAX, LOG_MAX)
    V = len(vertices)
    origin, dirs = spec.rays(camera)
    view = vertices[tets].mean(axis=1) - origin
    colour = spec.sh_color(sh, view / np.linalg.norm(view, axis=1, keepdims=True))

    def l_at(t, lam):
        out = float((n[tets[t]] * lam * (2 * lam - 1)).sum())
        for k, (i, j) in enumerate(P2_EDGES):
            out += 4 * n[V + edges[t, k]] * lam[i] * lam[j]
        return out

    out = np.empty((len(dirs), 3))
    for p, d in enumerate(dirs):
        segs = []
        for t, tet in enumerate(tets):
            seg = spec.segment_barycentric(vertices[tet], origin, d, full=True)
            if seg is not None:
                segs.append((seg[0], seg[1] - seg[0], t, seg[2], seg[3]))
        segs.sort(key=lambda s: s[0])
        acc, transmittance = np.zeros(3), 1.0
        for _, length, t, lam_in, lam_out in segs:
            tau = length * integrate.quad(lambda u: math.exp(l_at(t, lam_in + u * (lam_out - lam_in))), 0.0, 1.0,
                                          epsabs=0.0, epsrel=1e-11, limit=400)[0]
            acc += transmittance * -math.expm1(-tau) * colour[t]
            transmittance *= math.exp(-tau)
        out[p] = acc + transmittance * background
    return out.reshape(int(camera["height"]), int(camera["width"]), 3)
