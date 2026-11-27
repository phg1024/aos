"""Per-vertex density (decision 21, 2026-11-24; MEMO-edges.md lever 1), staged in hqref/ until the reference adopts
it (Book, 2026-11-24: nothing under reference/ moves; the adoption folds into the high-quality reference's new
freeze). The model, a render that scores it, and a slow per-ray oracle for tests, the way tetref/spec.py and
tetref/vectorized.py define the per-tet model.

The model: tetref's, with the per-tet raw density [T] ("density") replaced by a log density per mesh vertex,
"vertex_log_density" [V] float32. Colour stays per tet ("sh" [T, 4, 3], tetref's "tet" layout: degree-1 SH at the
view direction from the camera's centre to the tet's centroid). Inside a tet the log density l is the barycentric
interpolation of its four vertices' l, each vertex's value clamped first to [-LOG_MAX, LOG_MAX] (sigma at most
exp(30), fit.py's "log" clamp), so sigma = exp(l) is continuous across faces and l never leaves the range. Barycentric coordinates are affine along a ray, so along a
segment of length L, l runs linearly from l_in at the entry to l_out at the exit, and the segment's optical depth is
exactly
    tau = L exp(l_in) phi(l_out - l_in),  phi(x) = expm1(x) / x  (1 + x/2 + x^2/6 under PHI_SERIES),
the logarithmic mean of the two end densities times the length (L sigma when they are equal). With the colour
constant in the tet, the segment adds T_in (1 - exp(-tau)) c, as tetref's tet layout does: only tau changes.

layout(params): "tet" (tetref's "density") or "vertex" ("vertex_log_density"), exactly one.
save_model(path, params, meta): tetloop's file (tetloop.load_model reads either layout), meta density "vertex".
render(mesh, params, camera): a "tet" model is tetref.render itself (the same call, the same image); a "vertex"
model goes through tetref's own pieces (camera_rays, screen_boxes, band_pairs, segments, plane_barycentrics,
order, runs, the float64 scan), with tau from the vertex field, in the "sh" colour layout or (decision 23) the
"vertex_sh" one: each corner's colour at the direction to its vertex, linear along a segment, which adds
T [c_in (A - B) + c_out B] with segment_b's exact B (pure torch: e1s runs on the card).
oracle_render(...): ray by ray and tet by tet, the segment from spec.segment_barycentric (barycentric coordinates,
not face planes: an independent route), for tests on small meshes.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))

from tetref import spec  # noqa: E402

KEY = "vertex_log_density"
LOG_MAX = 30.0
PHI_SERIES = 1e-4
LAYOUTS = ("tet", "vertex")
COLORS = ("tet", "vertex")  # the colour layouts over the vertex field: per tet (sh), per vertex (vertex_sh)


def layout(params: dict) -> str:
    """"tet" when params hold tetref's per-tet "density", "vertex" when they hold KEY; exactly one."""
    have = [name for name, key in (("tet", "density"), ("vertex", KEY)) if key in params]
    if len(have) != 1:
        raise ValueError(f"params must hold exactly one of density, {KEY}")
    return have[0]


def save_model(path: Path, params: dict, meta: dict) -> None:
    """A model file tetloop.load_model reads: a "tet" model through tetloop.save_model; a "vertex" model as KEY
    (float32 [V]) and its colour, "sh" (float32 [T, 4, 3]) or "vertex_sh" ([V, 4, 3]), beside the same meta, marked
    density "vertex" and its colour layout."""
    import json
    import tetloop
    if layout(params) == "tet":
        tetloop.save_model(path, params, meta)
        return
    vlog = np.asarray(params[KEY], np.float32)
    kind = spec.color_kind(params)
    if kind not in COLORS:
        raise ValueError(f"{KEY} takes the colour layouts {COLORS}")
    key = spec.COLOR_KEYS[kind]
    sh = np.asarray(params[key], np.float32)
    if vlog.ndim != 1 or sh.ndim != 3 or sh.shape[1:] != (4, 3) or (kind == "vertex" and len(sh) != len(vlog)):
        lead = "V" if kind == "vertex" else "T"
        raise ValueError(f"shapes {vlog.shape} and {sh.shape}: {KEY} [V], {key} [{lead}, 4, 3]")
    with open(path, "wb") as f:
        np.savez(f, **{KEY: vlog, key: sh},
                 meta=np.array(json.dumps(dict(meta, format=tetloop.MODEL_FORMAT, color=kind, density="vertex"),
                                          sort_keys=True)))


def field_from_tets(tets: np.ndarray, n_vertices: int, raw_density: np.ndarray) -> np.ndarray:
    """[V] float32: a per-vertex field from a per-tet model, each vertex's mean of log sigma over the tets around it
    (sigma = softplus(raw), each log clamped to the range; a vertex in no tet gets -LOG_MAX)."""
    raw = np.asarray(raw_density, np.float64)
    sigma = spec.softplus(raw)
    logs = np.clip(np.log(np.maximum(sigma, 1e-300)), -LOG_MAX, LOG_MAX)
    acc, cnt = np.zeros(n_vertices), np.zeros(n_vertices)
    for j in range(4):
        np.add.at(acc, np.asarray(tets)[:, j], logs)
        np.add.at(cnt, np.asarray(tets)[:, j], 1.0)
    return np.where(cnt > 0, acc / np.maximum(cnt, 1.0), -LOG_MAX).astype(np.float32)


def phi(x):
    """expm1(x) / x for a tensor x, 1 at 0, with its series under PHI_SERIES (defined gradient at 0)."""
    import torch
    small = x.abs() < PHI_SERIES
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1 + x / 2 + x * x / 6, torch.expm1(safe) / safe)


def segment_tau(length, l_in, l_out):
    """Optical depth (float64) of segments whose log density runs linearly from l_in to l_out (each clamped to the
    range, a no-op for end values interpolated from clamped vertices)."""
    import torch
    a = l_in.double().clamp(-LOG_MAX, LOG_MAX)
    b = l_out.double().clamp(-LOG_MAX, LOG_MAX)
    return length.double() * torch.exp(a) * phi(b - a)


# --- per-vertex colour over the vertex field (decision 23; lindens.py's derivation): the linear-colour term B --------

Q_SMALL = 0.05  # |l_out - l_in| under this: B's series in q, to n = 8 (lindens.segment_b's)
E1_ASYMPTOTIC = 50.0
EULER_GAMMA = 0.5772156649015329
E1_SERIES_BELOW = 1.0  # 0 < z under this: E1's power series; from it to E1_ASYMPTOTIC its continued fraction
E1_FRACTION_TERMS = 80
EI_SERIES_TERMS = 140  # Ei(x)'s series for 0 < x < E1_ASYMPTOTIC: the terms x^k / (k k!) are past their peak by then


def _e1s_forward(z):
    """exp(z) E1(z) of a float64 tensor (any device), E1's real continuation -Ei(-z) for z < 0; z != 0. Each branch
    runs on its own elements: the asymptotic series at |z| >= E1_ASYMPTOTIC, the power series under E1_SERIES_BELOW,
    the continued fraction (modified Lentz, fixed terms) between, and Ei's series for -E1_ASYMPTOTIC < z < 0."""
    import torch
    out = torch.empty_like(z)
    big = z.abs() >= E1_ASYMPTOTIC
    if big.any():
        zb = z[big]
        acc, term = torch.ones_like(zb), torch.ones_like(zb)
        for n in range(1, 13):
            term = term * n / (-zb)
            acc = acc + term
        out[big] = acc / zb
    small = (z > 0) & (z < E1_SERIES_BELOW)
    if small.any():
        zs = z[small]
        acc, term = torch.zeros_like(zs), torch.ones_like(zs)
        for k in range(1, 26):
            term = term * (-zs) / k
            acc = acc + term / k
        out[small] = torch.exp(zs) * (-EULER_GAMMA - torch.log(zs) - acc)
    mid = (z >= E1_SERIES_BELOW) & ~big
    if mid.any():
        zm = z[mid]
        b = zm + 1.0
        c = torch.full_like(zm, 1e300)
        d = 1.0 / b
        h = d.clone()
        for i in range(1, E1_FRACTION_TERMS):
            an = -float(i * i)
            b = b + 2.0
            d = 1.0 / (an * d + b)
            c = b + an / c
            h = h * (c * d)
        out[mid] = h
    neg = (z < 0) & ~big
    if neg.any():
        x = -z[neg]
        acc, term = torch.zeros_like(x), torch.ones_like(x)
        for k in range(1, EI_SERIES_TERMS):
            term = term * x / k
            acc = acc + term / k
        out[neg] = -torch.exp(-x) * (EULER_GAMMA + torch.log(x) + acc)
    return out


_E1S = None


def e1s(z):
    """exp(z) E1(z), differentiable: d/dz = e1s(z) - 1/z. Pure torch, so it runs where z is (the card)."""
    global _E1S
    import torch
    if _E1S is None:
        class E1S(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                v = _e1s_forward(x)
                ctx.save_for_backward(x, v)
                return v

            @staticmethod
            def backward(ctx, g):
                x, v = ctx.saved_tensors
                return g * (v - 1.0 / x)
        _E1S = E1S
    return _E1S.apply(z)


def moments(X, n_max: int = 8) -> list:
    """[m_0 .. m_n_max] of float64 X >= 0: m_n = int_0^1 v^n exp(-X v) dv (a Taylor series under 1, else the upward
    recurrence)."""
    import torch
    small = X < 1.0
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


def dphi(x):
    """phi'(x) = (e^x (x - 1) + 1) / x^2, 1/2 + x/3 + x^2/8 under PHI_SERIES."""
    import torch
    small = x.abs() < PHI_SERIES
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 0.5 + x / 3 + x * x / 8, (torch.exp(safe) * (safe - 1) + 1) / (safe * safe))


_MSMALL = None


def mean_transmittance_small(X, q):
    """(1/L) int_0^L exp(-tau(s)) ds for |q| < Q_SMALL: phi(q) sum_{n<=8} (-expm1(q))^n m_n(X), as a Function whose
    backward is closed form (dm_n/dX = -m_{n+1}) and keeps only X and q, so a band's graph stays small."""
    global _MSMALL
    import torch
    if _MSMALL is None:
        class MSmall(torch.autograd.Function):
            @staticmethod
            def forward(ctx, X, q):
                m = moments(X, 8)
                eps = torch.expm1(q)
                ctx.save_for_backward(X, q)
                return phi(q) * sum((-eps) ** n * m[n] for n in range(9))

            @staticmethod
            def backward(ctx, g):
                X, q = ctx.saved_tensors
                m = moments(X, 9)
                eps = torch.expm1(q)
                ph = phi(q)
                d_x = -ph * sum((-eps) ** n * m[n + 1] for n in range(9))
                d_q = (dphi(q) * sum((-eps) ** n * m[n] for n in range(9))
                       - ph * torch.exp(q) * sum(n * (-eps) ** (n - 1) * m[n] for n in range(1, 9)))
                return g * d_x, g * d_q
        _MSMALL = MSmall
    return _MSMALL.apply(X, q)


def segment_b(length, l_in, l_out):
    """(X, B) in float64: a segment's optical depth and its linear-colour term B = (1/L) int_0^L exp(-tau(s)) ds -
    exp(-X), exact for log-linear density (lindens.py's docstring): [e1s(z1) - exp(-X) e1s(z2)] / q, z1 = L sigma_in /
    q, z2 = z1 exp(q), q = l_out - l_in, and under |q| < Q_SMALL phi(q) sum_n (-expm1(q))^n m_n(X). A segment adds
    T [c_in (A - B) + c_out B], A = 1 - exp(-X)."""
    import torch
    a = l_in.double().clamp(-LOG_MAX, LOG_MAX)
    q = l_out.double().clamp(-LOG_MAX, LOG_MAX) - a
    p = length.double() * torch.exp(a)
    X = p * phi(q)
    small = q.abs() < Q_SMALL
    qs = torch.where(small, q, torch.zeros_like(q))
    xs = torch.where(small, X, torch.zeros_like(X))
    mean_t = mean_transmittance_small(xs, qs)
    qe = torch.where(small, torch.ones_like(q), q)
    z1 = torch.where(small, torch.ones_like(q), p / qe)
    z2 = torch.where(small, torch.full_like(q, 2.0), z1 * torch.exp(qe))
    xe = torch.where(small, torch.ones_like(X), X)
    mean_e = (e1s(z1) - torch.exp(-xe) * e1s(z2)) / qe
    return X, torch.where(small, mean_t, mean_e) - torch.exp(-X)


COLOUR_TERMS = ("exact", "const", "mid")  # per-vertex colour's B: exact (segment_b), or a cheap one (lindens' screen)


def colour_term(meta: dict) -> str:
    """A model's colour term from its meta (fit.py's recipe["colour_term"]); a model without one is "exact"."""
    term = (meta.get("recipe") or {}).get("colour_term", "exact")
    if term not in COLOUR_TERMS:
        raise ValueError(f"colour_term is one of {COLOUR_TERMS}, not {term!r}")
    return term


def segment_colour_b(length, l_in, l_out, term: str = "exact"):
    """(X, B) in float64 under a colour term: "exact" is segment_b; "const" takes B as for a constant density of the
    segment's depth X (tetref's linear_segment, the corner-colour layout's B over per-tet density); "mid" weighs the
    two ends equally, B = A / 2. The edge ball (2026-11-26): both cheap terms within 0.06 dB of exact."""
    from tetref import vectorized as tv
    if term == "exact":
        return segment_b(length, l_in, l_out)
    if term not in COLOUR_TERMS:
        raise ValueError(f"colour_term is one of {COLOUR_TERMS}, not {term!r}")
    X = segment_tau(length, l_in, l_out)
    A, B = tv.linear_segment(X)
    return X, B if term == "const" else A / 2


def colour_ratio(X, B):
    """B / A in [0, 1] (A = 1 - exp(-X)): the weight of c_out in the segment's effective colour c_in + (c_out - c_in)
    B / A; 1/2 where A underflows (the segment adds nothing then)."""
    import torch
    A = -torch.expm1(-X)
    ok = A > 1e-300
    return torch.where(ok, B / torch.where(ok, A, torch.ones_like(A)), torch.full_like(A, 0.5)).clamp(0.0, 1.0)


LAM_SLACK = 0.25  # colour_weights: barycentrics within [-LAM_SLACK, 1 + LAM_SLACK], their sum within LAM_SLACK of 1
GUARD_COUNT = None  # while fit.py counts (its training forwards): a 0-d int64 tensor colour_weights adds its rows to


def colour_weights(lam):
    """The corner colours' weights [M, 4] at a segment's end from its plane barycentrics: lam / sum(lam), so a
    constant colour stays constant (float32 plane barycentrics of thin tets miss the sum by about 1e-4 on the 6M
    meshes, calib_vcolour's check, 2026-11-26). On a row that is not a barycentric (a value outside [-LAM_SLACK,
    1 + LAM_SLACK], a sum more than LAM_SLACK from 1, or a non-finite quotient: a sliver's float32 planes, where
    the sum can come out 0 and 0 / 0 is NaN; ficus vcol-10k, 2026-11-27) the row clamped to [0, 1] and scaled to
    sum 1 (a quarter each where nothing is left). Bit for bit lam / sum(lam) on every other row. The plain branch
    divides by the sum only where the sum is within LAM_SLACK of 1: autograd differentiates the branch torch.where
    drops, so a zero sum would give NaN gradients once lam carries one (vertex motion)."""
    import torch
    s = lam.sum(1, keepdim=True)
    ok_s = (s - 1).abs() <= LAM_SLACK
    plain = lam / torch.where(ok_s, s, torch.ones_like(s))
    ok = ((lam >= -LAM_SLACK) & (lam <= 1 + LAM_SLACK)).all(1, keepdim=True) & ok_s
    ok = ok & torch.isfinite(plain).all(1, keepdim=True)
    if GUARD_COUNT is not None:  # on the device: no sync
        GUARD_COUNT.add_((~ok).sum().to(GUARD_COUNT.device))
    c = torch.nan_to_num(lam, nan=0.0).clamp(0.0, 1.0)
    cs = c.sum(1, keepdim=True)
    fallback = torch.where(cs > 0, c / torch.where(cs > 0, cs, torch.ones_like(cs)), torch.full_like(c, 0.25))
    return torch.where(ok, plain, fallback)


def end_logs(mesh: dict, vertex_log, tet, lam_in, lam_out):
    """(l_in, l_out) of each segment from its tet's four vertex values and its entry and exit barycentrics."""
    corners = vertex_log.clamp(-LOG_MAX, LOG_MAX)[mesh["tets"][tet]]  # [M, 4]: clamped per vertex, then interpolated
    return (lam_in * corners).sum(1), (lam_out * corners).sum(1)


def render(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND, chunk_rows: int | None = None,
           sort: str | None = None, colour_term: str = "exact"):
    """[H, W, 3] of a model in either density layout; mesh is tetref.prepare's. colour_term (COLOUR_TERMS; the
    model's, colour_term(meta)) is per-vertex colour's B, and must be "exact" for any other colour layout."""
    import torch
    from tetref import vectorized as tv
    chunk_rows = tv.CHUNK_ROWS if chunk_rows is None else chunk_rows
    sort = tv.SORT if sort is None else sort
    if colour_term not in COLOUR_TERMS:
        raise ValueError(f"colour_term is one of {COLOUR_TERMS}, not {colour_term!r}")
    if colour_term != "exact" and (layout(params) != "vertex" or spec.color_kind(params) != "vertex"):
        raise ValueError("a cheap colour term is per-vertex colour's, over the vertex field")
    if layout(params) == "tet":
        return tv.render(mesh, params, camera, background, chunk_rows, sort)
    kind = spec.color_kind(params)
    if kind not in COLORS:
        raise ValueError(f"{KEY} takes the colour layouts {COLORS}")
    vlog = params[KEY]
    sh = params[spec.COLOR_KEYS[kind]]
    dtype, device = sh.dtype, sh.device
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, dtype, device)
    c0, c1, r0, r1 = tv.screen_boxes(mesh, w2c, K, W, H)
    rgb = tv.colors(mesh, sh, origin) if kind == "tet" else tv.corner_colors(mesh, params, "vertex", origin)
    bands = []
    for row0 in range(0, H, chunk_rows):
        row1 = min(row0 + chunk_rows, H)
        n_pixels = (row1 - row0) * W
        with torch.no_grad():
            pix, tet = tv.band_pairs(c0, c1, r0, r1, row0, row1, W)
            t_in, length, hit, nd, room = tv.segments(mesh, origin, dirs, pix, tet, planes=True)
            pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
            lam_in, lam_out = tv.plane_barycentrics(mesh, tet, t_in, length, nd[hit], room[hit])
            o = tv.order(pix - row0 * W, t_in, sort)
            pix, tet, length, lam_in, lam_out = pix[o] - row0 * W, tet[o], length[o], lam_in[o], lam_out[o]
            first, run = tv.runs(pix)
        l_in, l_out = end_logs(mesh, vlog, tet, lam_in.to(vlog.dtype), lam_out.to(vlog.dtype))
        if kind == "tet":
            tau = segment_tau(length, l_in, l_out)
        else:
            tau, B = segment_colour_b(length, l_in, l_out, colour_term)
        log_t, total = tv.log_transmittance_float64(tau, first, run)
        if kind == "tet":
            weight = (torch.exp(log_t) * -torch.expm1(-tau)).to(dtype)
            seg = weight[:, None] * rgb[tet]
        else:  # T [c_in (A - B) + c_out B]
            trans = torch.exp(log_t)
            corners = rgb[tet]  # the colour weights sum to 1 (trainer.unit_sum's reason)
            c_in = (colour_weights(lam_in).to(dtype)[:, :, None] * corners).sum(1)
            c_out = (colour_weights(lam_out).to(dtype)[:, :, None] * corners).sum(1)
            seg = ((trans * (-torch.expm1(-tau) - B)).to(dtype)[:, None] * c_in
                   + (trans * B).to(dtype)[:, None] * c_out)
        image = torch.zeros(n_pixels, 3, dtype=dtype, device=device).index_add(0, pix, seg)
        left = torch.zeros(n_pixels, dtype=total.dtype, device=device).index_add(0, pix[first], total)
        bands.append(image + background * torch.exp(-left).to(dtype)[:, None])
    return torch.cat(bands).reshape(H, W, 3)


def oracle_render(vertices, tets, vertex_log, sh, camera: dict, background: float = spec.BACKGROUND) -> np.ndarray:
    """[H, W, 3] float64, ray by ray and tet by tet (spec.oracle_render's route) for a per-vertex density."""
    vertices = np.asarray(vertices, np.float64)
    tets = np.asarray(tets)
    vlog = np.clip(np.asarray(vertex_log, np.float64), -LOG_MAX, LOG_MAX)
    origin, dirs = spec.rays(camera)
    view = vertices[tets].mean(axis=1) - origin
    colour = spec.sh_color(sh, view / np.linalg.norm(view, axis=1, keepdims=True))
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
            a = float(lam_in @ vlog[tets[t]])
            b = float(lam_out @ vlog[tets[t]])
            x = b - a
            ph = 1 + x / 2 + x * x / 6 if abs(x) < PHI_SERIES else math.expm1(x) / x
            tau = length * math.exp(a) * ph
            acc += transmittance * -math.expm1(-tau) * colour[t]
            transmittance *= math.exp(-tau)
        out[p] = acc + transmittance * background
    return out.reshape(int(camera["height"]), int(camera["width"]), 3)
