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
order, runs, the float64 scan), with tau from the vertex field, and only the "sh" colour layout.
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


def layout(params: dict) -> str:
    """"tet" when params hold tetref's per-tet "density", "vertex" when they hold KEY; exactly one."""
    have = [name for name, key in (("tet", "density"), ("vertex", KEY)) if key in params]
    if len(have) != 1:
        raise ValueError(f"params must hold exactly one of density, {KEY}")
    return have[0]


def save_model(path: Path, params: dict, meta: dict) -> None:
    """A model file tetloop.load_model reads: a "tet" model through tetloop.save_model; a "vertex" model as KEY
    (float32 [V]) and "sh" (float32 [T, 4, 3]) beside the same meta, marked density "vertex"."""
    import json
    import tetloop
    if layout(params) == "tet":
        tetloop.save_model(path, params, meta)
        return
    vlog = np.asarray(params[KEY], np.float32)
    if spec.color_kind(params) != "tet":
        raise ValueError(f"{KEY} takes the per-tet colour layout (sh) only")
    sh = np.asarray(params["sh"], np.float32)
    if vlog.ndim != 1 or sh.ndim != 3 or sh.shape[1:] != (4, 3):
        raise ValueError(f"shapes {vlog.shape} and {sh.shape}: {KEY} [V], sh [T, 4, 3]")
    with open(path, "wb") as f:
        np.savez(f, **{KEY: vlog, "sh": sh},
                 meta=np.array(json.dumps(dict(meta, format=tetloop.MODEL_FORMAT, color="tet", density="vertex"),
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


def end_logs(mesh: dict, vertex_log, tet, lam_in, lam_out):
    """(l_in, l_out) of each segment from its tet's four vertex values and its entry and exit barycentrics."""
    corners = vertex_log.clamp(-LOG_MAX, LOG_MAX)[mesh["tets"][tet]]  # [M, 4]: clamped per vertex, then interpolated
    return (lam_in * corners).sum(1), (lam_out * corners).sum(1)


def render(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND, chunk_rows: int | None = None,
           sort: str | None = None):
    """[H, W, 3] of a model in either density layout; mesh is tetref.prepare's."""
    import torch
    from tetref import vectorized as tv
    chunk_rows = tv.CHUNK_ROWS if chunk_rows is None else chunk_rows
    sort = tv.SORT if sort is None else sort
    if layout(params) == "tet":
        return tv.render(mesh, params, camera, background, chunk_rows, sort)
    if spec.color_kind(params) != "tet":
        raise ValueError(f"{KEY} takes the per-tet colour layout (sh) only")
    vlog = params[KEY]
    sh = params["sh"]
    dtype, device = sh.dtype, sh.device
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, dtype, device)
    c0, c1, r0, r1 = tv.screen_boxes(mesh, w2c, K, W, H)
    rgb = tv.colors(mesh, sh, origin)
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
        tau = segment_tau(length, l_in, l_out)
        log_t, total = tv.log_transmittance_float64(tau, first, run)
        weight = (torch.exp(log_t) * -torch.expm1(-tau)).to(dtype)
        image = torch.zeros(n_pixels, 3, dtype=dtype, device=device).index_add(0, pix, weight[:, None] * rgb[tet])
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
