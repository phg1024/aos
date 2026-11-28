"""What a tet render is, in numpy: the model, the camera, and a slow per-ray oracle. No PyTorch.

The model: a fixed tet mesh (tetmesh.py), a raw density s per tet, and color as degree-1 spherical
harmonics (the DC term and the three linear terms, per channel) in one of three layouts, COLORS:
- "tet": one SH set per tet, sh [T, 4, 3]; the tet's color is constant, at the view direction from
  the camera's center to the tet's centroid;
- "corner": one SH set per tet corner, corner_sh [T, 4, 4, 3]; discontinuous across faces;
- "vertex": one SH set per mesh vertex, vertex_sh [V, 4, 3], shared by the tets around it, so the
  color is continuous across faces.
  For "corner" and "vertex" each corner's color is at the direction from the camera to its vertex,
  and inside a tet the color is the barycentric interpolation of its four corners' colors.
SH are evaluated as 3DGS does: C0 sh0 - C1 y sh1 + C1 z sh2 - C1 x sh3 + 0.5, clamped below at 0.
- Density: sigma = softplus(s), per unit length along the ray, constant in a tet.
- Or, the "vertex" density layout (DENSITY_LAYOUTS; the high-quality reference, decisions 22 and 23): a log
  density per mesh vertex, vertex_log_density [V], each value clamped to [-LOG_MAX, LOG_MAX] and then
  interpolated barycentrically inside a tet, so l runs linearly along a segment from l_in to l_out and
      x = l exp(l_in) phi(l_out - l_in),  phi(q) = expm1(q) / q  (1 + q/2 + q^2/6 under PHI_SERIES).
  Its colour is "tet" (constant, as above) or "vertex"; with "vertex" the corners' colour weights at each end
  are colour_weights(lambda), the barycentrics scaled to sum to 1 (a row that is not a barycentric, a
  sliver's float32 planes, clamped to [0, 1] first, a quarter each when nothing is left), and B is the one
  above for a constant density of the segment's x (the "const" colour term the reference was fitted under).
- A ray meets a tet over [t_in, t_out] (t is length along the unit ray direction, t >= 0), length l,
  x = sigma l. Barycentric coordinates are affine along a ray, so the color is linear in the segment,
  from c_in at the entry to c_out at the exit, and the segment contributes exactly
      T_in [c_in A + (c_out - c_in) B],  A = 1 - exp(-x),  B = A / x - exp(-x)
  (the integral of sigma exp(-sigma s) c(s) over s in [0, l]); for small x, B's series
  x/2 - x^2/3 + x^3/8 - x^4/30 + x^5/144 (linear_segment). A constant color is c_in = c_out = c: T_in A c.
  T_in = exp(-(the sum of sigma * length over the segments before it)). The background (white, 1.0)
  is added with the transmittance left.
The camera: {"w2c": [4, 4] OpenCV world-to-camera, "K": [3, 3], "width": W, "height": H}. Pixel
(row i, column j) has its ray through (j + 0.5, i + 0.5), as blender.py's intrinsics put the centers.

oracle_render() loops over pixels and tets and finds each segment from barycentric coordinates, an
independent route from tetref.render's face planes; it is for tests on small meshes only.
"""

from __future__ import annotations

import math

import numpy as np

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
BACKGROUND = 1.0
COLORS = ("tet", "corner", "vertex")
COLOR_KEYS = {"tet": "sh", "corner": "corner_sh", "vertex": "vertex_sh"}
DENSITY_LAYOUTS = ("tet", "vertex")
DENSITY_KEYS = {"tet": "density", "vertex": "vertex_log_density"}
VERTEX_COLORS = ("tet", "vertex")  # the colour layouts over the vertex density
LOG_MAX = 30.0  # a vertex's log density is clamped to [-LOG_MAX, LOG_MAX] before interpolation
PHI_SERIES = 1e-4  # phi's series under this |q|
LAM_SLACK = 0.25  # colour_weights: a row within [-LAM_SLACK, 1 + LAM_SLACK], its sum within LAM_SLACK of 1
SERIES_BELOW = 1e-2  # linear_segment's B: the series below this x, the closed form above


def color_kind(params: dict) -> str:
    """Which layout a params dict holds: exactly one of sh, corner_sh, vertex_sh."""
    kinds = [k for k, key in COLOR_KEYS.items() if key in params]
    if len(kinds) != 1:
        raise ValueError(f"params must hold exactly one of {sorted(COLOR_KEYS.values())}")
    return kinds[0]


def density_layout(params: dict) -> str:
    """Which density layout a params dict holds: exactly one of density, vertex_log_density; a vertex density's
    colour is "sh" or "vertex_sh"."""
    have = [k for k, key in DENSITY_KEYS.items() if key in params]
    if len(have) != 1:
        raise ValueError(f"params must hold exactly one of {sorted(DENSITY_KEYS.values())}")
    if have[0] == "vertex" and color_kind(params) not in VERTEX_COLORS:
        raise ValueError(f"a vertex density takes the colour layouts {VERTEX_COLORS}")
    return have[0]


def phi(q: float) -> float:
    """expm1(q) / q, 1 at 0 (its series under PHI_SERIES)."""
    return 1 + q / 2 + q * q / 6 if abs(q) < PHI_SERIES else math.expm1(q) / q


def colour_weights(lam: np.ndarray) -> np.ndarray:
    """A segment end's corner-colour weights [4] from its barycentrics [4]: lam / sum(lam); on a row that is not a
    barycentric (a value outside [-LAM_SLACK, 1 + LAM_SLACK], a sum more than LAM_SLACK from 1, or a non-finite
    quotient) the row clamped to [0, 1] and scaled to sum 1, a quarter each when nothing is left."""
    lam = np.asarray(lam, np.float64)
    s = lam.sum()
    if abs(s - 1) <= LAM_SLACK and ((lam >= -LAM_SLACK) & (lam <= 1 + LAM_SLACK)).all():
        w = lam / s
        if np.isfinite(w).all():
            return w
    c = np.clip(np.nan_to_num(lam, nan=0.0), 0.0, 1.0)
    return c / c.sum() if c.sum() > 0 else np.full(4, 0.25)


def linear_segment(x):
    """(A, B) of a segment of optical depth x: A = 1 - exp(-x), B = A / x - exp(-x)."""
    x = np.asarray(x, np.float64)
    A = -np.expm1(-x)
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = A / np.where(x < SERIES_BELOW, 1.0, x) - np.exp(-x)
    series = x / 2 - x ** 2 / 3 + x ** 3 / 8 - x ** 4 / 30 + x ** 5 / 144
    return A, np.where(x < SERIES_BELOW, series, exact)


def softplus(x):
    x = np.asarray(x, np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def softplus_inverse(y: float) -> float:
    return float(y + math.log(-math.expm1(-y)))


def rays(camera: dict) -> tuple[np.ndarray, np.ndarray]:
    """The camera's center [3] and its unit ray directions [H * W, 3] in world space, row by row."""
    w2c = np.asarray(camera["w2c"], np.float64)
    K = np.asarray(camera["K"], np.float64)
    W, H = int(camera["width"]), int(camera["height"])
    c2w = np.linalg.inv(w2c)
    jj, ii = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    cam = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], axis=-1).reshape(-1, 3)
    d = cam @ c2w[:3, :3].T
    return c2w[:3, 3].copy(), d / np.linalg.norm(d, axis=1, keepdims=True)


def sh_color(sh: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """RGB [..., 3] of degree-1 SH [..., 4, 3] at unit directions [..., 3]."""
    sh = np.asarray(sh, np.float64)
    x, y, z = (np.asarray(direction, np.float64)[..., k:k + 1] for k in range(3))
    c = SH_C0 * sh[..., 0, :] - SH_C1 * y * sh[..., 1, :] + SH_C1 * z * sh[..., 2, :] - SH_C1 * x * sh[..., 3, :]
    return np.maximum(c + 0.5, 0.0)


def segment_barycentric(tet_vertices: np.ndarray, origin: np.ndarray, direction: np.ndarray, full: bool = False):
    """(t_in, t_out) of the ray origin + t direction (t >= 0) inside the tet, or None; with full,
    also the barycentric coordinates [4] at the entry and at the exit."""
    v = np.asarray(tet_vertices, np.float64)
    M = np.stack([v[1] - v[0], v[2] - v[0], v[3] - v[0]], axis=1)
    Minv = np.linalg.inv(M)
    a3 = Minv @ (origin - v[0])
    b3 = Minv @ direction
    a = np.concatenate([[1.0 - a3.sum()], a3])  # barycentric coordinates at t = 0
    b = np.concatenate([[-b3.sum()], b3])  # and their rate of change along the ray
    t_in, t_out = 0.0, math.inf
    for ai, bi in zip(a, b):
        if bi > 0:
            t_in = max(t_in, -ai / bi)
        elif bi < 0:
            t_out = min(t_out, -ai / bi)
        elif ai < 0:
            return None
    if not t_out > t_in:
        return None
    return (t_in, t_out, a + t_in * b, a + t_out * b) if full else (t_in, t_out)


def oracle_render(vertices, tets, density_raw, sh, camera: dict, background: float = BACKGROUND,
                  color: str = "tet", density: str = "tet") -> np.ndarray:
    """[H, W, 3] float64, ray by ray and tet by tet; sh in color's layout (COLORS); density_raw the raw density
    per tet, or with density "vertex" the log density per vertex (VERTEX_COLORS then)."""
    vertices = np.asarray(vertices, np.float64)
    tets = np.asarray(tets)
    if density not in DENSITY_LAYOUTS:
        raise ValueError(f"density is one of {DENSITY_LAYOUTS}, not {density!r}")
    if density == "vertex" and color not in VERTEX_COLORS:
        raise ValueError(f"a vertex density takes the colour layouts {VERTEX_COLORS}")
    if density == "tet":
        sigma = softplus(density_raw)
    else:
        vlog = np.clip(np.asarray(density_raw, np.float64), -LOG_MAX, LOG_MAX)
    origin, dirs = rays(camera)
    if color == "tet":
        view = vertices[tets].mean(axis=1) - origin
        flat = sh_color(sh, view / np.linalg.norm(view, axis=1, keepdims=True))
        corners = np.repeat(flat[:, None, :], 4, axis=1)
    else:
        vdir = vertices - origin
        vdir /= np.linalg.norm(vdir, axis=1, keepdims=True)
        if color == "corner":
            corners = sh_color(sh, vdir[tets])  # [T, 4, 3]
        elif color == "vertex":
            corners = sh_color(sh, vdir)[tets]
        else:
            raise ValueError(f"color is one of {COLORS}, not {color!r}")
    out = np.empty((len(dirs), 3))
    for p, d in enumerate(dirs):
        segments = []
        for t, tet in enumerate(tets):
            seg = segment_barycentric(vertices[tet], origin, d, full=True)
            if seg is not None:
                segments.append((seg[0], seg[1] - seg[0], t, seg[2], seg[3]))
        segments.sort(key=lambda s_: s_[0])
        acc, transmittance = np.zeros(3), 1.0
        for _, length, t, lam_in, lam_out in segments:
            if density == "tet":
                x = sigma[t] * length
                c_in, c_out = lam_in @ corners[t], lam_out @ corners[t]
            else:
                a, b = float(lam_in @ vlog[tets[t]]), float(lam_out @ vlog[tets[t]])
                x = length * math.exp(a) * phi(b - a)
                c_in, c_out = colour_weights(lam_in) @ corners[t], colour_weights(lam_out) @ corners[t]
            A, B = linear_segment(x)
            acc += transmittance * (c_in * A + (c_out - c_in) * B)
            transmittance *= math.exp(-x)
        out[p] = acc + transmittance * background
    return out.reshape(int(camera["height"]), int(camera["width"]), 3)
