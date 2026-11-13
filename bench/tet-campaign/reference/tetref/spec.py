"""What a tet render is, in numpy: the model, the camera, and a slow per-ray oracle. No PyTorch.

The model: a fixed tet mesh (tetmesh.py) and, per tet, a raw density s and degree-1 spherical
harmonics sh [4, 3] (the DC term and the three linear terms, per color channel).
- Density: sigma = softplus(s), per unit length along the ray.
- Color: the SH evaluated at the tet's view direction, the unit vector from the camera's center to
  the tet's centroid (one direction per tet per camera), as 3DGS evaluates SH: C0 sh0 - C1 y sh1 +
  C1 z sh2 - C1 x sh3 + 0.5, clamped below at 0.
- A ray meets a tet over [t_in, t_out] (t is length along the unit ray direction, t >= 0); the tet
  contributes the exact constant-density, constant-color integral over that segment:
  T_in (1 - exp(-sigma (t_out - t_in))) c, with T_in = exp(-(the sum of sigma * length over the
  segments before it)). The background (white, 1.0) is added with the transmittance left.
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


def segment_barycentric(tet_vertices: np.ndarray, origin: np.ndarray, direction: np.ndarray):
    """(t_in, t_out) of the ray origin + t direction (t >= 0) inside the tet, or None."""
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
    return (t_in, t_out) if t_out > t_in else None


def oracle_render(vertices, tets, density_raw, sh, camera: dict, background: float = BACKGROUND) -> np.ndarray:
    """[H, W, 3] float64, ray by ray and tet by tet."""
    vertices = np.asarray(vertices, np.float64)
    tets = np.asarray(tets)
    sigma = softplus(density_raw)
    origin, dirs = rays(camera)
    centroids = vertices[tets].mean(axis=1)
    view = centroids - origin
    colors = sh_color(sh, view / np.linalg.norm(view, axis=1, keepdims=True))
    out = np.empty((len(dirs), 3))
    for p, d in enumerate(dirs):
        segments = []
        for t, tet in enumerate(tets):
            seg = segment_barycentric(vertices[tet], origin, d)
            if seg is not None:
                segments.append((seg[0], seg[1] - seg[0], t))
        segments.sort()
        acc, transmittance = np.zeros(3), 1.0
        for _, length, t in segments:
            a = math.exp(-sigma[t] * length)
            acc += transmittance * (1.0 - a) * colors[t]
            transmittance *= a
        out[p] = acc + transmittance * background
    return out.reshape(int(camera["height"]), int(camera["width"]), 3)
