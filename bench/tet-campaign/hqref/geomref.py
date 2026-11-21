"""tetref's render with gradients to the vertices too: stage 2's reference (MOVING.md), plain PyTorch, any dtype.

    image = render(vertices, tets, params, camera)   # [H, W, 3], differentiable in vertices and params

vertices [V, 3] (a leaf with requires_grad, or not), tets [T, 4] positively oriented, params as tetref's ("sh" or
"corner_sh"). It is tetref.vectorized's render with three changes, and the same image:
1. The mesh's face planes, heights and centroids (planes()) are computed from the vertices under autograd every
   call, as tetref.prepare computes them.
2. Under no_grad, as tetref does, the screen boxes, the candidate pairs and the plane test pick each hit and,
   new, which face the ray enters by and which it leaves by (faces()): the argmax of the entry ratios over the
   faces with n . d < 0, the argmin of the exit ratios over n . d > 0.
3. With gradient, each hit's entry and exit are recomputed from those two faces' planes alone (exact()):
   t = (b - n . o) / (n . d), the entry 0 where the camera is inside the tet (tetref's clamp). The corner layout's
   barycentric coordinates come from all four planes and heights, as tetref.plane_barycentrics.
The colours' view directions (to the centroid, or to each vertex) depend on the vertices too, under autograd.
Within one topology (the same hits, the same entry and exit faces) the image is a smooth function of the vertices
and this is its exact derivative. A ray that changes tets as a vertex moves (an edge or a silhouette crossing)
has no term here: the visibility term Radiant Foam and Radiance Meshes also leave out. The CUDA geometry backward
(stage 2.2) is checked against this in float64, and this against central finite differences (test_hqref).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

from tetref import spec  # noqa: E402
from tetref import vectorized as tv  # noqa: E402


def planes(vertices, tets) -> dict:
    """tetref.prepare's mesh, in vertices' dtype, differentiable in vertices: unit outward normals [T, 4, 3]
    (face i opposite vertex i), offsets [T, 4], heights [T, 4] (each face's height over its opposite vertex) and
    centroids [T, 3]."""
    t = torch.as_tensor(tets, dtype=torch.long, device=vertices.device)
    p = vertices[t]
    normals, offsets = [], []
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        n = torch.linalg.cross(b - a, c - a)
        n = n / n.norm(dim=-1, keepdim=True)
        n = torch.where(((p[:, i] - a) * n).sum(-1, keepdim=True) > 0, -n, n)
        normals.append(n)
        offsets.append((n * a).sum(-1))
    normals, offsets = torch.stack(normals, 1), torch.stack(offsets, 1)
    heights = offsets - (normals * p).sum(-1)
    return {"vertices": vertices, "tets": t, "normals": normals, "offsets": offsets, "centroids": p.mean(1),
            "heights": heights}


def faces(mesh: dict, origin, dirs, pix, tet):
    """tetref.segments' test (no gradient), and for each pair the entry face, the exit face, and whether the
    entry was clamped to 0 (the camera inside the tet): (entry [M], exit [M], clamped [M], hit [M])."""
    n = mesh["normals"][tet]
    nd = (n * dirs[pix][:, None, :]).sum(-1)
    room = mesh["offsets"][tet] - (n * origin).sum(-1)
    ratio = room / torch.where(nd == 0, torch.ones_like(nd), nd)
    inf = torch.full_like(ratio, float("inf"))
    t_in, entry = torch.where(nd < 0, ratio, -inf).max(1)
    t_out, exit_ = torch.where(nd > 0, ratio, inf).min(1)
    clamped = t_in <= 0
    t_in = t_in.clamp(min=0)
    parallel_outside = ((nd == 0) & (room < 0)).any(1)
    hit = (t_out > t_in) & ~parallel_outside
    return entry, exit_, clamped, hit


def exact(mesh: dict, origin, dirs, pix, tet, entry, exit_, clamped, linear: bool):
    """(t_in, length, barycentrics or None) of each hit from its entry and exit planes, with gradient."""
    d = dirs[pix]

    def along(face):
        n = mesh["normals"][tet, face]
        return (mesh["offsets"][tet, face] - (n * origin).sum(-1)) / (n * d).sum(-1)

    t_in = torch.where(clamped, torch.zeros_like(d[:, 0]), along(entry))
    length = along(exit_) - t_in
    lam = None
    if linear:
        n = mesh["normals"][tet]
        nd = (n * d[:, None, :]).sum(-1)
        room = mesh["offsets"][tet] - (n * origin).sum(-1)
        lam = tv.plane_barycentrics(mesh, tet, t_in, length, nd, room)
    return t_in, length, lam


def render(vertices, tets, params: dict, camera: dict, background: float = spec.BACKGROUND,
           chunk_rows: int = tv.CHUNK_ROWS):
    """[H, W, 3] in params' dtype: tetref's image, differentiable in vertices and params."""
    density = params["density"]
    kind = spec.color_kind(params)
    if kind == "vertex":
        raise ValueError("the geometry reference renders the tet and corner layouts")
    dtype, device = density.dtype, density.device
    vertices = vertices.to(dtype)
    mesh = planes(vertices, tets)
    fixed = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in mesh.items()}
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, dtype, device)
    c0, c1, r0, r1 = tv.screen_boxes(fixed, w2c, K, W, H)
    sigma = torch.nn.functional.softplus(density)
    rgb = tv.colors(mesh, params["sh"], origin) if kind == "tet" else tv.corner_colors(mesh, params, kind, origin)
    linear = kind != "tet"
    bands = []
    for row0 in range(0, H, chunk_rows):
        row1 = min(row0 + chunk_rows, H)
        with torch.no_grad():
            pix, tet = tv.band_pairs(c0, c1, r0, r1, row0, row1, W)
            entry, exit_, clamped, hit = faces(fixed, origin, dirs, pix, tet)
            pix, tet, entry, exit_, clamped = pix[hit], tet[hit], entry[hit], exit_[hit], clamped[hit]
        t_in, length, lam = exact(mesh, origin, dirs, pix, tet, entry, exit_, clamped, linear)
        bands.append(tv.composite(pix - row0 * W, t_in.detach(), length, tet, sigma, rgb, (row1 - row0) * W,
                                  background, tv.SORT, tv.SCAN, None, lam))
    return torch.cat(bands).reshape(H, W, 3)
