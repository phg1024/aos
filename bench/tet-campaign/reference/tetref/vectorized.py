"""The reference renderer: plain, vectorized PyTorch with autograd, no per-tet Python loop.

    mesh = prepare(vertices, tets)               # once per mesh: face planes, centroids
    image = render(mesh, params, camera)         # [H, W, 3], differentiable in params

params: {"density": [T] raw densities, "sh": [T, 4, 3]}. The model is spec.py's. Per camera:
1. project: the rays of every pixel, and each tet's screen bounding box from its 4 projected
   vertices (every vertex must be in front of the camera; the scenes' cameras are outside the cube);
2. candidates: for each band of chunk_rows pixel rows, every (pixel, tet) pair whose pixel center
   lies in the tet's box, built with repeat_interleave, never a Python loop over tets;
3. exact segments: entry and exit from the tet's four outward face planes, n . x <= b: a face with
   n . d < 0 bounds t from below, n . d > 0 from above (t <= (b - n . o) / (n . d)); pairs whose
   interval is empty are dropped. No gradient flows here: the vertices are fixed;
4. order: torch.sort by entry, then a stable sort by pixel, so each pixel's segments are front to back;
5. compositing: tau = sigma * length; within each pixel's run, the exclusive cumulative sum of tau
   (in float64: a float32 running sum over millions of pairs would lose the small differences) gives
   T_in = exp(-sum before); weight = T_in (1 - exp(-tau)); index_add of weight * color into the band's
   pixels, and the background times exp(-total tau).
The bands are the chunks: a band's candidate pairs are built, intersected and composited, and only
its surviving segments stay in the graph. chunk_rows is the reference's one size knob; the freeze
sets it to the fastest value that fits, and records it.
"""

from __future__ import annotations

import torch

from . import spec

CHUNK_ROWS = 64


def prepare(vertices, tets, dtype=torch.float32, device=None, neighbors=None) -> dict:
    """The mesh as the renderer uses it: vertices, tets, unit outward face normals [T, 4, 3] and
    offsets [T, 4] (face i is opposite vertex i), and centroids [T, 3]. neighbors is accepted for the
    renderer interface (tetloop passes it) and not used."""
    v = torch.as_tensor(vertices, dtype=torch.float64, device=device)
    t = torch.as_tensor(tets, dtype=torch.long, device=device)
    p = v[t]  # [T, 4, 3]
    normals, offsets = [], []
    for i in range(4):  # the four faces, not the tets
        a, b, c = (p[:, j] for j in range(4) if j != i)
        n = torch.linalg.cross(b - a, c - a)
        n = n / n.norm(dim=-1, keepdim=True)
        # Outward: the opposite vertex lies on the inner side.
        n = torch.where(((p[:, i] - a) * n).sum(-1, keepdim=True) > 0, -n, n)
        normals.append(n)
        offsets.append((n * a).sum(-1))
    return {"vertices": v.to(dtype), "tets": t, "normals": torch.stack(normals, 1).to(dtype),
            "offsets": torch.stack(offsets, 1).to(dtype), "centroids": p.mean(1).to(dtype)}


def camera_rays(camera: dict, dtype, device):
    """The center [3], unit directions [H * W, 3] and the world-to-camera transform, as tensors."""
    w2c = torch.as_tensor(camera["w2c"], dtype=torch.float64, device=device)
    K = torch.as_tensor(camera["K"], dtype=torch.float64, device=device)
    W, H = int(camera["width"]), int(camera["height"])
    c2w = torch.linalg.inv(w2c)
    ii, jj = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=device) + 0.5,
                            torch.arange(W, dtype=torch.float64, device=device) + 0.5, indexing="ij")
    cam = torch.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], torch.ones_like(jj)], -1).reshape(-1, 3)
    d = cam @ c2w[:3, :3].T
    d = d / d.norm(dim=-1, keepdim=True)
    return c2w[:3, 3].to(dtype), d.to(dtype), w2c, K


def screen_boxes(mesh: dict, w2c, K, W: int, H: int):
    """Each tet's inclusive pixel column and row ranges [T] x 4 (empty where off screen)."""
    v = mesh["vertices"].to(torch.float64)
    cam = v @ w2c[:3, :3].T + w2c[:3, 3]
    if not (cam[:, 2] > 1e-6).all():
        raise ValueError("a mesh vertex is not in front of the camera; the reference renders cameras outside the mesh")
    u = cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2]
    w = cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2]
    tu, tw = u[mesh["tets"]], w[mesh["tets"]]  # [T, 4]
    # Pixel j's center is j + 0.5: the columns whose centers lie in [u_min, u_max].
    c0 = torch.ceil(tu.min(1).values - 0.5).clamp(min=0).long()
    c1 = torch.floor(tu.max(1).values - 0.5).clamp(max=W - 1).long()
    r0 = torch.ceil(tw.min(1).values - 0.5).clamp(min=0).long()
    r1 = torch.floor(tw.max(1).values - 0.5).clamp(max=H - 1).long()
    return c0, c1, r0, r1


def band_pairs(c0, c1, r0, r1, row0: int, row1: int, W: int):
    """(pixel, tet) candidate pairs for rows [row0, row1): every pixel of the band in a tet's box."""
    rr0, rr1 = r0.clamp(min=row0), r1.clamp(max=row1 - 1)
    keep = torch.nonzero((c0 <= c1) & (rr0 <= rr1)).squeeze(1)
    width = (c1 - c0 + 1)[keep]
    counts = width * (rr1 - rr0 + 1)[keep]
    total = int(counts.sum())
    if total == 0:
        empty = torch.empty(0, dtype=torch.long, device=c0.device)
        return empty, empty
    tet = torch.repeat_interleave(keep, counts)
    start = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    local = torch.arange(total, device=c0.device) - start
    w = torch.repeat_interleave(width, counts)
    col = c0[tet] + local % w
    row = rr0[tet] + local // w
    return row * W + col, tet


def segments(mesh: dict, origin, dirs, pix, tet):
    """Entry and length along each pair's ray, and which pairs meet: from the face planes."""
    n = mesh["normals"][tet]  # [M, 4, 3]
    nd = (n * dirs[pix][:, None, :]).sum(-1)  # n . d
    room = mesh["offsets"][tet] - (n * origin).sum(-1)  # b - n . o
    ratio = room / torch.where(nd == 0, torch.ones_like(nd), nd)
    inf = torch.full_like(ratio, float("inf"))
    t_in = torch.where(nd < 0, ratio, -inf).max(1).values.clamp(min=0)
    t_out = torch.where(nd > 0, ratio, inf).min(1).values
    parallel_outside = ((nd == 0) & (room < 0)).any(1)
    hit = (t_out > t_in) & ~parallel_outside
    return t_in, t_out - t_in, hit


def colors(mesh: dict, sh, origin):
    """Each tet's RGB at its view direction (camera center to centroid), as spec.sh_color."""
    view = mesh["centroids"] - origin
    view = view / view.norm(dim=-1, keepdim=True)
    x, y, z = view[:, 0:1], view[:, 1:2], view[:, 2:3]
    c = spec.SH_C0 * sh[:, 0] - spec.SH_C1 * y * sh[:, 1] + spec.SH_C1 * z * sh[:, 2] - spec.SH_C1 * x * sh[:, 3]
    return (c + 0.5).clamp(min=0.0)


def composite(pix, t_in, length, tet, sigma, rgb, n_pixels: int, background: float):
    """Front-to-back compositing of segments into n_pixels pixels; pix is local to the band."""
    order = torch.sort(t_in, stable=True).indices
    order = order[torch.sort(pix[order], stable=True).indices]
    pix, length, tet = pix[order], length[order], tet[order]
    tau = sigma[tet] * length
    tau64 = tau.to(torch.float64)
    cum = torch.cumsum(tau64, 0)
    first = torch.ones_like(pix, dtype=torch.bool)
    first[1:] = pix[1:] != pix[:-1]
    run = torch.cumsum(first.long(), 0) - 1
    before_run = (cum - tau64)[first]  # the running sum just before each pixel's first segment
    log_t_in = -(cum - tau64 - before_run[run])
    weight = (torch.exp(log_t_in) * -torch.expm1(-tau64)).to(rgb.dtype)
    image = torch.zeros(n_pixels, 3, dtype=rgb.dtype, device=rgb.device)
    image = image.index_add(0, pix, weight[:, None] * rgb[tet])
    total = torch.zeros(n_pixels, dtype=torch.float64, device=rgb.device).index_add(0, pix, tau64)
    return image + background * torch.exp(-total).to(rgb.dtype)[:, None]


def render(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND,
           chunk_rows: int = CHUNK_ROWS):
    """[H, W, 3] in params' dtype and device."""
    density, sh = params["density"], params["sh"]
    dtype, device = density.dtype, density.device
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = camera_rays(camera, dtype, device)
    c0, c1, r0, r1 = screen_boxes(mesh, w2c, K, W, H)
    sigma = torch.nn.functional.softplus(density)
    rgb = colors(mesh, sh, origin)
    bands = []
    for row0 in range(0, H, chunk_rows):  # the chunks: bands of pixel rows
        row1 = min(row0 + chunk_rows, H)
        with torch.no_grad():
            pix, tet = band_pairs(c0, c1, r0, r1, row0, row1, W)
            t_in, length, hit = segments(mesh, origin, dirs, pix, tet)
            pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
        bands.append(composite(pix - row0 * W, t_in, length, tet, sigma, rgb, (row1 - row0) * W, background))
    return torch.cat(bands).reshape(H, W, 3)
