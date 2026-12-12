"""The reference renderer: plain, vectorized PyTorch with autograd, no per-tet Python loop.

    mesh = prepare(vertices, tets)               # once per mesh: face planes, centroids
    image = render(mesh, params, camera)         # [H, W, 3], differentiable in params

params: {"density": [T] raw densities, "sh": [T, 4, 3]}, or a vertex density, {"vertex_log_density": [V],
"sh" or "vertex_sh"} (render_vertex). The model is spec.py's. Per camera:
1. project: the rays of every pixel, and each tet's screen bounding box from its 4 projected
   vertices (every vertex must be in front of the camera; the scenes' cameras are outside the cube);
2. candidates: for each band of chunk_rows pixel rows, every (pixel, tet) pair whose pixel center
   lies in the tet's box, built with repeat_interleave, never a Python loop over tets;
3. exact segments: entry and exit from the tet's four outward face planes, n . x <= b: a face with
   n . d < 0 bounds t from below, n . d > 0 from above (t <= (b - n . o) / (n . d)); pairs whose
   interval is empty are dropped. No gradient flows here: the vertices are fixed;
4. order: torch.sort by entry, then a stable sort by pixel, so each pixel's segments are front to back
   (or, sort="key", one sort of a combined int64 key);
5. compositing: tau = sigma * length; within each pixel's run, the exclusive cumulative sum of tau
   gives T_in = exp(-sum before); weight = T_in (1 - exp(-tau)); index_add of weight * color into the
   band's pixels, and the background times exp(-total tau). scan="float64" takes one global float64
   running sum minus each run's start (a float32 running sum over millions of pairs would lose the
   small differences); scan="float32" sums each pixel's run in its own row of a dense matrix, so
   float32 stays accurate (the campaign GPU runs float64 at 1/32 of float32).
The bands are the chunks: a band's candidate pairs are built, intersected and composited, and only
its surviving segments stay in the graph. chunk_rows is the reference's one size knob; the freeze
sets it to the fastest value that fits, and records it.
"""

from __future__ import annotations

import math

import torch

from . import fast as stage
from . import spec

CHUNK_ROWS = 64
# The variants the sizing job times (order(), log_transmittance_*); the freeze keeps the fastest
# whose images match.
# s1 (20k points, 400 px): the key sort saved about 2% of a step (317 against 325 ms); the float32 scan
# saved nothing in all (its backward was slower), so the float64 scan stays: as fast, more accurate.
SORT = "key"
SCAN = "float64"


def prepare(vertices, tets, dtype=torch.float32, device=None, neighbors=None) -> dict:
    """The mesh as the renderer uses it: vertices, tets, unit outward face normals [T, 4, 3] and
    offsets [T, 4] (face i is opposite vertex i), centroids [T, 3], and the faces' heights over their
    opposite vertices [T, 4], for barycentric coordinates. neighbors is accepted for the renderer
    interface (tetloop passes it) and not used."""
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
    normals, offsets = torch.stack(normals, 1), torch.stack(offsets, 1)
    # Each face's height over its opposite vertex: barycentric coordinate i of x is (b_i - n_i . x) / h_i.
    heights = offsets - (normals * p).sum(-1)
    return {"vertices": v.to(dtype), "tets": t, "normals": normals.to(dtype), "offsets": offsets.to(dtype),
            "centroids": p.mean(1).to(dtype), "heights": heights.to(dtype)}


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


def segments(mesh: dict, origin, dirs, pix, tet, planes: bool = False):
    """Entry and length along each pair's ray, and which pairs meet: from the face planes. With planes,
    also each face's n . d and b - n . o [M, 4], for plane_barycentrics."""
    n = mesh["normals"][tet]  # [M, 4, 3]
    nd = (n * dirs[pix][:, None, :]).sum(-1)  # n . d
    room = mesh["offsets"][tet] - (n * origin).sum(-1)  # b - n . o
    ratio = room / torch.where(nd == 0, torch.ones_like(nd), nd)
    inf = torch.full_like(ratio, float("inf"))
    t_in = torch.where(nd < 0, ratio, -inf).max(1).values.clamp(min=0)
    t_out = torch.where(nd > 0, ratio, inf).min(1).values
    parallel_outside = ((nd == 0) & (room < 0)).any(1)
    hit = (t_out > t_in) & ~parallel_outside
    if planes:
        return t_in, t_out - t_in, hit, nd, room
    return t_in, t_out - t_in, hit


def sh_rgb(sh, view):
    """RGB [..., 3] of degree-1 SH [..., 4, 3] at unit directions [..., 3], as spec.sh_color."""
    x, y, z = view[..., 0:1], view[..., 1:2], view[..., 2:3]
    c = (spec.SH_C0 * sh[..., 0, :] - spec.SH_C1 * y * sh[..., 1, :] + spec.SH_C1 * z * sh[..., 2, :]
         - spec.SH_C1 * x * sh[..., 3, :])
    return (c + 0.5).clamp(min=0.0)


def colors(mesh: dict, sh, origin):
    """Each tet's RGB at its view direction (camera center to centroid): the "tet" layout."""
    view = mesh["centroids"] - origin
    return sh_rgb(sh, view / view.norm(dim=-1, keepdim=True))


def corner_colors(mesh: dict, params: dict, kind: str, origin):
    """[T, 4, 3]: each tet corner's RGB at the direction from the camera to its vertex."""
    view = mesh["vertices"] - origin
    view = view / view.norm(dim=-1, keepdim=True)
    if kind == "corner":
        return sh_rgb(params["corner_sh"], view[mesh["tets"]])
    return sh_rgb(params["vertex_sh"], view)[mesh["tets"]]


def plane_barycentrics(mesh: dict, tet, t_in, length, nd, room):
    """[M, 4] barycentric coordinates at each segment's entry and exit, from its faces: coordinate i of
    o + t d is (b_i - n_i . o - t n_i . d) / h_i, with segments()'s room = b - n . o and nd = n . d."""
    h = mesh["heights"][tet]
    return (room - t_in[:, None] * nd) / h, (room - (t_in + length)[:, None] * nd) / h


def linear_segment(tau):
    """(A, B) of segments of optical depth tau, as spec.linear_segment; B's series below
    spec.SERIES_BELOW, with the closed form's x kept away from 0 so that no gradient is undefined."""
    small = tau < spec.SERIES_BELOW
    safe = torch.where(small, torch.ones_like(tau), tau)
    A = -torch.expm1(-tau)
    exact = -torch.expm1(-safe) / safe - torch.exp(-safe)
    series = tau / 2 - tau ** 2 / 3 + tau ** 3 / 8 - tau ** 4 / 30 + tau ** 5 / 144
    return A, torch.where(small, series, exact)


def order(pix, t_in, sort: str = "two"):
    """The permutation that puts the segments in pixel order, front to back within a pixel.
    "two": a stable sort by entry, then a stable sort by pixel. "key": one sort of an int64 key,
    pixel * 2^31 + entry quantized to 2^31 steps of the band's largest entry (ties only where two
    entries lie within about 1e-9 of each other)."""
    if sort == "two":
        o = torch.sort(t_in, stable=True).indices
        return o[torch.sort(pix[o], stable=True).indices]
    if sort == "key":
        top = t_in.max().clamp(min=1e-30) if t_in.numel() else t_in.new_tensor(1.0)
        q = (t_in.to(torch.float64) / top.to(torch.float64) * (2 ** 31 - 1)).long()
        return torch.sort(pix * 2 ** 31 + q).indices
    raise ValueError(f"sort is two or key, not {sort!r}")


def runs(pix):
    """For pixel-ordered segments: which are the first of their pixel, and each one's run number."""
    first = torch.ones_like(pix, dtype=torch.bool)
    first[1:] = pix[1:] != pix[:-1]
    return first, torch.cumsum(first.long(), 0) - 1


def log_transmittance_float64(tau, first, run):
    """-(sum of tau before each segment within its pixel) and each pixel run's total, in float64: a
    global cumulative sum minus the sum just before each run's first segment."""
    tau64 = tau.to(torch.float64)
    cum = torch.cumsum(tau64, 0)
    before_run = (cum - tau64)[first]
    excl = cum - tau64 - before_run[run]
    total = (cum[torch.cat([first[1:], first.new_ones(1)])] - before_run) if tau.numel() else tau64
    return -excl, total


def log_transmittance_float32(tau, first, run):
    """The same in tau's dtype, accurately: each pixel's segments are scattered into one row of a dense
    [runs, longest run] matrix and summed along the row, so no sum is larger than one pixel's total."""
    if tau.numel() == 0:
        return tau, tau
    idx = torch.arange(len(tau), device=tau.device)
    start = idx[first]
    pos = idx - start[run]
    dense = torch.zeros(len(start), int(pos.max()) + 1, dtype=tau.dtype, device=tau.device)
    dense = dense.index_put((run, pos), tau)
    cum = torch.cumsum(dense, 1)
    excl = cum[run, pos] - tau
    return -excl, cum[:, -1]


def composite(pix, t_in, length, tet, sigma, rgb, n_pixels: int, background: float, sort: str = "two",
              scan: str = "float64", profile: dict | None = None, lam=None, stop_below: float | None = None):
    """Front-to-back compositing of segments into n_pixels pixels; pix is local to the band. rgb is
    [T, 3] (a constant color per tet), or with lam = (entry, exit) barycentrics [M, 4] each, the
    corners' [T, 4, 3], interpolated linearly along each segment (spec.linear_segment).
    stop_below, a probe and never the reference's own setting: early termination, as 3DGS does it.
    A segment whose entry transmittance is below it adds nothing, color or optical depth, and has
    no gradient, so the background sees the transmittance where the ray stopped. Tet layout only."""
    o = order(pix, t_in, sort)
    pix, length, tet = pix[o], length[o], tet[o]
    if lam is not None:
        lam = (lam[0][o], lam[1][o])
    _tick(profile, "sort")
    first, run = runs(pix)
    tau = sigma[tet] * length
    if scan == "float64":
        log_t, total = log_transmittance_float64(tau, first, run)
    elif scan == "float32":
        log_t, total = log_transmittance_float32(tau, first, run)
    else:
        raise ValueError(f"scan is float64 or float32, not {scan!r}")
    image = torch.zeros(n_pixels, 3, dtype=rgb.dtype, device=rgb.device)
    if stop_below is not None:
        if lam is not None:
            raise ValueError("early termination is probed in the tet layout only")
        keep = log_t >= math.log(stop_below)
        tau = torch.where(keep, tau, torch.zeros_like(tau))
        total = torch.zeros(n_pixels, dtype=log_t.dtype, device=rgb.device).index_add(0, pix, tau.to(log_t.dtype))
    if lam is None:
        weight = (torch.exp(log_t) * -torch.expm1(-tau.to(log_t.dtype))).to(rgb.dtype)
        image = image.index_add(0, pix, weight[:, None] * rgb[tet])
    else:
        A, B = linear_segment(tau.to(log_t.dtype))
        trans = torch.exp(log_t)  # the transmittance at each segment's entry
        # c_in A + (c_out - c_in) B = c_in (A - B) + c_out B, with c = lam @ corners.
        w = ((trans * (A - B))[:, None] * lam[0] + (trans * B)[:, None] * lam[1]).to(rgb.dtype)  # [M, 4]
        image = image.index_add(0, pix, (w[:, :, None] * rgb[tet]).sum(1))
    if stop_below is None:
        left = torch.zeros(n_pixels, dtype=total.dtype, device=rgb.device).index_add(0, pix[first], total)
    else:
        left = total
    out = image + background * torch.exp(-left).to(rgb.dtype)[:, None]
    _tick(profile, "composite")
    return out


def phi(q):
    """expm1(q) / q of a tensor, 1 at 0, its series under spec.PHI_SERIES (a defined gradient at 0)."""
    small = q.abs() < spec.PHI_SERIES
    safe = torch.where(small, torch.ones_like(q), q)
    return torch.where(small, 1 + q / 2 + q * q / 6, torch.expm1(safe) / safe)


def segment_tau(length, l_in, l_out):
    """Optical depth (float64) of segments whose log density runs linearly from l_in to l_out (spec.py)."""
    a = l_in.double().clamp(-spec.LOG_MAX, spec.LOG_MAX)
    b = l_out.double().clamp(-spec.LOG_MAX, spec.LOG_MAX)
    return length.double() * torch.exp(a) * phi(b - a)


def end_logs(mesh: dict, vertex_log, tet, lam_in, lam_out):
    """(l_in, l_out) of each segment: its tet's four vertex values, each clamped, interpolated at entry and exit."""
    corners = vertex_log.clamp(-spec.LOG_MAX, spec.LOG_MAX)[mesh["tets"][tet]]
    return (lam_in * corners).sum(1), (lam_out * corners).sum(1)


def colour_weights(lam):
    """[M, 4] corner-colour weights from barycentrics [M, 4], spec.colour_weights row by row: lam / sum(lam), bit for
    bit, on every row that is a barycentric. The plain branch divides only where the sum is within the slack, so no
    gradient through it is undefined."""
    s = lam.sum(1, keepdim=True)
    ok_s = (s - 1).abs() <= spec.LAM_SLACK
    plain = lam / torch.where(ok_s, s, torch.ones_like(s))
    ok = ((lam >= -spec.LAM_SLACK) & (lam <= 1 + spec.LAM_SLACK)).all(1, keepdim=True) & ok_s
    ok = ok & torch.isfinite(plain).all(1, keepdim=True)
    c = torch.nan_to_num(lam, nan=0.0).clamp(0.0, 1.0)
    cs = c.sum(1, keepdim=True)
    fallback = torch.where(cs > 0, c / torch.where(cs > 0, cs, torch.ones_like(cs)), torch.full_like(c, 0.25))
    return torch.where(ok, plain, fallback)


def vertex_band(mesh: dict, vlog, kind: str, rgb, origin, dirs, boxes, row0: int, row1: int, W: int,
                background: float, sort: str = SORT):
    """One band [(row1 - row0) * W, 3] of a vertex-density model, the reference renderer's render_vertex band
    exactly: the band's pairs, segments, order and float64 scan, each segment's tau from its end logs; with
    "vertex" colour each end's colour from colour_weights and the segment adding T [c_in (A - B) + c_out B]. The
    PyTorch path of render_vertex, and the fallback for a band the card cannot serve."""
    c0, c1, r0, r1 = boxes
    dtype, device = rgb.dtype, rgb.device
    n_pixels = (row1 - row0) * W
    with torch.no_grad():
        pix, tet = band_pairs(c0, c1, r0, r1, row0, row1, W)
        t_in, length, hit, nd, room = segments(mesh, origin, dirs, pix, tet, planes=True)
        pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
        lam_in, lam_out = plane_barycentrics(mesh, tet, t_in, length, nd[hit], room[hit])
        o = order(pix - row0 * W, t_in, sort)
        pix, tet, length, lam_in, lam_out = pix[o] - row0 * W, tet[o], length[o], lam_in[o], lam_out[o]
        first, run = runs(pix)
    l_in, l_out = end_logs(mesh, vlog, tet, lam_in.to(vlog.dtype), lam_out.to(vlog.dtype))
    tau = segment_tau(length, l_in, l_out)
    log_t, total = log_transmittance_float64(tau, first, run)
    if kind == "tet":
        weight = (torch.exp(log_t) * -torch.expm1(-tau)).to(dtype)
        seg = weight[:, None] * rgb[tet]
    else:
        _, B = linear_segment(tau)
        trans = torch.exp(log_t)
        corners = rgb[tet]
        c_in = (colour_weights(lam_in).to(dtype)[:, :, None] * corners).sum(1)
        c_out = (colour_weights(lam_out).to(dtype)[:, :, None] * corners).sum(1)
        seg = ((trans * (-torch.expm1(-tau) - B)).to(dtype)[:, None] * c_in
               + (trans * B).to(dtype)[:, None] * c_out)
    image = torch.zeros(n_pixels, 3, dtype=dtype, device=device).index_add(0, pix, seg)
    left = torch.zeros(n_pixels, dtype=total.dtype, device=device).index_add(0, pix[first], total)
    return image + background * torch.exp(-left).to(dtype)[:, None]


def vertex_rgb(mesh: dict, vertex_sh, origin):
    """[V, 4] float32: each vertex's RGB at the direction from the camera to it (corner_colors' "vertex" colours
    before the gather by tet), the fourth component unused, so the card's walk reads one float4 per corner."""
    view = mesh["vertices"] - origin
    view = view / view.norm(dim=-1, keepdim=True)
    rgb = sh_rgb(vertex_sh, view)
    return torch.cat((rgb, rgb.new_zeros(rgb.shape[0], 1)), dim=-1).float().contiguous()


def render_vertex(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND,
                  chunk_rows: int = CHUNK_ROWS, sort: str = SORT, fast: dict | None = None):
    """[H, W, 3] of a vertex-density model (spec.py), the reference renderer's render_vertex band by band (vertex_band).
    fast, with the vertex workspaces (fast.for_mesh(..., vertex=True)), takes every band of a "vertex_sh" model
    off the card: the walk evaluates each hit's log-linear optical depth and its two ends' interpolated colours
    and leaves the segment's own colour, and the composite walks the sorted run (fast.py, NOTES.md). A band the
    card cannot serve - a pixel whose run is longer than the composite kernel holds - is rendered by vertex_band
    into the same rows, and a frame the card cannot run at all is rendered by vertex_band throughout."""
    kind = spec.color_kind(params)
    vlog = params[spec.DENSITY_KEYS["vertex"]]
    sh = params[spec.COLOR_KEYS[kind]]
    dtype, device = sh.dtype, sh.device
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = camera_rays(camera, dtype, device)
    boxes = screen_boxes(mesh, w2c, K, W, H)
    rows = [(row0, min(row0 + chunk_rows, H)) for row0 in range(0, H, chunk_rows)]
    image, flags = None, None
    if (fast is not None and fast.get("vertex") and kind == "vertex" and dtype == torch.float32
            and stage.USE_FUSED):
        try:
            rays = stage.rays(dirs)
            centre = origin.contiguous()
            try:
                verts = stage.project(mesh, w2c, K)
            except Exception:
                verts = torch.empty(0, dtype=torch.float32, device=device)
            vrgb = vertex_rgb(mesh, sh, origin)
            image, flags = stage.fuse_bands(fast, rays, centre, boxes, verts, rows, W, None, None, float(background),
                                            vertex=(vlog.float().contiguous(), vrgb))
        except Exception:
            image, flags = None, None  # the card could not run: vertex_band renders every band
    rgb = None
    bands = []
    for k, (row0, row1) in enumerate(rows):
        if image is not None and not flags[k]:
            continue  # the card composited this band into the image
        if rgb is None:
            rgb = colors(mesh, sh, origin) if kind == "tet" else corner_colors(mesh, params, "vertex", origin)
        out = vertex_band(mesh, vlog, kind, rgb, origin, dirs, boxes, row0, row1, W, background, sort)
        if image is not None:
            image[row0 * W:row1 * W] = out
        else:
            bands.append(out)
    if image is not None:
        return image.reshape(H, W, 3)
    return torch.cat(bands).reshape(H, W, 3)


def _tick(profile: dict | None, stage: str) -> None:
    """The reference's profiling helper, a no-op here: it imports time, which purity does not allow."""
    return None


def render(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND,
           chunk_rows: int = CHUNK_ROWS, sort: str = SORT, scan: str = SCAN, profile: dict | None = None,
           stop_below: float | None = None, fast: dict | None = None):
    """[H, W, 3] in params' dtype and device. params: "density" [T] and one color layout (spec.py):
    "sh" [T, 4, 3], "corner_sh" [T, 4, 4, 3] or "vertex_sh" [V, 4, 3]. sort and scan pick the variants (order(), the two
    log_transmittance functions); profile, a dict, collects seconds per stage (rays, candidates,
    segments, sort, composite), synchronizing the card between stages, so only for measuring, and the
    frame's candidate_pairs and hit_segments. stop_below is gradcheck's early-termination probe
    (composite()); the reference itself composites every segment.
    fast, the CUDA workspaces of fast.py (load makes them when it can), takes the candidate pairs and
    the plane intersection of every band off the card in one launch each, and reads back two ints per
    band once for the frame instead of synchronizing inside each band. A frame it cannot serve - no
    extension, a color layout it does not do, a band whose pairs do not fit the workspace, or any error
    - is rendered by the PyTorch path below, which stays exactly as it was. A vertex density
    (spec.density_layout) renders through render_vertex: the float64 scan, every segment, no profile, and the
    card's vertex kernels when fast has them."""
    if spec.density_layout(params) == "vertex":
        if scan != "float64" or profile is not None or stop_below is not None:
            raise ValueError("a vertex density renders with the float64 scan, unprofiled, every segment")
        return render_vertex(mesh, params, camera, background, chunk_rows, sort, fast=fast)
    density = params["density"]
    kind = spec.color_kind(params)
    dtype, device = density.dtype, density.device
    W, H = int(camera["width"]), int(camera["height"])
    _tick(profile, "start")
    origin, dirs, w2c, K = camera_rays(camera, dtype, device)
    c0, c1, r0, r1 = screen_boxes(mesh, w2c, K, W, H)
    sigma = torch.nn.functional.softplus(density)
    rgb = colors(mesh, params["sh"], origin) if kind == "tet" else corner_colors(mesh, params, kind, origin)
    _tick(profile, "rays")
    rows = [(row0, min(row0 + chunk_rows, H)) for row0 in range(0, H, chunk_rows)]
    # The card's path: every band walked ONCE straight into the pixel-major workspace and composited
    # there, in place of the candidate builder, the plane intersection, the key sort, the float64 running
    # sum and the two index_adds below. The frame's image starts as the background everywhere, which is
    # what a pixel with no segments gets from the PyTorch path's background term. A band the card cannot
    # serve - a pixel whose run is longer than the composite kernel's shared memory - is rendered by the
    # PyTorch path below into the same rows, so the frame is never wrong, only slower. Nothing
    # synchronises but the one readback of the bands' overflow words, and a frame the card cannot serve
    # at all is the frame it was.
    image, flags = None, None
    if fast is not None and kind == "tet" and stop_below is None and stage.USE_FUSED:
        try:
            rays = stage.rays(dirs)
            centre = origin.contiguous()
            try:
                # The frame's projected vertices, so each tet's walk is its footprint and not its box.
                # A frame that cannot project the mesh keeps the box walk it had.
                verts = stage.project(mesh, w2c, K)
            except Exception:
                verts = torch.empty(0, dtype=torch.float32, device=device)
            image, flags = stage.fuse_bands(fast, rays, centre, (c0, c1, r0, r1), verts, rows, W, sigma, rgb,
                                            float(background))
        except Exception:
            image, flags = None, None  # the card could not run: the PyTorch path renders every band
    bands = []
    for k, (row0, row1) in enumerate(rows):  # the chunks: bands of pixel rows
        if image is not None and not flags[k]:
            if profile is not None:
                profile["hit_segments"] = profile.get("hit_segments", 0) + states[k][1]
            _tick(profile, "segments")
            continue  # the card composited this band into the image
        with torch.no_grad():
            pix, tet = band_pairs(c0, c1, r0, r1, row0, row1, W)
            _tick(profile, "candidates")
            linear = kind != "tet"
            t_in, length, hit, *planes = segments(mesh, origin, dirs, pix, tet, planes=linear)
            if profile is not None:
                profile["candidate_pairs"] = profile.get("candidate_pairs", 0) + len(pix)
                profile["hit_segments"] = profile.get("hit_segments", 0) + int(hit.sum())
            pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
            lam = plane_barycentrics(mesh, tet, t_in, length, planes[0][hit], planes[1][hit]) if linear else None
            local = pix - row0 * W
            _tick(profile, "segments")
        out = composite(local, t_in, length, tet, sigma, rgb, (row1 - row0) * W, background,
                        sort, scan, profile, lam, stop_below)
        if image is not None:
            image[row0 * W:row1 * W] = out  # the PyTorch path's band, into the frame's image
        else:
            bands.append(out)
    if profile is not None:
        profile.pop("start", None)
        profile.pop("_last", None)
    if image is not None:
        return image.reshape(H, W, 3)
    return torch.cat(bands).reshape(H, W, 3)
