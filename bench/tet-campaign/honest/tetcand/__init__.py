"""The honest candidate: a tiled CUDA renderer for the "tet" layout, written to be correct and
readable, not fast (decision 11). Its bench speedup is recorded as measured.

    artifact = prepare(model)        # once per scene: the model as it is (decision 12's interface)
    state = load(artifact)           # once per scene: prepare_mesh, and the parameters on the card
    image = render(state, camera)    # [H, W, 3] float32; the trusted child calls it under no_grad

The render campaign (decision 12) uses the forward path only; render_params, the differentiable render the
fit campaign used, is kept beneath it.

How a render goes:
1. per tet, in PyTorch (autograd carries the gradients through these): sigma = softplus(density), and
   the RGB of its SH at the view direction from the camera to its centroid;
2. binning: each tet on the mesh's hull (one with a face that has no neighbour) is listed in the
   16 x 16 tiles its screen box covers (the pixel centres its four projected vertices span, as the
   reference finds them);
3. the kernels (csrc/tetcand_cuda/render.cu): one block per tile and one thread per pixel. A thread
   comes in at the boundary face of a listed tet that its ray crosses first (found from the face's
   vertices), and walks the mesh from neighbour to neighbour across the face the ray leaves by,
   compositing each tet's exact constant-density segment, found from its face planes; where the ray
   leaves by a boundary face, it comes in again at the next boundary face it crosses, if any. Every camera
   is outside the mesh, so the walk meets every tet the ray does, front to back, on any conforming mesh,
   convex or not. The geometry is in double (the planes, the vertices, the camera's centre): the hull
   tets on the cube's faces are slivers thinner than float32 resolves (pa-r1). The rays are float32, as
   the reference's. The backward pass walks each ray again.
A walk that cycles (more steps than tets), stops inside the mesh, or leaves a listed tet the ray meets
behind where it ended is an error (WalkFault), never a truncated image.
Nothing is cached across renders: each call bins afresh.
"""

from __future__ import annotations

import torch

import tetcand_cuda

TILE = 16  # render.cu's TILE
BACKGROUND = 1.0
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
FAULTS = ("capped", "stuck", "missed")  # render.cu's Fault, in order


class WalkFault(RuntimeError):
    pass


def check_faults(faults, stage: str) -> None:
    counts = faults.tolist()
    if any(counts):
        raise WalkFault(f"{stage}: rays whose walk failed: " + ", ".join(
            f"{name} {n}" for name, n in zip(FAULTS, counts) if n))


def prepare(model: dict) -> dict:
    """The artifact: the reference's mesh and its per-tet density and SH, unchanged."""
    return {k: model[k] for k in ("vertices", "tets", "neighbors", "density", "sh")}


def load(artifact: dict) -> dict:
    mesh = prepare_mesh(artifact["vertices"], artifact["tets"], artifact["neighbors"], artifact["vertices"].device)
    return {"mesh": mesh, "params": {"density": artifact["density"].float(), "sh": artifact["sh"].float()}}


def render(state: dict, camera: dict):
    """[H, W, 3] float32 on the card."""
    return render_params(state["mesh"], state["params"], camera)


def prepare_mesh(vertices, tets, neighbors=None, device=None) -> dict:
    """Per tet: unit outward face normals [T, 4, 3] and offsets [T, 4] in double (face i is opposite vertex
    i, the inside is n . x <= b), centroids [T, 3], neighbours [T, 4] across those faces (-1 on the hull),
    its vertices' indices as int32 (corners), and the tets on the hull."""
    v = torch.as_tensor(vertices, dtype=torch.float64, device=device)
    t = torch.as_tensor(tets, dtype=torch.long, device=device)
    p = v[t]  # [T, 4, 3]
    normals, offsets = [], []
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        n = torch.linalg.cross(b - a, c - a)
        n = n / n.norm(dim=-1, keepdim=True)
        n = torch.where(((p[:, i] - a) * n).sum(-1, keepdim=True) > 0, -n, n)  # the opposite vertex is inside
        normals.append(n)
        offsets.append((n * a).sum(-1))
    if neighbors is None:
        neighbors = face_neighbors(t, len(v))
    neighbors = torch.as_tensor(neighbors, device=device)
    return {"vertices": v.contiguous(), "tets": t, "corners": t.int().contiguous(),
            "normals": torch.stack(normals, 1).contiguous(), "offsets": torch.stack(offsets, 1).contiguous(),
            "centroids": p.mean(1).float(), "neighbors": neighbors.int().contiguous(),
            "hull": torch.nonzero((neighbors < 0).any(1)).squeeze(1)}


def face_neighbors(t, vertex_count: int):
    """[T, 4]: the tet across the face opposite each vertex, or -1, matched by the faces' vertices."""
    faces = torch.stack([t[:, [j for j in range(4) if j != i]] for i in range(4)], 1).reshape(-1, 3)
    faces = faces.sort(1).values
    key = (faces[:, 0] * vertex_count + faces[:, 1]) * vertex_count + faces[:, 2]
    order = torch.argsort(key)
    same = key[order][1:] == key[order][:-1]
    a, b = order[:-1][same], order[1:][same]
    neighbors = torch.full((len(faces),), -1, dtype=torch.long, device=t.device)
    neighbors[a], neighbors[b] = b // 4, a // 4
    return neighbors.reshape(-1, 4)


def camera_rays(camera: dict, device):
    """The centre [3] and unit directions [H * W, 3] (float32, via float64, as the reference), and the
    world-to-camera transform and intrinsics in float64."""
    w2c = torch.as_tensor(camera["w2c"], dtype=torch.float64, device=device)
    K = torch.as_tensor(camera["K"], dtype=torch.float64, device=device)
    W, H = int(camera["width"]), int(camera["height"])
    c2w = torch.linalg.inv(w2c)
    ii, jj = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=device) + 0.5,
                            torch.arange(W, dtype=torch.float64, device=device) + 0.5, indexing="ij")
    cam = torch.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], torch.ones_like(jj)], -1).reshape(-1, 3)
    d = cam @ c2w[:3, :3].T
    d = d / d.norm(dim=-1, keepdim=True)
    return c2w[:3, 3], d.float().contiguous(), w2c, K


def tile_lists(mesh: dict, w2c, K, W: int, H: int):
    """(the hull tets of each tile, concatenated, int32; each tile's start in that list and the end,
    int64 [tiles + 1]). Tiles are row-major."""
    v = mesh["vertices"]
    cam = v @ w2c[:3, :3].T + w2c[:3, 3]
    if not bool((cam[:, 2] > 1e-6).all()):
        raise ValueError("a mesh vertex is not in front of the camera")
    hull = mesh["hull"]
    corners = mesh["tets"][hull]
    u = (cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2])[corners]
    w = (cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2])[corners]
    # The pixel columns and rows whose centres (j + 0.5) the tet's projection spans, clipped to the frame.
    c0 = torch.ceil(u.min(1).values - 0.5).clamp(min=0).long()
    c1 = torch.floor(u.max(1).values - 0.5).clamp(max=W - 1).long()
    r0 = torch.ceil(w.min(1).values - 0.5).clamp(min=0).long()
    r1 = torch.floor(w.max(1).values - 0.5).clamp(max=H - 1).long()
    keep = torch.nonzero((c0 <= c1) & (r0 <= r1)).squeeze(1)
    x0, x1 = c0[keep] // TILE, c1[keep] // TILE
    y0, y1 = r0[keep] // TILE, r1[keep] // TILE
    across = x1 - x0 + 1
    counts = across * (y1 - y0 + 1)
    # One entry per tile of each tet's box: a tet's k-th is tile (y0 + k // across, x0 + k % across).
    tet = torch.repeat_interleave(hull[keep], counts)
    k = torch.arange(len(tet), device=v.device) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    across = torch.repeat_interleave(across, counts)
    tiles_x = (W + TILE - 1) // TILE
    tile = ((torch.repeat_interleave(y0, counts) + k // across) * tiles_x
            + torch.repeat_interleave(x0, counts) + k % across)
    tiles = tiles_x * ((H + TILE - 1) // TILE)
    start = torch.zeros(tiles + 1, dtype=torch.long, device=v.device)
    start[1:] = torch.cumsum(torch.bincount(tile, minlength=tiles), 0)
    return tet[torch.sort(tile, stable=True).indices].int().contiguous(), start


class Composite(torch.autograd.Function):
    """image [H * W, 3] from sigma [T] and rgb [T, 3] for one camera; the kernels' backward gives the
    gradients in sigma and rgb."""

    @staticmethod
    def forward(ctx, sigma, rgb, mesh, room, origin, dirs, listed, tile_start, width, height):
        image, color, faults = tetcand_cuda.forward(mesh["normals"], room, mesh["neighbors"], mesh["vertices"],
                                                    mesh["corners"], sigma, rgb, origin, dirs, listed, tile_start,
                                                    width, height, BACKGROUND)
        check_faults(faults, "forward")
        ctx.save_for_backward(sigma, rgb, room, origin, dirs, listed, tile_start, color)
        ctx.mesh, ctx.size = mesh, (width, height)
        return image

    @staticmethod
    def backward(ctx, grad_image):
        sigma, rgb, room, origin, dirs, listed, tile_start, color = ctx.saved_tensors
        (width, height), mesh = ctx.size, ctx.mesh
        grad_sigma, grad_rgb, faults = tetcand_cuda.backward(mesh["normals"], room, mesh["neighbors"],
                                                             mesh["vertices"], mesh["corners"], sigma, rgb, origin,
                                                             dirs, listed, tile_start, width, height, color,
                                                             grad_image.contiguous())
        check_faults(faults, "backward")
        return grad_sigma, grad_rgb, None, None, None, None, None, None, None, None


def sh_rgb(sh, view):
    """RGB [T, 3] of degree-1 SH [T, 4, 3] at unit directions [T, 3], as spec.sh_color."""
    x, y, z = view[:, 0:1], view[:, 1:2], view[:, 2:3]
    c = SH_C0 * sh[:, 0] - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
    return (c + 0.5).clamp(min=0.0)


def render_params(mesh: dict, params: dict, camera: dict):
    """[H, W, 3] float32 on the mesh's device, differentiable in params["density"] and params["sh"]."""
    density, sh = params["density"], params["sh"]
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = camera_rays(camera, density.device)
    listed, tile_start = tile_lists(mesh, w2c, K, W, H)
    room = (mesh["offsets"] - (mesh["normals"] * origin).sum(-1)).contiguous()  # b - n . o per face, in double
    view = mesh["centroids"] - origin.float()
    rgb = sh_rgb(sh, view / view.norm(dim=-1, keepdim=True)).contiguous()
    sigma = torch.nn.functional.softplus(density).contiguous()
    image = Composite.apply(sigma, rgb, mesh, room, origin.contiguous(), dirs, listed, tile_start, W, H)
    return image.reshape(H, W, 3)
