"""The reference renderer, tetref, as a candidate: the round-1 start (campaign/startpkg.py writes this
package; do not edit it by hand in the repository).

    artifact = prepare(model)        # once per scene: the model as it is, the reference's mesh and parameters
    state = load(artifact)           # once per scene: tetref's prepare of the mesh
    image = render(state, camera)    # [H, W, 3] float32, called under torch.no_grad
"""

import torch

from . import fast, spec, vectorized

__all__ = ["prepare", "load", "render"]

# A tet no ray can darken by more than this is dropped in load(): a segment through a tet has length
# at most the tet's longest edge, so its optical depth, its weight and the background change it makes
# are all at most tau = sigma * length <= sigma * max_edge. Tets below the threshold cannot move a
# pixel by more than their own tau, and a ray only crosses a handful of them, so the worst pixel error
# stays a few thousandths -- far inside the quality bar (mean 40 dB, worst 35 dB; lego's worst frame at
# this threshold measured 62 dB against the same renderer without culling).
#
# 1e-3 is the largest threshold on that bound that keeps a wide margin: measured on lego, 1e-5 keeps
# every tet (37 of 1,343,382 fall below it, no speedup at all), 1e-3 drops 16.3% of them and cuts the
# 400 x 400 frame time by 1.8x, 3e-3 drops 21.3% for 2.1x but only 55 dB, and 1e-2 for 2.4x only 48 dB.
CULL_TAU = 1e-3

# The vertex layout's threshold on the same bound (exp of the largest clamped corner log x the longest edge); 0 is
# no cull at all, and load() then keeps every tet without computing the bound. The S6 card sweep over 1e-3, 1e-4,
# 1e-5 and 0 on the four reference meshes (3.1M-6.0M tets): 1e-3 kept 99.3-99.7% of the tets and saved only 2-3%
# of the frame time over no cull, and no threshold fixed a frame that missed without it, so the vertex layout
# does not cull. The per-tet layout keeps CULL_TAU.
CULL_TAU_VERTEX = 0.0

_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

# The mesh arrays indexed by tet; "vertices" is indexed by vertex and stays whole.
_TET_KEYS = ("tets", "normals", "offsets", "centroids", "heights")


# The parameters of either layout (reference/artifact.py LAYOUTS): the reference's per vertex, or a per-tet bake.
PARAMS = ("vertex_log_density", "vertex_sh", "density", "sh")
# The parameters indexed by tet, which load() compacts with the mesh; the per-vertex ones stay whole.
_TET_PARAMS = ("density", "sh")


def prepare(model: dict) -> dict:
    """The artifact: the reference's mesh and its parameters, in whichever layout the model holds, unchanged."""
    return {k: model[k] for k in ("vertices", "tets", "neighbors", *PARAMS) if k in model}


def _max_edge(vertices: torch.Tensor, tets: torch.Tensor) -> torch.Tensor:
    """Each tet's longest edge, in float64: [T]."""
    p = vertices.to(torch.float64)[tets]  # [T, 4, 3]
    longest = torch.zeros(p.shape[0], dtype=torch.float64, device=p.device)
    for i, j in _EDGES:
        longest = torch.maximum(longest, (p[:, i] - p[:, j]).norm(dim=-1))
    return longest


def _keep_mask(vertices, tets, density=None, vertex_log_density=None, threshold=None) -> torch.Tensor:
    """Which tets can still move a pixel: sigma_max * longest_edge >= threshold (CULL_TAU by default).
    Computed on the CPU in float64, once, so it is exact and never depends on where the artifact's arrays
    sit; tets whose bound is not finite (a NaN density) are kept.

    sigma_max is the largest density anywhere in the tet. Per tet it is softplus(density). With the vertex
    layout the log density is the barycentric interpolation of the four corners' values, each clamped to
    [-LOG_MAX, LOG_MAX] first (spec.py), so inside the tet it never exceeds the largest clamped corner and
    sigma_max = exp(max over the corners of clamp(l)): a segment's tau is the integral of exp(l) over a
    length of at most the longest edge, so the same bound and the same threshold hold."""
    v = torch.as_tensor(vertices, dtype=torch.float64).cpu()
    t = torch.as_tensor(tets, dtype=torch.long).cpu()
    if (density is None) == (vertex_log_density is None):
        raise ValueError("_keep_mask takes exactly one of density and vertex_log_density")
    if density is not None:
        sigma = torch.nn.functional.softplus(torch.as_tensor(density, dtype=torch.float64).cpu())
    else:
        vlog = torch.as_tensor(vertex_log_density, dtype=torch.float64).cpu()
        corners = vlog.clamp(-spec.LOG_MAX, spec.LOG_MAX)[t]  # [T, 4]; NaN stays NaN through the clamp
        # A NaN corner makes the bound NaN (kept), as a NaN per-tet density does; max() alone would skip it.
        sigma = torch.exp(corners.max(1).values) + corners.sum(1) * 0
    tau = sigma * _max_edge(v, t)
    return (tau >= (CULL_TAU if threshold is None else threshold)) | ~torch.isfinite(tau)


def load(artifact: dict) -> dict:
    mesh = vectorized.prepare(artifact["vertices"], artifact["tets"], dtype=torch.float32,
                              device=artifact["vertices"].device)
    params = {k: artifact[k].float() for k in PARAMS if k in artifact}
    layout = spec.density_layout(params)  # exactly one density, and a colour it takes; refuses anything else
    # Cull the tets no ray can darken, once, outside the frame time: the CUDA walk, the candidate
    # builder and the compositing then all see the compacted mesh. Vertices and the interface are
    # unchanged, the kernel gathers each kept tet's hull vertices from the full vertex array, and the
    # per-vertex parameters stay whole (a kept tet's corners index them as before).
    if layout == "vertex":
        keep = None if not CULL_TAU_VERTEX > 0 else _keep_mask(
            artifact["vertices"], artifact["tets"], vertex_log_density=params["vertex_log_density"],
            threshold=CULL_TAU_VERTEX)
    else:
        keep = _keep_mask(artifact["vertices"], artifact["tets"], density=params["density"])
    if keep is not None and not bool(keep.all()) and bool(keep.any()):
        index = torch.nonzero(keep).squeeze(1)
        mesh = {k: (torch.index_select(mesh[k], 0, index.to(mesh[k].device)).contiguous()
                    if k in _TET_KEYS else mesh[k]) for k in mesh}
        params = {k: (torch.index_select(v, 0, index.to(v.device)).contiguous() if k in _TET_PARAMS else v)
                  for k, v in params.items()}
    # The card's vertex kernels serve the reference's layout (vertex density, vertex colour); a per-tet bake
    # takes the per-tet kernels, as it always did.
    vertex = layout == "vertex" and "vertex_sh" in params
    return {"mesh": mesh, "params": params, "fast": fast.for_mesh(mesh, vertex=vertex)}


def render(state: dict, camera: dict):
    return vectorized.render(state["mesh"], state["params"], camera, fast=state.get("fast"))
