"""The reference renderer, tetref, as a candidate: the round-1 start (campaign/startpkg.py writes this
package; do not edit it by hand in the repository).

    artifact = prepare(model)        # once per scene: the model as it is, the reference's mesh and parameters
    state = load(artifact)           # once per scene: tetref's prepare of the mesh
    image = render(state, camera)    # [H, W, 3] float32, called under torch.no_grad
"""

import torch

from . import fast, vectorized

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

_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

# The mesh arrays indexed by tet; "vertices" is indexed by vertex and stays whole.
_TET_KEYS = ("tets", "normals", "offsets", "centroids", "heights")


def prepare(model: dict) -> dict:
    """The artifact: the reference's mesh and its per-tet density and SH, unchanged."""
    return {k: model[k] for k in ("vertices", "tets", "neighbors", "density", "sh")}


def _max_edge(vertices: torch.Tensor, tets: torch.Tensor) -> torch.Tensor:
    """Each tet's longest edge, in float64: [T]."""
    p = vertices.to(torch.float64)[tets]  # [T, 4, 3]
    longest = torch.zeros(p.shape[0], dtype=torch.float64, device=p.device)
    for i, j in _EDGES:
        longest = torch.maximum(longest, (p[:, i] - p[:, j]).norm(dim=-1))
    return longest


def _keep_mask(vertices, tets, density) -> torch.Tensor:
    """Which tets can still move a pixel: sigma * longest_edge >= CULL_TAU. Computed on the CPU in
    float64, once, so it is exact and never depends on where the artifact's arrays sit; NaN densities
    (sigma not finite) are kept."""
    v = torch.as_tensor(vertices, dtype=torch.float64).cpu()
    t = torch.as_tensor(tets, dtype=torch.long).cpu()
    sigma = torch.nn.functional.softplus(torch.as_tensor(density, dtype=torch.float64).cpu())
    tau = sigma * _max_edge(v, t)
    return (tau >= CULL_TAU) | ~torch.isfinite(tau)


def load(artifact: dict) -> dict:
    mesh = vectorized.prepare(artifact["vertices"], artifact["tets"], dtype=torch.float32,
                              device=artifact["vertices"].device)
    density = artifact["density"]
    params = {"density": density.float(), "sh": artifact["sh"].float()}
    # Cull the tets no ray can darken, once, outside the frame time: the CUDA walk, the candidate
    # builder and the compositing then all see the compacted mesh. Vertices and the interface are
    # unchanged, and the kernel gathers each kept tet's hull vertices from the full vertex array.
    keep = _keep_mask(artifact["vertices"], artifact["tets"], density)
    if not bool(keep.all()) and bool(keep.any()):
        index = torch.nonzero(keep).squeeze(1)
        mesh = {k: (torch.index_select(mesh[k], 0, index.to(mesh[k].device)).contiguous()
                    if k in _TET_KEYS else mesh[k]) for k in mesh}
        params = {k: torch.index_select(v, 0, index.to(v.device)).contiguous() for k, v in params.items()}
    return {"mesh": mesh, "params": params, "fast": fast.for_mesh(mesh)}


def render(state: dict, camera: dict):
    return vectorized.render(state["mesh"], state["params"], camera, fast=state.get("fast"))
