"""The reference renderer, tetref, as a candidate: the round-1 start (campaign/startpkg.py writes this
package; do not edit it by hand in the repository).

    artifact = prepare(model)        # once per scene: the model as it is, the reference's mesh and parameters
    state = load(artifact)           # once per scene: tetref's prepare of the mesh
    image = render(state, camera)    # [H, W, 3] float32, called under torch.no_grad
"""

import torch

from . import vectorized

__all__ = ["prepare", "load", "render"]

# The parameters of either layout (reference/artifact.py LAYOUTS): the reference's per vertex, or per tet.
PARAMS = ("vertex_log_density", "vertex_sh", "density", "sh")


def prepare(model: dict) -> dict:
    """The artifact: the reference's mesh and its parameters, unchanged."""
    return {k: model[k] for k in ("vertices", "tets", "neighbors", *PARAMS) if k in model}


def load(artifact: dict) -> dict:
    mesh = vectorized.prepare(artifact["vertices"], artifact["tets"], dtype=torch.float32,
                              device=artifact["vertices"].device)
    return {"mesh": mesh, "params": {k: artifact[k].float() for k in PARAMS if k in artifact}}


def render(state: dict, camera: dict):
    return vectorized.render(state["mesh"], state["params"], camera)
