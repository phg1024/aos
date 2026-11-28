"""A built candidate's package, for the trusted children that run it (preparechild.py, renderchild.py).

    tetcand = candidate.load(BUILD_DIR)

The interface a candidate implements (decisions 13 and 14, Part 2):
- prepare(model) -> artifact, once per scene, in preparechild.py: model is the reference's fitted model as
  torch tensors on the card: "vertices" float32 [V, 3], "tets" int64 [T, 4], "neighbors" int64 [T, 4] (-1 on
  the hull), "vertex_log_density" float32 [V] (log sigma, within [-30, 30]) and "vertex_sh" float32 [V, 4, 3]
  (decision 25's reference; tetref/spec.py); and "seconds", a float, the
  budget this prepare is granted (an hour at the gate, a short one in an agent's run), past which it is killed.
  It may simplify, re-mesh or re-fit, from the model alone: no photos reach it. The artifact is a dict of tensors
  (or numpy arrays): a conforming tet mesh ("vertices", "tets", and "neighbors" if it likes) and exactly one
  layout's parameters (artifact.LAYOUTS: the reference's per vertex, or a per-tet bake, "density" and "sh"), no
  bigger than artifact.cap of the reference's mesh; artifact.py says the format and checks it. Trusted code saves it; the candidate writes no file but its scratch, which is removed.
- load(artifact) -> state, once per scene, in renderchild.py's setup (60 s at most, outside the frame time):
  artifact is what prepare returned, as saved and read back, as tensors on the card, neighbors included.
- render(state, camera) -> [H, W, 3] float32 on the card, called under torch.no_grad. camera: "w2c" [4, 4]
  and "K" [3, 3] (numpy, float64; OpenCV axes), "width", "height".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(build: str):
    """The tetcand package of a build directory (build.py's --out), importable with its extensions."""
    path = Path(build).resolve()
    if not (path / "src" / "tetcand" / "__init__.py").is_file():
        raise ValueError(f"{path} is not a build with a tetcand package")
    record = json.loads((path / "build.json").read_text())
    sys.path[:0] = [str(path / "src")] + [str(path / "work" / "ext" / e["name"]) for e in record["extensions"]]
    import tetcand
    return tetcand
