"""A built candidate's package, for the trusted children that run it (preparechild.py, renderchild.py).

    tetcand = candidate.load(BUILD_DIR)

The interface a candidate implements (decisions 12 and 14):
- prepare(model) -> artifact, once per scene, in preparechild.py: model is the reference's fitted model as
  torch tensors on the card: "vertices" float32 [V, 3], "tets" int64 [T, 4], "neighbors" int64 [T, 4] (-1 on
  the hull), "density" float32 [T] (raw, before softplus) and "sh" float32 [T, 4, 3]. The artifact is a dict
  of tensors (or numpy arrays): a tetrahedral mesh ("vertices", "tets", "neighbors"), per-tet parameters
  (any other key, each with T rows), and "aux", a dict of auxiliary arrays, capped; artifact.py says the
  format and checks it. Trusted code saves it; the candidate writes no file.
- load(artifact) -> state, once per scene, in renderchild.py's setup: artifact is what prepare returned, as
  saved and read back, as tensors on the card ("aux" a dict of them).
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
