"""gatefit's score child: the reference renders a fitted model's views and scores them. gatefit.py runs it
confined, on a copy of model.npz it hashed; no candidate code runs here. It is not run by hand.

    python3 -I scorechild.py SPEC

SPEC is JSON: {"model", "mesh", "scene_dir", "split", "views" (or null for all), "device", "out",
"recipe" (the frozen one), "mesh_sha256", "max_bytes"}. Before rendering anything it checks the model:
at most max_bytes; read without pickles; exactly density, sh and meta; format, the tet layout, the recipe
and the mesh's hash as frozen; density float32 [T] and sh float32 [T, 4, 3] for the mesh's T tets, all
finite. Then tetloop.evaluate with tetref (float32, as the sizing scored), and <out>/scores.json:
{"psnr", "ssim", "views", "psnr_per_view"}. Exit status: 0 scored, 3 the model was refused, 1 failed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetloop  # noqa: E402
import tetmesh  # noqa: E402


class Refused(ValueError):
    pass


def check_model(path: Path, mesh, spec: dict) -> None:
    size = os.path.getsize(path)
    if size > spec["max_bytes"]:
        raise Refused(f"model.npz is {size} bytes, more than {spec['max_bytes']}")
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ["density", "meta", "sh"]:
            raise Refused(f"model.npz holds {sorted(z.files)}, not density, sh and meta")
        density, sh = z["density"], z["sh"]
        meta = json.loads(str(z["meta"]))
    T = len(mesh.tets)
    if (density.dtype, density.shape, sh.dtype, sh.shape) != (np.float32, (T,), np.float32, (T, 4, 3)):
        raise Refused(f"density {density.dtype} {density.shape}, sh {sh.dtype} {sh.shape}; want float32 ({T},) "
                      f"and ({T}, 4, 3)")
    if not (np.isfinite(density).all() and np.isfinite(sh).all()):
        raise Refused("model.npz is not finite")
    if meta.get("format") != tetloop.MODEL_FORMAT or meta.get("color") != "tet":
        raise Refused(f"format {meta.get('format')!r}, color {meta.get('color')!r}")
    if meta.get("recipe") != spec["recipe"] or meta.get("mesh_sha256") != spec["mesh_sha256"]:
        raise Refused("the model was not fitted with the frozen recipe on the frozen mesh")


def main(argv: list) -> int:
    spec = json.loads(argv[0])
    out = Path(spec["out"])
    mesh = tetmesh.load(Path(spec["mesh"]))
    if mesh.meta["sha256"] != spec["mesh_sha256"]:
        print("scorechild: the mesh is not the frozen one", file=sys.stderr)
        return 1
    try:
        check_model(Path(spec["model"]), mesh, spec)
    except Refused as e:
        (out / "refused.json").write_text(json.dumps({"reason": str(e)}) + "\n")
        print(f"scorechild: refused: {e}", file=sys.stderr)
        return 3
    import tetref
    scores = tetloop.evaluate(tetref, Path(spec["scene_dir"]), Path(spec["mesh"]), Path(spec["model"]), spec["split"],
                              spec["device"], spec.get("views"))
    (out / "scores.json").write_text(json.dumps(scores) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
