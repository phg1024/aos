"""gatefit's score child: the reference renders a fitted model's views and scores them. gatefit.py runs it
confined, on a copy of model.npz it hashed; no candidate code runs here. It is not run by hand.

    python3 -I scorechild.py SPEC

SPEC is JSON: {"model", "mesh", "scene_dir", "split", "views" (or null for all), "device", "out",
"recipe" (the frozen one, or null: photobar's vertex models, whose file the freeze accepted by its sha256),
"mesh_sha256", "max_bytes"}. Before rendering anything it checks the model: at most max_bytes; read without
pickles; exactly one layout's arrays and meta, either Part 1's (density float32 [T] and sh float32 [T, 4, 3], meta
color "tet") or decision 25's reference (vertex_log_density float32 [V] within [-30, 30] and vertex_sh float32
[V, 4, 3], meta density and color "vertex"), for the mesh's T tets and V vertices, all finite; the format, and the
recipe (unless null) and the mesh's hash as frozen. Then tetloop.evaluate with tetref (float32, as the sizing scored), and <out>/scores.json:
{"psnr", "ssim", "views", "psnr_per_view"}. Exit status: 0 scored, 3 the model was refused, 1 failed. On CUDA torch's
allocator is capped at renderchild.POOL_MIB before tetref is imported, as the render child's is.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import renderchild  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402


class Refused(ValueError):
    pass


def check_model(path: Path, mesh, spec: dict) -> None:
    size = os.path.getsize(path)
    if size > spec["max_bytes"]:
        raise Refused(f"model.npz is {size} bytes, more than {spec['max_bytes']}")
    layouts = {"tet": {"density": (len(mesh.tets),), "sh": (len(mesh.tets), 4, 3)},
               "vertex": {"vertex_log_density": (len(mesh.vertices),), "vertex_sh": (len(mesh.vertices), 4, 3)}}
    with np.load(path, allow_pickle=False) as z:
        names = sorted(z.files)
        layout = [k for k, want in layouts.items() if names == sorted([*want, "meta"])]
        if not layout:
            raise Refused(f"model.npz holds {names}, not density, sh and meta, nor vertex_log_density, vertex_sh "
                          f"and meta")
        layout = layout[0]
        arrays = {k: z[k] for k in layouts[layout]}
        meta = json.loads(str(z["meta"]))
    for k, shape in layouts[layout].items():
        if (arrays[k].dtype, arrays[k].shape) != (np.float32, shape):
            raise Refused(f"{k} {arrays[k].dtype} {arrays[k].shape}; want float32 {shape}")
        if not np.isfinite(arrays[k]).all():
            raise Refused("model.npz is not finite")
    if layout == "vertex" and np.abs(arrays["vertex_log_density"]).max() > 30.0:
        raise Refused("vertex_log_density leaves [-30, 30], the render's clamp")
    want = {"tet": ("tet", "tet"), "vertex": ("vertex", "vertex")}[layout]
    if meta.get("format") != tetloop.MODEL_FORMAT or (meta.get("density", "tet"), meta.get("color")) != want:
        raise Refused(f"format {meta.get('format')!r}, density {meta.get('density', 'tet')!r}, "
                      f"color {meta.get('color')!r}")
    if (spec["recipe"] is not None and meta.get("recipe") != spec["recipe"]) \
            or meta.get("mesh_sha256") != spec["mesh_sha256"]:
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
    import torch
    renderchild.cap_pool(torch, spec["device"], renderchild.POOL_MIB)  # torch's pool under the card's guard
    import tetref
    scores = tetloop.evaluate(tetref, Path(spec["scene_dir"]), Path(spec["mesh"]), Path(spec["model"]), spec["split"],
                              spec["device"], spec.get("views"))
    (out / "scores.json").write_text(json.dumps(scores) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
