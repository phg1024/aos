"""The freeze port's S4 (decision 25): one scene's chosen fit made into the reference's freeze inputs. CPU, numpy,
no card; run on the node, where the fits' files are.

    python3 -I refbuild.py --run RUN_DIR --scene NAME --out DIR [--iteration N]

RUN_DIR is a study's output (study.py: study.json, and fit/ with the snapshots' model and mesh files). The snapshot
is the last one, or --iteration's. Into DIR (which must not hold the scene's files yet):
- <scene>-mesh.npz: the snapshot's mesh, saved again by tetmesh (its arrays' hash, the mesh_sha256 the model
  names, is checked on load and unchanged);
- <scene>-model.npz: the model in tetloop's vertex layout (vertex_log_density [V] and vertex_sh [V, 4, 3],
  meta density and color "vertex"), each vertex's log density clipped to [-LOG_MAX, LOG_MAX]: the render clamps
  each vertex there before interpolating (tetref/spec.py), so the image is the fit's own bit for bit, and the
  artifact format refuses a value past it. Its meta keeps the fit's (recipe, iterations, mesh_sha256, colour term)
  and adds "reference": {"arm", "run", "iteration", "clipped"};
- <scene>.json, the fits record freezepkg --assemble reads with "meshes": "fitted": {"scene", "mesh_sha256",
  "model_sha256", "source" (arm, run, iteration, tets, vertices, colour_term), "clipped" (the vertices clipped and
  the largest |value| before), "quality" (the study's scores of that snapshot: test, held-out and train PSNR and
  SSIM with their view counts, and LPIPS when scored)}.
Only a per-vertex colour model under the const term is taken (Book's ruling: one layout). Prints the record.
Exit status: 0 written, 1 refused or failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import refcommon  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

FORMAT = "aos-ch13-hqref-reference-fit-1"
SPLITS = ("test", "heldout", "train")


def snapshot(study: dict, iteration: int | None) -> dict:
    snaps = [s for s in study.get("snapshots", []) if s.get("score")]
    if iteration is not None:
        snaps = [s for s in snaps if s["iteration"] == iteration]
    if not snaps:
        raise ValueError(f"no scored snapshot{'' if iteration is None else f' at {iteration}'}")
    return snaps[-1]


def build(run: Path, scene: str, out: Path, iteration: int | None = None) -> dict:
    study = json.loads((run / "study.json").read_text())
    if study.get("scene") != scene:
        raise ValueError(f"{run} is {study.get('scene')!r}'s study, not {scene!r}'s")
    snap = snapshot(study, iteration)
    params, meta = tetloop.load_model(run / "fit" / snap["model"])
    mesh = tetmesh.load(run / "fit" / snap["mesh"])
    if meta.get("mesh_sha256") != mesh.meta["sha256"]:
        raise ValueError(f"{snap['model']} was fitted on another mesh")
    term = (meta.get("recipe") or {}).get("colour_term", "exact")
    if meta.get("density") != "vertex" or meta.get("color") != "vertex" or term != "const":
        raise ValueError(f"not decision 25's layout: density {meta.get('density')!r}, color {meta.get('color')!r}, "
                         f"colour term {term!r}")
    targets = [out / f"{scene}{suffix}" for suffix in ("-mesh.npz", "-model.npz", ".json")]
    if any(p.exists() for p in targets):
        raise ValueError(f"{out} already holds {scene}'s files")
    vlog = np.asarray(params["vertex_log_density"], np.float32)
    over = np.abs(vlog) > spec.LOG_MAX
    clipped = {"vertices": int(over.sum()), "max_abs_before": float(np.abs(vlog).max())}
    source = {"arm": study.get("arm"), "run": run.name, "iteration": snap["iteration"], "tets": int(len(mesh.tets)),
              "vertices": int(len(mesh.vertices)), "colour_term": term}
    out.mkdir(parents=True, exist_ok=True)
    tetmesh.save(mesh, targets[0])
    tetloop.save_model(targets[1], {"vertex_log_density": np.clip(vlog, -spec.LOG_MAX, spec.LOG_MAX),
                                    "vertex_sh": params["vertex_sh"]},
                       {k: v for k, v in dict(meta, reference={**source, "clipped": clipped["vertices"]}).items()
                        if k not in ("format", "color", "density")})
    score = snap["score"]
    quality = {s: {k: score[s][k] for k in ("psnr", "ssim", "views")} for s in SPLITS if score.get(s)}
    if snap.get("lpips"):
        quality["lpips"] = snap["lpips"]
    record = {"format": FORMAT, "scene": scene, "mesh_sha256": mesh.meta["sha256"],
              "model_sha256": refcommon.file_sha256(targets[1]), "source": source, "clipped": clipped,
              "quality": quality}
    targets[2].write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iteration", type=int)
    args = ap.parse_args(argv)
    try:
        record = build(Path(args.run), args.scene, Path(args.out), args.iteration)
    except (OSError, KeyError, ValueError) as e:
        print(f"refbuild: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
