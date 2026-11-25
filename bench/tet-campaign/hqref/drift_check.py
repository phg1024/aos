"""Why refine-js-logd-move5-lego's cross-check drifted (Book, 2026-11-24): 108 dB at 1k, 58.1 at 19k, a steady fall,
no non-finite values, slivers or reverts. A scoring-only diagnosis: its numbers go under reports/, never into a round.

With fixed vertices the training renderer (trainer.render) and tetref share one set of planes, tetref.prepare's,
computed in float64 and cast to float32. With moving vertices the training renderer takes trainer.render_geom,
which computes the planes in float32 from the float32 vertices at every render (geomref.planes, or
trainer.oriented_planes with "orient": "index"), while fit.crosscheck syncs the mesh and renders tetref on
tetref.prepare's planes of the same vertices and tets. Nothing is stale between them (the sync is at the
cross-check, and render_geom keeps no geometry from step to step), so what can differ is the planes' rounding or
the two renderers' arithmetic. (On move5's 10k model it was the arithmetic: 67.9 dB on either set of planes,
repairs moving nothing; MEMO-capacity.md, "move5's cross-check drift".)

This renders a synced snapshot (its mesh is the vertices where the snapshot was taken) at the fit's check view
(fit.CHECK_VIEW of train) in each of these, and scores each against tetref:
- fixed: trainer.render on tetref.prepare's planes (what the cross-check of a fixed-vertex fit compares);
- geom: trainer.render_geom with --orient (what move5's cross-check compared);
- geom64: the trainer on planes computed in float64 from the float32 vertices, cast (the same as fixed, if the
  planes' rounding is all of it);
- tetref32: tetref itself on render_geom's float32 planes (the rendering arithmetic held, the planes swapped);
- repaired at each share, by each ranking: render_geom's planes with the top share of tets given tetref.prepare's
  planes instead, ranked "rel" by their plane rounding (worst |offset error|) over their smallest height, or "tau"
  by sigma times that rounding (the optical depth the rounding can move): how few tets carry the drift, and which.
Each tet's shape is logged against moving.py's floors as the fit had them (HEIGHT_FLOOR x the median smallest
height, H_HARD), with its sigma and tau = sigma x smallest height, over all tets and over the tets the repair
singles out.

    <tet env>/bin/python -I drift_check.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR
        [--orient index|sign] [--backend cuda --build-dir DIR | --backend torch]

OUT/drift_check.json; prints a summary line. Exit status: 0 written, 1 failed, 2 usage.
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

import blender  # noqa: E402
import quality  # noqa: E402
import refine  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-drift-1"
SHARES = (1e-5, 1e-4, 1e-3, 1e-2)
PIXEL_OFF = 1e-3  # a pixel whose largest channel difference from tetref is over this is off
CHECK_VIEW = 0  # fit.CHECK_VIEW


def planes64(vertices, tets) -> dict:
    """tetref.prepare's planes of these float32 vertices, as float32 tensors on their device."""
    import tetref
    return tetref.prepare(vertices, tets, device=vertices.device)


def oriented(vertices, tets, orient: str) -> dict:
    import geomref
    import trainer
    return (trainer.oriented_planes if orient == "index" else geomref.planes)(vertices, tets)


def mixed(p32: dict, p64: dict, pick) -> dict:
    """p32 with the tets in pick (bool [T]) taking p64's normals, offsets and heights."""
    out = dict(p32)
    for k in ("normals", "offsets", "heights"):
        m = pick.reshape(-1, *([1] * (p32[k].dim() - 1)))
        out[k] = p64[k].where(m, p32[k])
    return out


def trainer_on(mesh: dict, params: dict, camera: dict, backend: str):
    import torch
    import trainer
    from tetref import spec
    fixed = {k: (v.detach().contiguous() if torch.is_tensor(v) else v) for k, v in mesh.items()}
    with torch.no_grad():
        return trainer._composite(fixed, fixed, params, trainer._check(params, backend), camera,
                                  float(spec.BACKGROUND), backend)


def stats(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {"n": 0}
    q = np.quantile(x, [0.0, 0.001, 0.01, 0.5, 0.99, 1.0])
    return {"n": int(len(x)), "min": float(q[0]), "q001": float(q[1]), "q01": float(q[2]), "median": float(q[3]),
            "q99": float(q[4]), "max": float(q[5])}


def analyse(scene_dir: Path, mesh_path: Path, model_path: Path, orient: str = "index", backend: str = "torch",
            device: str = "cpu", view: int = CHECK_VIEW, shares=SHARES) -> dict:
    import torch
    import tetref
    import moving
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    if "sh" not in arrays:
        raise ValueError(f"{model_path}: drift_check takes the tet colour layout (sh)")
    size = int(meta["recipe"]["size"])
    train = blender.load_split(scene_dir, "train", size, with_images=False)
    camera = tetloop.camera(train, view)
    v = torch.as_tensor(np.asarray(mesh.vertices, np.float32), device=device)
    t = torch.as_tensor(mesh.tets, dtype=torch.long, device=device)
    params = {"density": torch.as_tensor(np.asarray(arrays["density"], np.float32), device=device),
              "sh": torch.as_tensor(np.asarray(arrays["sh"], np.float32), device=device)}
    p64 = planes64(v, t)
    p32 = oriented(v, t, orient)
    with torch.no_grad():
        ref = tetref.render(p64, params, camera).clamp(0, 1).double().cpu().numpy()
        tet32 = tetref.render(p32, params, camera).clamp(0, 1).double().cpu().numpy()

    def score(img) -> dict:
        a = img if isinstance(img, np.ndarray) else img.clamp(0, 1).double().cpu().numpy()
        off = np.abs(a - ref).max(-1)
        return {"psnr": quality.psnr(a, ref), "pixels_off": int((off > PIXEL_OFF).sum()),
                "worst": float(off.max())}

    import trainer
    renders = {"fixed": score(trainer_on(p64, params, camera, backend)),
               "geom": score(trainer.render_geom(v, t, params, camera, backend=backend, orient=orient)
                             .detach()),
               "geom64": score(trainer_on({k: (x.float() if torch.is_tensor(x) and x.is_floating_point() else x)
                                           for k, x in oriented(v.double(), t, orient).items()},
                                          params, camera, backend)),
               "tetref32": score(tet32)}
    p64v = np.asarray(mesh.vertices, np.float64)
    hmin = refine.tet_heights(p64v, mesh.tets).min(axis=1)
    rounding = (p32["offsets"] - p64["offsets"]).abs().amax(1).double().cpu().numpy()
    rel = rounding / np.maximum(hmin, 1e-30)
    sigma = torch.nn.functional.softplus(params["density"].double()).cpu().numpy()
    repaired = {}
    for name, key in (("rel", rel), ("tau", sigma * rounding)):
        order = np.argsort(-key)
        repaired[name] = {}
        for s in shares:
            k = max(1, int(round(s * len(order))))
            pick = np.zeros(len(order), bool)
            pick[order[:k]] = True
            r = score(trainer_on(mixed(p32, p64, torch.as_tensor(pick, device=device)), params, camera, backend))
            repaired[name][str(s)] = dict(r, tets=k, cut=float(key[order[k - 1]]), hmin=stats(hmin[pick]),
                                          sigma=stats(sigma[pick]), tau=stats(sigma[pick] * hmin[pick]))
    h_floor = moving.HEIGHT_FLOOR * float(np.median(hmin))
    return {"format": FORMAT, "scene": Path(scene_dir).name, "model": model_path.name, "mesh": mesh_path.name,
            "tets": int(len(mesh.tets)), "view": Path(train.names[view]).stem, "orient": orient, "backend": backend,
            "renders": renders, "repaired": repaired,
            "shape": {"hmin": stats(hmin), "h_floor": h_floor, "h_hard": moving.H_HARD,
                      "under_2x_floor": int((hmin < 2 * h_floor).sum()), "under_hard": int((hmin < moving.H_HARD).sum()),
                      "rounding": stats(rounding), "rel_rounding": stats(rel)},
            "sigma": stats(sigma), "tau": stats(sigma * hmin)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orient", choices=("index", "sign"), default="index")
    ap.add_argument("--backend", choices=("cuda", "torch"), default="cuda")
    ap.add_argument("--build-dir")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("drift_check: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    try:
        device = "cpu"
        if args.backend == "cuda":
            import trainer
            if not (Path(args.build_dir) / "build.json").exists():
                trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
            device = "cuda"
        rep = analyse(Path(args.scene_dir), Path(args.mesh), Path(args.model), args.orient, args.backend, device)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "drift_check.json").write_text(json.dumps(rep, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"drift_check: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"renders": {k: round(r["psnr"], 1) for k, r in rep["renders"].items()},
                      "repaired": {n: {s: round(r["psnr"], 1) for s, r in by.items()}
                                   for n, by in rep["repaired"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
