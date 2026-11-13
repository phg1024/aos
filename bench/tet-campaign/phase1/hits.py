"""Hit segments per frame of a scene's mesh over its train views, on the CPU, and the fit time they
predict: a scene's gate-fit time without a fit.

    <tet env>/bin/python -I hits.py --scene-dir DIR [--points 200000] [--uniform] [--placement shell|fill]
        [--inside 0.9] [--views 10] [--iterations 2500]

The mesh is built as the reference builds it (hull.py, or tetmesh's uniform build with --uniform); the
defaults are the frozen size (freeze-size.json), and the report carries the mesh's sha256.
Hit segments depend on the mesh and the cameras, never on the fitted densities. The step time is
the fit to g1 (lego, uniform, 20k points: 20.75M hits a frame, 0.310 s an iteration; the profile put
0.091 s of a step outside the per-segment work): seconds per iteration = 0.091 + 1.055e-8 x hits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender  # noqa: E402
import hull  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FIXED_SECONDS = 0.091
SECONDS_PER_HIT = (0.310 - FIXED_SECONDS) / 20_750_324


def predict_seconds_per_iteration(hits: float) -> float:
    return FIXED_SECONDS + SECONDS_PER_HIT * hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--points", type=int, default=hull.POINTS)
    ap.add_argument("--uniform", action="store_true")
    ap.add_argument("--placement", choices=hull.MODES, default=hull.PLACEMENT["mode"])
    ap.add_argument("--inside", type=float, default=hull.PLACEMENT["inside"])
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=tetloop.RECIPE["iterations"])
    args = ap.parse_args(argv)
    from capacity import hit_tets
    scene_dir = Path(args.scene_dir)
    if args.uniform:
        mesh = tetmesh.build_for_scene(scene_dir.name, args.points)
    else:
        mesh = hull.build(scene_dir, scene_dir.name, args.points, {"mode": args.placement, "inside": args.inside})
    train = blender.load_split(scene_dir, "train", tetloop.RECIPE["size"], with_images=False)
    step = max(1, len(train.names) // args.views)
    hits, pairs = [], []
    for i in range(0, len(train.names), step)[:args.views]:
        h, p = hit_tets(mesh, tetloop.camera(train, i))
        hits.append(len(h))
        pairs.append(p)
    mean_hits = float(np.mean(hits))
    s = predict_seconds_per_iteration(mean_hits)
    report = {"scene": scene_dir.name, "builder": mesh.meta["builder"], "points": args.points,
              "placement": mesh.meta.get("placement"), "tets": int(len(mesh.tets)),
              "mesh_sha256": mesh.meta["sha256"], "views": len(hits),
              "hit_segments": {"mean": mean_hits, "min": int(min(hits)), "max": int(max(hits))},
              "candidate_pairs_mean": float(np.mean(pairs)),
              "predicted_seconds_per_iteration": s, "iterations": args.iterations,
              "predicted_loop_minutes": s * args.iterations / 60}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
