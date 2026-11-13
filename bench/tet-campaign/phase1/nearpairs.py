"""What renderdiff's poses cost: candidate pairs per frame on the frozen lego mesh, per pose class, before
renderdiff caps them. CPU, numpy only beyond the mesh's build; no render.

    <tet env>/bin/python -I nearpairs.py (--scene-dir DIR | --mesh LEGO.npz) [--draws 10] [--seed 0]

It builds lego's mesh at the frozen size (hull.py's defaults) unless --mesh names one, checks it against
freeze-size.json's hash, and draws --draws sets of renderdiff's poses with the cap off. Per class it
prints the pairs (min, median, max), their ratio to the ring poses' median, the nearest vertex's depth,
and how many would exceed renderdiff's cap (PAIR_FACTOR x the ring median). Then the same draws with the
cap on: how many poses had to be drawn again. The near class's depth range (renderdiff.NEAR_DEPTH) is
set from this.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "reference"))

import gradcheck  # noqa: E402
import hull  # noqa: E402
import renderdiff  # noqa: E402
import tetmesh  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene-dir")
    src.add_argument("--mesh")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.mesh:
        mesh = tetmesh.load(Path(args.mesh))
    else:
        scene = Path(args.scene_dir)
        mesh = hull.build(scene, scene.name, hull.POINTS)
    want = json.loads((CODE / "reference" / "freeze-size.json").read_text())["scenes"]["lego"]["mesh_sha256"]
    report = {"mesh_sha256": mesh.meta["sha256"], "frozen_lego": mesh.meta["sha256"] == want,
              "tets": int(len(mesh.tets)), "near_depth": list(renderdiff.NEAR_DEPTH),
              "pair_factor": renderdiff.PAIR_FACTOR}
    rng = np.random.default_rng(args.seed)
    rows = []
    for _ in range(args.draws):
        drawn = renderdiff.draw_poses(rng, mesh.vertices, mesh.tets, renderdiff.POSES, capped=False)
        ring = float(np.median([p for c, _, p in drawn["poses"] if c == "ring"]))
        for cls, cam, pairs in drawn["poses"]:
            rows.append({"class": cls, "pairs": pairs, "over_ring": pairs / ring,
                         "min_depth": renderdiff.min_depth(mesh.vertices, cam)})
    for cls in renderdiff.CLASSES:
        r = [x for x in rows if x["class"] == cls]
        pairs = np.array([x["pairs"] for x in r], np.float64)
        over = np.array([x["over_ring"] for x in r])
        report[cls] = {"poses": len(r), "pairs_min": float(pairs.min()), "pairs_median": float(np.median(pairs)),
                       "pairs_max": float(pairs.max()), "over_ring_median": float(np.median(over)),
                       "over_ring_max": float(over.max()), "over_cap": int((over > renderdiff.PAIR_FACTOR).sum()),
                       "min_depth_min": float(min(x["min_depth"] for x in r))}
    redraws = [renderdiff.draw_poses(rng, mesh.vertices, mesh.tets, renderdiff.POSES)["redraws"]
               for _ in range(args.draws)]
    report["capped_redraws"] = {"per_set_mean": float(np.mean(redraws)), "per_set_max": int(max(redraws))}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
