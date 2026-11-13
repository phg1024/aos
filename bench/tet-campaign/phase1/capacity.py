"""Why the reference reaches about 20 dB: where its tets and hit segments are, against the object's
visual hull, and what a hull-based mesh would cost. Diagnosis for a decision; changes nothing.

    <tet env>/bin/python -I capacity.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR
        [--grid 128] [--view 0]

1. The visual hull, hull.py's carving from the train views' alpha masks only.
2. The mesh against it: the fraction of tets, of tet volume and of one view's hit segments (pairs
   whose segment is non-empty) whose tet's centroid is in the hull.
3. The fitted model's opacity per tet: alpha = 1 - exp(-sigma h), h the tet's volume to the 1/3, in
   and out of the hull.
4. One test view rendered with the reference renderer (CPU) beside its ground truth.
5. The hull mesh (hull.py, its default placement) at the same point count: its tets, edge lengths and
   the same view's hit segments, for the time and memory it would cost (no fit).
It writes OUT/capacity.json and OUT/view.png. Everything runs on the CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "reference"))

import blender  # noqa: E402
import hull as hullmesh  # noqa: E402
import tetmesh  # noqa: E402

from hull import carve, dilate, lookup, train_masks  # noqa: E402,F401


def hit_tets(mesh_arrays, camera: dict):
    """The tet of every hit segment of one view, by the reference's own candidate and segment steps (CPU)."""
    import torch
    import tetref
    from tetref import vectorized as v
    m = tetref.prepare(mesh_arrays.vertices, mesh_arrays.tets)
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = v.camera_rays(camera, torch.float32, None)
    c0, c1, r0, r1 = v.screen_boxes(m, w2c, K, W, H)
    out, pairs = [], 0
    for row0 in range(0, H, 16):
        pix, tet = v.band_pairs(c0, c1, r0, r1, row0, min(row0 + 16, H), W)
        _, _, hit = v.segments(m, origin, dirs, pix, tet)
        pairs += len(pix)
        out.append(tet[hit])
    return torch.cat(out).numpy(), pairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--view", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"capacity: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    import torch
    import tetloop
    import tetref
    import visuals
    scene, n = Path(args.scene_dir), args.grid
    report = {"scene": scene.name, "grid": n}
    masks, w2cs, Kfull = train_masks(scene)
    hull = carve(masks, w2cs, Kfull, n)
    report["hull_fraction_of_cube"] = float(hull.mean())
    mesh = tetmesh.load(Path(args.mesh))
    cent = mesh.vertices.astype(np.float64)[mesh.tets].mean(1)
    vol = tetmesh.signed_volumes(mesh.vertices, mesh.tets)
    inside = lookup(hull, n, cent)
    report["mesh"] = {"tets": int(len(mesh.tets)), "tets_in_hull": float(inside.mean()),
                      "volume_in_hull": float(vol[inside].sum() / vol.sum())}
    test = blender.load_split(scene, "test", 400)
    cam = tetloop.camera(test, args.view)
    hits, pairs = hit_tets(mesh, cam)
    report["mesh"].update(candidate_pairs=pairs, hit_segments=int(len(hits)),
                          hit_segments_in_hull=float(inside[hits].mean()))
    arrays, _ = tetloop.load_model(Path(args.model))
    density = arrays["density"]
    sigma = np.log1p(np.exp(np.minimum(density.astype(np.float64), 30))) + np.maximum(density - 30, 0)
    alpha = 1 - np.exp(-sigma * np.cbrt(vol))
    edges = [0, 0.01, 0.05, 0.1, 0.3, 0.6, 0.9, 1.0001]
    report["cell_alpha"] = {where: {"histogram": np.histogram(alpha[sel], edges)[0].tolist(), "edges": edges,
                                    "median": float(np.median(alpha[sel]))}
                            for where, sel in (("in_hull", inside), ("out_of_hull", ~inside))}
    prepared = tetref.prepare(mesh.vertices, mesh.tets)
    with torch.no_grad():
        img = tetref.render(prepared, {k: torch.as_tensor(v) for k, v in arrays.items()}, cam)
    img = img.clamp(0, 1).double().numpy()
    visuals.write_png(out / "view.png", visuals.comparison(test.images[args.view], img))
    report["view"] = {"index": args.view, "psnr": float(-10 * np.log10(((img - test.images[args.view] / 255.0) ** 2).mean()))}
    # Option (a) as the reference builds it (hull.py), at the same point count.
    points = int(mesh.meta.get("points", len(mesh.vertices) - 8))
    sketch = hullmesh.build(scene, scene.name, points, hull=hull, n=n)
    s_cent = sketch.vertices.astype(np.float64)[sketch.tets].mean(1)
    s_vol = tetmesh.signed_volumes(sketch.vertices, sketch.tets)
    s_in = lookup(hull, n, s_cent)
    s_hits, s_pairs = hit_tets(sketch, cam)
    report["hull_mesh"] = {"points": points, "placement": sketch.meta["placement"], "tets": int(len(sketch.tets)),
                           "tets_in_hull": float(s_in.mean()),
                           "mean_edge_in_hull": float(np.cbrt(np.mean(s_vol[s_in]) * 6 * np.sqrt(2))),
                           "mean_edge_uniform_in_hull": float(np.cbrt(np.mean(vol[inside]) * 6 * np.sqrt(2))),
                           "candidate_pairs": s_pairs, "hit_segments": int(len(s_hits)),
                           "hit_segments_in_hull": float(s_in[s_hits].mean())}
    (out / "capacity.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
