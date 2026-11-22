"""Two CPU checks behind ficus's semi-transparent foliage (Book, 2026-11-22). numpy, scipy and Pillow; no card, no
test photo: train views and a fitted model only. Output goes under reports/, never into reference/ or a round.

    python3 -I ficus_checks.py reproject --scene-dir DIR --out DIR [--views 5]
    python3 -I ficus_checks.py opacity --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR [--canopy-z Z]

reproject: the scene's carved hull (hull.scene_hull, the reference's 128^3 grid) projected into --views train views
spread over the split: each kept voxel splatted as a disc of its projected circumradius (sqrt(3)/2 of its edge, so
"covered" errs wide and a missed pixel is surely missed). Against each view's undilated mask (alpha above
hull.ALPHA): mask pixels the hull misses, and the same for the hull dilated by one voxel (its recall). A miss that
the one-voxel dilation recovers is a rim; one it does not is a hole beyond a voxel (Book holds the 256^3 grid until
there are such). OUT/reproject.json, and per view OUT/reproject-<view>.png: mask grey, misses red, misses the
dilation recovers orange.

opacity: the fitted model's tets inside the hull's region (dilated by hull.MARGIN_VOXELS), each tet's opacity
1 - exp(-sigma s) at its size s (refine.tet_scale) against s over the region's median: a 2D histogram, for all of the
region and, with --canopy-z, for the tets whose centroid is above that height (the foliage, above the pot). Coarse
tets at middle opacity mean under-resolution. OUT/opacity.json.
Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402
import hull  # noqa: E402
import refine  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-ficus-checks-1"
OPACITY_BINS = [0.0, 0.01, 0.1, 0.3, 0.7, 0.9, 0.99, 1.0 + 1e-9]
SIZE_BINS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf]


def covered(voxels: np.ndarray, w2c: np.ndarray, K: np.ndarray, shape: tuple, n: int,
            extent: float = tetmesh.EXTENT) -> np.ndarray:
    """[H, W] bool: pixels within any kept voxel's projected circumradius."""
    H, W = shape
    pts = hull.grid_centers(n, extent)[voxels]
    cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    front = z > 1e-6
    cam, z = cam[front], z[front]
    u = cam[:, 0] / z * K[0, 0] + K[0, 2]
    v = cam[:, 1] / z * K[1, 1] + K[1, 2]
    r = (math.sqrt(3) / 2) * (2 * extent / n) * K[0, 0] / z  # pixels
    out = np.zeros((H, W), bool)
    R = int(math.ceil(r.max())) if len(r) else 0
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            ok = dx * dx + dy * dy <= r * r
            x = np.floor(u[ok] + dx).astype(np.int64)
            y = np.floor(v[ok] + dy).astype(np.int64)
            inb = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            out[y[inb], x[inb]] = True
    return out


def reproject(scene_dir: Path, out: Path, views: int = 5) -> dict:
    from PIL import Image
    n = hull.GRID
    carved = hull.scene_hull(scene_dir, n)
    wide = hull.dilate(carved, n, 1)
    masks, w2cs, K = hull.train_masks(scene_dir, dilation=0)
    _, frames = blender.read_frames(scene_dir, "train")
    pick = np.linspace(0, len(masks) - 1, views).round().astype(int)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for k in pick:
        mask = masks[k]
        c0 = covered(carved, w2cs[k], K, mask.shape, n)
        c1 = covered(wide, w2cs[k], K, mask.shape, n)
        miss0, miss1 = mask & ~c0, mask & ~c1
        name = Path(frames[k]["file_path"]).name
        rows.append({"view": name, "mask_pixels": int(mask.sum()), "missed": int(miss0.sum()),
                     "missed_share": float(miss0.sum() / max(1, mask.sum())), "missed_dilated": int(miss1.sum()),
                     "recall": float(1 - miss0.sum() / max(1, mask.sum())),
                     "recall_dilated": float(1 - miss1.sum() / max(1, mask.sum()))})
        img = np.full(mask.shape + (3,), 255, np.uint8)
        img[mask] = (170, 170, 170)
        img[miss0 & ~miss1] = (255, 150, 0)
        img[miss1] = (220, 20, 20)
        Image.fromarray(img).save(out / f"reproject-{name}.png")
    report = {"format": FORMAT, "check": "reproject", "scene": Path(scene_dir).name, "grid": n,
              "hull_voxels": int(carved.sum()), "views": rows,
              "recall_min": min(r["recall"] for r in rows), "recall_dilated_min": min(r["recall_dilated"] for r in rows)}
    (out / "reproject.json").write_text(json.dumps(report, indent=1))
    return report


def histogram(op: np.ndarray, rel: np.ndarray) -> dict:
    h, _, _ = np.histogram2d(rel, op, [SIZE_BINS, OPACITY_BINS])
    return {"tets": int(len(op)), "size_bins": SIZE_BINS[1:-1], "opacity_bins": OPACITY_BINS[1:-1],
            "counts": h.astype(int).tolist(),
            "middle_opacity_share": float(((op > 0.1) & (op < 0.9)).mean()) if len(op) else 0.0,
            "middle_opacity_coarse_share": float(((op > 0.1) & (op < 0.9) & (rel > 2)).mean()) if len(op) else 0.0}


def opacity(scene_dir: Path, mesh_path: Path, model_path: Path, out: Path, canopy_z: float | None = None) -> dict:
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    n = hull.GRID
    region = hull.dilate(hull.scene_hull(scene_dir, n), n, hull.MARGIN_VOXELS)
    cent = refine.centroids(mesh.vertices, mesh.tets)
    inside = hull.lookup(region, n, cent)
    sigma = np.log1p(np.exp(-np.abs(arrays["density"]))) + np.maximum(arrays["density"], 0)  # softplus
    s = refine.tet_scale(mesh.vertices, mesh.tets)
    op = refine.opacity(sigma, s)
    rel = s / np.median(s[inside])
    report = {"format": FORMAT, "check": "opacity", "scene": Path(scene_dir).name, "model": model_path.name,
              "region": histogram(op[inside], rel[inside])}
    if canopy_z is not None:
        top = inside & (cent[:, 2] > canopy_z)
        report["canopy_z"] = canopy_z
        report["canopy"] = histogram(op[top], rel[top])
    out.mkdir(parents=True, exist_ok=True)
    (out / "opacity.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="check", required=True)
    r = sub.add_parser("reproject")
    r.add_argument("--scene-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--views", type=int, default=5)
    o = sub.add_parser("opacity")
    o.add_argument("--scene-dir", required=True)
    o.add_argument("--mesh", required=True)
    o.add_argument("--model", required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--canopy-z", type=float)
    args = ap.parse_args(argv)
    try:
        if args.check == "reproject":
            rep = reproject(Path(args.scene_dir), Path(args.out), args.views)
            print(json.dumps({k: rep[k] for k in ("hull_voxels", "recall_min", "recall_dilated_min")}))
        else:
            rep = opacity(Path(args.scene_dir), Path(args.mesh), Path(args.model), Path(args.out), args.canopy_z)
            print(json.dumps({k: (v["middle_opacity_share"] if isinstance(v, dict) and "counts" in v else v)
                              for k, v in rep.items() if k in ("region", "canopy")}))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"ficus_checks: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
