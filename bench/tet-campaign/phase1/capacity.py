"""Why the reference reaches about 20 dB: where its tets and hit segments are, against the object's
visual hull, and what a hull-based mesh would cost. Diagnosis for a decision; changes nothing.

    <tet env>/bin/python -I capacity.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR
        [--grid 128] [--view 0]

1. The visual hull, carved from the train views' alpha masks only (trusted data): a voxel of a grid
   over the +-1.5 cube is kept when, in every train view whose image it projects into, it lands on a
   pixel with alpha above 0.5 after a 2-pixel dilation (so the hull contains the object).
2. The mesh against it: the fraction of tets, of tet volume and of one view's hit segments (pairs
   whose segment is non-empty) whose tet's centroid is in the hull.
3. The fitted model's opacity per tet: alpha = 1 - exp(-sigma h), h the tet's volume to the 1/3, in
   and out of the hull.
4. One test view rendered with the reference renderer (CPU) beside its ground truth.
5. A sketch of option (a): hull_points() puts most of the same point count inside the hull (dilated
   by a margin) and the rest uniform in the cube, plus the corners; its mesh's tets and the same
   view's hit segments, for the time and memory it would cost (no fit).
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
import tetmesh  # noqa: E402

EXTENT = tetmesh.EXTENT


def grid_centers(n: int, extent: float = EXTENT) -> np.ndarray:
    """[n^3, 3] voxel centers over the cube, x fastest."""
    c = (np.arange(n) + 0.5) / n * 2 * extent - extent
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    return np.stack([x, y, z], -1).reshape(-1, 3)


def carve(masks: list, w2cs: list, K: np.ndarray, n: int, extent: float = EXTENT) -> np.ndarray:
    """Boolean [n^3] hull from boolean masks [H, W] (already dilated) seen by cameras w2c (OpenCV) with K."""
    pts = grid_centers(n, extent)
    keep = np.ones(len(pts), bool)
    for mask, w2c in zip(masks, w2cs):
        cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        u = np.floor(cam[:, 0] / z * K[0, 0] + K[0, 2]).astype(np.int64)
        v = np.floor(cam[:, 1] / z * K[1, 1] + K[1, 2]).astype(np.int64)
        H, W = mask.shape
        seen = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        on = np.zeros(len(pts), bool)
        on[seen] = mask[v[seen], u[seen]]
        keep &= ~seen | on
    return keep


def lookup(hull: np.ndarray, n: int, points: np.ndarray, extent: float = EXTENT) -> np.ndarray:
    """Whether each point's voxel is in the hull."""
    idx = np.clip(np.floor((points + extent) / (2 * extent) * n).astype(np.int64), 0, n - 1)
    return hull[(idx[:, 2] * n + idx[:, 1]) * n + idx[:, 0]]


def dilate(hull: np.ndarray, n: int, voxels: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    return binary_dilation(hull.reshape(n, n, n), iterations=voxels).reshape(-1) if voxels else hull


def hull_points(hull: np.ndarray, n: int, points: int, inside: float, seed: int,
                extent: float = EXTENT) -> np.ndarray:
    """The sketch of option (a): `inside` of the points uniform in the hull's voxels, the rest uniform in
    the cube. (The corners are added by the mesh build, as tetmesh.build does.)"""
    rng = np.random.default_rng(seed)
    n_in = int(round(points * inside))
    cells = np.nonzero(hull)[0]
    pick = cells[rng.integers(0, len(cells), n_in)]
    z, rem = np.divmod(pick, n * n)
    y, x = np.divmod(rem, n)
    size = 2 * extent / n
    inner = (np.stack([x, y, z], 1) + rng.uniform(0, 1, (n_in, 3))) * size - extent
    outer = rng.uniform(-extent, extent, (points - n_in, 3))
    return np.concatenate([inner, outer])


def mesh_from_points(pts: np.ndarray, extent: float = EXTENT) -> tetmesh.TetMesh:
    """tetmesh.build's steps on given points: the cube's corners added, float32, Delaunay, orientation."""
    from scipy.spatial import Delaunay
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * extent
    vertices = np.concatenate([corners, pts]).astype(np.float32)
    tets = Delaunay(vertices.astype(np.float64)).simplices.astype(np.int64)
    vol = tetmesh.signed_volumes(vertices, tets)
    tets = tets[np.abs(vol) > 1e-12 * np.abs(vol).max()]
    flip = tetmesh.signed_volumes(vertices, tets) < 0
    tets[flip, 2], tets[flip, 3] = tets[flip, 3].copy(), tets[flip, 2].copy()
    return tetmesh.TetMesh(vertices, tets.astype(np.int32), tetmesh.face_neighbors(tets).astype(np.int32), {})


def train_masks(scene_dir: Path, dilation: int = 2):
    """The train views' alpha > 0.5 masks at their full size, dilated, with w2c and K at that size."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    angle, frames = blender.read_frames(scene_dir, "train")
    masks, w2cs, K = [], [], None
    for f in frames:
        with Image.open(scene_dir / (f["file_path"].removeprefix("./") + ".png")) as im:
            alpha = np.asarray(im.convert("RGBA"))[..., 3] > 127
        masks.append(binary_dilation(alpha, iterations=dilation) if dilation else alpha)
        w2cs.append(np.linalg.inv(blender.opengl_to_opencv(np.array(f["transform_matrix"], np.float64))))
        K = blender.intrinsics(angle, alpha.shape[1], alpha.shape[0])
    return masks, w2cs, K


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
    density, sh, _ = tetloop.load_model(Path(args.model))
    sigma = np.log1p(np.exp(np.minimum(density.astype(np.float64), 30))) + np.maximum(density - 30, 0)
    alpha = 1 - np.exp(-sigma * np.cbrt(vol))
    edges = [0, 0.01, 0.05, 0.1, 0.3, 0.6, 0.9, 1.0001]
    report["cell_alpha"] = {where: {"histogram": np.histogram(alpha[sel], edges)[0].tolist(), "edges": edges,
                                    "median": float(np.median(alpha[sel]))}
                            for where, sel in (("in_hull", inside), ("out_of_hull", ~inside))}
    prepared = tetref.prepare(mesh.vertices, mesh.tets)
    with torch.no_grad():
        img = tetref.render(prepared, {"density": torch.as_tensor(density), "sh": torch.as_tensor(sh)}, cam)
    img = img.clamp(0, 1).double().numpy()
    visuals.write_png(out / "view.png", visuals.comparison(test.images[args.view], img))
    report["view"] = {"index": args.view, "psnr": float(-10 * np.log10(((img - test.images[args.view] / 255.0) ** 2).mean()))}
    # Option (a), sketched: the same point count, 80 percent in the hull dilated by 2 voxels.
    points = int(mesh.meta.get("points", len(mesh.vertices) - 8))
    near = dilate(hull, n, 2)
    sketch = mesh_from_points(hull_points(near, n, points, 0.8, seed=tetmesh.scene_seed(scene.name)))
    s_cent = sketch.vertices.astype(np.float64)[sketch.tets].mean(1)
    s_vol = tetmesh.signed_volumes(sketch.vertices, sketch.tets)
    s_in = lookup(hull, n, s_cent)
    s_hits, s_pairs = hit_tets(sketch, cam)
    report["hull_sketch"] = {"points": points, "inside": 0.8, "dilation_voxels": 2, "tets": int(len(sketch.tets)),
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
