"""The scene's tet mesh from its visual hull: points where the object is, from the train views alone.

    python3 -I hull.py OUT.npz --scene-dir DIR [--points 200000] [--placement shell|fill] [--inside 0.9]
        [--shell-voxels 4]

The synthetic scenes have no SfM points, and points uniform in the +-1.5 cube put about 95 percent of
the tets in empty space (capacity.py on g1's lego: 4.7 percent in the hull). So:
1. The visual hull, from the train split only (transforms_train.json and the images it lists; no
   test or val file is opened): a voxel of a GRID^3 grid over the cube is kept when, in every train
   view whose image it projects into, it lands on a pixel whose alpha is above ALPHA after a
   DILATION_PX dilation at the images' own size. Then dilated by MARGIN_VOXELS, so that the object's
   surface lies inside the region, not on its edge.
2. Points: `inside` of them in the region, the rest uniform in the cube (the background), plus the
   cube's corners (tetmesh.triangulate). In the region, "fill" draws voxels uniformly; "shell" draws
   them by d, the voxel's distance in voxels to the hull's own boundary (surface_distance): with
   weight exp(-d / shell_voxels) inside the hull and exp(-d) in the margin. So most land in a band
   just inside the hull's surface, where the object's surface lies (the object is inside its hull);
   the hidden interior and the margin stay coarse.
   Each point is uniform within its voxel.
3. tetmesh.triangulate: Delaunay, flat tets dropped, orientation, neighbors, the arrays' hash.
Everything is drawn from tetmesh.scene_seed(scene). meta records the builder, every parameter, the
hull's own sha256 and its share of the cube; tetmesh.load checks the arrays' hash as for any mesh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender  # noqa: E402
import tetmesh  # noqa: E402

GRID = 128
ALPHA = 127  # alpha > 127 of 255: above one half
DILATION_PX = 2
MARGIN_VOXELS = 2
# h2 (lego, 50k points, 1500 iterations): shell 0.9 24.571 dB test at 0.275 s an iteration, shell 0.8
# 24.473 at 0.307, fill 0.8 24.222 at 0.307. Shell 0.9 led on quality, speed and memory.
PLACEMENT = {"mode": "shell", "inside": 0.9, "shell_voxels": 4.0}
# Frozen 2026-11-13 (freeze-size.json): h3t and h3c compared tet 200k and 400k with corner 80k and 100k
# at equal time; 200k ties 400k on quality with 1.4 GB less memory and 20 percent faster rendering.
POINTS = 200_000
MODES = ("shell", "fill")


def grid_centers(n: int, extent: float = tetmesh.EXTENT) -> np.ndarray:
    """[n^3, 3] voxel centers over the cube, x fastest."""
    c = (np.arange(n) + 0.5) / n * 2 * extent - extent
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    return np.stack([x, y, z], -1).reshape(-1, 3)


def carve(masks: list, w2cs: list, K: np.ndarray, n: int, extent: float = tetmesh.EXTENT) -> np.ndarray:
    """Boolean [n^3]: voxels on a mask pixel in every view they project into (OpenCV w2c, one K)."""
    pts = grid_centers(n, extent)
    keep = np.ones(len(pts), bool)
    for mask, w2c in zip(masks, w2cs):
        cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor(cam[:, 0] / z * K[0, 0] + K[0, 2])
            v = np.floor(cam[:, 1] / z * K[1, 1] + K[1, 2])
        H, W = mask.shape
        seen = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        on = np.zeros(len(pts), bool)
        on[seen] = mask[v[seen].astype(np.int64), u[seen].astype(np.int64)]
        keep &= ~seen | on
    return keep


def lookup(hull: np.ndarray, n: int, points: np.ndarray, extent: float = tetmesh.EXTENT) -> np.ndarray:
    """Whether each point's voxel is in the hull."""
    idx = np.clip(np.floor((np.asarray(points) + extent) / (2 * extent) * n).astype(np.int64), 0, n - 1)
    return hull[(idx[:, 2] * n + idx[:, 1]) * n + idx[:, 0]]


def dilate(hull: np.ndarray, n: int, voxels: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    return binary_dilation(hull.reshape(n, n, n), iterations=voxels).reshape(-1) if voxels else hull


def train_masks(scene_dir: Path, alpha: int = ALPHA, dilation: int = DILATION_PX):
    """The train views' alpha masks at their own size, dilated, with their w2c (OpenCV) and K."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    angle, frames = blender.read_frames(scene_dir, "train")
    masks, w2cs, K = [], [], None
    for f in frames:
        rel = f["file_path"].removeprefix("./")
        if not rel.startswith("train/"):
            raise ValueError(f"a train frame outside train/: {rel}")
        with Image.open(Path(scene_dir) / (rel + ".png")) as im:
            a = np.asarray(im.convert("RGBA"))[..., 3] > alpha
        masks.append(binary_dilation(a, iterations=dilation) if dilation else a)
        w2cs.append(np.linalg.inv(blender.opengl_to_opencv(np.array(f["transform_matrix"], np.float64))))
        K = blender.intrinsics(angle, a.shape[1], a.shape[0])
    return masks, w2cs, K


def hull_sha256(hull: np.ndarray, n: int) -> str:
    return hashlib.sha256(f"{n}:".encode() + np.packbits(hull).tobytes()).hexdigest()


def scene_hull(scene_dir: Path, n: int = GRID) -> np.ndarray:
    masks, w2cs, K = train_masks(scene_dir)
    return carve(masks, w2cs, K, n)


def surface_distance(hull: np.ndarray, n: int) -> np.ndarray:
    """Each voxel's distance in voxels to the hull's boundary: inside, to the nearest voxel out of it;
    outside, to the nearest voxel in it; less a half, so the voxels on either side of the boundary are
    at 0.5."""
    from scipy.ndimage import distance_transform_edt
    h = hull.reshape(n, n, n)
    inside = distance_transform_edt(h)
    outside = distance_transform_edt(~h)
    return (np.where(h, inside, outside) - 0.5).reshape(-1)


def place(region: np.ndarray, n: int, points: int, rng, mode: str = "shell", inside: float = 0.8,
          shell_voxels: float = 4.0, extent: float = tetmesh.EXTENT, hull: np.ndarray | None = None) -> np.ndarray:
    """[points, 3]: `inside` of them in the region's voxels (by mode), the rest uniform in the cube. The
    shell weights a voxel by its distance d to the hull's boundary (hull; the region if not given):
    exp(-d / shell_voxels) inside the hull, exp(-d) outside it. The object lies inside its visual hull,
    so the band reaches shell_voxels inward and about one voxel into the margin."""
    if mode not in MODES:
        raise ValueError(f"placement mode is one of {MODES}, not {mode!r}")
    if not 0 <= inside <= 1:
        raise ValueError("inside is a fraction")
    cells = np.nonzero(region)[0]
    if len(cells) == 0:
        raise ValueError("the hull is empty")
    n_in = int(round(points * inside))
    if mode == "fill":
        pick = cells[rng.integers(0, len(cells), n_in)]
    else:
        h = region if hull is None else hull
        d = surface_distance(h, n)[cells]
        w = np.where(h[cells], np.exp(-d / shell_voxels), np.exp(-d))
        pick = rng.choice(cells, size=n_in, p=w / w.sum())
    z, rem = np.divmod(pick, n * n)
    y, x = np.divmod(rem, n)
    size = 2 * extent / n
    inner = (np.stack([x, y, z], 1) + rng.uniform(0, 1, (n_in, 3))) * size - extent
    outer = rng.uniform(-extent, extent, (points - n_in, 3))
    return np.concatenate([inner, outer])


def build(scene_dir: Path, scene: str, points: int, placement: dict | None = None, n: int = GRID,
          hull: np.ndarray | None = None) -> tetmesh.TetMesh:
    """The scene's hull mesh. hull, if given, must be scene_hull(scene_dir, n) (to share one carving)."""
    placement = dict(PLACEMENT, **(placement or {}))
    if points < 1:
        raise ValueError("want at least one point")
    hull = scene_hull(scene_dir, n) if hull is None else hull
    region = dilate(hull, n, MARGIN_VOXELS)
    seed = tetmesh.scene_seed(scene)
    pts = place(region, n, points, np.random.default_rng(seed), hull=hull, **placement)
    mesh = tetmesh.triangulate(pts)
    mesh.meta.update({"builder": "hull", "scene": scene, "seed": seed, "points": points,
                      "hull": {"grid": n, "alpha": ALPHA, "dilation_px": DILATION_PX, "margin_voxels": MARGIN_VOXELS,
                               "split": "train", "sha256": hull_sha256(hull, n),
                               "fraction_of_cube": float(hull.mean())},
                      "placement": placement})
    return mesh


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--points", type=int, default=POINTS)
    ap.add_argument("--placement", choices=MODES, default=PLACEMENT["mode"])
    ap.add_argument("--inside", type=float, default=PLACEMENT["inside"])
    ap.add_argument("--shell-voxels", type=float, default=PLACEMENT["shell_voxels"])
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"hull: {out} exists", file=sys.stderr)
        return 2
    scene_dir = Path(args.scene_dir)
    mesh = build(scene_dir, scene_dir.name, args.points,
                 {"mode": args.placement, "inside": args.inside, "shell_voxels": args.shell_voxels})
    tetmesh.save(mesh, out)
    print(json.dumps(mesh.meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
