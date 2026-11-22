"""Hull placement with a margin weight of its own (hqref only; reference/hull.py, frozen with Part 1, is unchanged).

hull.place weights a region voxel by its distance d to the hull's boundary: exp(-d / shell_voxels) inside the hull,
exp(-d) in the margin. A canopy's leaf rims fall about a voxel outside its carved hull (refine-jit-sh1lo-ficus-r2's
re-meshes: 80 to 92% of the points they added outside the hull were in opaque tets a median 0.5 to 0.9 voxel past
it), where exp(-d) seeds about a third of the inside's density. With "outer_voxels" in the placement, build() weights
the margin exp(-d / outer_voxels) instead; without it, it is hull.build itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import hull  # noqa: E402
import tetmesh  # noqa: E402


def place(region, n, points, rng, mode="shell", inside=0.8, shell_voxels=4.0, outer_voxels=1.0,
          extent=tetmesh.EXTENT, hull_mask=None):
    """hull.place with the margin weighted exp(-d / outer_voxels) (outer_voxels 1 is hull.place, draw for draw)."""
    if mode not in hull.MODES:
        raise ValueError(f"placement mode is one of {hull.MODES}, not {mode!r}")
    if not 0 <= inside <= 1 or outer_voxels <= 0:
        raise ValueError("inside is a fraction and outer_voxels positive")
    cells = np.nonzero(region)[0]
    if len(cells) == 0:
        raise ValueError("the hull is empty")
    n_in = int(round(points * inside))
    if mode == "fill":
        pick = cells[rng.integers(0, len(cells), n_in)]
    else:
        h = region if hull_mask is None else hull_mask
        d = hull.surface_distance(h, n)[cells]
        w = np.where(h[cells], np.exp(-d / shell_voxels), np.exp(-d / outer_voxels))
        pick = rng.choice(cells, size=n_in, p=w / w.sum())
    z, rem = np.divmod(pick, n * n)
    y, x = np.divmod(rem, n)
    size = 2 * extent / n
    inner = (np.stack([x, y, z], 1) + rng.uniform(0, 1, (n_in, 3))) * size - extent
    outer = rng.uniform(-extent, extent, (points - n_in, 3))
    return np.concatenate([inner, outer])


def build(scene_dir: Path, scene: str, points: int, placement: dict | None = None, region: np.ndarray | None = None):
    """hull.build, the margin weighted by placement's outer_voxels when it has one. region is the carved hull
    (hull.scene_hull at hull.GRID), as fit.py passes it to hull.build."""
    placement = dict(hull.PLACEMENT, **(placement or {}))
    if "outer_voxels" not in placement:
        return hull.build(scene_dir, scene, points, placement, hull=region)
    n = hull.GRID
    carved = hull.scene_hull(scene_dir, n) if region is None else region
    dilated = hull.dilate(carved, n, hull.MARGIN_VOXELS)
    seed = tetmesh.scene_seed(scene)
    pts = place(dilated, n, points, np.random.default_rng(seed), hull_mask=carved, **placement)
    mesh = tetmesh.triangulate(pts)
    mesh.meta.update({"builder": "hull", "scene": scene, "seed": seed, "points": points,
                      "hull": {"grid": n, "alpha": hull.ALPHA, "dilation_px": hull.DILATION_PX,
                               "margin_voxels": hull.MARGIN_VOXELS, "split": "train",
                               "sha256": hull.hull_sha256(carved, n), "fraction_of_cube": float(carved.mean())},
                      "placement": placement})
    return mesh
