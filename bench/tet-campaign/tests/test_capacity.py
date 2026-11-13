"""Tests for phase1/capacity.py's numpy parts: carving, lookup, the hull sketch's points and mesh.
The render and the hit counts use the reference renderer, which test_tetref covers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "phase1"))
sys.path.insert(0, str(CAMPAIGN / "reference"))

import blender  # noqa: E402
import capacity  # noqa: E402
import tetmesh  # noqa: E402


def ring_w2c(angle: float, elevation: float, radius: float = 4.0) -> np.ndarray:
    pos = radius * np.array([math.cos(elevation) * math.cos(angle), math.cos(elevation) * math.sin(angle),
                             math.sin(elevation)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    gl = np.eye(4)
    gl[:3, 0], gl[:3, 1], gl[:3, 2], gl[:3, 3] = right, up, back, pos
    return np.linalg.inv(blender.opengl_to_opencv(gl))


def sphere_mask(w2c: np.ndarray, K: np.ndarray, size: int, radius: float) -> np.ndarray:
    """The silhouette of a sphere at the origin: pixels whose center ray passes within radius."""
    c2w = np.linalg.inv(w2c)
    o = c2w[:3, 3]
    jj, ii = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    d = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], -1) @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    closest = np.linalg.norm(np.cross(d, -o), axis=-1)
    return closest < radius


class CapacityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n, size = 48, 96
        K = blender.intrinsics(0.6911112070083618, size, size)
        w2cs = [ring_w2c(2 * math.pi * k / 24, e) for k in range(24) for e in (0.2, 0.8, 1.3)]
        masks = [sphere_mask(w, K, size, 0.8) for w in w2cs]
        cls.hull = capacity.carve(masks, w2cs, K, cls.n)

    def test_the_hull_contains_the_sphere_and_not_much_more(self):
        pts = capacity.grid_centers(self.n)
        r = np.linalg.norm(pts, axis=1)
        self.assertTrue(self.hull[r < 0.75].all())  # inside, away from the silhouette's pixel edge
        self.assertFalse(self.hull[r > 1.1].any())
        sphere = 4 / 3 * math.pi * 0.8 ** 3
        hull_volume = self.hull.mean() * 27.0
        self.assertTrue(sphere * 0.9 < hull_volume < sphere * 1.5, (sphere, hull_volume))

    def test_lookup_agrees_with_the_grid(self):
        pts = capacity.grid_centers(self.n)
        np.testing.assert_array_equal(capacity.lookup(self.hull, self.n, pts), self.hull)

    def test_hull_points_put_the_share_inside(self):
        pts = capacity.hull_points(self.hull, self.n, 4000, 0.8, seed=1)
        self.assertEqual(pts.shape, (4000, 3))
        self.assertLessEqual(np.abs(pts).max(), 1.5)
        inside = capacity.lookup(self.hull, self.n, pts).mean()
        self.assertGreater(inside, 0.8)  # 80 percent placed inside, and some of the uniform rest falls in too
        self.assertLess(inside, 0.8 + 0.2 * self.hull.mean() + 0.03)

    def test_dilate_grows_the_hull(self):
        grown = capacity.dilate(self.hull, self.n, 2)
        self.assertTrue(grown[self.hull].all())
        self.assertGreater(grown.sum(), self.hull.sum())

    def test_mesh_from_points_fills_the_cube(self):
        pts = capacity.hull_points(self.hull, self.n, 600, 0.8, seed=2)
        m = capacity.mesh_from_points(pts)
        vol = tetmesh.signed_volumes(m.vertices, m.tets)
        self.assertTrue((vol > 0).all())
        self.assertAlmostEqual(float(vol.sum()), 27.0, places=5)
        cent = m.vertices.astype(np.float64)[m.tets].mean(1)
        inside = capacity.lookup(self.hull, self.n, cent)
        # Tets in the hull are smaller than the rest: the points are denser there.
        self.assertLess(np.median(vol[inside]), np.median(vol[~inside]) / 5)


if __name__ == "__main__":
    unittest.main()
