"""Tests for reference/hull.py, the hull mesh: carving, placement, determinism, train-only inputs, the
hash. numpy, scipy and Pillow only. A synthetic scene, a sphere of radius 0.8 seen by cameras on
rings, is written in the Blender layout (RGBA PNGs and transforms files), with test and val files
present, so a build that opened them would be caught."""

from __future__ import annotations

import builtins
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "phase1"))

import blender  # noqa: E402
import hits  # noqa: E402
import hull  # noqa: E402
import tetmesh  # noqa: E402

ANGLE = 0.6911112070083618
RADIUS = 0.8


def ring_c2w_gl(angle: float, elevation: float, radius: float = 4.0) -> np.ndarray:
    pos = radius * np.array([math.cos(elevation) * math.cos(angle), math.cos(elevation) * math.sin(angle),
                             math.sin(elevation)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return m


def sphere_alpha(c2w_gl: np.ndarray, size: int) -> np.ndarray:
    """uint8 alpha of a sphere at the origin: 255 where a pixel's center ray passes within RADIUS."""
    c2w = blender.opengl_to_opencv(c2w_gl)
    K = blender.intrinsics(ANGLE, size, size)
    o = c2w[:3, 3]
    jj, ii = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    d = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], -1) @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.where(np.linalg.norm(np.cross(d, -o), axis=-1) < RADIUS, 255, 0).astype(np.uint8)


def write_scene(root: Path, size: int = 96) -> Path:
    from PIL import Image
    scene = root / "ball"
    for split, rings in (("train", (0.2, 0.8, 1.3)), ("test", (0.5,)), ("val", (0.5,))):
        (scene / split).mkdir(parents=True)
        frames = []
        for e in rings:
            for k in range(24 if split == "train" else 2):
                c2w = ring_c2w_gl(2 * math.pi * k / 24, e)
                rgba = np.zeros((size, size, 4), np.uint8)
                rgba[..., 3] = sphere_alpha(c2w, size)
                name = f"r_{len(frames)}"
                Image.fromarray(rgba, "RGBA").save(scene / split / f"{name}.png")
                frames.append({"file_path": f"./{split}/{name}", "transform_matrix": c2w.tolist()})
        (scene / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))
    return scene


class HullTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scene = write_scene(Path(cls.tmp.name))
        cls.n = 48
        cls.hull = hull.scene_hull(cls.scene, cls.n)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def build(self, points=3000, placement=None, scene="ball"):
        return hull.build(self.scene, scene, points, placement, n=self.n, hull=self.hull)

    def test_the_hull_contains_the_sphere_and_not_much_more(self):
        r = np.linalg.norm(hull.grid_centers(self.n), axis=1)
        self.assertTrue(self.hull[r < RADIUS - 0.05].all())
        self.assertFalse(self.hull[r > RADIUS + 0.3].any())
        sphere = 4 / 3 * math.pi * RADIUS ** 3
        self.assertTrue(sphere * 0.9 < self.hull.mean() * 27.0 < sphere * 1.6)

    def test_lookup_agrees_with_the_grid(self):
        np.testing.assert_array_equal(hull.lookup(self.hull, self.n, hull.grid_centers(self.n)), self.hull)

    def test_it_reads_only_the_train_split(self):
        opened = []
        real_open, real_read = builtins.open, Path.read_text
        from PIL import Image
        real_image_open = Image.open

        def spy_open(file, *a, **k):
            opened.append(str(file))
            return real_open(file, *a, **k)

        def spy_read(self_, *a, **k):
            opened.append(str(self_))
            return real_read(self_, *a, **k)

        def spy_image(fp, *a, **k):
            opened.append(str(fp))
            return real_image_open(fp, *a, **k)

        with mock.patch.object(builtins, "open", spy_open), mock.patch.object(Path, "read_text", spy_read), \
                mock.patch.object(Image, "open", spy_image):
            carved = hull.scene_hull(self.scene, self.n)
        np.testing.assert_array_equal(carved, self.hull)
        mine = [p for p in opened if str(self.scene) in p]
        self.assertTrue(any(p.endswith("transforms_train.json") for p in mine))
        # Pillow opens through open() too, under another spelling of the same path: count the files.
        self.assertEqual(len({Path(p).name for p in mine if "/train/" in p}), 72)
        self.assertFalse([p for p in mine if "test" in Path(p).name or "/test/" in p or "val" in Path(p).name
                          or "/val/" in p], mine)

    def test_deterministic_and_hashed(self):
        a, b = self.build(), self.build()
        self.assertEqual(a.meta["sha256"], b.meta["sha256"])
        np.testing.assert_array_equal(a.vertices, b.vertices)
        self.assertNotEqual(self.build(scene="other").meta["sha256"], a.meta["sha256"])  # its own seed
        self.assertEqual(a.meta["builder"], "hull")
        self.assertEqual(a.meta["hull"]["sha256"], hull.hull_sha256(self.hull, self.n))
        self.assertEqual(a.meta["hull"]["split"], "train")
        self.assertEqual({k: a.meta["hull"][k] for k in ("grid", "alpha", "dilation_px", "margin_voxels")},
                         {"grid": self.n, "alpha": hull.ALPHA, "dilation_px": hull.DILATION_PX,
                          "margin_voxels": hull.MARGIN_VOXELS})
        self.assertEqual(a.meta["placement"], hull.PLACEMENT)
        with tempfile.TemporaryDirectory() as d:
            tetmesh.save(a, Path(d) / "m.npz")
            self.assertEqual(tetmesh.load(Path(d) / "m.npz").meta["sha256"], a.meta["sha256"])
        self.assertNotEqual(hull.hull_sha256(~self.hull, self.n), a.meta["hull"]["sha256"])

    def test_the_mesh_fills_the_cube_with_small_tets_in_the_hull(self):
        m = self.build()
        vol = tetmesh.signed_volumes(m.vertices, m.tets)
        self.assertTrue((vol > 0).all())
        self.assertAlmostEqual(float(vol.sum()), 27.0, places=4)
        cent = m.vertices.astype(np.float64)[m.tets].mean(1)
        inside = hull.lookup(self.hull, self.n, cent)
        far = ~hull.lookup(hull.dilate(self.hull, self.n, hull.MARGIN_VOXELS + 2), self.n, cent)
        self.assertLess(np.median(vol[inside]), np.median(vol[far]) / 5)

    def test_placement_shares(self):
        region = hull.dilate(self.hull, self.n, hull.MARGIN_VOXELS)
        for mode in hull.MODES:
            for inside in (0.8, 0.9):
                pts = hull.place(region, self.n, 4000, np.random.default_rng(0), mode, inside)
                share = hull.lookup(region, self.n, pts).mean()
                self.assertGreaterEqual(share, inside, (mode, inside))
                self.assertLess(share, inside + (1 - inside) * region.mean() + 0.03, (mode, inside))

    def test_the_shell_sits_at_the_surface(self):
        # The default width (4 voxels inward, 1 outward). Measured here: median distance to the sphere's
        # surface 0.072 against the fill's 0.106, and 73 percent of the points inside the hull.
        region = hull.dilate(self.hull, self.n, hull.MARGIN_VOXELS)
        depth = {}
        for mode in hull.MODES:
            pts = hull.place(region, self.n, 6000, np.random.default_rng(1), mode, 1.0, hull=self.hull)
            depth[mode] = np.abs(RADIUS - np.linalg.norm(pts, axis=1))
            if mode == "shell":
                self.assertGreater(hull.lookup(self.hull, self.n, pts).mean(), 0.7)
        self.assertLess(np.median(depth["shell"]), np.median(depth["fill"]) * 0.8)

    def test_surface_distance(self):
        d = hull.surface_distance(self.hull, self.n)
        r = np.linalg.norm(hull.grid_centers(self.n), axis=1)
        voxel = 3.0 / self.n
        self.assertTrue((d >= 0.5 - 1e-9).all())
        # The sphere's center is deep inside; a corner of the cube is far outside.
        self.assertGreater(d[np.argmin(r)], RADIUS / voxel * 0.8)
        self.assertGreater(d[np.argmax(r)], (math.sqrt(3) * 1.5 - RADIUS) / voxel * 0.8)

    def test_the_default_placement_is_h2s_winner(self):
        self.assertEqual(hull.PLACEMENT, {"mode": "shell", "inside": 0.9, "shell_voxels": 4.0})

    def test_the_cli_builds_the_frozen_size_by_default(self):
        self.assertEqual(hull.POINTS, 200_000)
        with mock.patch.object(hull, "build", side_effect=SystemExit(7)) as build, \
                tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            hull.main([str(Path(d) / "m.npz"), "--scene-dir", str(self.scene)])
        self.assertEqual(build.call_args[0][2], hull.POINTS)

    def test_refusals(self):
        region = hull.dilate(self.hull, self.n, 1)
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            hull.place(region, self.n, 10, rng, "everywhere")
        with self.assertRaises(ValueError):
            hull.place(region, self.n, 10, rng, "shell", 1.5)
        with self.assertRaises(ValueError):
            hull.place(np.zeros_like(region), self.n, 10, rng)


class HitsTest(unittest.TestCase):
    def test_the_prediction_reproduces_g1(self):
        self.assertAlmostEqual(hits.predict_seconds_per_iteration(20_750_324), 0.310, places=6)
        self.assertAlmostEqual(hits.predict_seconds_per_iteration(0), hits.FIXED_SECONDS)


if __name__ == "__main__":
    unittest.main()
