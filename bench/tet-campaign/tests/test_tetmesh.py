"""Tests for reference/tetmesh.py. numpy and scipy only."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import tetmesh  # noqa: E402


class TetMeshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = tetmesh.build(2000, seed=7, extent=1.5)

    def test_counts_and_orientation(self):
        m = self.mesh
        self.assertEqual(m.vertices.shape, (2008, 3))
        self.assertEqual(m.vertices.dtype, np.float32)
        self.assertEqual(m.tets.dtype, np.int32)
        self.assertGreater(len(m.tets), 5 * 2000)  # a Delaunay mesh has about 6.5 tets per point
        self.assertTrue((tetmesh.signed_volumes(m.vertices, m.tets) > 0).all())
        self.assertEqual(m.meta["tets"], len(m.tets))

    def test_tets_fill_the_cube_exactly(self):
        self.assertAlmostEqual(self.mesh.meta["total_volume"], 3.0 ** 3, places=6)
        self.assertLessEqual(np.abs(self.mesh.vertices).max(), 1.5)

    def test_face_neighbors_match_qhulls(self):
        self.assertEqual(self.mesh.meta["flat_dropped"], 0)
        np.testing.assert_array_equal(tetmesh.face_neighbors(self.mesh.tets.astype(np.int64)), self.mesh.neighbors)

    def test_flat_corner_tets_are_dropped(self):
        # 12 points with seed 3: Qhull returns three flat tets, each four corners of a cube face.
        m = tetmesh.build(12, seed=3, extent=1.5)
        self.assertEqual(m.meta["flat_dropped"], 3)
        vol = tetmesh.signed_volumes(m.vertices, m.tets)
        self.assertTrue((vol > 1e-9).all())
        self.assertAlmostEqual(float(vol.sum()), 27.0, places=6)
        # Every hull face lies on one face of the cube.
        for t, i in zip(*np.nonzero(m.neighbors == -1)):
            face = m.vertices[np.delete(m.tets[t], i)]
            self.assertTrue(any(np.allclose(face[:, a], s * 1.5) for a in range(3) for s in (-1, 1)))
        for t in range(len(m.tets)):
            for i in range(4):
                n = m.neighbors[t, i]
                if n >= 0:
                    shared = set(m.tets[t].tolist()) - {int(m.tets[t, i])}
                    self.assertEqual(len(shared & set(m.tets[n].tolist())), 3)
                    self.assertIn(t, m.neighbors[n].tolist())

    def test_neighbors_share_the_opposite_face_both_ways(self):
        m = self.mesh
        tets, nb = m.tets, m.neighbors
        for t in range(0, len(tets), 37):
            for i in range(4):
                u = nb[t, i]
                face = set(np.delete(tets[t], i))
                if u < 0:
                    # A hull face lies on one of the cube's faces.
                    pts = m.vertices[list(face)]
                    self.assertTrue(any(np.allclose(pts[:, a], s * 1.5) for a in range(3) for s in (-1, 1)))
                    continue
                j = list(nb[u]).index(t)
                self.assertEqual(face, set(np.delete(tets[u], j)))

    def test_hull_faces_cover_the_cube_surface(self):
        m = self.mesh
        area = 0.0
        for t, i in zip(*np.nonzero(m.neighbors < 0)):
            a, b, c = m.vertices[np.delete(m.tets[t], i)].astype(np.float64)
            area += 0.5 * np.linalg.norm(np.cross(b - a, c - a))
        self.assertAlmostEqual(area, 6 * 3.0 ** 2, places=5)

    def test_deterministic_for_a_seed(self):
        again = tetmesh.build(2000, seed=7, extent=1.5)
        self.assertEqual(again.meta["sha256"], self.mesh.meta["sha256"])
        other = tetmesh.build(2000, seed=8, extent=1.5)
        self.assertNotEqual(other.meta["sha256"], self.mesh.meta["sha256"])

    def test_each_scene_has_its_own_seed(self):
        seeds = {s: tetmesh.scene_seed(s) for s in ("lego", "ficus", "ship", "drums")}
        self.assertEqual(len(set(seeds.values())), 4)
        self.assertEqual(tetmesh.scene_seed("lego"), seeds["lego"])
        lego, ficus = tetmesh.build_for_scene("lego", 300), tetmesh.build_for_scene("ficus", 300)
        self.assertEqual((lego.meta["scene"], lego.meta["seed"]), ("lego", seeds["lego"]))
        self.assertNotEqual(lego.meta["sha256"], ficus.meta["sha256"])
        self.assertEqual(tetmesh.build_for_scene("lego", 300).meta["sha256"], lego.meta["sha256"])

    def test_save_load_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mesh.npz"
            tetmesh.save(self.mesh, path)
            back = tetmesh.load(path)
            np.testing.assert_array_equal(back.tets, self.mesh.tets)
            np.testing.assert_array_equal(back.vertices, self.mesh.vertices)
            self.assertEqual(back.meta, self.mesh.meta)
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            arrays["vertices"] = arrays["vertices"].copy()
            arrays["vertices"][100, 0] += 1e-3
            bad = Path(d) / "bad.npz"
            np.savez(bad, **arrays)
            with self.assertRaisesRegex(ValueError, "sha256"):
                tetmesh.load(bad)

    def test_main(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "m.npz"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(tetmesh.main([str(out), "--scene", "ficus", "--points", "50"]), 0)
            meta = tetmesh.load(out).meta
            self.assertEqual((meta["points"], meta["scene"], meta["seed"]), (50, "ficus", tetmesh.scene_seed("ficus")))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tetmesh.main([str(out), "--scene", "ficus", "--points", "50"]), 2)


if __name__ == "__main__":
    unittest.main()
