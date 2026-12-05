"""hqref/booktiles.py's pieces that run without a card: arguments, the heat map, tiles, gsplat's renders."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hqref"))
sys.path.insert(0, str(HERE.parent / "reference"))

import booktiles  # noqa: E402
import visuals  # noqa: E402


class BooktilesTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_pairs(self):
        self.assertEqual(booktiles.parse_pairs(["c1r10=/a/gate", "bake-c2r06=/b"], "--cand"),
                         [("c1r10", Path("/a/gate")), ("bake-c2r06", Path("/b"))])
        for bad in (["nolabel"], ["=/a"], ["a b=/x"], ["x=/a", "x=/b"]):
            with self.assertRaises(ValueError):
                booktiles.parse_pairs(bad, "--cand")

    def test_bakes_name_their_sha(self):
        sha = "a" * 64
        self.assertEqual(booktiles.parse_bakes([f"bake-c2r06={sha}:/in/cand/{sha}"]),
                         [("bake-c2r06", sha, Path(f"/in/cand/{sha}"))])
        for bad in (["b=/in/cand/x"], [f"b={'A' * 64}:/x"], [f"b={sha[:-1]}:/x"]):
            with self.assertRaises(ValueError):
                booktiles.parse_bakes(bad)

    def test_usage_is_refused_before_anything_runs(self):
        out = self.dir / "out"
        for argv in ([], ["--cand", "a=/g", "--diff", "b"], ["--cand", "a=/g", "--gsplat", "mars=/x.npz"],
                     ["--cand", "a=/g", "--bake", "a=/h"], ["--cand", "a=/g", "--bake", f"a={'a' * 64}:/h"],
                     ["--cand", "a=/g", "--note", "b=from somewhere"], ["--cand", "a=/g", "--note", "a"]):
            self.assertEqual(booktiles.main(["--scratch", str(self.dir), "--out", str(out), *argv]), 2, argv)
        self.assertFalse(out.exists())

    def test_heat_is_the_pilots(self):
        d = np.linspace(0, 0.2, 50).reshape(5, 10)
        got = booktiles.heat(d, visuals.COLORMAP)
        self.assertEqual(got.shape, (5, 10, 3))
        # The pilot's gain of 10 is visuals.heat's scale with top 0.1.
        np.testing.assert_array_equal(visuals.to_uint8(got), visuals.heat(d, top=0.1))
        np.testing.assert_allclose(booktiles.heat(np.zeros((1, 1)), visuals.COLORMAP)[0, 0], visuals.COLORMAP[0] / 255)
        np.testing.assert_allclose(booktiles.heat(np.ones((1, 1)), visuals.COLORMAP)[0, 0], visuals.COLORMAP[-1] / 255)

    def test_tiles_and_gsplat(self):
        from PIL import Image
        img = np.random.default_rng(0).random((400, 400, 3))
        p = self.dir / "lego" / "r_0" / "photo.png"
        sha = booktiles.to_png(p, img)
        self.assertEqual(sha, hashlib.sha256(p.read_bytes()).hexdigest())
        back = np.asarray(Image.open(p), np.float64) / 255
        self.assertLessEqual(np.abs(back - img).max(), 0.5 / 255 + 1e-9)
        names = np.array([f"test/r_{i}.png" for i in (0, 50, 100, 150)])
        images = np.stack([np.full((4, 4, 3), i, np.uint8) for i in (10, 20, 30, 40)])
        npz = self.dir / "test.npz"
        np.savez(npz, names=names, images=images)
        got = booktiles.gsplat_views(npz, [0, 100])
        self.assertEqual([float(g[0, 0, 0]) for g in got], [10 / 255, 30 / 255])
        with self.assertRaises(ValueError):
            booktiles.gsplat_views(npz, [7])

    def test_the_entrypoint_is_executable(self):
        self.assertTrue(os.access(HERE.parent / "hqref" / "booktiles.sh", os.X_OK))


if __name__ == "__main__":
    unittest.main()
