"""hidden/prep_300w.py: the 300W-3D conversion and its IBUG check, on a tiny tree in the node's layouts."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

import fakes
import start_fixture as fx

sys.path.insert(0, os.path.join(os.path.dirname(fx.START), "hidden"))

import prep_300w  # noqa: E402
from flowkpt import geometry, splits  # noqa: E402

W3D = {"AFW": ["1051618982_1", "111076519_1"], "HELEN": ["100032540_1", "100040721_2"],
       "LFPW": ["image_train_0001", "image_train_0002", "image_test_0001"], "IBUG": ["image_003_1", "image_004_1"]}


class PrepTest(unittest.TestCase):
    def setUp(self):
        import scipy.io
        from PIL import Image
        self.dir = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        self.pt2d = {}
        self.w3d = os.path.join(self.dir, "300W-3D")
        self.ibug = os.path.join(self.dir, "ibug")
        os.makedirs(self.ibug)
        for folder, stems in W3D.items():
            d = os.path.join(self.w3d, folder)
            os.makedirs(d)
            for s in stems:
                img = Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
                img.save(os.path.join(d, s + ".jpg"))
                kp = fx.face(rng, 64, 48)
                self.pt2d[s] = kp
                scipy.io.savemat(os.path.join(d, s + ".mat"), {"pt2d": kp.T, "roi": np.zeros((1, 4))})
                if folder == "IBUG":
                    shutil.copy(os.path.join(d, s + ".jpg"), os.path.join(self.ibug, s + ".jpg"))
                    self.write_ibug_pts(s, kp)
        self.private = os.path.join(self.dir, "300W")
        for sub in ("01_Indoor", "02_Outdoor"):
            os.makedirs(os.path.join(self.private, sub))
            Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(os.path.join(self.private, sub, f"{sub}_001.png"))
            with open(os.path.join(self.private, sub, f"{sub}_001.pts"), "w") as f:
                f.write(fakes.pts(fx.face(rng, 64, 48)))
        self.out = os.path.join(self.dir, "prepared")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def write_ibug_pts(self, stem, kp):
        with open(os.path.join(self.ibug, stem + ".pts"), "w") as f:
            f.write(fakes.pts(kp))

    def prep(self, *extra):
        return prep_300w.main(["--w3d", self.w3d, "--ibug", self.ibug, "--private", self.private, "--out", self.out,
                               "--report", os.path.join(self.dir, "report.json"), *extra])

    def report(self):
        with open(os.path.join(self.dir, "report.json")) as f:
            return json.load(f)

    def test_the_tree_splits_py_reads(self):
        self.assertEqual(self.prep(), 0)
        rep = self.report()
        check = rep["ibug_check"]
        self.assertEqual((check["n"], check["images_byte_identical"]), (2, 2))
        self.assertLess(check["max_abs_px"], 1e-3)  # .pts keeps 3 decimals here
        self.assertEqual(rep["counts"], {"afw": 2, "helen/trainset": 2, "lfpw/trainset": 2, "lfpw/testset": 1,
                                         "ibug": 2, "300W/01_Indoor": 1, "300W/02_Outdoor": 1})
        np.testing.assert_allclose(geometry.read_pts(os.path.join(self.out, "afw", "1051618982_1.pts")),
                                   self.pt2d["1051618982_1"], atol=1e-5)
        self.assertTrue(os.path.exists(os.path.join(self.out, "PREP.json")))
        tr, va, te, summary = splits.build(self.out, "", val_fraction=0.0)
        sets = lambda m: sorted({it["set"] for it in m["items"]})
        self.assertEqual(sets(tr), ["300w/afw", "300w/helen_train", "300w/lfpw_train"])
        self.assertEqual(sets(te), ["300w/challenging", "300w/common", "300w/private_indoor", "300w/private_outdoor"])
        self.assertEqual(sum(1 for it in te["items"] if it["set"] == "300w/common"), 1)

    def test_ibug_test_copies_keep_the_original_annotation(self):
        # pt2d a little off the original, within the tolerance: the test copy is still the original .pts.
        import scipy.io
        orig = self.pt2d["image_003_1"]
        scipy.io.savemat(os.path.join(self.w3d, "IBUG", "image_003_1.mat"), {"pt2d": (orig + 0.005).T})
        with open(os.path.join(self.ibug, "image_003_1.pts")) as f:
            text = f.read()
        self.assertEqual(self.prep("--tolerance", "0.01"), 0)
        with open(os.path.join(self.out, "ibug", "image_003_1.pts")) as f:
            self.assertEqual(f.read(), text)
        np.testing.assert_allclose(geometry.read_pts(os.path.join(self.out, "ibug", "image_003_1.pts")), orig, atol=1e-3)

    def test_an_offset_stops_it_until_book_decides(self):
        for s in W3D["IBUG"]:
            self.write_ibug_pts(s, self.pt2d[s] + 1.0)  # as if the originals were 1-based and pt2d 0-based
        self.assertEqual(self.prep(), 3)
        self.assertFalse(os.path.exists(self.out))
        check = self.report()["ibug_check"]
        self.assertAlmostEqual(check["max_abs_px"], 1.0, places=2)
        np.testing.assert_allclose(check["best_constant_offset_px"], [-1.0, -1.0], atol=1e-2)
        self.assertLess(check["residual_max_after_best_offset_px"], 1e-2)
        # With the offset applied, it passes, and every pt2d landmark is shifted alike.
        self.assertEqual(self.prep("--pt2d-offset", "1", "--tolerance", "0.01"), 0)
        np.testing.assert_allclose(geometry.read_pts(os.path.join(self.out, "afw", "111076519_1.pts")),
                                   self.pt2d["111076519_1"] + 1.0, atol=1e-5)

    def test_refusals(self):
        os.remove(os.path.join(self.ibug, "image_004_1.pts"))
        self.assertEqual(self.prep(), 3)
        self.assertEqual(self.report()["ibug_check"]["reason"], "the IBUG names differ")
        self.write_ibug_pts("image_004_1", self.pt2d["image_004_1"])
        import scipy.io
        scipy.io.savemat(os.path.join(self.w3d, "AFW", "111076519_1.mat"), {"pt2d": np.zeros((3, 68))})
        self.assertEqual(self.prep(), 2)
        scipy.io.savemat(os.path.join(self.w3d, "AFW", "111076519_1.mat"), {"pt2d": self.pt2d["111076519_1"].T})
        os.rename(os.path.join(self.w3d, "LFPW", "image_test_0001.mat"), os.path.join(self.w3d, "LFPW", "image_0001.mat"))
        self.assertEqual(self.prep(), 2)
        os.rename(os.path.join(self.w3d, "LFPW", "image_0001.mat"), os.path.join(self.w3d, "LFPW", "image_test_0001.mat"))
        self.assertEqual(self.prep(), 0)
        self.assertEqual(self.prep(), 2, "an existing output is never overwritten")


if __name__ == "__main__":
    unittest.main()
