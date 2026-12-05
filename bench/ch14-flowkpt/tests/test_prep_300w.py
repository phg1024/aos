"""hidden/prep_300w.py: the 300W-3D conversion and its IBUG check, on a tiny tree in the node's layouts.

As on the node, the 300W-3D images are resampled crops of the originals: an original IBUG .pts is
s * pt2d + t, with one isotropic scale and shift per image, and the image bytes differ.
"""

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
SIMILARITY = {"image_003_1": (1.7, (12.0, -5.0)), "image_004_1": (0.6, (-3.0, 40.0))}


def pts_text(kp) -> str:
    """A .pts with the precision of the originals' 6 decimals (fakes.pts keeps only 3)."""
    body = "\n".join(f"{x:.9f} {y:.9f}" for x, y in kp)
    return f"version: 1\nn_points: {len(kp)}\n{{\n{body}\n}}\n"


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
                Image.fromarray(rng.integers(0, 255, (45, 45, 3), dtype=np.uint8)).save(os.path.join(d, s + ".jpg"))
                kp = fx.face(rng, 45, 45)
                self.pt2d[s] = kp
                scipy.io.savemat(os.path.join(d, s + ".mat"), {"pt2d": kp.T, "roi": np.zeros((1, 4))})
                if folder == "IBUG":
                    # The original: a larger image, other bytes, and the annotation under a similarity.
                    Image.fromarray(rng.integers(0, 255, (90, 100, 3), dtype=np.uint8)).save(os.path.join(self.ibug, s + ".jpg"))
                    self.write_ibug_pts(s, self.original(s))
        self.private = os.path.join(self.dir, "300W")
        for sub in ("01_Indoor", "02_Outdoor"):
            os.makedirs(os.path.join(self.private, sub))
            Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(os.path.join(self.private, sub, f"{sub}_001.png"))
            with open(os.path.join(self.private, sub, f"{sub}_001.pts"), "w") as f:
                f.write(fakes.pts(fx.face(rng, 64, 48)))
        self.out = os.path.join(self.dir, "prepared")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def original(self, stem):
        s, t = SIMILARITY[stem]
        return s * self.pt2d[stem] + np.array(t)

    def write_ibug_pts(self, stem, kp):
        with open(os.path.join(self.ibug, stem + ".pts"), "w") as f:
            f.write(pts_text(kp))

    def prep(self, *extra):
        return prep_300w.main(["--w3d", self.w3d, "--ibug", self.ibug, "--private", self.private, "--out", self.out,
                               "--report", os.path.join(self.dir, "report.json"), *extra])

    def report(self):
        with open(os.path.join(self.dir, "report.json")) as f:
            return json.load(f)

    def test_a_similarity_passes_and_the_tree_is_what_splits_reads(self):
        self.assertEqual(self.prep(), 0)
        rep = self.report()
        check = rep["ibug_check"]
        self.assertEqual((check["n"], check["images_byte_identical"]), (2, 0))
        self.assertLess(check["residual_max_px"], 1e-6)
        self.assertAlmostEqual(check["scale"]["min"], 0.6, places=6)
        self.assertAlmostEqual(check["scale"]["max"], 1.7, places=6)
        self.assertGreater(check["information_only"]["raw_max_abs_px"], 1.0, "the raw difference is large")
        self.assertIn("450 x 450", rep["source_note"])
        self.assertEqual(rep["counts"], {"afw": 2, "helen/trainset": 2, "lfpw/trainset": 2, "lfpw/testset": 1,
                                         "ibug": 2, "300W/01_Indoor": 1, "300W/02_Outdoor": 1})
        # The 3D sets carry pt2d with their own jpg; IBUG test carries the original image and .pts.
        np.testing.assert_allclose(geometry.read_pts(os.path.join(self.out, "afw", "1051618982_1.pts")),
                                   self.pt2d["1051618982_1"], atol=1e-5)
        with open(os.path.join(self.ibug, "image_003_1.pts")) as a, open(os.path.join(self.out, "ibug", "image_003_1.pts")) as b:
            self.assertEqual(a.read(), b.read())
        self.assertEqual(splits.sha256(os.path.join(self.ibug, "image_003_1.jpg")),
                         splits.sha256(os.path.join(self.out, "ibug", "image_003_1.jpg")))
        with open(os.path.join(self.out, "PREP.json")) as f:
            self.assertIn("eval_crop_300w3d", json.load(f))
        tr, va, te, summary = splits.build(self.out, "", val_fraction=0.0)
        sets = lambda m: sorted({it["set"] for it in m["items"]})
        self.assertEqual(sets(tr), ["300w/afw", "300w/helen_train", "300w/lfpw_train"])
        self.assertEqual(sets(te), ["300w/challenging", "300w/common", "300w/private_indoor", "300w/private_outdoor"])

    def test_a_difference_no_similarity_explains_stops_it(self):
        bad = self.original("image_004_1")
        bad[10] += (0.01, 0.0)
        self.write_ibug_pts("image_004_1", bad)
        self.assertEqual(self.prep(), 3)
        self.assertFalse(os.path.exists(self.out))
        check = self.report()["ibug_check"]
        self.assertGreater(check["residual_max_px"], 1e-3)
        self.assertEqual(check["worst_residuals"][0][0], "image_004_1")
        self.assertIn("eval_crop_300w3d", self.report(), "the crop report is there either way")

    def test_the_crop_report(self):
        rep = prep_300w.crop_report({"IBUG": os.path.join(self.w3d, "IBUG")})
        r = rep["IBUG"]
        self.assertEqual((r["n"], r["sizes"]), (2, {"45x45": 2}))
        # Landmarks span 30-70% of the 45 px frame: with the 0.2 margin and squaring the box stays inside.
        self.assertEqual(r["fraction_leaving_frame"], 0.0)
        import scipy.io
        edge = self.pt2d["image_003_1"].copy()
        edge[0] = (0.0, 0.0)  # a landmark at the corner: the box must pad
        scipy.io.savemat(os.path.join(self.w3d, "IBUG", "image_003_1.mat"), {"pt2d": edge.T})
        r = prep_300w.crop_report({"IBUG": os.path.join(self.w3d, "IBUG")})["IBUG"]
        self.assertEqual(r["fraction_leaving_frame"], 0.5)
        self.assertGreater(r["mean_padded_fraction_when_leaving"], 0.0)

    def test_refusals(self):
        os.remove(os.path.join(self.ibug, "image_004_1.pts"))
        self.assertEqual(self.prep(), 3)
        self.assertEqual(self.report()["ibug_check"]["reason"], "the IBUG names differ")
        self.write_ibug_pts("image_004_1", self.original("image_004_1"))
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
