"""node/unpack.py and hidden/vw_exclude.py, on tiny archives in the node's layouts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np

import start_fixture as fx

ROOT = os.path.dirname(fx.START)
sys.path.insert(0, os.path.join(ROOT, "node"))
sys.path.insert(0, os.path.join(ROOT, "hidden"))

import place  # noqa: E402
import unpack  # noqa: E402
import vw_exclude  # noqa: E402


def zipped(entries: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def mat(frames) -> bytes:
    import scipy.io
    buf = io.BytesIO()
    scipy.io.savemat(buf, {"error": np.asarray(frames, dtype=np.uint16).reshape(1, -1)})
    return buf.getvalue()


class UnpackTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.raw = os.path.join(self.dir, "raw")
        self.data = os.path.join(self.dir, "data")
        os.makedirs(self.raw)
        os.makedirs(self.data)
        private = zipped({"300W/01_Indoor/indoor_001.png": b"png1", "300W/01_Indoor/indoor_001.pts": b"pts1",
                          "300W/02_Outdoor/outdoor_001.png": b"png2", "300W/02_Outdoor/outdoor_001.pts": b"pts2"})
        third = len(private) // 3
        files = {f"300w.zip.00{i + 1}": private[i * third:(i + 1) * third if i < 2 else None] for i in range(3)}
        files["300W-3D.zip"] = zipped({"300W-3D/AFW/1_1.jpg": b"j", "300W-3D/AFW/1_1.mat": b"m",
                                       "300W-3D/Code/fit.m": b"matlab"})
        files["ibug.zip"] = zipped({"image_003_1.jpg": b"j", "image_003_1.pts": b"p", "__MACOSX/._image_003_1.jpg": b"x",
                                    "._image_003_1.pts": b"x", ".DS_Store": b"x"})
        files["300VW_Dataset_2015_12_14.zip"] = zipped({
            "300VW_Dataset_2015_12_14/ReadMe.txt": b"readme", "300VW_Dataset_2015_12_14/001/vid.avi": b"v",
            "300VW_Dataset_2015_12_14/001/annot/000001.pts": b"p",
            "300VW_Dataset_2015_12_14/extra.zip": zipped({"401.mat": b"m401"})})
        for name, data in files.items():
            with open(os.path.join(self.raw, name), "wb") as f:
                f.write(data)
        self.sums = os.path.join(self.dir, "SHA256SUMS")
        self.write_sums(files)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def write_sums(self, files, override=None):
        with open(self.sums, "w") as f:
            for name, data in files.items():
                digest = (override or {}).get(name) or hashlib.sha256(data).hexdigest()
                f.write(f"{digest}  {name}\n")

    def run_(self):
        return unpack.main(["--raw", self.raw, "--sums", self.sums, "--data", self.data])

    def test_the_layout(self):
        self.assertEqual(self.run_(), 0)
        d = self.data
        with open(os.path.join(d, "private", "300W", "02_Outdoor", "outdoor_001.pts"), "rb") as f:
            self.assertEqual(f.read(), b"pts2")  # the byte-split parts, joined
        self.assertTrue(os.path.exists(os.path.join(d, "staging", "300W-3D", "AFW", "1_1.mat")))
        self.assertFalse(os.path.exists(os.path.join(d, "staging", "300W-3D", "Code")))
        self.assertTrue(os.path.exists(os.path.join(d, "staging", "ibug", "image_003_1.pts")))
        self.assertEqual(sorted(os.listdir(os.path.join(d, "staging", "ibug"))), ["image_003_1.jpg", "image_003_1.pts"])
        self.assertTrue(os.path.exists(os.path.join(d, "300VW", "300VW_Dataset_2015_12_14", "001", "vid.avi")))
        with open(os.path.join(d, "300VW-extra", "401.mat"), "rb") as f:
            self.assertEqual(f.read(), b"m401")
        with open(os.path.join(d, "UNPACK.json")) as f:
            rec = json.load(f)
        self.assertEqual(rec["archives"]["private_parts"], ["300w.zip.001", "300w.zip.002", "300w.zip.003"])
        self.assertEqual(rec["out"]["300VW-extra"]["from"], "300VW/300VW_Dataset_2015_12_14/extra.zip")
        self.assertEqual(rec["out"]["ibug"]["debris_skipped"], 3)
        self.assertEqual(self.run_(), 1, "never overwrites")

    def test_the_committed_sums_name_the_seven_archives(self):
        sums = unpack.read_sums(os.path.join(ROOT, "node", "raw.sha256"))
        self.assertEqual(len(sums), 7)
        by = unpack.classify(sums)
        self.assertEqual(by["private_parts"], ["300w.zip.001", "300w.zip.002", "300w.zip.003", "300w.zip.004"])
        self.assertEqual((by["w3d"], by["ibug"], by["vw"], by["extra"]),
                         ("300W-3D.zip", "ibug.zip", "300VW_Dataset_2015_12_14.zip", None))

    def test_a_wrong_sha_unpacks_nothing(self):
        with open(self.sums) as f:
            lines = f.read().splitlines()
        lines[0] = "0" * 64 + lines[0][64:]
        with open(self.sums, "w") as f:
            f.write("\n".join(lines) + "\n")
        self.assertEqual(self.run_(), 1)
        self.assertEqual(os.listdir(self.data), [])

    def test_unsafe_members_are_refused(self):
        with open(os.path.join(self.raw, "ibug.zip"), "wb") as f:
            f.write(zipped({"../escape.pts": b"x"}))
        with open(os.path.join(self.raw, "ibug.zip"), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        with open(self.sums) as f:
            text = "".join(l if not l.rstrip().endswith("ibug.zip") else f"{digest}  ibug.zip\n" for l in f)
        with open(self.sums, "w") as f:
            f.write(text)
        self.assertEqual(self.run_(), 1)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "escape.pts")))


class ExcludeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.w, self.vw = fx.make(self.dir)
        self.extra = os.path.join(self.dir, "extra")
        os.makedirs(self.extra)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def put(self, name, data):
        with open(os.path.join(self.extra, name), "wb") as f:
            f.write(data)

    def test_read_and_place(self):
        self.put("114.mat", mat([1, 3]))
        self.put("410.mat", mat([2]))
        rec = vw_exclude.read_extra(self.extra, self.vw)
        self.assertEqual(rec["videos"], {"114": [1, 3], "410": [2]})
        self.assertEqual((rec["total"], rec["per_video"]), (3, {"114": 2, "410": 1}))
        s = os.path.join(self.dir, "s")
        rc = place.main(["--scratch", s, "--data-300w", self.w, "--data-300vw", self.vw, "--vw-readme",
                         fx.readme(self.dir), "--vw-extra", self.extra, "--val-videos", "1"])
        self.assertEqual(rc, 1, "the fixture lacks most official videos, so the full CLI refuses")
        rec = place.place(s, self.w, self.vw, vw_readme=fx.readme(self.dir), vw_exclude=rec["videos"],
                          val_videos=1, allow_missing_videos=True, image_size=56)
        self.assertEqual(rec["300vw_excluded_frames"], {"114": 2, "410": 1})
        with open(os.path.join(s, "hidden", "manifests", "test.json")) as f:
            keys = {it["key"] for it in json.load(f)["items"]}
        self.assertNotIn("300vw:114:000001", keys)
        self.assertIn("300vw:114:000002", keys)

    def test_refusals(self):
        import scipy.io
        cases = {
            "not increasing": mat([3, 2]),
            "outside": mat([1, 4]),  # video 114 has 3 annotated frames
        }
        for why, data in cases.items():
            with self.subTest(why):
                self.put("114.mat", data)
                with self.assertRaises(ValueError):
                    vw_exclude.read_extra(self.extra, self.vw)
        buf = io.BytesIO()
        scipy.io.savemat(buf, {"error": np.array([[1]], np.uint16), "other": np.zeros(1)})
        self.put("114.mat", buf.getvalue())
        with self.assertRaisesRegex(ValueError, "only 'error'"):
            vw_exclude.read_extra(self.extra, self.vw)
        os.remove(os.path.join(self.extra, "114.mat"))
        self.put("999.mat", mat([1]))
        with self.assertRaisesRegex(ValueError, "no video 999"):
            vw_exclude.read_extra(self.extra, self.vw)


if __name__ == "__main__":
    unittest.main()
