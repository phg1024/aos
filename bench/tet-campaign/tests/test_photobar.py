"""reference/photobar.py, Part 2's photo bar for the freeze, with the score child faked (test_renderqual's freeze
and test splits). numpy only.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_photobar.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "phase0" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import photobar  # noqa: E402
import refcommon  # noqa: E402
import test_renderqual  # noqa: E402
import unpack  # noqa: E402


class PhotoBarTest(test_renderqual.Fixture):
    def scenes4(self):
        return [(n, m, o, self.photos[n]) for n, m, o in self.scenes]

    def test_the_bar(self):
        calls = []

        def score(python, model, mesh, test, split, views, work, device, gpu, nvml, confine, health, **kw):
            calls.append((model, mesh, test, split, views))
            self.assertEqual(kw, {"frozen_file": True})  # the freeze's own file: no recipe comparison
            return {"kind": "ok", "reason": "", "scores": {"psnr": 26.0, "ssim": 0.9, "views": 200}}
        out = photobar.measure(self.scenes4(), self.frozen, "cpu", score=score, workdir=self.work)
        self.assertTrue(out["passed"])
        lego = out["scenes"]["lego"]
        self.assertEqual((lego["psnr"], lego["ssim"], lego["views"]), (26.0, 0.9, 200))
        self.assertAlmostEqual(lego["psnr_min"], 26.0 - 0.5)  # decision 24's offsets
        self.assertAlmostEqual(lego["ssim_min"], 0.9 - 0.01)
        self.assertEqual(out["bar"], {"psnr_db": 0.5, "ssim": 0.01})
        self.assertEqual(lego["test_sha256"], unpack.tree_hash(self.photos["lego"])[0])
        self.assertEqual(lego["model_sha256"], refcommon.file_sha256(self.scenes[0][2]))
        self.assertEqual([c[3:] for c in calls], [("test", None), ("test", None)])  # every view of the test split
        self.assertEqual(list(self.work.iterdir()), [])

    def test_failures_are_rows(self):
        def score(*a, **kw):
            return {"kind": "refused", "reason": "the model: not the frozen recipe", "scores": None}
        out = photobar.measure(self.scenes4(), self.frozen, "cpu", score=score, workdir=self.work)
        self.assertFalse(out["passed"])
        self.assertIn("not the frozen recipe", out["scenes"]["lego"]["error"])
        swapped = [("lego", self.scenes[0][1], self.scenes[1][2], self.photos["lego"])]
        out = photobar.measure(swapped, self.frozen, "cpu", score=score, workdir=self.work)
        self.assertIn("not the freeze's lego model", out["scenes"]["lego"]["error"])

    def test_the_cli(self):
        out = self.base / "bar.json"
        with mock.patch.object(photobar, "measure", return_value={"passed": True, "scenes": {}}) as m, \
                mock.patch("fitrun.subreaper"):
            self.assertEqual(photobar.main(["--frozen", str(self.frozen), "--scene", "lego:/m:/o:/t", "--out",
                                            str(out)]), 0)
        self.assertEqual(m.call_args.args[0], [("lego", Path("/m"), Path("/o"), Path("/t"))])
        self.assertEqual(json.loads(out.read_text()), {"passed": True, "scenes": {}})
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(photobar.main(["--frozen", "f", "--scene", "lego:/m:/o:/t", "--out", str(out)]), 2)


class StartTest(unittest.TestCase):
    def test_start2_is_tet2_r10_as_kept(self):
        # Part 2's start: tet-2 r10 as its campaign kept it (candidates/<hash>, tree f4fed586...) and the post-hoc
        # re-gate passed it, ported to decision 25's per-vertex layout by the freeze port's S6 (tree 52ef2ed6...),
        # then S6's card fix: the composite scan's chunk start, the (entry, tet) sort in both layouts, no vertex cull.
        self.assertEqual(refcommon.tree_hash(CAMPAIGN / "reference" / "start2"),
                         "2995c259720afaf50084f99ac9c95bd67a4aba6ee6970a5ed2ec0fc7d845843e")


if __name__ == "__main__":
    unittest.main()
