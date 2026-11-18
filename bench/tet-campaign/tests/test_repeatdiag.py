"""reference/repeatdiag.py: renderqual's repeat recorded over runs and candidates, with test_renderqual's stub
children (no torch, no card).

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_repeatdiag.py'
"""

from __future__ import annotations

import functools
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import renderqual  # noqa: E402
import repeatdiag  # noqa: E402
import test_renderqual  # noqa: E402


class RepeatDiagTest(test_renderqual.Fixture):
    def stub(self, behaviour: str) -> Path:
        stub = self.base / f"stub-{behaviour}.py"
        stub.write_text(f"#!{sys.executable}\n" + test_renderqual.STUB.format(
            reference=str(CAMPAIGN / "reference"), behaviour=behaviour))
        stub.chmod(0o755)
        return stub

    def diag(self, behaviour: str, **kw) -> dict:
        check = functools.partial(renderqual.check, quick=True, device="cpu",
                                  confine=test_renderqual.no_confinement([]), python=str(self.stub(behaviour)),
                                  health=lambda: True)
        repeat = dict(renderqual.REPEAT, floor=None, reference=True)
        out = repeatdiag.run([("exact", self.cand)], self.frozen, self.scenes, 2, None, repeat, check=check,
                             workdir=self.work, **kw)
        self.assertEqual(list(self.work.iterdir()), [])
        json.dumps(out)
        return out

    def test_an_exact_candidate(self):
        out = self.diag("plain")
        self.assertTrue(out["passed"])
        self.assertEqual(len(out["candidates"]["exact"]["runs"]), 2)
        summary = out["summary"]["exact"]
        self.assertEqual((summary["repeat_worst"], summary["fresh_worst"]), (300.0, 300.0))
        lego = summary["scenes"]["lego"]["poses"]
        self.assertEqual(len(lego), sum(renderqual.REPEAT["counts"].values()))
        self.assertTrue(all(p["pairs"] > 0 and p["reference"] == 300.0 and p["errors"] == 0 for p in lego))

    def test_a_candidate_whose_repeat_differs(self):
        # Recorded, not judged: the check passes on its fresh poses, and the summary shows the pairs at 40 dB.
        out = self.diag("flaky")
        self.assertTrue(out["passed"])
        summary = out["summary"]["exact"]
        self.assertAlmostEqual(summary["repeat_worst"], 40.0, places=3)
        self.assertEqual(summary["fresh_worst"], 300.0)
        self.assertTrue(all(abs(p["reference"] - 40.0) < 1e-3 for p in summary["scenes"]["ficus"]["poses"]))

    def test_a_failed_build_is_reported(self):
        out = self.diag("plain", build=lambda candidate, out: {"passed": False, "reason": "nvcc"})
        self.assertFalse(out["passed"])
        self.assertEqual((out["candidates"]["exact"]["build"]["reason"], out["summary"]), ("nvcc", {}))

    def test_the_cli(self):
        with mock.patch.object(repeatdiag, "run", return_value={"passed": True}) as run, \
                mock.patch("fitrun.subreaper") as sub:
            rc = repeatdiag.main(["--candidate", f"r7={self.cand}", "--frozen", str(self.frozen), "--scene",
                                  f"lego:{self.scenes[0][1]}:{self.scenes[0][2]}", "--runs", "3", "--seed", "5",
                                  "--counts", "2:4:4", "--repeat-seed", "9", "--out", str(self.base / "o.json")])
        self.assertEqual((rc, sub.call_count), (0, 1))
        candidates, frozen, scenes, runs, seed, repeat = run.call_args.args
        self.assertEqual((candidates, runs, seed), ([("r7", self.cand)], 3, 5))
        self.assertEqual(repeat, {"counts": {"ring": 2, "near": 4, "frame": 4}, "seed": 9, "floor": None,
                                  "reference": True})
        self.assertEqual(repeatdiag.main(["--frozen", "x", "--out", "y"]), 2)


if __name__ == "__main__":
    unittest.main()
