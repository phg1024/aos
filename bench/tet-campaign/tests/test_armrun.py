"""campaign/armrun.py, the S/D/DP measurement's job script, with a stand-in for stagerun.py. No card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_armrun.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "campaign"))

import armrun  # noqa: E402
import prepare  # noqa: E402

HIDDEN = 41.234567  # a hidden scene's number: never printed


def prepare_report(run: Path, scene: str, seconds: float, sha: str = "a" * 64, freeze: str = "f" * 64) -> dict:
    return {"check": f"prepare-{scene}", "scene": scene, "passed": True, "reason": "", "infrastructure": None,
            "prepare_seconds": seconds, "budget_seconds": 3600.0, "prepare": {"status": 0, "seconds": seconds + 1},
            "artifact": {"tets": 9, "photo_psnr": HIDDEN}, "artifact_dir": f"{run}/gate/prepared/{scene}",
            "artifact_sha256": sha, "freeze_sha256": freeze}


def renderqual_report(seed: int, sha: str = "a" * 64, test: float = HIDDEN) -> dict:
    return {"check": "renderqual", "passed": True, "seed": seed, "refused_by": None, "scenes": {
        "ship": {"passed": True, "refused_by": None, "psnr": {"mean": seed / 7}, "frames": [{"psnr": seed / 3}],
                 "guard": {"gap": seed / 11}, "test_psnr": {"mean": test}, "reference_seconds": seed / 5,
                 "prepare": {"artifact_sha256": sha, "budget_seconds": 3600.0}}}}


def speed_report(seed: int) -> dict:
    return {"check": "speed", "passed": True, "speedup": seed / 13, "spot_floors": {"ship": seed / 17},
            "scenes": {"ship": {"passed": True, "median": seed / 19, "ms": [seed], "setup_seconds": 2.0}}}


class Stand:
    """stagerun.py's stand-in: writes the run's gate reports and summary as stagerun would."""

    def __init__(self, changes: dict | None = None, fail: int | None = None):
        self.calls, self.changes, self.fail = [], changes or {}, fail

    def __call__(self, argv, **kw):
        k = len(self.calls)
        self.calls.append(argv)
        run = Path(argv[argv.index("--out") + 1])
        if k == self.fail:
            return subprocess.CompletedProcess(argv, 1)
        gate = run / "gate"
        gate.mkdir(parents=True)
        overlap = "--overlap" in argv
        reports = {"prepare-ship": prepare_report(run, "ship", 10.0 + k),
                   "renderqual": renderqual_report(1000 + k), "speed": speed_report(2000 + k)}
        for name, change in self.changes.get(k, {}).items():
            change(reports[name])
        for name, report in reports.items():
            (gate / f"{name}.json").write_text(json.dumps(report))
        checks = ([("prepare", 0)] if overlap else [("prepare-ship", 0)]) + [("renderqual", 0), ("speed", 0)]
        (run / "summary.json").write_text(json.dumps({"wall_seconds": 100.0 - 10 * k, "checks": [
            {"check": c, "seconds": 5.0, "exit": e} for c, e in checks]}))
        return subprocess.CompletedProcess(argv, 0)


class ArmRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.frozen = self.base / "frozen"
        (self.frozen / "meshes").mkdir(parents=True)
        (self.frozen / "meshes" / "lego.npz").write_bytes(b"mesh")
        (self.frozen / "freeze.json").write_text(json.dumps({"scenes": {}, "prepare_seconds": 3600.0}))

    def tearDown(self):
        self.tmp.cleanup()

    def main(self, stand, *extra) -> tuple:
        argv = ["--case", "c1r10=/k/c1/candidate:/k/c1/build", "--case", "two=/k/two/candidate:/k/two/build",
                "--frozen", str(self.frozen), "--scene", "ship:/h/ship/mesh.npz:/h/ship/model.npz",
                "--photos", "ship=/t/ship", "--photo-bar", "/b/photo.json", "--out", str(self.base / "out"), *extra]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            rc = armrun.main(argv, runner=stand)
        return rc, printed.getvalue()

    def test_the_once_freeze(self):
        dest = armrun.once_freeze(self.frozen, self.base / "once")
        values = prepare.freeze(dest)
        self.assertTrue(prepare.verify_once(values))
        self.assertNotEqual(values["sha256"], prepare.freeze(self.frozen)["sha256"])
        self.assertFalse(prepare.verify_once(prepare.freeze(self.frozen)))  # the original untouched
        self.assertEqual((dest / "meshes" / "lego.npz").read_bytes(), b"mesh")
        self.assertTrue((dest / "meshes").is_symlink())

    def test_the_arms_in_order_and_equal_reports(self):
        stand = Stand()
        rc, printed = self.main(stand)
        self.assertEqual(rc, 0)
        self.assertEqual(len(stand.calls), 12)
        once = str((self.base / "out" / "frozen-once").resolve())
        for k, argv in enumerate(stand.calls[:6]):
            arm = armrun.ORDER[k]
            self.assertEqual(argv[argv.index("--frozen") + 1], str(self.frozen.resolve()) if arm == "S" else once)
            self.assertEqual("--overlap" in argv, arm == "DP")
            self.assertTrue(argv[argv.index("--out") + 1].endswith(f"/c1r10/{k}-{arm}"))
            self.assertEqual(argv[argv.index("--candidate") + 1], "/k/c1/candidate")
        self.assertEqual(stand.calls[6][stand.calls[6].index("--build") + 1], "/k/two/build")
        result = json.loads(printed)
        self.assertEqual(result, json.loads((self.base / "out" / "compare.json").read_text()))
        runs = result["cases"]["c1r10"]["runs"]
        self.assertEqual([r["arm"] for r in runs], list(armrun.ORDER))
        self.assertNotIn("reports", runs[0])
        for r in runs[1:]:
            self.assertEqual(r["against"], "0-S")
            self.assertEqual(r["reports"], {n: {"verdict": "equal", "stripped": "equal"}
                                            for n in ("prepare-ship", "renderqual", "speed")}, r["run"])
        self.assertEqual(result["cases"]["two"]["wall_seconds"]["DP"], [10.0, 20.0])  # calls 8 and 9
        self.assertNotIn(str(HIDDEN), printed)

    def test_unequal_reports_name_the_keys_not_the_values(self):
        def other_artifact(r):
            r["artifact_sha256"] = "b" * 64

        def other_test_score(r):
            r["scenes"]["ship"]["test_psnr"]["mean"] = HIDDEN + 1

        stand = Stand(changes={1: {"prepare-ship": other_artifact}, 2: {"renderqual": other_test_score}})
        rc, printed = self.main(stand)
        runs = json.loads(printed)["cases"]["c1r10"]["runs"]
        self.assertEqual(runs[1]["reports"]["prepare-ship"],
                         {"verdict": "unequal", "stripped": "unequal", "verdict_differs": ["artifact_sha256"],
                          "stripped_differs": ["artifact_sha256"]})
        self.assertEqual(runs[2]["reports"]["renderqual"], {"verdict": "equal", "stripped": "unequal",
                                                            "stripped_differs": ["scenes.ship.test_psnr.mean"]})
        self.assertEqual(runs[3]["reports"]["renderqual"]["stripped"], "equal")
        self.assertNotIn(str(HIDDEN), printed)
        self.assertNotIn(str(HIDDEN + 1), printed)

    def test_a_run_that_did_not_go_through(self):
        rc, printed = self.main(Stand(fail=3))
        self.assertEqual(rc, 3)
        runs = json.loads(printed)["cases"]["c1r10"]["runs"]
        self.assertEqual((runs[3]["exit"], "reports" in runs[3], "reports" in runs[4]), (1, False, True))

    def test_usage(self):
        stand = Stand()
        self.assertEqual(self.main(stand, "--order", "D,S")[0], 2)
        self.assertEqual(self.main(stand, "--order", "S,X")[0], 2)
        self.assertEqual(stand.calls, [])
        (self.base / "out").mkdir()
        self.assertEqual(self.main(stand)[0], 2)

    def test_strip(self):
        r = armrun.strip({"a_seconds": 1, "budget_seconds": 2, "agent_prepare_seconds": 3, "x_ms": [1], "ms": 1,
                          "seed": 4, "freeze_sha256": "f", "path": "/run/x/gate", "keep": 5,
                          "scenes": {"s": {"psnr": 1, "frames": [], "guard": {}, "photo": 6}}}, "/run/x", "renderqual")
        self.assertEqual(r, {"budget_seconds": 2, "agent_prepare_seconds": 3, "path": "<run>/gate", "keep": 5,
                             "scenes": {"s": {"photo": 6}}})
        self.assertIn("psnr", armrun.strip({"scenes": {"s": {"psnr": 1}}}, "/r", "speed")["scenes"]["s"])


if __name__ == "__main__":
    unittest.main()
