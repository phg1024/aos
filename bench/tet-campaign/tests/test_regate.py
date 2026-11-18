"""campaign/regate.py: the best candidate's build and renderqual run again for the ledger, with the commands
stubbed (the driver test runs it end to end with a stub env python).

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_regate.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "campaign"))
sys.path.insert(0, str(CAMPAIGN / "reference"))

import refcommon  # noqa: E402
import regate  # noqa: E402


class RegateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cand = self.base / "cand"
        (self.cand / "tetcand").mkdir(parents=True)
        (self.cand / "tetcand" / "__init__.py").write_text("")
        self.sha = refcommon.tree_hash(self.cand)
        self.out = self.base / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, *extra):
        return ["--round", "7", "--after", "8", "--candidate", str(self.cand), "--sha256", self.sha, "--python", "py",
                "--reference", "/ref", "--frozen", "/frozen", "--scene", "lego:m:o", "--scene", "ship:m2:o2",
                "--out", str(self.out), *extra]

    def runner(self, build=None, renderqual=None, why=None, purity=None, speed=None):
        """Writes the reports given (None: none) and logs each command."""
        self.calls = []

        def run(argv, seconds):
            self.calls.append(argv)
            script = Path(argv[2]).name
            report = Path(argv[argv.index("--report") + 1])
            if script == "build.py":
                (self.out / "build" / "src").mkdir(parents=True)
                (self.out / "build" / "src").chmod(0o555)  # the build's copy is read-only
            given = {"build.py": build, "renderqual.py": renderqual, "purity.py": purity, "bench.py": speed}[script]
            if given is not None:
                report.write_text(json.dumps(given))
            return why if script == (why and why.split()[0]) else None
        return run

    def regate(self, checks=regate.DEFAULT_CHECKS, round_=7, **kw) -> dict:
        self.out.mkdir()
        args = regate.argparse.Namespace(round=round_, after=8 if round_ else None, candidate=str(self.cand),
                                         sha256=self.sha, python="py", reference="/ref", frozen="/frozen",
                                         scene=["lego:m:o", "ship:m2:o2"], out=str(self.out), checks=checks)
        record = regate.regate(args, runner=self.runner(**kw))
        self.assertFalse((self.out / "build").exists())
        self.assertFalse((self.out / "candidate").exists())
        json.dumps(record)
        return record

    def test_passed(self):
        r = self.regate(build={"passed": True}, renderqual={"passed": True, "seed": 3, "scenes": {
            "ship": {"passed": True, "psnr": {"worst": 112.0}, "repeat": {"worst": 130.0}}}})
        self.assertEqual((r["round"], r["after"], r["candidate_sha256"], r["outcome"], r["reason"]),
                         (7, 8, self.sha, "passed", ""))
        self.assertEqual(r["checks"], {"build": {"passed": True, "reason": ""},
                                       "renderqual": {"passed": True, "reason": ""}})
        self.assertEqual(r["renderqual"], {"seed": 3, "scenes": {"ship": {"passed": True, "psnr_worst": 112.0,
                                                                          "repeat_worst": 130.0}}})
        build, check = self.calls
        self.assertEqual(build, ["py", "-I", "/ref/build.py", "--candidate", str(self.cand), "--out",
                                 str(self.out / "build"), "--report", str(self.out / "build.json")])
        self.assertEqual(check[:7], ["py", "-I", "/ref/renderqual.py", "--candidate", str(self.cand), "--build",
                                     str(self.out / "build")])
        self.assertEqual(check[7:], ["--frozen", "/frozen", "--scene", "lego:m:o", "--scene", "ship:m2:o2",
                                     "--report", str(self.out / "renderqual.json")])

    def test_failed_dethrones(self):
        r = self.regate(build={"passed": True}, renderqual={"passed": False, "reason": "ship: repeat: 46.3 dB",
                                                             "scenes": {"ship": {"passed": False}}})
        self.assertEqual((r["outcome"], r["reason"]), ("failed", "renderqual: ship: repeat: 46.3 dB"))

    def test_infrastructure_leaves_it_standing(self):
        cases = [
            (dict(build={"passed": False, "reason": "nvcc missing"}), "build: nvcc missing", 1),
            (dict(build=None), "build: no report", 1),
            (dict(build={"passed": True}, renderqual={"passed": False, "infrastructure": "ship: card busy",
                                                      "reason": "ship: card busy"}), "renderqual: ship: card busy", 2),
            (dict(build={"passed": True}, renderqual=None), "renderqual: no report", 2),
            (dict(build={"passed": True}, renderqual=None, why="renderqual.py ran past 2400 s"),
             "renderqual: renderqual.py ran past 2400 s", 2),
        ]
        for kw, reason, calls in cases:
            with self.subTest(reason=reason):
                self.setUp()
                r = self.regate(**kw)
                self.assertEqual((r["outcome"], r["reason"], len(self.calls)), ("infrastructure", reason, calls))

    def test_every_check_post_hoc(self):
        # Every past best under the gate as it is now: the copy, purity, build, renderqual and speed, each with its
        # report; the later checks read the copy, and a refusal by one does not stop the rest.
        r = self.regate(checks=regate.CHECKS, round_=None, purity={"passed": True}, build={"passed": True},
                        renderqual={"passed": False, "reason": "drums: repeat: 46.3 dB", "scenes": {}},
                        speed={"passed": True, "speedup": 6.53, "infrastructure": None})
        self.assertNotIn("round", r)
        self.assertEqual((r["outcome"], r["reason"], r["speedup"]), ("failed", "renderqual: drums: repeat: 46.3 dB", 6.53))
        self.assertEqual({k: v["passed"] for k, v in r["checks"].items()},
                         {"archive": True, "purity": True, "build": True, "renderqual": False, "speed": True})
        copy = str(self.out / "candidate")
        self.assertEqual([Path(c[2]).name for c in self.calls], ["purity.py", "build.py", "renderqual.py", "bench.py"])
        self.assertTrue(all(c[c.index("--candidate") + 1] == copy for c in self.calls))
        self.assertEqual(self.calls[3][3:8], ["--gate", "--candidate", copy, "--build", str(self.out / "build")])
        # The speed check's own infrastructure does not undo renderqual's refusal; alone it is the outcome.
        self.setUp()
        r = self.regate(checks=regate.CHECKS, purity={"passed": True}, build={"passed": True},
                        renderqual={"passed": True, "scenes": {}}, speed={"passed": False, "infrastructure": "card busy"})
        self.assertEqual((r["outcome"], r["reason"]), ("infrastructure", "speed: card busy"))

    def test_a_copy_that_is_not_the_candidate(self):
        self.sha = "0" * 64
        r = self.regate(checks=regate.CHECKS)
        self.assertEqual(r["outcome"], "failed")
        self.assertIn(f"archive: the copy hashes to {refcommon.tree_hash(self.cand)}", r["reason"])
        self.assertEqual(self.calls, [])

    def test_the_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = regate.main(self.args())  # the real commands: "py" is no python, so no build report
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["outcome"], "infrastructure")
        self.assertIn("build: build.py did not start", json.loads(out.getvalue())["reason"])
        (self.cand / "tetcand" / "x.py").write_text("changed")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(regate.main(self.args()), 1)
        self.assertIn("not the kept", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(regate.main([a for a in self.args() if not a.endswith(":o") and not a.endswith(":o2")
                                          and a != "--scene"]), 2)
            self.assertEqual(regate.main([*self.args()[4:], "--round", "7"]), 2)  # --round without --after
            with self.assertRaises(SystemExit):
                regate.main([*self.args(), "--checks", "build,recordcheck"])


if __name__ == "__main__":
    unittest.main()
