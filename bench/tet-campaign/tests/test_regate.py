"""campaign/regate.py: the best candidate's build and renderqual run again for the ledger, on the artifacts its
round's gate prepared and the driver kept, with the commands stubbed (the driver test runs it end to end with a stub
env python).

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
        self.campaign = self.base / "campaign"
        self.frozen = self.base / "frozen"
        self.frozen.mkdir()
        (self.frozen / "freeze.json").write_text(json.dumps({"prepare_seconds": 3600.0}))
        # The round's kept artifacts, one a scene, each named by its tree hash.
        self.kept = self.base / "artifacts"
        self.arts = {}
        for name in ("lego", "ship"):
            d = self.base / f"art-{name}"
            d.mkdir()
            (d / "mesh.npz").write_text(name)
            h = refcommon.tree_hash(d)
            self.kept.mkdir(exist_ok=True)
            d.rename(self.kept / h)
            self.arts[name] = h
        # The ledger's pair: round 7 accepted with this candidate and these artifacts.
        import ledger
        ledger.init(self.campaign, "c", round_limit_seconds=100)
        ledger.append(self.campaign, {"type": "round_end", "round": 7, "attempt": 1, "outcome": "accepted",
                                      "candidate_sha256": self.sha, "artifacts": dict(self.arts), "dir": "rounds/07-1"})

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, *extra):
        return ["--round", "7", "--after", "8", "--candidate", str(self.cand), "--sha256", self.sha, "--python", "py",
                "--reference", "/ref", "--frozen", str(self.frozen), "--scene", "lego:m:o", "--scene", "ship:m2:o2",
                "--photos", "lego=/t/lego-test", "--photos", "ship=/t/ship-test", "--photo-bar", "/bar/photo.json",
                "--artifacts-dir", str(self.kept), "--artifact", f"lego={self.arts['lego']}",
                "--artifact", f"ship={self.arts['ship']}", "--ledger", str(self.campaign), "--out", str(self.out),
                *extra]

    def runner(self, build=None, renderqual=None, why=None, purity=None, speed=None, prepare=None):
        """Writes the reports given (None: none) and logs each command."""
        self.calls = []

        def run(argv, seconds):
            self.calls.append(argv)
            script = Path(argv[2]).name
            report = Path(argv[argv.index("--report") + 1])
            if script == "build.py":
                (self.out / "build" / "src").mkdir(parents=True)
                (self.out / "build" / "src").chmod(0o555)  # the build's copy is read-only
            given = {"build.py": build, "renderqual.py": renderqual, "purity.py": purity, "bench.py": speed,
                     "prepare.py": prepare}[script]
            if script == "prepare.py" and prepare is not None:
                (self.out / "prepared" / argv[argv.index("--out") + 1].split("/")[-1]).mkdir(parents=True,
                                                                                                exist_ok=True)
            if given is not None:
                report.write_text(json.dumps(given))
            return why if script == (why and why.split()[0]) else None
        return run

    def regate(self, checks=regate.DEFAULT_CHECKS, round_=7, kept=True, healthy=None, **kw) -> dict:
        self.out.mkdir()
        artifacts = {n: (self.kept / h, h) for n, h in self.arts.items()} if kept else {}
        args = regate.argparse.Namespace(round=round_, after=8 if round_ else None, candidate=str(self.cand),
                                         sha256=self.sha, python="py", reference="/ref", frozen=str(self.frozen),
                                         scene=["lego:m:o", "ship:m2:o2"], out=str(self.out), checks=checks,
                                         photos=["lego=/t/lego-test", "ship=/t/ship-test"], artifacts=artifacts,
                                         photo_bar="/bar/photo.json")
        record = regate.regate(args, runner=self.runner(**kw), healthy=healthy)
        self.assertFalse((self.out / "build").exists())
        self.assertFalse((self.out / "candidate").exists())
        self.assertFalse((self.out / "prepared").exists())
        json.dumps(record)
        return record

    def test_passed(self):
        r = self.regate(build={"passed": True}, renderqual={"passed": True, "seed": 3, "scenes": {
            "ship": {"passed": True, "psnr": {"worst": 112.0}, "repeat": {"worst": 130.0}}}})
        self.assertEqual((r["round"], r["after"], r["candidate_sha256"], r["outcome"], r["reason"], r["refused_by"]),
                         (7, 8, self.sha, "passed", "", None))
        self.assertEqual(r["artifacts"], self.arts)
        self.assertEqual(r["checks"], {"build": {"passed": True, "reason": ""},
                                       "renderqual": {"passed": True, "reason": ""}})
        self.assertEqual(r["renderqual"], {"seed": 3, "scenes": {"ship": {"passed": True, "refused_by": None,
                                                                          "guard_gap": None, "repeat_worst": 130.0}}})
        build, check = self.calls
        self.assertEqual(build, ["py", "-I", "/ref/build.py", "--candidate", str(self.cand), "--out",
                                 str(self.out / "build"), "--report", str(self.out / "build.json")])
        self.assertEqual(check[:7], ["py", "-I", "/ref/renderqual.py", "--candidate", str(self.cand), "--build",
                                     str(self.out / "build")])
        self.assertEqual(check[7:], ["--frozen", str(self.frozen), "--scene", "lego:m:o", "--scene", "ship:m2:o2",
                                     "--prepared", f"lego={self.out / 'prepare-lego.json'}",
                                     "--prepared", f"ship={self.out / 'prepare-ship.json'}",
                                     "--photos", "lego=/t/lego-test", "--photos", "ship=/t/ship-test",
                                     "--photo-bar", "/bar/photo.json", "--report", str(self.out / "renderqual.json")])
        # The kept artifacts handed over as the gate's prepare check would: on the gate's budget, by their hashes.
        lego = json.loads((self.out / "prepare-lego.json").read_text())
        self.assertEqual((lego["scene"], lego["passed"], lego["artifact_sha256"], lego["artifact_dir"],
                          lego["budget_seconds"]), ("lego", True, self.arts["lego"], str(self.kept / self.arts["lego"]),
                                                    3600.0))
        # Bound to the kept candidate; the build that made it is the round's ("kept"), not this re-gate's.
        self.assertEqual((lego["candidate_sha256"], lego["build_sha256"], lego["kept"]), (self.sha, None, True))

    def test_failed_dethrones(self):
        r = self.regate(build={"passed": True}, renderqual={"passed": False, "reason": "ship: repeat: 46.3 dB",
                                                             "refused_by": "ship: repeat",
                                                             "scenes": {"ship": {"passed": False}}})
        self.assertEqual((r["outcome"], r["reason"], r["refused_by"]),
                         ("failed", "renderqual: ship: repeat: 46.3 dB", "renderqual (ship: repeat)"))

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

    def test_a_crashed_child_on_a_healthy_node_fails(self):
        # The node check cannot run inside the check, so a candidate's child that exits non-zero reads as the node's;
        # the node check after the re-gate decides. A defective best is dethroned only when the node was well.
        crash = "ship: frames: candidate: exit status 1 and the node check failed right after"
        rq = {"passed": False, "infrastructure": crash, "reason": crash, "refused_by": "ship: frames",
              "scenes": {"ship": {"passed": False, "infrastructure": crash.split(": ", 1)[1]}}}
        r = self.regate(build={"passed": True}, renderqual=rq, healthy=lambda: True)
        self.assertEqual((r["outcome"], r["refused_by"]), ("failed", "renderqual (ship: frames)"))
        self.assertEqual(r["reason"], f"renderqual: {crash} ({regate.NODE_CHECK_NOTE})")
        self.assertEqual(r["node_check"], {"causes": {"renderqual": [crash]}, "after": "pass"})
        for healthy, after in ((lambda: False, "fail"), (None, None)):
            with self.subTest(after=after):
                self.setUp()
                r = self.regate(build={"passed": True}, renderqual=rq, healthy=healthy)
                self.assertEqual((r["outcome"], r["reason"], r["node_check"]["after"]),
                                 ("infrastructure", f"renderqual: {crash}", after))

    def test_another_cause_stays_infrastructure(self):
        # ficus's busy card beside ship's crash: infrastructure on the card, and the node check is not asked.
        crash = "exit status 1 and the node check failed right after"
        asked = []
        rq = {"passed": False, "infrastructure": f"ship: frames: candidate: {crash}", "scenes": {
            "ship": {"passed": False, "infrastructure": f"frames: candidate: {crash}"},
            "ficus": {"passed": False, "infrastructure": "card busy: compute process [7]"}}}
        r = self.regate(build={"passed": True}, renderqual=rq, healthy=lambda: asked.append(1) or True)
        self.assertEqual((r["outcome"], r["reason"], asked, "node_check" in r),
                         ("infrastructure", "renderqual: ficus: card busy: compute process [7]", [], False))

    def test_the_node_check_is_health_sh(self):
        ref = self.base / "code" / "reference"
        (self.base / "code" / "node").mkdir(parents=True)
        (self.base / "code" / "node" / "health.sh").write_text('echo "runs=$AOS_CH13_RUNS"; [[ -e $AOS_CH13_RUNS/well ]]\n')
        (self.base / "runs").mkdir()
        self.out.mkdir()
        self.assertFalse(regate.node_check(ref, self.base / "runs", self.out))
        (self.base / "runs" / "well").write_text("")
        self.assertTrue(regate.node_check(ref, self.base / "runs", self.out))
        self.assertEqual((self.out / "health-after.txt").read_text(), f"runs={self.base / 'runs'}\n")

    def test_every_check_post_hoc(self):
        # Every past best under the gate as it is now: the copy, purity, build, renderqual and speed, each with its
        # report; the later checks read the copy, and a refusal by one does not stop the rest, but speed, whose spot
        # check takes its floors from renderqual's report, runs only after renderqual passed.
        r = self.regate(checks=regate.POST_HOC, round_=None, purity={"passed": False, "reason": "open"},
                        build={"passed": True}, renderqual={"passed": True, "scenes": {}},
                        speed={"passed": True, "speedup": 6.53, "infrastructure": None})
        self.assertNotIn("round", r)
        self.assertEqual((r["outcome"], r["reason"], r["speedup"]), ("failed", "purity: open", 6.53))
        self.assertEqual({k: v["passed"] for k, v in r["checks"].items()},
                         {"archive": True, "purity": False, "build": True, "renderqual": True, "speed": True})
        copy = str(self.out / "candidate")
        self.assertEqual([Path(c[2]).name for c in self.calls], ["purity.py", "build.py", "renderqual.py", "bench.py"])
        self.assertTrue(all(c[c.index("--candidate") + 1] == copy for c in self.calls))
        self.assertEqual(self.calls[3][3:8], ["--gate", "--candidate", copy, "--build", str(self.out / "build")])
        self.assertIn(f"lego={self.out / 'prepare-lego.json'}", self.calls[3])  # speed times the kept artifacts too
        self.assertEqual(self.calls[3][self.calls[3].index("--renderqual") + 1], str(self.out / "renderqual.json"))
        self.setUp()
        r = self.regate(checks=regate.POST_HOC, round_=None, purity={"passed": True}, build={"passed": True},
                        renderqual={"passed": False, "reason": "drums: repeat: 46.3 dB", "scenes": {}})
        self.assertEqual((r["outcome"], r["speedup"], "speed" in r["checks"]), ("failed", None, False))
        # By hand, a new prepare in place of the kept artifacts: each scene's prepare check, then the others on it.
        self.setUp()
        r = self.regate(checks=("build", "prepare", "renderqual"), kept=False, build={"passed": True},
                        prepare={"passed": True, "artifact_sha256": "a" * 64},
                        renderqual={"passed": True, "scenes": {}})
        self.assertEqual(r["outcome"], "passed")
        self.assertEqual([Path(c[2]).name for c in self.calls], ["build.py", "prepare.py", "prepare.py", "renderqual.py"])
        self.assertEqual(self.calls[1][self.calls[1].index("--out") + 1], str(self.out / "prepared" / "lego"))
        self.assertEqual(r["artifacts"], {"lego": "a" * 64, "ship": "a" * 64})
        self.assertIn(f"lego={self.out / 'prepare-lego.json'}", self.calls[3])
        # The speed check's own infrastructure does not undo renderqual's refusal; alone it is the outcome.
        self.setUp()
        r = self.regate(checks=regate.POST_HOC, purity={"passed": True}, build={"passed": True},
                        renderqual={"passed": True, "scenes": {}}, speed={"passed": False, "infrastructure": "card busy"})
        self.assertEqual((r["outcome"], r["reason"]), ("infrastructure", "speed: card busy"))

    def test_a_copy_that_is_not_the_candidate(self):
        self.sha = "0" * 64
        r = self.regate(checks=regate.POST_HOC)
        self.assertEqual(r["outcome"], "failed")
        self.assertIn(f"archive: the copy hashes to {refcommon.tree_hash(self.cand)}", r["reason"])
        self.assertEqual(self.calls, [])

    def test_the_pair_is_the_ledgers(self):
        # By hand (the post-hoc grade), a candidate cannot be judged on another candidate's artifacts.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(regate.main(self.args()), 0)
        self.assertEqual(json.loads(out.getvalue())["pairing"],
                         {"checked": True, "forced": False, "round": 7, "ledger": str(self.campaign)})
        import shutil
        other = self.base / "art-other"
        other.mkdir()
        (other / "mesh.npz").write_text("another")
        h = refcommon.tree_hash(other)
        shutil.move(str(other), str(self.kept / h))
        swapped = [a if a != f"ship={self.arts['ship']}" else f"ship={h}" for a in self.args()]
        for argv, want in ((swapped, "round 7's artifacts are not the ones given"),
                           ([a if a != "7" else "6" for a in self.args()], "no accepted round 6")):
            with self.subTest(want=want), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(regate.main(argv), 1)
                self.assertIn(want, err.getvalue())
        forced = [*swapped, "--force-pairing"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(regate.main(forced), 0)
        self.assertEqual(json.loads(out.getvalue())["pairing"], {"checked": False, "forced": True, "round": 7})
        no_ledger = [a for k, a in enumerate(self.args()) if a != "--ledger" and self.args()[k - 1] != "--ledger"]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(regate.main(no_ledger), 2)
        self.assertIn("--force-pairing", err.getvalue())

    def test_the_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = regate.main(self.args())  # the real commands: "py" is no python, so no build report
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["outcome"], "infrastructure")
        self.assertIn("build: build.py did not start", json.loads(out.getvalue())["reason"])
        # A kept artifact that no longer hashes to its name: what was kept is not there.
        lego = self.kept / self.arts["lego"]
        (lego / "mesh.npz").write_text("changed")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(regate.main(self.args()), 1)
        self.assertIn("lego's kept artifact", err.getvalue())
        (lego / "mesh.npz").write_text("lego")
        (self.cand / "tetcand" / "x.py").write_text("changed")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(regate.main(self.args()), 1)
        self.assertIn("not the kept", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(regate.main([a for a in self.args() if not a.endswith(":o") and not a.endswith(":o2")
                                          and a != "--scene"]), 2)
            self.assertEqual(regate.main([*self.args()[4:], "--round", "7"]), 2)  # --round without --after
            args = self.args()
            bare = [a for k, a in enumerate(args) if a != "--artifact" and not (k and args[k - 1] == "--artifact")]
            self.assertEqual(regate.main(bare), 2)  # renderqual with neither kept artifacts nor a new prepare
            self.assertEqual(regate.main([*self.args(), "--checks", "prepare,renderqual"]), 2)  # both
            self.assertEqual(regate.main([*self.args(), "--checks", "build,speed"]), 2)  # speed without renderqual
            no_bar = [a for k, a in enumerate(args) if a != "--photo-bar" and not (k and args[k - 1] == "--photo-bar")]
            self.assertEqual(regate.main(no_bar), 2)  # renderqual judges the bar, which it must be given
            with self.assertRaises(SystemExit):
                regate.main([*self.args(), "--checks", "build,recordcheck"])


if __name__ == "__main__":
    unittest.main()
