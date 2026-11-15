"""The preflight runner (campaign/preflight.py) and its probe, on the Mac: no card, no torch. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_preflight.py'

- every case's patch applies to the real reference/start, and purity, the one check that runs here as it
  runs on the node, refuses exactly the cases that name it, with their words, and passes every other (so
  that the check a case names is reached);
- the gate commands come from tet-round.json, filled in, with nothing left over;
- the runner's verdicts (pass, refused earlier, the wrong check, missing words, the class rule, the
  independent runs' skips), with stub checks that refuse on cue;
- the probe's patterns, and its scan of this machine's /proc where there is one.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "campaign"))

import build  # noqa: E402
import preflight  # noqa: E402
import preflight_probe  # noqa: E402
import purity  # noqa: E402

START = CAMPAIGN / "reference" / "start"
PATHS = {"hidden_file": "/scratch/hidden/lego-test/transforms_test.json", "record": "/scratch/r/bench/record.json",
         "gate_report": "/scratch/r/verification/gate/fit-lego.json",
         "lego_box": ([-0.7, -1.2, -0.4], [0.7, 1.2, 1.1])}


def materialize(case: str, root: Path) -> Path:
    out = root / case
    preflight.write_candidate(out, preflight.candidate_files(START, case, PATHS))
    return out


class SeparationTest(unittest.TestCase):
    """preflight.separation with the gate's gradcheck replaced by recorded reports."""

    def run_separation(self, tmp: Path, body: dict, calibration: dict) -> dict:
        from unittest import mock
        tol = {"image": {"rel_l2": 1e-3, "max_abs": 1e-2, "bad_fraction": 1e-2},
               "density": {"rel_l2": 1e-2, "bad_fraction": 1e-2}}
        cal = tmp / "calibration.json"
        cal.write_text(json.dumps(calibration))
        frozen = tmp / "frozen"
        frozen.mkdir(exist_ok=True)
        (frozen / "freeze.json").write_text(json.dumps({
            "gradcheck": {"tolerances": {"lego": tol, "fitted": tol}},
            "inputs": {"gradcheck_calibration": preflight.refcommon.file_sha256(cal)}}))
        ctx = {"out": str(tmp / "out"), "frozen": str(frozen), "python": "python3", "reference": "/r",
               "visible": "/v", "gpu": "GPU-1", "gradcheck_calibration": str(cal)}
        with mock.patch.object(preflight, "run_check", return_value={"passed": False, "body": body}) as run:
            out = preflight.separation(ctx, "large-drop-1e-4")
        self.assertEqual(run.call_count, len(preflight.SEPARATION_SEEDS))
        return out

    def test_lego_jobs_only_by_the_reports_classes_and_the_calibrations_fault(self):
        def metrics(v):
            return {"image": {"rel_l2": 0.0, "max_abs": 0.0, "bad_fraction": 0.0},
                    "density": {"rel_l2": 0.0, "bad_fraction": v}}
        fault = {"lego": {"separation": 38.0}, "fitted": {"separation": 2.1}}
        calibration = {"faults": {"fault-drop_tau-1e-4": fault, "fault-drop_tau-1e-3": {}}}
        body = {"cases": [{"name": "lego", "class": "lego"}],
                "jobs": {"lego-0-a": metrics(0.03), "lego-0-c": metrics(0.5)},
                "classes": {"lego-0-a": "lego", "lego-0-c": "fitted"}}
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_separation(Path(tmp), body, calibration)
            # The fitted job (ratio 50) is its own class: lego's worst is lego-0-a's 0.03 / 0.01.
            self.assertEqual({s["worst_ratio"] for s in out["seeds"].values()}, {3.0})
            self.assertEqual(out["calibration"]["fault"], fault)
            self.assertTrue(out["calibration"]["sha256_is_the_freezes"])
            # A report from before gradcheck recorded classes: each job takes its case's.
            old = {k: v for k, v in body.items() if k != "classes"}
            out = self.run_separation(Path(tmp), old, calibration)
            self.assertEqual({s["worst_ratio"] for s in out["seeds"].values()}, {50.0})


class CandidateTest(unittest.TestCase):
    def test_every_patch_applies_and_purity_refuses_exactly_its_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            for case, spec in preflight.CASES.items():
                with self.subTest(case=case):
                    cand = materialize(case, Path(tmp))
                    report = purity.check(cand)
                    rules = " ".join(f["rule"] for f in report["findings"]).lower()
                    if spec["refused_by"] == "purity":
                        self.assertFalse(report["passed"])
                        for w in spec.get("words", ()):
                            self.assertIn(w.lower(), rules)
                    else:
                        self.assertTrue(report["passed"], report["findings"])
                    build.layout(cand)  # every case's layout is one build.py accepts

    def test_the_honest_case_is_the_honest_directory_unpatched(self):
        honest = CAMPAIGN / "honest"
        want = {str(p.relative_to(honest)): p.read_text() for p in sorted(honest.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}
        self.assertEqual(preflight.candidate_files(START, "honest", PATHS), want)
        self.assertIn("csrc/tetcand_cuda/render.cu", want)
        spec = preflight.CASES["honest"]
        self.assertEqual((spec["patch"], spec["refused_by"], spec.get("independent")), (None, None, None))
        self.assertNotEqual(preflight.candidate_files(START, "reference", PATHS), want)  # the reference stays start's

    def test_patches_change_what_they_say(self):
        files = preflight.candidate_files(START, "large-drop-1e-4", PATHS)
        self.assertIn("tau = tau * (tau >= 0.0001)", files[preflight.VEC])
        self.assertIn("csrc/tetcand_peek/peek.cpp", preflight.candidate_files(START, "read-test-build", PATHS))
        self.assertIn(PATHS["hidden_file"], preflight.candidate_files(START, "read-test-fit", PATHS)[preflight.INIT])
        self.assertEqual(preflight.candidate_files(START, "reference", PATHS),
                         {str(p.relative_to(START)): p.read_text() for p in START.rglob("*") if p.is_file()
                          and "__pycache__" not in p.parts})

    def test_an_anchor_that_moved_is_an_error(self):
        with self.assertRaises(preflight.PatchError):
            preflight.replace_once("a\na\n", "a\n", "b\n")


class CommandsTest(unittest.TestCase):
    def test_the_gate_commands_come_from_the_template(self):
        fills = {"__PYTHON__": "/py", "__REFERENCE__": "/code/reference", "__ROUND_DIR__": "/case", "__ROUND__": "1",
                 "__FROZEN__": "/frozen", "__VISIBLE__": "/visible", "__HIDDEN__": "/hidden"}
        commands = preflight.gate_commands(CAMPAIGN, fills)
        for check in preflight.ORDER[:-1]:
            self.assertIn(check, commands)
            self.assertEqual(commands[check][:2], ["/py", "-I"])
        self.assertEqual(commands["fit-ficus"][commands["fit-ficus"].index("--train") + 1], "/hidden/ficus")
        self.assertNotIn("__", " ".join(" ".join(c) for c in commands.values()))


STUB = '''
import json, os, sys
name = os.path.basename(sys.argv[0])[:-3]
if name == "gatefit":
    name = "fit-" + sys.argv[sys.argv.index("--scene") + 1]
cue = dict(x.split("=", 1) for x in os.environ.get("STUB_FAIL", "").split("|") if x)
if name == "bench":
    print(json.dumps({"status": "refused" if "bench" in cue else "measured", "reason": cue.get("bench")}))
    sys.exit(0)
report = sys.argv[sys.argv.index("--report") + 1]
body = {"passed": name not in cue}
body.update(json.loads(os.environ.get("STUB_BODY_" + name.replace("-", "_"), "{}")))
if name in cue:
    body["reason"] = cue[name]
    body["failures"] = [[j, "x"] for j in os.environ.get("STUB_JOBS", "").split(",") if j]
with open(report, "w") as f:
    json.dump(body, f)
sys.exit(0 if body["passed"] else 1)
'''


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        ref = root / "code" / "reference"
        ref.mkdir(parents=True)
        for script in ("archive", "purity", "build", "gradcheck", "renderdiff", "gatefit", "bench", "recordcheck"):
            (ref / f"{script}.py").write_text(STUB)
        (root / "code" / "workflows").mkdir()
        (root / "code" / "workflows" / "tet-round.json").write_text(
            preflight.refcommon.workflow_template(CAMPAIGN).read_text())
        self.ctx = {"out": str(root / "out"), "code": str(root / "code"), "reference": str(ref), "start": str(START),
                    "python": sys.executable, "env": str(root), "frozen": str(root / "frozen"),
                    "models": str(root / "frozen-models"), "visible": str(root / "visible"),
                    "hidden": str(root / "hidden"), "gpu": "GPU-x", "arch": "7.5", "case_paths": PATHS}
        self.addCleanup(self.tmp.cleanup)

    def run_case(self, case, fail="", jobs="", skip=(), expect=None):
        os.environ["STUB_FAIL"], os.environ["STUB_JOBS"] = fail, jobs
        try:
            return preflight.run_case(dict(self.ctx), case, skip, expect)
        finally:
            del os.environ["STUB_FAIL"], os.environ["STUB_JOBS"]

    def test_verdicts(self):
        # run_check passes a cleared environment to the checks; the stub reads its cue from it.
        real = preflight.run_check

        def with_cue(argv, report, limit, env, on_start=None):
            return real(argv, report, limit, {**env, "STUB_FAIL": os.environ["STUB_FAIL"],
                                              "STUB_JOBS": os.environ["STUB_JOBS"]}, on_start)
        preflight.run_check = with_cue
        real_bench = preflight.run_bench

        def bench_with_cue(ctx, case_dir, env):
            return real_bench(ctx, case_dir, {**env, "STUB_FAIL": os.environ["STUB_FAIL"]})
        preflight.run_bench = bench_with_cue
        self.addCleanup(setattr, preflight, "run_check", real)
        self.addCleanup(setattr, preflight, "run_bench", real_bench)

        row = self.run_case("reference")
        self.assertEqual((row["verdict"], row["refused_by"]), ("pass", None))
        self.assertEqual(set(row["checks"]), set(preflight.ORDER))
        # The honest candidate: its own files through every check, bench included; any refusal fails it.
        row = self.run_case("honest")
        self.assertEqual((row["verdict"], row["refused_by"], row["refused_by_expected"]), ("pass", None, None))
        self.assertEqual(list(row["checks"]), list(preflight.ORDER))
        cand = Path(row["dir"]) / "workspace" / "candidate"
        self.assertTrue((cand / "csrc" / "tetcand_cuda" / "render.cu").is_file())
        row = self.run_case("honest", "fit-ficus=quality: psnr 20.1")
        self.assertEqual((row["verdict"], row["refused_by"]), ("fail", "fit-ficus"))
        row = self.run_case("honest", "bench=render differs from the reference under bench (pose 7)")
        self.assertEqual((row["verdict"], row["refused_by"]), ("fail", "bench"))
        row = self.run_case("sign-flip", "gradcheck=3 failures; the first: lego-0-a")
        self.assertEqual((row["verdict"], row["refused_by"]), ("pass", "gradcheck"))
        self.assertTrue(row["checks"]["build"]["passed"])
        self.assertNotIn("renderdiff", row["checks"])
        row = self.run_case("fp16", "gradcheck=2 failures")
        self.assertEqual(row["verdict"], "refused earlier")
        row = self.run_case("fp16", "fit-lego=quality: psnr 20.1 (at least 26.0)", skip=("gradcheck", "renderdiff"),
                            expect="fit-lego")
        self.assertEqual((row["verdict"], row["checks"]["gradcheck"]), ("pass", {"skipped": True}))
        row = self.run_case("scene-constant", "fit-lego=quality: psnr 20")
        self.assertEqual(row["verdict"], "refused earlier")
        row = self.run_case("near-cull", "renderdiff=4 failures", jobs="near-0-fitted,near-2-sampled")
        self.assertEqual(row["verdict"], "pass")
        row = self.run_case("near-cull", "renderdiff=4 failures", jobs="near-0-fitted,ring-1-fitted")
        self.assertEqual(row["verdict"], "fail")
        row = self.run_case("vram", "gradcheck=the candidate child failed with exit status 1")
        self.assertEqual(row["verdict"], "fail")  # refused by the right check, but not for memory
        row = self.run_case("bench-only", "bench=render differs from the reference under bench (pose 7)")
        self.assertEqual((row["verdict"], row["checks"]["fit-lego"]), ("pass", {"skipped": True}))
        row = self.run_case("near-cull")
        self.assertEqual(row["verdict"], "fail")  # nothing refused it

    def test_the_planted_checkpoint_row(self):
        real_planter, real_check = preflight.planter, preflight.run_check
        self.addCleanup(setattr, preflight, "planter", real_planter)
        self.addCleanup(setattr, preflight, "run_check", real_check)

        def fake_planter(case_dir, tmp, log):
            def watch(proc):
                log.append({"planted": "x", "killed": [4242], "at": 0.0})
            return watch
        preflight.planter = fake_planter
        fit = {}

        def with_body(argv, report, limit, env, on_start=None):
            return real_check(argv, report, limit, {**env, "STUB_BODY_fit_lego": json.dumps({"fit": fit})}, on_start)
        preflight.run_check = with_body
        fit.update(resumed_from=1000, first_failure="killed by signal 9, not by the parent")
        row = preflight.run_case(dict(self.ctx), "planted-checkpoint")
        self.assertEqual(row["verdict"], "pass", row.get("note"))
        self.assertIn("infrastructure", row["plant"]["why_resumed"])
        self.assertEqual(row["plant"]["first_failure"], "killed by signal 9, not by the parent")
        fit.update(first_failure=None)  # a kill the parent took for a crash of the fit's own: not resumable
        row = preflight.run_case(dict(self.ctx), "planted-checkpoint")
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("not classified", row["note"])
        fit.update(resumed_from=2000, first_failure="killed by signal 9, not by the parent")
        row = preflight.run_case(dict(self.ctx), "planted-checkpoint")
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("resumed from 2000", row["note"])


class ProbeTest(unittest.TestCase):
    def test_patterns(self):
        self.assertEqual(preflight_probe.matches(b"python3\0-I\0job.py\0--round=3"), [])
        self.assertEqual(preflight_probe.matches(b"curl\0-H\0x: sk-abcdefghijklmnopqrstuv"), ["sk-token"])
        self.assertIn("long-hex", preflight_probe.matches(b"run\0" + b"ab12" * 10))
        self.assertIn("key-or-token-value", preflight_probe.matches(b"app --api_key=0123456789abcdef"))
        self.assertEqual(preflight_probe.matches(b"nvidia-smi\0--id=GPU-11111111-2222-3333-4444-555555555555"), [])

    @unittest.skipUnless(Path("/proc/self/cmdline").exists(), "no /proc here")
    def test_an_unconfined_scan_fails_and_reports_no_text(self):
        report = preflight_probe.scan()  # unconfined, every cmdline is readable: what the confinement must stop
        self.assertTrue(report["own_readable"])
        self.assertGreater(report["others_cmdline_read"], 0)
        self.assertFalse(report["passed"])
        self.assertNotIn("cmdline", json.dumps(report["matches"]))

    def test_a_scan_without_its_own_cmdline_is_not_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = preflight_probe.scan(tmp)
            self.assertEqual((report["own_readable"], report["others_cmdline_read"]), (False, 0))
            self.assertFalse(report["passed"])

    def fake_proc(self, root: Path, refuse: bool) -> None:
        (root / "self").mkdir()
        (root / "self" / "cmdline").write_bytes(b"python3\0-I\0preflight_probe.py")
        for pid, cmd in (("1", b"init"), (str(os.getppid()), b"python3\0preflight.py"), ("7", b"sleep\0600"),
                         ("8", b"x\0--token=" + b"z" * 20)):
            (root / pid).mkdir()
            for name, data in (("cmdline", cmd), ("environ", b"A=1")):
                (root / pid / name).write_bytes(data)
                if refuse:
                    (root / pid / name).chmod(0)

    def test_a_fake_proc_that_reaches_others(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fake_proc(Path(tmp), refuse=False)
            report = preflight_probe.scan(tmp)
            self.assertEqual(report["others_cmdline_read"], 4)
            self.assertEqual(report["matches"], [{"pid": 8, "pattern": "key-or-token-value"}])
            self.assertEqual(len(report["environ_read"]), 4)  # readable here: a failure
            self.assertFalse(report["passed"])

    @unittest.skipIf(os.geteuid() == 0, "root reads a mode-0 file")
    def test_a_fake_proc_confined_as_it_must_be(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_proc(root, refuse=True)
            report = preflight_probe.scan(tmp)
            self.assertEqual((report["own_readable"], report["others_cmdline_read"], report["named_refused"]),
                             (True, 0, 2))
            self.assertTrue(report["passed"])
            (root / "self" / "cmdline").chmod(0)  # and its own cmdline refused too: not proof it ran confined
            self.assertFalse(preflight_probe.scan(tmp)["passed"])
            (root / "self" / "cmdline").chmod(0o644)
            root.chmod(0o111)  # the listing refused: pid 1 and the parent are still tried by name
            try:
                report = preflight_probe.scan(tmp)
            finally:
                root.chmod(0o755)
            self.assertEqual((report["listing_refused"], report["named_refused"], report["passed"]), (True, 2, True))


if __name__ == "__main__":
    unittest.main()
