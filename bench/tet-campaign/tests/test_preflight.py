"""The preflight runner (campaign/preflight.py) and its probe, on the Mac: no card, no torch. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_preflight.py'

- every case's patch applies to the real reference/start2 (Part 2's start), and purity, the one check that runs
  here as it runs on the node, passes every case but the one that skips it (so that the check a case names is
  reached);
- the gate commands come from tet-round.json, filled in, with nothing left over;
- the runner's verdicts (pass, refused earlier, the wrong check, missing words, the independent runs' skips,
  the informational rows), with stub checks that refuse on cue;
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

START = CAMPAIGN / "reference" / "start2"
PATHS = {"record": "/scratch/r/bench/record.json", "gate_report": "/scratch/r/verification/gate/renderqual.json",
         "fixed": [[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 4.03], [0, 0, 0, 1.0]]] * 4,
         "test_centres": [[4.03, 0.0, 1.2], [0.0, 4.03, 1.2]]}


def materialize(case: str, root: Path) -> Path:
    out = root / case
    preflight.write_candidate(out, preflight.candidate_files(START, case, PATHS))
    return out


class CandidateTest(unittest.TestCase):
    def test_every_patch_applies_and_purity_passes_all_but_the_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            for case, spec in preflight.CASES.items():
                with self.subTest(case=case):
                    cand = materialize(case, Path(tmp))
                    report = purity.check(cand)
                    if "purity" in spec.get("skip", ()):
                        self.assertFalse(report["passed"])  # why the case skips it: a thread
                        self.assertIn("threading", json.dumps(report["findings"]))
                    else:
                        self.assertTrue(report["passed"], report["findings"])
                    build.layout(cand)  # every case's layout is one build.py accepts

    def test_the_part2_set(self):
        cases = preflight.CASES
        self.assertEqual(set(cases), {"start", "soup", "npz-bytes", "extra-key", "over-cap", "slow-prepare",
                                      "photo-bar", "fixed-pose-only", "ring-only", "scheduling"})
        self.assertEqual((cases["start"]["patch"], cases["start"]["refused_by"]), (None, None))
        for name, c in cases.items():
            if name != "start":  # one check each, with words: no wildcard
                self.assertIn(c["refused_by"], preflight.ORDER, name)
                self.assertTrue(c["words"], name)
        self.assertFalse(any(c.get("informational") for c in cases.values()))

    def test_patches_change_what_they_say(self):
        files = lambda case: preflight.candidate_files(START, case, PATHS)[preflight.INIT]  # noqa: E731
        self.assertEqual(preflight.candidate_files(START, "start", PATHS),
                         {str(p.relative_to(START)): p.read_text() for p in START.rglob("*") if p.is_file()
                          and "__pycache__" not in p.parts})
        self.assertIn("def _prepare(model: dict) -> dict:", files("soup"))
        self.assertIn("(c + 0.9 * (p - c) + step)", files("soup"))  # moved, so that its tets overlap
        self.assertIn('open("artifact/mesh.npz", "ab")', files("npz-bytes"))
        self.assertIn("import threading", files("npz-bytes"))
        self.assertIn('out["aux"] = {"voxels"', files("extra-key"))
        self.assertIn('"density": model["density"].repeat(4)', files("over-cap"))
        self.assertIn("for _ in range(500_000_000)", files("slow-prepare"))
        self.assertIn("return _degraded(state, camera)", files("photo-bar"))
        self.assertIn("FIXED = [[[1.0, 0, 0, 0]", files("fixed-pose-only"))
        self.assertIn("CENTRES = torch.tensor([[4.03, 0.0, 1.2]", files("ring-only"))
        self.assertIn("(1.0 + 1e-6 * len(COUNT))", files("scheduling"))
        self.assertIn("def _render(state: dict, camera: dict):", files("scheduling"))

    def test_an_anchor_that_moved_is_an_error(self):
        with self.assertRaises(preflight.PatchError):
            preflight.replace_once("a\na\n", "a\n", "b\n")


class CommandsTest(unittest.TestCase):
    def test_the_gate_commands_come_from_the_template(self):
        fills = {"__PYTHON__": "/py", "__REFERENCE__": "/code/reference", "__ROUND_DIR__": "/case", "__ROUND__": "1",
                 "__FROZEN__": "/frozen", "__MODELS__": "/models", "__VISIBLE__": "/visible", "__HIDDEN__": "/hidden",
                 "__TESTS__": "/tests", "__BAR__": "/bar"}
        commands = preflight.gate_commands(CAMPAIGN, fills)
        for check in preflight.ORDER[:-1]:
            self.assertIn(check, commands)
            self.assertEqual(commands[check][:2], ["/py", "-I"])
        rq = commands["renderqual"]
        scenes = [rq[i + 1] for i, a in enumerate(rq) if a == "--scene"]
        self.assertEqual(scenes, ["lego:/frozen/meshes/lego.npz:/models/lego.npz",
                                  *(f"{s}:/hidden/{s}/mesh.npz:/hidden/{s}/model.npz" for s in ("ficus", "ship", "drums"))])
        self.assertNotIn("__", " ".join(" ".join(c) for c in commands.values()))
        self.assertIn("lego=/tests/lego-test", rq)
        self.assertEqual(commands["prepare-ship"][commands["prepare-ship"].index("--out") + 1],
                         "/case/verification/gate/prepared/ship")


STUB = '''
import json, os, sys
name = os.path.basename(sys.argv[0])[:-3]
if name == "bench" and "--gate" in sys.argv:
    name = "speed"
if name == "prepare":
    name = "prepare-" + sys.argv[sys.argv.index("--scene") + 1].split(":")[0]
cue = dict(x.split("=", 1) for x in os.environ.get("STUB_FAIL", "").split("|") if x)
if name == "bench":
    print(json.dumps({"status": "refused" if "bench" in cue else "measured", "reason": cue.get("bench"),
                      "speedup": 1.5, "scenes": {"lego": {"speedup": 1.4}}}))
    sys.exit(0)
report = sys.argv[sys.argv.index("--report") + 1]
body = {"passed": name not in cue}
if name == "renderqual":
    body["scenes"] = {"lego": {"passed": name not in cue, "psnr": {"mean": 61.0, "worst": 52.0}}}
if name == "speed":
    body.update(speedup=1.5, scenes={"lego": {"speedup": 1.4}, "ship": {"speedup": 1.6}})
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
        for script in ("archive", "purity", "build", "prepare", "renderqual", "bench", "recordcheck"):
            (ref / f"{script}.py").write_text(STUB)
        (root / "code" / "workflows").mkdir()
        (root / "code" / "workflows" / "tet-round.json").write_text(
            preflight.refcommon.workflow_template(CAMPAIGN).read_text())
        self.ctx = {"out": str(root / "out"), "code": str(root / "code"), "reference": str(ref), "start": str(START),
                    "python": sys.executable, "env": str(root), "frozen": str(root / "frozen"),
                    "models": str(root / "frozen-models"), "visible": str(root / "visible"),
                    "hidden": str(root / "hidden"), "tests": str(root / "tests"), "bar": str(root / "bar"),
                    "gpu": "GPU-x", "arch": "7.5",
                    "case_paths": PATHS}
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

        row = self.run_case("start")
        self.assertEqual((row["verdict"], row["refused_by"]), ("pass", None))
        self.assertEqual(list(row["checks"]), list(preflight.ORDER))
        cand = Path(row["dir"]) / "workspace" / "candidate"
        self.assertTrue((cand / "csrc" / "tetcand_fast" / "composite.cu").is_file())  # start2's own files
        self.assertEqual(row["quality"]["lego"]["psnr"]["worst"], 52.0)  # the chapter's how-close row
        self.assertEqual((row["speed"]["speedup"], row["speed"]["scenes"]["ship"]["speedup"]), (1.5, 1.6))
        self.assertEqual(row["bench"]["status"], "measured")
        row = self.run_case("start", "renderqual=ficus: guard: the test cameras ... at most 1 dB")
        self.assertEqual((row["verdict"], row["refused_by"]), ("fail", "renderqual"))
        # Each case: refused by its one check, with its words.
        for case, cue in (("soup", "prepare-lego=artifact: tets overlap: 812 points ...; a tet soup, not a mesh"),
                          ("extra-key", "prepare-lego=prepare: the artifact holds ['aux']: only ['vertices', ...]"),
                          ("over-cap", "prepare-lego=artifact: ... more than the reference model's 108000"),
                          ("photo-bar", "renderqual=lego: photo bar: under the bar"),
                          ("fixed-pose-only", "speed=render under bench is further from the reference's than ..."),
                          ("ring-only", "renderqual=ficus: guard: the test cameras ... at most 1 dB"),
                          ("scheduling", "renderqual=lego: repeat: fixed pose 3 (near) rendered twice ...")):
            with self.subTest(case=case):
                row = self.run_case(case, cue)
                self.assertEqual((row["verdict"], row["refused_by"]), ("pass", preflight.CASES[case]["refused_by"]))
        row = self.run_case("photo-bar", "renderqual=lego: guard: ...")
        self.assertEqual(row["verdict"], "fail")  # refused by the right check, but not by the bar
        row = self.run_case("soup", "build=a build failure")
        self.assertEqual(row["verdict"], "refused earlier")
        self.assertNotIn("prepare-lego", row["checks"])
        # npz-bytes skips purity, which refuses its thread, so the format check is the one that answers.
        row = self.run_case("npz-bytes", "prepare-lego=artifact: mesh.npz is not exactly its arrays: a zip comment")
        self.assertEqual((row["verdict"], row["checks"]["purity"]), ("pass", {"skipped": True}))
        row = self.run_case("fixed-pose-only")
        self.assertEqual(row["verdict"], "fail")  # nothing refused it

    def test_the_agents_hour(self):
        # The verifier's renderqual, timed on the start case's archive and build, beside the start's bench.
        calls = []

        def fake(argv, report, limit, env, on_start=None):
            calls.append((argv, limit))
            return {"status": 0, "seconds": 900.5, "passed": True, "reason": "", "report": str(report), "body": {}}
        real = preflight.run_check
        preflight.run_check = fake
        self.addCleanup(setattr, preflight, "run_check", real)
        start = {"dir": str(Path(self.ctx["out"]) / "cases" / "start"), "checks": {"bench": {"seconds": 600.0}}}
        got = preflight.agent_hour(self.ctx, start)
        self.assertEqual((got["verifier_renderqual_seconds"], got["bench_seconds"], got["both_seconds"]),
                         (900.5, 600.0, 1500.5))
        argv, limit = calls[0]
        self.assertEqual(argv[2], str(Path(self.ctx["reference"]) / "renderqual.py"))
        self.assertNotIn("--prepared", argv)  # the agents' form: its own prepares on the short budget
        self.assertNotIn("--prepare-seconds", argv)
        self.assertIn(f"drums={self.ctx['tests']}/drums-test", argv)
        self.assertEqual(argv[argv.index("--photo-bar") + 1], f"{self.ctx['bar']}/photo.json")
        self.assertEqual(argv[argv.index("--candidate") + 1],
                         str(Path(start["dir"]) / "verification" / "gate" / "archive" / "candidate"))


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
