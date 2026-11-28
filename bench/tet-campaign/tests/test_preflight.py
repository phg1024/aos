"""The preflight runner (campaign/preflight.py) and its probe, on the Mac: no card, no torch. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_preflight.py'

- every case's patch applies to the real reference/start2 (Part 2's start), and purity, the one check that runs
  here as it runs on the node, passes every case but the one that skips it (so that the check a case names is
  reached);
- the gate commands come from tet-round.json, filled in, with nothing left over;
- reach(): every command of both templates imports only from what AOS lets it read where it runs it, and the
  gate's from its uses; p2-smoke-1's workflow (renderqual's unpack out of the verifier's reach) fails it, and the
  preflight then runs nothing;
- the runner's verdicts (pass, refused earlier, the wrong check, missing words, the independent runs' skips,
  the informational rows), with stub checks that refuse on cue;
- the probe's patterns, and its scan of this machine's /proc where there is one.
"""

from __future__ import annotations

import contextlib
import io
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
import make_workflow  # noqa: E402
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
        self.assertIn('torch.cat([vlog, vlog[t].mean(1)])', files("over-cap"))
        self.assertIn('model["vertex_sh"][t[:n]]', files("soup"))  # the reference's per-vertex layout
        self.assertIn('key = "vertex_sh" if "vertex_sh" in params else "sh"', files("photo-bar"))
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
                 "__TESTS__": "/tests", "__BAR__": "/bar", "__DATA__": "/code/phase0/data"}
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
                    "data": str(root / "code" / "phase0" / "data"), "gpu": "GPU-x", "arch": "7.5",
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
        # Its report, which run_check reads (a passing run recorded "no report (exit 0)" without it).
        self.assertEqual(argv[argv.index("--report") + 1], str(Path(self.ctx["out"]) / "agent-hour" / "renderqual.json"))
        self.assertEqual(argv[argv.index("--candidate") + 1],
                         str(Path(start["dir"]) / "verification" / "gate" / "archive" / "candidate"))


FILLS = {"__PYTHON__": "/s/envs/tet/bin/python3", "__REFERENCE__": str(CAMPAIGN / "reference"),
         "__ROUND_DIR__": "/s/round", "__ROUND__": "1", "__FROZEN__": "/s/frozen", "__MODELS__": "/s/frozen-models",
         "__VISIBLE__": "/s/visible", "__HIDDEN__": "/s/frozen-hidden", "__TESTS__": "/s/hidden",
         "__BAR__": "/s/frozen-gate", "__DATA__": str(CAMPAIGN / "phase0" / "data"), "__ENV__": "/s/envs/tet",
         "__GPU_UUID__": "GPU-x"}


def without_data(spec: dict, agents=("coordinator", "verifier"), uses: bool = True) -> dict:
    """spec as 62548f6 made it (p2-smoke-1's): phase0/data neither mounted nor readable for agents, nor in uses."""
    spec = json.loads(json.dumps(spec))
    data = FILLS["__DATA__"]
    for a in spec["agents"]:
        if a["id"] in agents:
            a["mounts"] = [m for m in a["mounts"] if m["host_path"] != data]
            for part in (a["capabilities"], a.get("delegable", {})):
                if "read_paths" in part:
                    part["read_paths"] = [p for p in part["read_paths"] if p != data]
    if uses:
        for c in spec["verification"]["checks"]:
            c["uses"] = [u for u in c["uses"] if u != data]
        spec["verification"]["trusted"] = [t for t in spec["verification"]["trusted"] if t != data]
    return spec


class ReachTest(unittest.TestCase):
    def spec(self, template="tet-round.json"):
        return preflight.filled(CAMPAIGN, FILLS, preflight.refcommon.workflow_template(CAMPAIGN).with_name(template))

    def test_both_templates_reach_what_they_import(self):
        for t in preflight.TEMPLATES:
            self.assertEqual(preflight.reach(self.spec(t)), [], t)

    def test_the_smoke_workflow_fails(self):
        # p2-smoke-1: the gate's renderqual, and the verifier's own, could not import unpack.
        got = preflight.reach(without_data(self.spec()))
        self.assertEqual(got, [
            f"gate renderqual: renderqual.py imports unpack from {FILLS['__DATA__']}, which its confinement does not "
            "let it read",
            f"gate renderqual: renderqual.py imports unpack from {FILLS['__DATA__']}, outside the check's uses",
            f"verifier's prompt: renderqual.py imports unpack from {FILLS['__DATA__']}, which its confinement does "
            "not let it read"])

    def test_the_delegation_narrows_the_verifier(self):
        # Mounted and readable for the verifier, but not the coordinator's to grant: the gate's check reads it (the
        # spec's verifier), the delegated verifier does not.
        got = preflight.reach(without_data(self.spec(), agents=("coordinator",), uses=False))
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0].startswith("verifier's prompt: renderqual.py imports unpack"), got)

    def test_uses_alone(self):
        got = preflight.reach(without_data(self.spec(), agents=(), uses=True))
        self.assertEqual(got, [f"gate renderqual: renderqual.py imports unpack from {FILLS['__DATA__']}, outside "
                               "the check's uses"])

    def test_imports(self):
        ref, data = str(CAMPAIGN / "reference"), FILLS["__DATA__"]
        found, problems = preflight.imports_from(CAMPAIGN / "reference" / "renderqual.py")
        self.assertEqual((sorted(found), problems), ([data, ref], []))
        self.assertEqual(found[data], {"unpack"})
        self.assertIn("tetref", found[ref])  # a package
        # prepare.py imports renderqual for its node check; renderqual's check() alone imports unpack.
        found, problems = preflight.imports_from(CAMPAIGN / "reference" / "prepare.py")
        self.assertEqual((sorted(found), problems), ([ref], []))

    def test_a_child_and_a_helper(self):
        # a.py runs b.py, which in its own main puts lib/ on sys.path and imports c; a imports h for a helper, whose
        # function would put far/ on sys.path: b's entry counts, h's does not.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ref").mkdir()
            (root / "lib").mkdir()
            (root / "far").mkdir()
            (root / "lib" / "c.py").write_text("")
            (root / "far" / "d.py").write_text("")
            here = "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            (root / "ref" / "a.py").write_text(here + "import h\nCHILD = 'b.py'\n")
            (root / "ref" / "b.py").write_text("import sys\nfrom pathlib import Path\nHERE = Path(__file__).resolve()"
                                               ".parent\ndef main():\n    sys.path.insert(0, str(HERE.parent / 'lib'))"
                                               "\n    import c\n")
            (root / "ref" / "h.py").write_text("import sys\nfrom pathlib import Path\ndef f():\n    sys.path.insert("
                                               "0, str(Path(__file__).resolve().parent.parent / 'far'))\n    import d\n")
            found, problems = preflight.imports_from(root / "ref" / "a.py")
            self.assertEqual(problems, [])
            self.assertEqual({Path(k).name: v for k, v in found.items()}, {"ref": {"h"}, "lib": {"c"}})

    def test_an_entry_it_cannot_read_is_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "x.py"
            script.write_text("import sys\nsys.path.insert(0, where())\nimport y\n")
            self.assertEqual(preflight.imports_from(script), ({}, ["sys.path entry not read: x.py:2"]))

    def test_the_scopes(self):
        mounts = [{"host_path": "/r", "read_only": False}, {"host_path": "/ro", "read_only": True}]
        self.assertEqual(preflight.run_scopes(mounts, ["/r/a", "/ro", "/elsewhere"], ["/r/w", "/ro/w"]),
                         ["/r/a", "/r/w", "/ro"])
        self.assertEqual(preflight.derive(["/a", "/b/c"], ["/a/x", "/b", "/z"]), ["/a/x", "/b/c"])
        self.assertEqual(preflight.attenuate([{"host_path": "/a", "read_only": True}],
                                             [{"host_path": "/a/x", "read_only": False}, {"host_path": "/z"}]),
                         [{"host_path": "/a/x", "read_only": True}])

    def test_the_preflight_stops_before_any_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            saved = (preflight.reach, preflight.case_data, preflight.probe, preflight.run_case)
            preflight.reach = lambda spec: ["gate renderqual: renderqual.py imports unpack from /d, which ..."]
            preflight.case_data = lambda scratch: {}
            preflight.probe = preflight.run_case = lambda *a, **k: calls.append(a)

            def restore():
                preflight.reach, preflight.case_data, preflight.probe, preflight.run_case = saved
            self.addCleanup(restore)
            out = Path(tmp) / "out"
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(preflight.main(["--scratch", tmp, "--gpu", "GPU-x", "--out", str(out)]), 1)
            self.assertIn("tet-round.json: gate renderqual", err.getvalue())
            self.assertEqual(calls, [])
            result = json.loads((out / "preflight.json").read_text())
            self.assertFalse(result["all_as_expected"])
            self.assertEqual(sorted(result["reach"]), sorted(preflight.TEMPLATES))

    def test_the_spec_is_make_workflows(self):
        self.assertEqual(json.loads(make_workflow.render()), json.loads(
            preflight.refcommon.workflow_template(CAMPAIGN).read_text()))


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
