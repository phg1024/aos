"""Tests for reference/bench.py (decision 12: per-scene render speed, the geometric mean; Part 2: the gate's
prepared artifacts, and the spot check against the candidate's own frames) and childrun.py's pipe. numpy only.

A stub stands in for the interpreter that runs preparechild.py and renderchild.py: a prepare that speaks the
pipe protocol and saves the model as the artifact, and a render child that answers each pose (or misbehaves,
as mode.json beside it says). The confinement is a stub; the leftover scan reads a fake /proc. The real
children (torch) are the node's: test_artifact's ChildrenTest, and NodeRenderTest here.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_bench.py'
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import bench  # noqa: E402
import childrun  # noqa: E402
import refcommon  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None

STUB = f"""#!{sys.executable}
import json, sys, time
from pathlib import Path
sys.path.insert(0, {str(CAMPAIGN / "reference")!r})
import numpy as np, artifact, tetmesh
here = Path(__file__).resolve().parent
mode = json.loads((here / "mode.json").read_text())["mode"]
script, spec = Path(sys.argv[2]).name, json.loads(sys.argv[3])
out = Path(spec["out"])

def image(camera, timed, reference=False):
    v = 0.5 + 0.1 * np.sin(camera["w2c"][0][3])
    if mode == "cheat" and timed:
        v += 0.2  # fast only when benchmarked: a different image from its own outside the timing
    if mode == "fast-wrong" and not reference:
        v += 0.2  # wrong wherever renderqual's fixed poses are not seen: timed child and twin agree
    return np.full((camera["height"], camera["width"], 3), v, np.float32)

if script == "preparechild.py":
    mesh, z = tetmesh.load(Path(spec["mesh"])), np.load(spec["params"])
    print("ready", flush=True)
    nonce = sys.stdin.readline().strip()
    if mode == "crash":
        (out / "error.txt").write_text("Traceback: boom in prepare")
        sys.exit(1)
    arrays = {{"vertices": mesh.vertices, "tets": mesh.tets, "neighbors": mesh.neighbors, "density": z["density"],
              "sh": z["sh"]}}
    if mode == "voxel":
        arrays["aux"] = {{"voxels": np.zeros(4_000_000, np.float32)}}
    if mode == "bigger":
        arrays["sh"] = np.concatenate([z["sh"], z["sh"]], axis=1)  # a richer colour per tet: not the layout
    print("prepared " + nonce, flush=True)
    artifact.save(arrays, Path(spec["artifact"]))
    print("saved", flush=True)
    sys.exit(0)
reference = spec.get("renderer") == "tetref"
start = str(spec.get("build", "")).endswith("start-build")
if spec["poses"] is not None:
    for k, cam in enumerate(spec["poses"]):
        np.save(out / f"pose-{{k}}.npy", image(cam, False, reference))
    (out / "results.json").write_text('{{"inputs_unchanged": true}}')
    sys.exit(0)
print("candidate chatter on stdout", flush=True) if mode == "chatty" else None
time.sleep(0.4) if mode == "slow_setup" and not start else None  # a load() that builds for a while
sys.stdout.write("ready\\n"); sys.stdout.flush()
images = {{}}
for line in sys.stdin:
    r = json.loads(line)
    if r.get("end"):
        for i, im in images.items():
            np.save(out / f"pose-{{i}}.npy", im)
        sys.stdout.write("saved\\n"); sys.stdout.flush()
        sys.exit(0)
    images[r["i"]] = image(r["camera"], True)
    time.sleep(0.02 if start and mode == "slow_reference" else 0.002)
    nonce = "0" * 16 if mode == "fake_ack" else r["nonce"]
    sys.stdout.write(f"done {{r['i']}} {{nonce}}\\n"); sys.stdout.flush()
sys.exit(1)
"""


def no_confinement(read, out, gpu=None, proc="self"):
    return None


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.stub = self.base / "stub" / "python"
        self.stub.parent.mkdir()
        self.stub.write_text(STUB)
        self.stub.chmod(0o755)
        self.mode("ok")
        round_dir = self.base / "rounds" / "01-1"
        self.bench_dir = round_dir / "bench"
        self.bench_dir.mkdir(parents=True)
        self.candidate = round_dir / "workspace" / "candidate"
        (self.candidate / "tetcand").mkdir(parents=True)
        (self.candidate / "tetcand" / "__init__.py").write_text("")
        self.frozen = self.base / "frozen"
        self.frozen.mkdir()
        self.scenes, self.hashes = [], {}
        for k, name in enumerate(("lego", "ficus")):
            mesh = tetmesh.build(40, seed=5 + k)
            tetmesh.save(mesh, self.base / f"{name}.npz")
            T = len(mesh.tets)
            tetloop.save_model(self.base / f"{name}-model.npz", {"density": np.zeros(T), "sh": np.zeros((T, 4, 3))},
                               {"mesh_sha256": mesh.meta["sha256"]})
            self.scenes.append({"name": name, "mesh": str(self.base / f"{name}.npz"),
                                "model": str(self.base / f"{name}-model.npz")})
            self.hashes[name] = {"mesh_sha256": mesh.meta["sha256"],
                                 "model_sha256": refcommon.file_sha256(self.base / f"{name}-model.npz")}
        self.freeze({"lego": 250.0, "ficus": 500.0})
        self.config = {"round": 1, "candidate": str(self.candidate), "bench_dir": str(self.bench_dir),
                       "frozen": str(self.frozen), "env": "/env", "gpu": None, "scenes": self.scenes}

    def freeze(self, ms: dict):
        import artifact
        sizes = {}
        for s in self.scenes:
            mesh = tetmesh.load(Path(s["mesh"]))
            sizes[s["name"]] = artifact.size(len(mesh.vertices), len(mesh.tets))
        (self.frozen / "freeze.json").write_text(json.dumps({
            "reference": {"scenes": {k: {"ms": v} for k, v in ms.items()}}, "scenes": self.hashes,
            "prepare_seconds": 3600.0, "agent_prepare_seconds": 180.0, "artifact": {"max_bytes": sizes},
            "guard": {"db": 1.0, "cap": 50.0}, "visible": ["lego"]}))

    def mode(self, m: str):
        (self.stub.parent / "mode.json").write_text(json.dumps({"mode": m}))

    def tearDown(self):
        for dirpath, _, _ in os.walk(self.base):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()

    def run_bench(self, mode="ok", round_no=1, drift=100.0) -> dict:
        """drift: the bound, wide by default (a stub's timing is not stable to 10 percent); the drift test
        sets the real one."""
        self.mode(mode)
        with mock.patch.object(bench, "DRIFT", drift):
            record = bench.bench(self.config, round_no, str(self.stub), no_confinement, None, lambda: True, "cpu",
                                 proc=str(self.base / "no-proc"))
        self.assertEqual([p.name for p in self.bench_dir.iterdir() if p.name.startswith(".bench-")], [])
        json.dumps(record)
        return record


class BenchTest(Tmp):
    def test_a_measured_record(self):
        r = self.run_bench()
        self.assertEqual(r["status"], "measured", r["reason"])
        self.assertEqual(sorted(r["scenes"]), ["ficus", "lego"])
        for name, ref in (("lego", 250.0), ("ficus", 500.0)):
            row = r["scenes"][name]
            self.assertEqual(len(row["ms"]), bench.POSES)
            self.assertEqual(len(row["warmup_ms"]), bench.WARMUP)
            self.assertAlmostEqual(row["speedup"], ref / row["median"])
            self.assertEqual(len(row["spot_check"]), bench.SPOT)
            self.assertIsNotNone(row["prepare_seconds"])
            self.assertLess(row["setup_seconds"], bench.SETUP_LIMIT)
            self.assertEqual(row["artifact"]["tets"], len(tetmesh.load(self.base / f"{name}.npz").tets))
        want = math.exp((math.log(r["scenes"]["lego"]["speedup"]) + math.log(r["scenes"]["ficus"]["speedup"])) / 2)
        self.assertAlmostEqual(r["speedup"], want)
        self.assertEqual(r["reference_drift"]["scene"], "lego")
        self.assertEqual(r["frozen"]["freeze_sha256"], refcommon.file_sha256(self.frozen / "freeze.json"))
        self.assertTrue((self.bench_dir / r["archived"]).is_dir())

    def test_drift_is_infrastructure_and_gives_no_speedup(self):
        r = self.run_bench("slow_reference", drift=bench.DRIFT)
        self.assertIn("drift", r["infrastructure"])
        self.assertIsNone(r["speedup"])

    def test_refusals(self):
        for mode, want in (("crash", "lego prepare"), ("cheat", "under bench"), ("voxel", "lego prepare"),
                           ("bigger", "lego artifact: sh is float32 ["), ("fake_ack", "not the child's")):
            with self.subTest(mode=mode):
                r = self.run_bench(mode)
                self.assertEqual(r["status"], "refused")
                self.assertIn(want, r["reason"])
                self.assertIsNone(r["infrastructure"])

    def test_a_setup_over_its_limit_is_refused(self):
        # smoke-1 round 3 built an acceleration grid in load(): allowed, timed and bounded as prepare is.
        with mock.patch.object(bench, "SETUP_LIMIT", 0.3):
            r = self.run_bench("slow_setup")
        self.assertEqual(r["status"], "refused")
        self.assertIn("lego setup", r["reason"])
        self.assertIn("over 0.3 s", r["reason"])
        self.assertIsNone(r["infrastructure"])

    def test_a_chatty_render_child_cannot_fake_an_answer(self):
        r = self.run_bench("chatty")
        self.assertEqual(r["status"], "refused")
        self.assertIn("did not set up", r["reason"])

    def test_the_budget_fits_the_benchmarkers_run(self):
        sys.path.insert(0, str(CAMPAIGN / "campaign"))
        import make_workflow
        self.assertLess(bench.BUDGET_SECONDS + 60, make_workflow.BENCH_RUN_SECONDS)

    def test_a_record_is_written_within_the_budget(self):
        with mock.patch.object(bench, "BUDGET_SECONDS", 0.5):
            r = self.run_bench()
        self.assertEqual(r["status"], "refused")
        self.assertIn("out of time", r["reason"])

    def test_the_round_the_config_and_the_freezes_scenes(self):
        r = self.run_bench(round_no=2)
        self.assertIn("for round 1, not 2", r["infrastructure"])
        self.config["scenes"] = [dict(self.scenes[0], model=self.scenes[1]["model"])]
        r = self.run_bench()
        self.assertIn("not the freeze's", r["infrastructure"])
        self.config["scenes"] = []
        self.assertIn("names no scenes", self.run_bench()["infrastructure"])

    def test_stdout_is_the_record_alone(self):
        config = self.base / "bench.json"
        config.write_text(json.dumps(dict(self.config, round=7)))
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "AOS_LLM_API_KEY", "OPENAI_API_KEY")}
        env["AOS_TET_BENCH_CONFIG"] = str(config)
        r = subprocess.run([sys.executable, "-I", str(CAMPAIGN / "reference" / "bench.py"), "--round=7"], env=env,
                           capture_output=True, timeout=120)
        self.assertEqual((r.returncode, r.stderr), (0, b""))
        record = json.loads(r.stdout)
        self.assertEqual(r.stdout, refcommon.report_bytes(record))
        self.assertEqual((record["tool"], record["round"]), ("bench.py", 7))
        self.assertTrue((self.bench_dir / "bench.log").exists())

    def prepared(self, b: Path) -> dict:
        """Each scene's prepare check, as the gate runs it before speed: {name: its report}."""
        import prepare
        out = {}
        for s in self.scenes:
            report = prepare.check(self.candidate, b, self.frozen, (s["name"], Path(s["mesh"]), Path(s["model"])),
                                   self.base / "prepared" / s["name"], "cpu", no_confinement, str(self.stub),
                                   health=lambda: True)
            self.assertTrue(report["passed"], report["reason"])
            out[s["name"]] = self.base / f"prepare-{s['name']}.json"
            out[s["name"]].write_text(json.dumps(report))
        return out

    def renderqual_report(self, prepared: dict, worst: float = 40.0) -> Path:
        """The gate's renderqual report, as speed reads it: passed, each scene on its prepare check's artifact."""
        path = self.base / "renderqual.json"
        path.write_text(json.dumps({"passed": True, "scenes": {
            n: {"passed": True, "psnr": {"worst": worst - 10, "classes": {"ring": {"worst": worst},
                                                                     "near": {"worst": worst - 10}}},
                "prepare": {"artifact_sha256": json.loads(Path(r).read_text())["artifact_sha256"]}}
            for n, r in prepared.items()}}))
        return path

    def test_the_gate_check(self):
        import build
        b = self.base / "gate-build"
        self.assertTrue(build.build(self.candidate, b)["passed"])
        self.mode("ok")
        prepared = self.prepared(b)
        scenes = [(s["name"], Path(s["mesh"]), Path(s["model"])) for s in self.scenes]
        work = self.base / "gate-work"
        work.mkdir()
        rq = self.renderqual_report(prepared)

        def gate(**kw):
            with mock.patch.object(bench, "DRIFT", 100.0):
                return bench.gate(self.candidate, b, self.frozen, kw.get("scenes", scenes), kw.get("prepared", prepared),
                                  kw.get("rq", rq), str(self.stub), no_confinement, None, lambda: True, "cpu",
                                  workdir=work)
        import prepare
        with mock.patch.object(bench, "DRIFT", 100.0), \
                mock.patch.object(prepare, "prepare_scene", wraps=prepare.prepare_scene) as again:
            r = gate()
        self.assertTrue(r["passed"], r["reason"])
        # The gate's artifacts are timed, never prepared again: the one prepare is the drift check's reference.
        self.assertEqual([Path(c.args[3]).name for c in again.call_args_list], ["start-build"])
        self.assertEqual((r["check"], sorted(r["scenes"])), ("speed", ["ficus", "lego"]))
        self.assertAlmostEqual(r["speedup"], math.exp(sum(math.log(x["speedup"]) for x in r["scenes"].values()) / 2))
        lego = json.loads(prepared["lego"].read_text())
        self.assertEqual(r["scenes"]["lego"]["artifact_sha256"], lego["artifact_sha256"])
        self.assertEqual(list(work.iterdir()), [])
        self.mode("cheat")
        r = gate()
        self.assertFalse(r["passed"])
        self.assertIn("differs under bench from the same candidate's frame outside it", r["reason"])
        self.assertIsNone(r["infrastructure"])
        self.mode("ok")
        self.assertIn("every scene's prepare check", gate(prepared={"lego": prepared["lego"]})["reason"])
        # Fast and wrong outside renderqual's view, its timed frames and its twin agreeing: the floor against the
        # reference's render refuses it (renderqual's worst ring pose, not near, clamped at the guard's cap, less
        # SPOT_MARGIN).
        self.mode("fast-wrong")
        r = gate()
        self.assertFalse(r["passed"])
        self.assertIn("further from the reference's than renderqual saw", r["reason"])
        self.assertEqual(r["spot_floors"], {"lego": 37.0, "ficus": 37.0})
        self.mode("ok")
        r = gate(rq=self.renderqual_report(prepared, worst=120.0))
        self.assertTrue(r["passed"], r["reason"])
        self.assertEqual(r["spot_floors"]["lego"], 47.0)  # an exact renderer's noise clamped at the cap
        self.assertGreater(min(r["scenes"]["lego"]["spot_reference"]["psnr"]), 47.0)
        bad = json.loads(rq.read_text())
        bad["scenes"]["ficus"]["prepare"]["artifact_sha256"] = "0" * 64
        (self.base / "rq-bad.json").write_text(json.dumps(bad))
        self.assertIn("renderqual judged another artifact", gate(rq=self.base / "rq-bad.json")["reason"])
        self.assertIn("no renderqual report", gate(rq=self.base / "missing.json")["reason"])
        # An artifact changed after its prepare check is refused, not timed.
        art = self.base / "prepared" / "lego"
        os.chmod(art, 0o755)
        os.chmod(art / "params.npz", 0o644)
        (art / "params.npz").write_bytes((art / "params.npz").read_bytes() + b"\0")
        r = gate()
        self.assertFalse(r["passed"])
        self.assertIn("lego: the prepare check's artifact: lego's artifact hashes to", r["reason"])
        (self.candidate / "tetcand" / "x.py").write_text("")
        self.assertFalse(gate()["passed"])  # not the build's candidate

    def test_the_spot_check_renders_through_renderqual_entry_point(self):
        # Book's condition on G4: the spot check's twin is rendered as renderqual renders the candidate it judges
        # (renderchild.py, the candidate's setup), so a candidate cannot tell the two apart.
        import build
        import fitrun
        import renderqual
        b = self.base / "gate-build"
        self.assertTrue(build.build(self.candidate, b)["passed"])
        prepared = self.prepared(b)
        real, seen = fitrun.run, []

        def logged(argv, *a, **kw):
            seen.append((Path(argv[2]), sorted(json.loads(argv[3]))))
            return real(argv, *a, **kw)
        scenes = [(s["name"], Path(s["mesh"]), Path(s["model"])) for s in self.scenes[:1]]
        rq = self.renderqual_report({"lego": prepared["lego"]})
        with mock.patch.object(fitrun, "run", side_effect=logged), mock.patch.object(bench, "DRIFT", 100.0):
            r = bench.gate(self.candidate, b, self.frozen, scenes, {"lego": prepared["lego"]}, rq, str(self.stub),
                           no_confinement, None, lambda: True, "cpu", workdir=self.base)
            self.assertTrue(r["passed"], r["reason"])
            spot = [x for x in seen if "build" in x[1]]
            seen.clear()
            report = renderqual.check(self.candidate, b, self.frozen, scenes, quick=True, device="cpu",
                                      confine=no_confinement, python=str(self.stub), health=lambda: True,
                                      workdir=self.base)
            judged = [x for x in seen if "build" in x[1]]
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertEqual(len(spot), 1)
        self.assertEqual(len(judged), 1)
        self.assertEqual(spot[0][0], judged[0][0])
        self.assertEqual(spot[0][0].name, "renderchild.py")
        self.assertEqual(spot[0][1], judged[0][1])  # the same spec's keys: build, artifact, device, out, poses

    def test_the_reference_speed(self):
        self.mode("ok")
        r = bench.reference_speed(self.config, 2, str(self.stub), no_confinement, None, lambda: True, "cpu",
                                  proc=str(self.base / "no-proc"))
        self.assertEqual(r["status"], "measured", r["reason"])
        for name in ("lego", "ficus"):
            row = r["scenes"][name]
            self.assertEqual((len(row["runs"]), len(row["raw"][0])), (2, bench.POSES))
            self.assertEqual(row["ms"], sorted(row["runs"])[0] + (sorted(row["runs"])[1] - sorted(row["runs"])[0]) / 2)
            self.assertEqual(r["inputs"][name], self.hashes[name])
            # The run's own seconds, beside the frame times: each frames child's setup and each scene's pass.
            self.assertEqual((len(row["setup_seconds"]), len(row["wall_seconds"])), (2, 2))
            self.assertTrue(all(0 <= a <= w for a, w in zip(row["setup_seconds"], row["wall_seconds"])))
        self.assertIsInstance(r["build_seconds"], float)
        self.assertGreaterEqual(r["wall_seconds"], sum(w for row in r["scenes"].values() for w in row["wall_seconds"]))
        self.assertEqual(r["start_sha256"], refcommon.tree_hash(bench.START))
        self.assertEqual([p.name for p in self.bench_dir.iterdir() if p.name.startswith(".refspeed-")], [])
        # Part 2's start, measured the same way for its speedup.
        r = bench.reference_speed(self.config, 1, str(self.stub), no_confinement, None, lambda: True, "cpu",
                                  proc=str(self.base / "no-proc"), package=self.candidate)
        self.assertEqual((r["status"], r["start_sha256"]), ("measured", refcommon.tree_hash(self.candidate)))


class LeftoverTest(Tmp):
    def test_the_marker_and_a_process_under_the_round(self):
        proc = self.base / "proc"
        round_dir = self.bench_dir.parent
        me = os.getpid()
        for pid, ppid in ((me, 1), (123, 1), (456, 1), (789, 1)):
            (proc / str(pid)).mkdir(parents=True)
            (proc / str(pid) / "stat").write_text(f"{pid} (x) S {ppid} 0 0\n")
            (proc / str(pid) / "environ").write_bytes(b"PATH=/bin\0")
        (proc / "123" / "environ").write_bytes(b"PATH=/bin\0AOS_CH13_RUN=" + str(round_dir).encode() + b"\0")
        os.symlink(str(self.bench_dir.resolve()), proc / "456" / "cwd")
        os.symlink("/usr/bin/python3", proc / "789" / "exe")
        found = bench.leftovers(round_dir, self.bench_dir, str(proc))
        self.assertEqual(found, [(123, "AOS_CH13_RUN"), (456, "cwd")])

    def test_host(self):
        with mock.patch.object(os, "getloadavg", return_value=(9.5, 4.0, 2.0)):
            self.assertTrue(bench.host()["host_busy"])
        with mock.patch.object(os, "getloadavg", return_value=(0.5, 0.4, 0.2)):
            h = bench.host()
        if h["mem_available_bytes"] is not None:
            self.assertEqual(h["host_busy"], h["mem_available_bytes"] < bench.JOB_MEMORY_BYTES)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU")
class NodeRenderTest(Tmp):
    """The real children over the pipe on the CPU: the start package's prepare and frames, and a candidate's
    print kept off the pipe."""

    def test_the_pipe_with_the_start_and_a_chatty_candidate(self):
        import build
        import poses
        cand = self.base / "cand-src"
        (cand / "tetcand").mkdir(parents=True)
        start = (bench.START / "tetcand" / "__init__.py").read_text()
        for f in ("vectorized.py", "spec.py"):
            (cand / "tetcand" / f).write_text((bench.START / "tetcand" / f).read_text())
        (cand / "tetcand" / "__init__.py").write_text(start.replace(
            "def render(state: dict, camera: dict):\n",
            "def render(state: dict, camera: dict):\n    print('done 0 0000000000000000')\n"))
        rng = np.random.default_rng(1)
        cams = []
        for _ in range(bench.WARMUP + 3):
            cam = dict(poses.ring_pose(rng), width=64, height=64)
            cam["K"] = [[cam["K"][0][0] * 64 / 400, 0, 32.0], [0, cam["K"][1][1] * 64 / 400, 32.0], [0, 0, 1]]
            cams.append(cam)
        for src in (bench.START, cand):
            with self.subTest(candidate=src.name):
                b = self.base / f"build-{src.name}"
                self.assertTrue(build.build(src, b)["passed"])
                prep = self.base / f"prep-{src.name}"
                (prep / "artifact").mkdir(parents=True)
                run = childrun.prepare(sys.executable, {"build": str(b), "mesh": self.scenes[0]["mesh"],
                                                        "params": self.scenes[0]["model"], "device": "cpu",
                                                        "out": str(prep), "artifact": str(prep / "artifact")},
                                       [], prep, None, None, no_confinement, childrun.AGENT_PREPARE_SECONDS)
                self.assertEqual((run["error"], run["status"]), (None, 0), run.get("child_error") or run["stderr_tail"])
                out = self.base / f"frames-{src.name}"
                out.mkdir()
                r = childrun.frames(sys.executable, {"build": str(b), "artifact": str(prep / "artifact"),
                                                     "device": "cpu", "out": str(out), "poses": None},
                                    [], out, cams, None, None, no_confinement, 300.0, bench.WARMUP)
                self.assertEqual((r["error"], r["status"]), (None, 0), r["stderr_tail"])
                self.assertEqual(len(r["ms"]), 3)
                if src is cand:
                    self.assertIn("done 0 0000000000000000", (out / "stdout.txt").read_text())


if __name__ == "__main__":
    unittest.main()
