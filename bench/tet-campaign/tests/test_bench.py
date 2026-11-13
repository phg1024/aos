"""Tests for reference/bench.py and renderchild.py's protocol. numpy only.

A stub stands in for the interpreter that runs tetloop.py and renderchild.py: short fits that sleep and
write a model, and a render child that speaks the pipe protocol (or misbehaves, as mode.json beside it
says). The confinement is a stub; the leftover scan reads a fake /proc. The real render child (torch) is
the node's: test_renderdiff's harness covers tetref, and NodeRenderTest here the pipe on the CPU.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_bench.py'
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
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

import archive  # noqa: E402
import bench  # noqa: E402
import fitrun  # noqa: E402
import gatefit  # noqa: E402
import recordcheck  # noqa: E402
import refcommon  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None

STUB = f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, {str(CAMPAIGN / "reference")!r})
import numpy as np, tetloop, tetmesh
here = Path(__file__).resolve().parent
mode = json.loads((here / "mode.json").read_text())["mode"]
script, args = Path(sys.argv[2]).name, sys.argv[3:]

def image(camera, reference):
    v = 0.5 + 0.1 * np.sin(camera["w2c"][0][3])
    if mode == "cheat" and not reference:
        v += 0.2  # fast only when benchmarked: a different image
    return np.full((camera["height"], camera["width"], 3), v, np.float64 if reference else np.float32)

if script == "renderchild.py":
    spec = json.loads(args[0])
    out, reference = Path(spec["out"]), spec["renderer"] == "tetref"
    if spec["poses"] is not None:
        for k, cam in enumerate(spec["poses"]):
            np.save(out / f"pose-{{k}}.npy", image(cam, reference))
        sys.exit(0)
    print("candidate chatter on stdout", flush=True) if mode == "chatty" else None
    sys.stdout.write("ready\\n"); sys.stdout.flush()
    images = {{}}
    for line in sys.stdin:
        r = json.loads(line)
        if r.get("end"):
            for i, im in images.items():
                np.save(out / f"pose-{{i}}.npy", im)
            sys.stdout.write("saved\\n"); sys.stdout.flush()
            sys.exit(0)
        images[r["i"]] = image(r["camera"], reference)
        time.sleep(0.002)
        nonce = "0" * 16 if mode == "fake_ack" else r["nonce"]
        sys.stdout.write(f"done {{r['i']}} {{nonce}}\\n"); sys.stdout.flush()
    sys.exit(1)
opt = dict(zip(args[::2], args[1::2]))
out = Path(opt["--out"])
reference = opt["--renderer"] == "tetref"
if mode == "crash" and not reference:
    print("Traceback: boom", file=sys.stderr)
    sys.exit(1)
time.sleep(0.3 if reference and mode == "slow_reference" else 0.05)
mesh = tetmesh.load(Path(opt["--mesh"]))
T = len(mesh.tets)
iterations = int(opt["--iterations"])
tetloop.save_model(out / "model.npz", {{"density": np.zeros(T), "sh": np.zeros((T, 4, 3))}},
                   {{"recipe": dict(tetloop.RECIPE, iterations=iterations), "iterations": iterations,
                     "mesh_sha256": mesh.meta["sha256"]}})
conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
print(json.dumps({{"alloc_conf_at_start": conf, "alloc_conf_at_end": conf}}))
"""

RING = {"psnr": 60.0, "max_abs": 1e-3, "bad_fraction": 1e-3}


def no_confinement(read, out, gpu=None):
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
        (self.frozen / "meshes").mkdir(parents=True)
        tetmesh.save(tetmesh.build(40, seed=5), self.frozen / "meshes" / "lego.npz")
        self.freeze({"fit_lego_seconds": 1000.0, "short_fit_lego_seconds": None, "render_ms": 250.0})
        (self.base / "visible" / "lego").mkdir(parents=True)
        self.config = {"round": 1, "candidate": str(self.candidate), "bench_dir": str(self.bench_dir),
                       "frozen": str(self.frozen), "visible": str(self.base / "visible"), "env": "/env", "gpu": None}

    def freeze(self, reference: dict):
        (self.frozen / "freeze.json").write_text(json.dumps({"reference": reference,
                                                             "renderdiff": {"tolerances": {"ring": RING}}}))

    def mode(self, m: str):
        (self.stub.parent / "mode.json").write_text(json.dumps({"mode": m}))

    def tearDown(self):
        for dirpath, _, _ in os.walk(self.base):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()

    def run_bench(self, mode="ok", short_seconds=None, round_no=1, drift=100.0) -> dict:
        """drift: the bound, wide by default (a stub's timing is not stable to 10 percent); the drift test
        sets the real one."""
        self.mode(mode)
        if short_seconds is not None:
            self.freeze({"fit_lego_seconds": 1000.0, "short_fit_lego_seconds": short_seconds, "render_ms": 250.0})
        with mock.patch.object(gatefit, "frozen_mesh", return_value=self.frozen / "meshes" / "lego.npz"), \
                mock.patch.object(fitrun, "POLL_SECONDS", 0.05), mock.patch.object(bench, "DRIFT", drift):
            record = bench.bench(self.config, round_no, str(self.stub), no_confinement, None, lambda: True, "cpu",
                                 proc=str(self.base / "no-proc"))
        self.assertEqual([p.name for p in self.bench_dir.iterdir() if p.name.startswith(".bench-")], [])
        json.dumps(record)
        return record



class BenchTest(Tmp):
    def test_a_measured_record(self):
        r = self.run_bench(short_seconds=1.0)
        self.assertEqual((r["status"], r["infrastructure"], r["reason"]), ("measured", None, None))
        self.assertEqual(r["candidate_sha256"], refcommon.tree_hash(self.candidate))
        self.assertEqual(refcommon.tree_hash(self.bench_dir / r["archived"]), r["candidate_sha256"])
        self.assertEqual(len(r["fit"]["seconds"]), bench.K)
        self.assertEqual((len(r["render"]["ms"]), len(r["render"]["warmup_ms"])), (bench.POSES, bench.WARMUP))
        self.assertEqual(len(r["spot_check"]), bench.SPOT)
        self.assertTrue(all(bench.WARMUP <= s["pose"] < bench.WARMUP + bench.POSES for s in r["spot_check"]))
        self.assertAlmostEqual(r["speedup_fit"], r["frozen"]["short_fit_lego_seconds"] / r["fit"]["median"])
        self.assertAlmostEqual(r["speedup_render"], 250.0 / r["render"]["median"])
        self.assertEqual(r["frozen"]["freeze_sha256"],
                         hashlib.sha256((self.frozen / "freeze.json").read_bytes()).hexdigest())
        self.assertIn("host_busy", r["host"])
        # recordcheck ties it to the gate's archive of the same candidate.
        (self.bench_dir / "record.json").write_bytes(refcommon.report_bytes(r))
        a = archive.archive(self.candidate, self.bench_dir, self.base / "gate-archive", 1, [str(self.candidate)], [])
        self.assertTrue(a["passed"], a)
        rc = recordcheck.check(self.bench_dir / "record.json", self.base / "gate-archive", 1)
        self.assertTrue(rc["passed"], rc["failures"])

    def test_drift_is_infrastructure_and_gives_no_speedups(self):
        r = self.run_bench(short_seconds=100.0, drift=bench.DRIFT)
        self.assertEqual(r["status"], "measured")
        self.assertRegex(r["infrastructure"], r"^drift: the reference's short fit -\d")
        self.assertEqual((r["speedup_fit"], r["speedup_render"]), (None, None))
        self.assertEqual(len(r["fit"]["seconds"]), bench.K)  # still measured, for the record

    def test_refusals(self):
        cases = {"cheat": "render differs from the reference under bench", "fake_ack": "is not the child's",
                 "crash": "candidate fit 0: exit status 1"}
        for mode, want in cases.items():
            with self.subTest(mode=mode):
                r = self.run_bench(mode, short_seconds=1.0)
                self.assertEqual(r["status"], "refused")
                self.assertIn(want, r["reason"])
                self.assertIsNone(r["infrastructure"])
                for d in self.bench_dir.glob("archived*"):
                    os.chmod(d, 0o755)

    def test_a_chatty_render_child_cannot_fake_an_answer(self):
        # Its stray line is not "ready": the real renderchild moves fd 1 aside; here the protocol refuses it.
        r = self.run_bench("chatty", short_seconds=1.0)
        self.assertEqual(r["status"], "refused")
        self.assertIn("did not set up", r["reason"])

    def test_the_budget_fits_the_benchmarkers_run(self):
        sys.path.insert(0, str(CAMPAIGN / "campaign"))
        import make_workflow
        self.assertLess(bench.BUDGET_SECONDS + 60, make_workflow.BENCH_RUN_SECONDS)

    def test_a_record_is_written_within_the_budget(self):
        with mock.patch.object(bench, "BUDGET_SECONDS", 0.5):
            r = self.run_bench(short_seconds=1.0)
        self.assertEqual(r["status"], "refused")
        self.assertIn("out of time", r["reason"])

    def test_the_round_and_the_config(self):
        r = self.run_bench(round_no=2, short_seconds=1.0)
        self.assertEqual(r["status"], "refused")
        self.assertIn("for round 1, not 2", r["infrastructure"])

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
    """The real renderchild over the pipe with tetref on the CPU, and a candidate's print kept off the pipe."""

    def test_the_pipe_with_the_reference_and_a_chatty_candidate(self):
        import gradcheck
        import renderdiff
        mesh = self.frozen / "meshes" / "lego.npz"
        m = tetmesh.load(mesh)
        p = gradcheck.sample_params(np.random.default_rng(0), m.vertices, m.tets)
        params = self.base / "params.npz"
        np.savez(params, density=p["density"].astype(np.float32), sh=p["sh"].astype(np.float32))
        rng = np.random.default_rng(1)
        poses = [dict(renderdiff.ring_pose(rng), width=64, height=64) for _ in range(bench.WARMUP + 4)]
        for cam in poses:
            cam["K"] = [[cam["K"][0][0] * 64 / 400, 0, 32.0], [0, cam["K"][1][1] * 64 / 400, 32.0], [0, 0, 1]]
        cand = self.base / "cand-src"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text(
            "import tetref\nprepare = tetref.prepare\ndef render(mesh, params, camera):\n"
            "    print('done 0 0000000000000000')\n    return tetref.render(mesh, params, camera)\n")
        import build
        self.assertTrue(build.build(cand, self.base / "cand-build")["passed"])
        for renderer in ("tetref", str(self.base / "cand-build")):
            with self.subTest(renderer=renderer):
                out = self.base / f"out-{len(list(self.base.glob('out-*')))}"
                out.mkdir()
                spec = {"renderer": renderer, "mesh": str(mesh), "params": str(params), "device": "cpu",
                        "dtype": "float32", "out": str(out), "poses": None}
                r = bench.render_speed(sys.executable, spec, [], out, poses, None, None, no_confinement, 300.0)
                self.assertEqual((r["error"], r["status"]), (None, 0), r["stderr_tail"])
                self.assertEqual(len(r["ms"]), 4)
                self.assertTrue((out / f"pose-{bench.WARMUP}.npy").exists())
                if renderer != "tetref":
                    self.assertIn("done 0 0000000000000000", (out / "stdout.txt").read_text())


if __name__ == "__main__":
    unittest.main()
