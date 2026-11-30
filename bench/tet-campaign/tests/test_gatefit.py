"""Tests for reference/gatefit.py, fitrun.py and scorechild.py's model checks. numpy only, but for
ScoreChildPoolTest: the real scorechild on the CPU with torch (the tet env), for its pool cap.

A stub stands in for the interpreter that runs tetloop.py and scorechild.py: it reads what it should do
from mode.json beside it (fitrun clears the child's environment), writes checkpoints and a real-format
model.npz, prints tetloop's summary, kills itself with a signal, or scores. The confinement is a stub;
the subreaper and the leftover check need Linux and /proc and are tested where they exist. The real fit
(torch) is test_tetloop's.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_gatefit.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import build  # noqa: E402
import fitrun  # noqa: E402
import gatefit  # noqa: E402
import scorechild  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None

STUB = f"""#!{sys.executable}
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, {str(CAMPAIGN / "reference")!r})
import numpy as np, scorechild, tetloop, tetmesh
here = Path(__file__).resolve().parent
mode = json.loads((here / "mode.json").read_text())["mode"]
script, args = Path(sys.argv[2]).name, sys.argv[3:]
if script == "scorechild.py":
    spec = json.loads(args[0])
    if mode == "refusemodel":
        (Path(spec["out"]) / "refused.json").write_text(json.dumps({{"reason": "density float64"}}))
        sys.exit(3)
    try:  # the real model check, recipe and all, as scorechild runs it
        scorechild.check_model(Path(spec["model"]), tetmesh.load(Path(spec["mesh"])), spec)
    except scorechild.Refused as e:
        (Path(spec["out"]) / "refused.json").write_text(json.dumps({{"reason": str(e)}}))
        sys.exit(3)
    psnr = 10.0 if mode == "badquality" else 30.0
    (Path(spec["out"]) / "scores.json").write_text(json.dumps({{"psnr": psnr, "ssim": 0.95, "views": 3,
                                                                 "psnr_per_view": [psnr] * 3}}))
    sys.exit(0)
opt = dict(zip(args[::2], args[1::2]))
out = Path(opt["--out"])
resuming = "--resume" in opt
seed = int(opt.get("--seed", 0))
every = tetloop.RECIPE["checkpoint_every"]
iterations = int(opt.get("--iterations", tetloop.RECIPE["iterations"]))

def checkpoints(upto):
    for it in range(every, upto + 1, every):
        p = out / f"checkpoint-{{it:06d}}.pt"
        if not p.exists():
            (out / "tmp").write_bytes(b"state %d" % it)
            os.replace(out / "tmp", p)
            time.sleep(0.15)

if mode == "crash":
    print("Traceback: CUDA error: an illegal memory access", file=sys.stderr)
    sys.exit(1)
if mode == "killed_early" or (mode == "killed_after_checkpoints" and not resuming):
    if mode == "killed_after_checkpoints":
        checkpoints(2 * every)
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "tampered_ckpt":
    (out / "checkpoint-002000.pt").write_bytes(b"x")
    time.sleep(0.2)
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "sleep":
    time.sleep(60)
checkpoints(iterations - every)
mesh = tetmesh.load(Path(opt["--mesh"]))
T = len(mesh.tets)
if mode != "nomodel":
    recipe = dict(tetloop.RECIPE, seed=seed, iterations=iterations)
    tetloop.save_model(out / "model.npz", {{"density": np.zeros(T), "sh": np.zeros((T, 4, 3))}},
                       {{"recipe": recipe, "iterations": iterations, "mesh_sha256": mesh.meta["sha256"]}})
conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
if mode == "alloc":
    conf = "garbage"
print(json.dumps({{"iterations": iterations, "resumed_from": int(opt["--resume"][-9:-3]) if resuming else 0,
                  "alloc_conf_at_start": conf, "alloc_conf_at_end": conf}}))
"""


def no_confinement(calls: list):
    def confine(read, out, gpu=None):
        calls.append({"read": [str(p) for p in read], "out": str(out), "gpu": gpu})
        return None
    return confine


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.stub = self.base / "stub" / "python"
        self.stub.parent.mkdir()
        self.stub.write_text(STUB)
        self.stub.chmod(0o755)
        self.mode("ok")

    def mode(self, m: str):
        (self.stub.parent / "mode.json").write_text(json.dumps({"mode": m}))

    def tearDown(self):
        for dirpath, _, _ in os.walk(self.base):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()


class ChildEnvTest(unittest.TestCase):
    def test_numpy_gives_no_huge_page_advice(self):
        # Every confined child (fitrun.run, childrun's prepare, frames and batch) imports numpy with its huge-page
        # advice off: numpy reads NUMPY_MADVISE_HUGEPAGE at import, and python -I does not clear it.
        env = fitrun.child_env(Path("/x"), "expandable_segments:True")
        self.assertEqual(env["NUMPY_MADVISE_HUGEPAGE"], "0")
        r = subprocess.run([sys.executable, "-I", "-c", "import numpy, os; print(os.environ['NUMPY_MADVISE_HUGEPAGE'])"],
                           env={**env, "PATH": os.environ.get("PATH", "/usr/bin:/bin")}, capture_output=True, text=True,
                           cwd=tempfile.gettempdir())
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "0"), r.stderr)


class ClassifyTest(unittest.TestCase):
    def test_parent_side_signals_only(self):
        base = {"status": 0, "signal": None, "killed_by_parent": None, "leftovers": [], "xid": [], "nvml": {}}
        cases = [
            ({}, "ok"),
            ({"nvml": {"foreign": [4242]}}, "infrastructure"),
            ({"status": 1, "xid": [79]}, "infrastructure"),
            ({"status": -9, "signal": 9}, "infrastructure"),
            ({"status": -9, "signal": 9, "killed_by_parent": "memcap"}, "refused"),
            ({"status": -9, "signal": 9, "killed_by_parent": "timeout"}, "refused"),
            ({"leftovers": [77]}, "refused"),
            ({"status": 1, "stderr_tail": "Traceback"}, "refused"),
        ]
        for extra, want in cases:
            with self.subTest(extra=extra):
                self.assertEqual(fitrun.classify(dict(base, **extra))[0], want)
        kind, why = fitrun.classify(dict(base, status=1), health=lambda: False)
        self.assertEqual(kind, "infrastructure")
        self.assertIn("node check failed", why)
        # What the child prints never makes it infrastructure.
        self.assertEqual(fitrun.classify(dict(base, status=1, stderr_tail="Xid 79 card busy"))[0], "refused")


class ResumableTest(Tmp):
    def seen(self, names_at: list) -> list:
        out = []
        for name, at in names_at:
            (self.base / name).write_bytes(name.encode())
            out.append({"name": name, "iteration": int(name[11:17]), "sha256": fitrun.file_sha256(self.base / name),
                        "size": len(name), "at": at})
        return out

    def test_the_rule(self):
        seen = self.seen([("checkpoint-000500.pt", 10.0), ("checkpoint-001000.pt", 20.0), ("checkpoint-001500.pt", 30.0)])
        self.assertEqual(fitrun.resumable(seen, self.base, 500)[0].name, "checkpoint-001500.pt")
        (self.base / "checkpoint-001500.pt").write_bytes(b"changed after it was hashed")
        self.assertEqual(fitrun.resumable(seen, self.base, 500)[0].name, "checkpoint-001000.pt")
        # 2000 without 500..1500 seen first: refused, as is one whose predecessors appeared after it.
        alone = self.seen([("checkpoint-002000.pt", 1.0)])
        self.assertIsNone(fitrun.resumable(alone, self.base, 500)[0])
        late = self.seen([("checkpoint-000500.pt", 9.0), ("checkpoint-001000.pt", 5.0)])
        self.assertEqual(fitrun.resumable(late, self.base, 500)[0].name, "checkpoint-000500.pt")
        self.assertIsNone(fitrun.resumable([], self.base, 500)[0])


class RunTest(Tmp):
    def test_timing_checkpoints_and_signals(self):
        out = self.base / "fit"
        out.mkdir()
        self.mode("killed_after_checkpoints")
        mesh = self.base / "m.npz"
        tetmesh.save(tetmesh.build(40, seed=1), mesh)
        argv = [str(self.stub), "-I", str(CAMPAIGN / "reference" / "tetloop.py"), "--out", str(out), "--mesh", str(mesh)]
        calls = []
        run = fitrun.run(argv, ["/r"], out, None, 30.0, None, no_confinement(calls), poll=0.05)
        self.assertEqual((run["status"], run["signal"], run["killed_by_parent"]), (-9, 9, None))
        self.assertEqual([c["iteration"] for c in run["checkpoints"]], [500, 1000])
        # Seen in order; under load both may first be seen by the same poll, so the times may be equal.
        self.assertLessEqual(run["checkpoints"][0]["at"], run["checkpoints"][1]["at"])
        self.assertGreater(run["seconds"], 0.2)
        self.assertEqual(calls, [{"read": ["/r"], "out": str(out), "gpu": None}])
        env_file = out / ".fit-0.stdout"
        self.assertTrue(env_file.exists())

    def test_the_time_limit(self):
        out = self.base / "fit"
        out.mkdir()
        self.mode("sleep")
        mesh = self.base / "m.npz"
        tetmesh.save(tetmesh.build(40, seed=1), mesh)
        run = fitrun.run([str(self.stub), "-I", "tetloop.py", "--out", str(out), "--mesh", str(mesh)], [], out, None,
                         1.0, None, no_confinement([]), poll=0.05)
        self.assertEqual(run["killed_by_parent"], "timeout")
        self.assertEqual(fitrun.classify(run)[0], "refused")

    @unittest.skipUnless(platform.system() == "Linux" and os.path.isdir("/proc"), "needs Linux's subreaper and /proc")
    def test_a_leftover_process_fails_the_fit(self):
        self.assertTrue(fitrun.subreaper())
        out = self.base / "fit"
        out.mkdir()
        script = self.base / "orphan.py"
        script.write_text("import os, subprocess, sys\nsubprocess.Popen(['setsid', 'sleep', '60'])\n")
        run = fitrun.run([sys.executable, "-I", str(script)], [], out, None, 30.0, None, no_confinement([]), poll=0.05)
        self.assertEqual(run["status"], 0)
        self.assertTrue(run["leftovers"])
        self.assertEqual(fitrun.classify(run)[0], "refused")


class ScoreChildTest(Tmp):
    def setUp(self):
        super().setUp()
        self.mesh = tetmesh.build(40, seed=2)
        self.T = len(self.mesh.tets)
        self.spec = {"recipe": tetloop.RECIPE, "mesh_sha256": self.mesh.meta["sha256"], "max_bytes": gatefit.model_bytes(self.T)}

    def model(self, name="m.npz", **kw) -> Path:
        path = self.base / name
        meta = {"format": tetloop.MODEL_FORMAT, "color": "tet", "recipe": tetloop.RECIPE, "mesh_sha256": self.mesh.meta["sha256"]}
        arrays = {"density": np.zeros(self.T, np.float32), "sh": np.zeros((self.T, 4, 3), np.float32)}
        arrays.update(kw.pop("arrays", {}))
        meta.update(kw.pop("meta", {}))
        np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
        return path

    def test_a_good_model_passes(self):
        scorechild.check_model(self.model(), self.mesh, self.spec)

    def test_refusals(self):
        cases = {
            "density float64": {"arrays": {"density": np.zeros(self.T)}},
            "sh float32 (": {"arrays": {"sh": np.zeros((self.T, 4, 4, 3), np.float32)}},
            "holds": {"arrays": {"extra": np.zeros(1)}},
            "not finite": {"arrays": {"density": np.full(self.T, np.nan, np.float32)}},
            "frozen recipe": {"meta": {"recipe": dict(tetloop.RECIPE, iterations=10)}},
            "color": {"meta": {"color": "corner"}},
        }
        for want, kw in cases.items():
            with self.subTest(want=want):
                with self.assertRaisesRegex(scorechild.Refused, want.split(" (")[0]):
                    scorechild.check_model(self.model(**kw), self.mesh, self.spec)
        with self.assertRaisesRegex(scorechild.Refused, "bytes"):
            scorechild.check_model(self.model(), self.mesh, dict(self.spec, max_bytes=100))
        pickled = self.base / "p.npz"
        np.savez(pickled, density=np.array([{"x": 1}], dtype=object), sh=np.zeros(1), meta=np.array("{}"))
        with self.assertRaises((ValueError, scorechild.Refused)):
            scorechild.check_model(pickled, self.mesh, self.spec)


    def test_score_passes_the_recipe_or_none_for_a_frozen_file(self):
        """gatefit.score hands the child the frozen recipe, the caller's, or with frozen_file (photobar) none."""
        tetmesh.save(self.mesh, self.base / "mesh.npz")
        model = self.model()
        specs = []

        def run(cmd, read, out, *a, **kw):
            specs.append(json.loads(cmd[-1]))
            (Path(out) / "scores.json").write_text(json.dumps({"psnr": 30.0}))
            return {"status": 0}
        with mock.patch.object(gatefit.fitrun, "run", run), \
                mock.patch.object(gatefit.fitrun, "classify", return_value=("ok", "")):
            for k, kw in enumerate(({}, {"recipe": {"x": 1}}, {"frozen_file": True})):
                work = self.base / f"w{k}"
                work.mkdir()
                got = gatefit.score(sys.executable, model, self.base / "mesh.npz", self.base, "test", None, work,
                                    "cpu", None, None, None, None, **kw)
                self.assertEqual(got["kind"], "ok")
        self.assertEqual([sp["recipe"] for sp in specs], [tetloop.RECIPE, {"x": 1}, None])

    def test_the_vertex_layout(self):
        """Decision 25's reference model: vertex_log_density [V] and vertex_sh [V, 4, 3], meta density and color
        "vertex"; with recipe null (photobar's: the freeze accepted the file by its sha256) the recipe is not
        compared, the mesh still is."""
        V = len(self.mesh.vertices)
        vertex = {"density": None, "sh": None, "vertex_log_density": np.zeros(V, np.float32),
                  "vertex_sh": np.zeros((V, 4, 3), np.float32)}

        made = []

        def model(arrays=None, meta=None):
            made.append(1)
            path = self.base / f"v{len(made)}.npz"
            m = {"format": tetloop.MODEL_FORMAT, "color": "vertex", "density": "vertex", "recipe": {"any": 1},
                 "mesh_sha256": self.mesh.meta["sha256"]}
            m.update(meta or {})
            a = {k: v for k, v in dict(vertex, **(arrays or {})).items() if v is not None}
            np.savez(path, meta=np.array(json.dumps(m)), **a)
            return path

        spec = dict(self.spec, recipe=None)
        scorechild.check_model(model(), self.mesh, spec)
        cases = {
            "frozen recipe": (model(), self.spec),
            "leaves [-30, 30]": (model(arrays={"vertex_log_density": np.full(V, 31.0, np.float32)}), spec),
            "vertex_log_density float32 (": (model(arrays={"vertex_log_density": np.zeros(V + 1, np.float32)}), spec),
            "vertex_sh float64": (model(arrays={"vertex_sh": np.zeros((V, 4, 3))}), spec),
            "density 'tet'": (model(meta={"density": "tet"}), spec),
            "color 'tet'": (model(meta={"color": "tet"}), spec),
            "holds": (model(arrays={"density": np.zeros(self.T, np.float32)}), spec),  # a mix
            "mesh": (model(meta={"mesh_sha256": "0" * 64}), spec),
        }
        for want, (path, sp) in cases.items():
            with self.subTest(want=want):
                with self.assertRaisesRegex(scorechild.Refused, want.split(" (")[0].replace("[", r"\[")):
                    scorechild.check_model(path, self.mesh, sp)


class CheckTest(Tmp):
    def setUp(self):
        super().setUp()
        self.frozen = self.base / "frozen"
        (self.frozen / "meshes").mkdir(parents=True)
        tetmesh.save(tetmesh.build(40, seed=3), self.frozen / "meshes" / "lego.npz")
        (self.frozen / "freeze.json").write_text(json.dumps({"quality": {"lego": {"psnr_min": 25.0, "ssim_min": 0.9}}}))
        cand = self.base / "cand-src"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text("")
        self.cand, self.build = cand, self.base / "cand-build"
        self.assertTrue(build.build(cand, self.build)["passed"])
        self.train, self.test = self.base / "train", self.base / "test"
        self.train.mkdir()
        self.test.mkdir()
        self.work = self.base / "work"
        self.work.mkdir()

    def run_check(self, mode="ok", quick=False, health=lambda: True) -> dict:
        self.mode(mode)
        self.calls = []
        with mock.patch.object(gatefit, "frozen_mesh", return_value=self.frozen / "meshes" / "lego.npz"), \
                mock.patch.object(fitrun, "POLL_SECONDS", 0.05):
            report = gatefit.check(self.cand, self.build, "lego", self.frozen, self.train, None if quick else self.test,
                                   quick, "cpu", no_confinement(self.calls), str(self.stub), health=health,
                                   workdir=self.work)
        self.assertEqual(list(self.work.iterdir()), [])
        json.dumps(report)
        return report

    def test_a_good_fit_passes_and_is_timed_by_the_parent(self):
        r = self.run_check()
        self.assertTrue(r["passed"], r.get("reason"))
        self.assertEqual((r["fit"]["resumed"], len(r["fit"]["children"]), r["infrastructure"]), (False, 1, None))
        self.assertGreater(r["fit"]["wall_seconds"], 0)
        self.assertTrue(r["quality"]["pass"])
        self.assertEqual(r["quality"]["psnr_min"], 25.0)
        fit_call, score_call = self.calls
        # The fit reads the build, the train split and the mesh file; never the test split.
        self.assertIn(str(self.build.resolve()), fit_call["read"])
        self.assertIn(str(self.train.resolve()), fit_call["read"])
        self.assertNotIn(str(self.test.resolve()), fit_call["read"])
        self.assertIn(str((self.frozen / "meshes" / "lego.npz").resolve()), fit_call["read"])
        self.assertNotIn(str(self.frozen.resolve()), fit_call["read"])
        # The score reads the test split and never the build.
        self.assertIn(str(self.test.resolve()), score_call["read"])
        self.assertNotIn(str(self.build.resolve()), score_call["read"])

    def test_an_infrastructure_kill_resumes_once_from_a_checkpoint(self):
        r = self.run_check("killed_after_checkpoints")
        self.assertTrue(r["passed"], r.get("reason"))
        self.assertEqual((r["fit"]["resumed"], r["fit"]["resumed_from"], len(r["fit"]["children"])), (True, 1000, 2))
        self.assertIn("signal 9", r["fit"]["first_failure"])
        self.assertAlmostEqual(r["fit"]["wall_seconds"], sum(c["seconds"] for c in r["fit"]["children"]), places=2)
        self.assertIn("--resume", r["fit"]["children"][1]["argv_tail"])

    def test_failures(self):
        cases = {"crash": "exit status 1", "alloc": "allocator", "nomodel": "no model.npz", "badquality": "quality: psnr",
                 "refusemodel": "the model: density float64"}
        for mode, want in cases.items():
            with self.subTest(mode=mode):
                r = self.run_check(mode)
                self.assertFalse(r["passed"])
                self.assertIn(want, r["reason"])
                self.assertIsNone(r["infrastructure"])
                self.assertFalse(r.get("fit", {}).get("resumed"))

    def test_infrastructure_without_a_resumable_checkpoint(self):
        for mode in ("killed_early", "tampered_ckpt"):
            with self.subTest(mode=mode):
                r = self.run_check(mode)
                self.assertFalse(r["passed"])
                self.assertIn("signal 9", r["infrastructure"])
                self.assertIn("no resume", r["infrastructure"])
        r = self.run_check("crash", health=lambda: False)
        self.assertIn("node check failed", r["infrastructure"])

    def test_quick(self):
        r = self.run_check(quick=True)
        self.assertTrue(r["passed"])
        self.assertNotIn("pass", r["quality"])
        self.assertEqual(r["quality"]["split"], "train")
        self.assertIn(str(gatefit.QUICK_ITERATIONS), r["fit"]["children"][0]["argv_tail"])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = gatefit.main(["--candidate", str(self.cand), "--build", str(self.build), "--scene", "lego", "--frozen",
                               str(self.frozen), "--train", str(self.train), "--quick", "--report", str(self.base / "r.json")])
        self.assertEqual(rc, 2)
        self.assertIn("full one", err.getvalue())


class FreezeTest(Tmp):
    def test_seeds_thresholds_and_medians(self):
        mesh = self.base / "lego.npz"
        tetmesh.save(tetmesh.build(40, seed=4), mesh)
        train, test, out = self.base / "train", self.base / "test", self.base / "freeze"
        train.mkdir()
        test.mkdir()
        with mock.patch.object(fitrun, "POLL_SECONDS", 0.05):
            record = gatefit.freeze("lego", mesh, train, test, out, [0, 1, 2], [0, 1], "cpu", no_confinement([]),
                                    str(self.stub), health=lambda: True, check_mesh=False,
                                    plan={"fits": [0, 1, 2], "short": [0, 1]})
        self.assertEqual([r["seed"] for r in record["fits"]], [0, 1, 2])
        self.assertEqual(len(record["short"]), 2)
        self.assertAlmostEqual(record["quality"]["psnr_min"], 30.0 - 0.2)  # sd 0: the 0.2 dB floor
        self.assertAlmostEqual(record["quality"]["ssim_min"], 0.95 - 0.01)
        self.assertEqual(record["fit_seconds"], statistics.median(r["wall_seconds"] for r in record["fits"]))
        self.assertIn("short_fit_seconds", record)
        self.assertTrue(all("--seed" in r["children"][0]["argv_tail"] and "tetref" in r["children"][0]["argv_tail"]
                            for r in record["fits"]))
        # A continuation skips the seeds already there.
        with mock.patch.object(fitrun, "POLL_SECONDS", 0.05), mock.patch.object(gatefit, "fit") as fit:
            again = gatefit.freeze("lego", mesh, train, test, out, [0, 1, 2], [0, 1], "cpu", no_confinement([]),
                                   str(self.stub), health=lambda: True, check_mesh=False)
        fit.assert_not_called()
        self.assertEqual(again["quality"], record["quality"])

    def setup_freeze(self):
        mesh = self.base / "lego.npz"
        tetmesh.save(tetmesh.build(40, seed=4), mesh)
        train, test = self.base / "train", self.base / "test"
        train.mkdir()
        test.mkdir()
        return mesh, train, test, self.base / "freeze"

    def freeze(self, seeds, short, plan=None, out=None):
        mesh, train, test, default = self.paths
        with mock.patch.object(fitrun, "POLL_SECONDS", 0.05):
            return gatefit.freeze("lego", mesh, train, test, out or default, seeds, short, "cpu", no_confinement([]),
                                  str(self.stub), health=lambda: True, check_mesh=False, plan=plan)

    def test_each_fit_is_scored_against_the_recipe_it_ran(self):
        # fit and score stubbed in-process: the fit writes the model tetloop --seed writes; the score child's
        # spec goes through scorechild's own check, which stays strict about the seed.
        mesh, train, test, out = self.setup_freeze()
        specs = []

        def fit(argv, read, fit_out, *a, **k):
            seed = int(argv[argv.index("--seed") + 1])
            m = tetmesh.load(mesh)
            tetloop.save_model(fit_out / "model.npz", {"density": np.zeros(len(m.tets)), "sh": np.zeros((len(m.tets), 4, 3))},
                               {"recipe": dict(tetloop.RECIPE, seed=seed), "iterations": tetloop.RECIPE["iterations"],
                                "mesh_sha256": m.meta["sha256"]})
            return {"kind": "ok", "reason": "", "wall_seconds": 10.0 + seed, "resumed": False, "runs": []}

        def run(argv, read, score_out, *a, **k):
            spec = json.loads(argv[-1])
            specs.append(spec)
            scorechild.check_model(Path(spec["model"]), tetmesh.load(Path(spec["mesh"])), spec)
            (score_out / "scores.json").write_text(json.dumps({"psnr": 30.0, "ssim": 0.95, "views": 3}))
            return {"status": 0, "signal": None, "killed_by_parent": None, "leftovers": [], "xid": [], "nvml": {}}

        with mock.patch.object(gatefit, "fit", side_effect=fit), mock.patch.object(gatefit.fitrun, "run", side_effect=run):
            record = gatefit.freeze("lego", mesh, train, test, out, [0, 1], [], "cpu", no_confinement([]), "python",
                                    health=lambda: True, check_mesh=False, plan={"fits": [0, 1], "short": []})
        self.assertEqual([s["recipe"]["seed"] for s in specs], [0, 1])
        self.assertEqual(specs[1]["recipe"], dict(tetloop.RECIPE, seed=1))
        self.assertEqual([r["seed"] for r in record["fits"]], [0, 1])
        self.assertNotIn("failed", record)
        # The gate's recipe, seed 0, is still refused for seed 1's model: the check was not loosened.
        m = self.base / "seed1.npz"
        fit(["--seed", "1"], [], self.base, None)
        os.replace(self.base / "model.npz", m)
        with self.assertRaisesRegex(scorechild.Refused, "frozen recipe"):
            scorechild.check_model(m, tetmesh.load(mesh), dict(specs[1], recipe=tetloop.RECIPE))

    def test_per_seed_calls_leave_no_quality_until_the_plan_is_in(self):
        self.paths = self.setup_freeze()
        out = self.paths[3]
        plan = {"fits": [0, 1, 2], "short": [0]}
        steps = [([0], [], plan), ([1], [], None), ([], [0], plan), ([2], [], None)]
        for i, (seeds, short, p) in enumerate(steps):
            record = self.freeze(seeds, short, p)
            on_disk = json.loads((out / "lego.json").read_text())
            self.assertEqual(on_disk["plan"], plan)
            last = i == len(steps) - 1
            for key in gatefit.QUALITY_FIELDS:
                with self.subTest(step=i, key=key):
                    self.assertEqual(key in record, last)
                    self.assertEqual(key in on_disk, last)
        self.assertEqual([r["seed"] for r in record["fits"]], [0, 1, 2])
        # A stale record's fields from a partial set are dropped by the next call that cannot complete it.
        stale = dict(on_disk, quality={"psnr_min": 1.0}, fits=on_disk["fits"][:1])
        (out / "lego.json").write_text(json.dumps(stale))
        with mock.patch.object(gatefit, "fit") as fit:
            again = self.freeze([], [], None)
        fit.assert_not_called()
        self.assertNotIn("quality", again)

    def test_the_plan(self):
        self.paths = self.setup_freeze()
        with self.assertRaisesRegex(ValueError, "no plan yet"):
            self.freeze([0], [])
        self.assertEqual(self.freeze([0], [], {"fits": [0, 1], "short": []})["plan"], {"fits": [0, 1], "short": []})
        with self.assertRaisesRegex(ValueError, "plans"):
            self.freeze([1], [], {"fits": [0, 1, 2], "short": []})
        with self.assertRaisesRegex(ValueError, r"fits seeds \[5\] are not in"):
            self.freeze([5], [])
        with self.assertRaisesRegex(ValueError, r"short seeds \[0\] are not in"):
            self.freeze([], [0])

    def test_a_failure_that_is_not_infrastructure_stops_the_call(self):
        self.paths = self.setup_freeze()
        out = self.paths[3]
        plan = {"fits": [0, 1], "short": []}
        for mode, words in (("refusemodel", "score refused"), ("crash", "fits seed 0: refused")):
            with self.subTest(mode=mode):
                self.mode(mode)
                where = out / mode
                with mock.patch.object(gatefit, "score", wraps=gatefit.score) as sc, \
                        self.assertRaisesRegex(gatefit.Failed, words):
                    self.freeze([0, 1], [], plan, out=where)
                record = json.loads((where / "lego.json").read_text())
                self.assertEqual(([f["seed"] for f in record["failed"]], record["fits"]), ([0], []))  # seed 1 never ran
                self.assertLessEqual(sc.call_count, 1)
                self.assertFalse(set(gatefit.QUALITY_FIELDS) & set(record))
        # Infrastructure (a signal from outside, no checkpoint to resume from) is recorded, and the call goes on.
        self.mode("killed_early")
        record = self.freeze([0, 1], [], plan, out=out / "infra")
        self.assertEqual([(f["seed"], f["kind"]) for f in record["failed"]], [(0, "infrastructure"), (1, "infrastructure")])
        # main: a Failed is exit 1, a wrong plan too.
        mesh, train, test, _ = self.paths
        args = ["--freeze", "--scene", "lego", "--mesh", str(mesh), "--train", str(train), "--test", str(test), "--out",
                str(out / "main"), "--device", "cpu", "--seeds", "0", "--plan-seeds", "0", "--plan-short="]
        for error in (gatefit.Failed("lego fits seed 0: score refused"), ValueError("not in the plan")):
            with self.subTest(error=error), mock.patch.object(gatefit, "freeze", side_effect=error), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(gatefit.main(args), 1)
                self.assertIn(str(error), err.getvalue())
        with mock.patch.object(gatefit, "freeze") as fz, contextlib.redirect_stdout(io.StringIO()):
            fz.return_value = {"scene": "lego"}
            self.assertEqual(gatefit.main(args), 0)
        self.assertEqual(fz.call_args.kwargs["plan"], {"fits": [0], "short": []})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            gatefit.main(args[:-1])  # --plan-seeds without --plan-short

    def test_the_frozen_mesh_only(self):
        mesh = self.base / "lego.npz"
        tetmesh.save(tetmesh.build(40, seed=4), mesh)
        with self.assertRaisesRegex(ValueError, "not the frozen lego mesh"):
            gatefit.freeze("lego", mesh, self.base, self.base, self.base / "f", [0], [], "cpu", no_confinement([]),
                           str(self.stub))
        # Since set r1 (2026-11-15) ship's and drums's entries hold their meshes: another mesh is refused.
        sizes = json.loads((CAMPAIGN / "reference" / "freeze-size.json").read_text())["scenes"]
        self.assertEqual({s: (sizes[s]["mesh_sha256"][:12], sizes[s]["tets"]) for s in ("ship", "drums")},
                         {"ship": ("9578deeb3e29", 1341206), "drums": ("6174deee3b34", 1337878)})
        with self.assertRaisesRegex(ValueError, "not the frozen ship mesh"):
            gatefit.freeze("ship", mesh, self.base, self.base, self.base / "f", [], [], "cpu", no_confinement([]),
                           str(self.stub), plan={"fits": [0], "short": []})
        # A null entry (how ship and drums began, decision 12) is filled by the first freeze fits' record.
        here = self.base / "here"
        here.mkdir()
        frozen_size = json.loads((CAMPAIGN / "reference" / "freeze-size.json").read_text())
        frozen_size["scenes"]["ship"] = {"mesh_sha256": None, "tets": None}
        (here / "freeze-size.json").write_text(json.dumps(frozen_size))
        with mock.patch.object(gatefit, "HERE", here):
            record = gatefit.freeze("ship", mesh, self.base, self.base, self.base / "f", [], [], "cpu",
                                    no_confinement([]), str(self.stub), plan={"fits": [0], "short": []})
            self.assertEqual(record["mesh_sha256"], tetmesh.load(mesh).meta["sha256"])
            other = self.base / "other.npz"
            tetmesh.save(tetmesh.build(40, seed=5), other)
            with self.assertRaisesRegex(ValueError, "was measured on mesh"):  # the record pins it from then on
                gatefit.freeze("ship", other, self.base, self.base, self.base / "f", [], [], "cpu",
                               no_confinement([]), str(self.stub), plan={"fits": [0], "short": []})

    def test_threshold_rule(self):
        t = gatefit.thresholds([{"psnr": p, "ssim": 0.9} for p in (30.0, 30.6, 29.4)])
        self.assertAlmostEqual(t["psnr_min"], 30.0 - 3 * 0.6)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU")
class ScoreChildPoolTest(Tmp):
    """scorechild.main in process on a tiny scene: torch's pool is capped before the reference renders, and the
    scores are those of the child with no cap at all (on the card the cap is the allocator's setting alone)."""

    def setUp(self):
        super().setUp()
        import math
        from PIL import Image
        self.mesh = tetmesh.build(40, seed=0, extent=1.5)
        mesh_path, scene, model = self.base / "mesh.npz", self.base / "scene", self.base / "model.npz"
        tetmesh.save(self.mesh, mesh_path)
        rng = np.random.default_rng(3)
        (scene / "test").mkdir(parents=True)
        frames = []
        for k in range(2):
            a, el = math.pi * k, 0.45
            pos = 4.0 * np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
            back = pos / np.linalg.norm(pos)
            right = np.cross([0.0, 0.0, 1.0], back)
            right /= np.linalg.norm(right)
            c2w = np.eye(4)
            c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, np.cross(back, right), back, pos
            Image.fromarray(rng.integers(0, 256, (16, 16, 4), dtype=np.uint8), "RGBA").save(scene / "test" / f"r_{k}.png")
            frames.append({"file_path": f"./test/r_{k}", "transform_matrix": c2w.tolist()})
        (scene / "transforms_test.json").write_text(json.dumps({"camera_angle_x": 0.69, "frames": frames}))
        recipe = dict(tetloop.RECIPE, size=16)
        T = len(self.mesh.tets)
        tetloop.save_model(model, {"density": rng.normal(0.5, 1.0, T), "sh": rng.normal(0.0, 0.5, (T, 4, 3))},
                           {"recipe": recipe, "mesh_sha256": self.mesh.meta["sha256"]})
        self.spec = {"model": str(model), "mesh": str(mesh_path), "scene_dir": str(scene), "split": "test",
                     "views": None, "device": "cpu", "recipe": recipe, "mesh_sha256": self.mesh.meta["sha256"],
                     "max_bytes": gatefit.model_bytes(T)}

    def score(self, name: str) -> bytes:
        out = self.base / name
        out.mkdir()
        self.assertEqual(scorechild.main([json.dumps(dict(self.spec, out=str(out)))]), 0)
        return (out / "scores.json").read_bytes()

    def test_the_pool_is_capped_and_the_scores_do_not_change(self):
        import renderchild
        events, cap_pool, evaluate = [], renderchild.cap_pool, tetloop.evaluate
        with mock.patch.object(renderchild, "cap_pool",
                               side_effect=lambda *a: events.append("cap") or cap_pool(*a)) as cap, \
                mock.patch.object(tetloop, "evaluate",
                                  side_effect=lambda *a, **k: events.append("evaluate") or evaluate(*a, **k)):
            capped = self.score("capped")
        self.assertEqual(events, ["cap", "evaluate"])  # set once, before the reference renders
        self.assertEqual(cap.call_args.args[1:], ("cpu", renderchild.POOL_MIB))
        with mock.patch.object(renderchild, "cap_pool", return_value=None) as none:
            plain = self.score("plain")
        none.assert_called_once()
        self.assertEqual(capped, plain)
        self.assertEqual(json.loads(capped)["views"], 2)


class CandidateRefusalsTest(unittest.TestCase):
    def test_tetloop_refuses_a_seed_for_a_candidate(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()) as err:
            rc = tetloop.main(["--scene-dir", d, "--mesh", str(Path(d) / "m.npz"), "--out", d, "--renderer", d,
                               "--seed", "3"])
        self.assertEqual(rc, 2)
        self.assertIn("--seed is for the reference", err.getvalue())


if __name__ == "__main__":
    unittest.main()
