"""start/'s documented commands, each run once from a copy of start/ in another directory, under -I.

Arm B's live smoke: the evaluator copied evaluate.py's docstring, `python -I -B -m flowkpt.evaluate` with
PYTHONPATH set to the candidate, and it failed three times with ModuleNotFoundError: -I leaves PYTHONPATH and
the current directory off sys.path. Every command start documents is now a script beside the package that puts
its own directory on the path (train.py, predict.py, evaluate.py, splits.py, frames.py, cache.py). Here each one
runs as `python -I -B <copy>/<script>.py ...` from an unrelated directory, with nothing else on the path.

On the Mac, where the test env lacks cv2 and hydra, a script runs under a small boot that installs tests/fakes.py
first and then runs the script as __main__ (runpy), the tests directory gone from sys.path again: the script still
finds flowkpt only through its own directory. train.py needs the real hydra, so it runs only where hydra is
installed (the node's suite). CPU only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import start_fixture as fx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(fx.START), "hidden"))

import testsets  # noqa: E402
from flowkpt import splits, train  # noqa: E402

BOOT = ("import runpy, sys; sys.path.insert(0, sys.argv[1]); import fakes; fakes.install(); sys.path.pop(0); "
        "sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')")
DOCUMENTED = ("train.py", "predict.py", "evaluate.py", "splits.py", "frames.py", "cache.py")


def hydra_is_real() -> bool:
    import hydra
    return hasattr(hydra, "__file__")


class StartCommandsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.copy = os.path.join(cls.dir, "elsewhere", "candidate")
        shutil.copytree(fx.START, cls.copy, ignore=shutil.ignore_patterns("__pycache__", "runs"))
        cls.cwd = os.path.join(cls.dir, "cwd")
        os.makedirs(cls.cwd)
        cls.w, cls.vw = fx.make(cls.dir)
        fx.build_manifests(cls.dir, cls.w, cls.vw)
        cls.ck = train.run(fx.config(cls.dir, cls.w, cls.vw, train={"max_steps": 2, "eval_interval_steps": 100}))["checkpoint"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def run_script(self, script: str, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
        path = os.path.join(self.copy, script)
        if script == "train.py":
            command = [sys.executable, "-I", "-B", path, *args]
        else:
            command = [sys.executable, "-I", "-B", "-c", BOOT, HERE, path, *args]
        proc = subprocess.run(command, cwd=self.cwd, env={**os.environ, **(env or {})}, capture_output=True,
                              text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, f"{script}: {proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
        return proc

    def test_every_documented_command_is_a_script_here(self):
        for name in DOCUMENTED:
            self.assertTrue(os.path.isfile(os.path.join(fx.START, name)), name)
        for dirpath, _, names in os.walk(fx.START):
            for n in names:
                if n.endswith((".py", ".md")):
                    with open(os.path.join(dirpath, n)) as f:  # a command line, not a sentence saying it fails
                        self.assertNotRegex(f.read(), r"(?m)^\s*python3?\b.*-m flowkpt", os.path.join(dirpath, n))

    def test_splits(self):
        out = os.path.join(self.dir, "split-out")
        self.run_script("splits.py", "--data-300w", self.w, "--data-300vw", self.vw, "--vw-readme", fx.readme(self.dir),
                        "--out", out, "--test-out", os.path.join(self.dir, "split-hidden", "test.json"),
                        "--allow-missing-videos", "--val-fraction", "0.2", "--val-videos", "1")
        self.assertEqual(sorted(os.listdir(out)), ["summary.json", "train.json", "val.json"])

    def test_frames(self):
        out = os.path.join(self.dir, "frames-out")
        proc = self.run_script("frames.py", "--manifest", os.path.join(self.dir, "manifests", "train.json"),
                               "--manifest", os.path.join(self.dir, "manifests", "val.json"), "--data-300vw", self.vw,
                               "--out", out, "--format", "png")
        self.assertEqual(json.loads(proc.stdout.strip().splitlines()[-1])["missing"], {})
        self.assertTrue(os.path.exists(os.path.join(out, "FRAMES.json")))

    def test_evaluate(self):
        out = os.path.join(self.dir, "scores.json")
        test = os.path.join(self.dir, "hidden", "test.json")
        self.run_script("evaluate.py", "--checkpoint", self.ck, "--manifest", test, "--out", out, "--device", "cpu",
                        "--data-300w", self.w, "--data-300vw", self.vw, "--workers", "0")
        with open(out) as f:
            self.assertEqual(json.load(f)["n"], len(splits.load(test)["items"]))

    def test_cache(self):
        out = os.path.join(self.dir, "cache-out")
        val = os.path.join(self.dir, "manifests", "val.json")
        self.run_script("cache.py", "--manifest", val, "--out", out, "--device", "cpu", "--workers", "0",
                        env={"AOS_CH14_DINO": "stub", "DATA_300W": self.w, "DATA_300VW": self.vw})
        self.assertTrue(os.path.isdir(os.path.join(out, splits.load(val)["sha256"][:16], "eval")))

    def test_predict(self):
        gate_m, _ = testsets.select(splits.load(os.path.join(self.dir, "hidden", "test.json")))
        inputs, labels = os.path.join(self.dir, "in"), os.path.join(self.dir, "labels")
        testsets.build_inputs(gate_m, self.w, self.vw, inputs, labels, image_size=56)
        out = os.path.join(self.dir, "pred")
        os.makedirs(out)
        self.run_script("predict.py", "--checkpoint", self.ck, "--inputs", inputs, "--out", out, "--device", "cpu")
        want = sorted(n[:-len(".keys.json")] + ".npy" for n in os.listdir(inputs) if n.endswith(".keys.json"))
        self.assertTrue(want)
        self.assertEqual(sorted(os.listdir(out)), want)

    def test_train(self):
        if not hydra_is_real():
            self.skipTest("train.py's command line needs hydra, which this env lacks (the node's suite runs it)")
        run = os.path.join(self.dir, "train-run")
        self.run_script("train.py", f"run_dir={run}", f"hydra.run.dir={run}/hydra", f"paths.data_300w={self.w}",
                        f"paths.data_300vw={self.vw}", f"paths.manifests={self.dir}/manifests", "paths.dino=stub",
                        "data.frames=false", "data.workers=0", "data.image_size=56", "device=cpu", "train.batch_size=4",
                        "train.max_steps=2", "train.eval_interval_steps=2", "train.precision=fp32", "eval.precision=fp32")
        self.assertTrue(os.path.exists(os.path.join(run, "metrics.jsonl")))


if __name__ == "__main__":
    unittest.main()
