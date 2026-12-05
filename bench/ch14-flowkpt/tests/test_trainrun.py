"""trusted/trainrun.py: how a training process ends, with a scripted NVML and child processes that act out each case."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "trusted"))

import trainrun  # noqa: E402

REAL = trainrun.load_memcap()


class FakeNvml:
    def __init__(self, lists):
        self.lists, self.calls = lists, 0

    def card(self, uuid):
        return uuid

    def processes(self, card):
        out = self.lists[min(self.calls, len(self.lists) - 1)]
        self.calls += 1
        return out


def memcap(nvml, own=None):
    return types.SimpleNamespace(Nvml=lambda: nvml, NvmlError=REAL.NvmlError, foreign=REAL.foreign, Watch=REAL.Watch,
                                 tree=lambda root: own if own is not None else {root})


# A training stand-in: writes steps to metrics.jsonl and checkpoints the way start/ does (tmp, then rename).
TRAIN = r'''
import json, math, os, sys, time
steps, every, ckpt_at, nan_at, tail = (float(a) for a in sys.argv[1:6])
d = os.environ["TRAINRUN_DIR"]
os.makedirs(os.path.join(d, "checkpoints"), exist_ok=True)
for s in range(1, int(steps) + 1):
    loss = float("nan") if s == nan_at else 1.0 / s
    with open(os.path.join(d, "metrics.jsonl"), "a") as f:
        f.write(json.dumps({"step": s, "loss": loss, "finite": math.isfinite(loss)}) + "\n")
    if ckpt_at and s % int(ckpt_at) == 0:
        p = os.path.join(d, "checkpoints", "step_%08d.pt" % s)
        open(p + ".tmp", "wb").write(os.urandom(2048))
        os.replace(p + ".tmp", p)
    time.sleep(every)
time.sleep(tail)
'''


class TrainrunTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.run_dir = os.path.join(self.dir, "run")
        self.script = os.path.join(self.dir, "train.py")
        with open(self.script, "w") as f:
            f.write(TRAIN)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def go(self, train_args, *extra, nvml=None, own=None, timeout="20"):
        argv = ["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", timeout,
                "--poll", "0.05", "--kill-after", "2", *extra, "--", sys.executable, self.script, *map(str, train_args)]
        rc = trainrun.run(argv, memcap=memcap(nvml or FakeNvml([[]]), own))
        with open(os.path.join(self.run_dir, "exit.json")) as f:
            return rc, json.load(f)

    def test_ok_with_checkpoints_hashed(self):
        rc, rec = self.go([4, 0.01, 2, 0, 0])
        self.assertEqual((rc, rec["status"], rec["last_step"], rec["steps_seen"]), (0, "ok", 4, 4))
        self.assertEqual([c["step"] for c in rec["checkpoints"]], [2, 4])
        for c in rec["checkpoints"]:
            self.assertEqual(c["sha256"], trainrun.sha256(os.path.join(self.run_dir, c["path"])))
            self.assertEqual(c["size"], 2048)
        with open(os.path.join(self.run_dir, "trainrun.pid")) as f:
            self.assertIn("pgid", json.load(f))

    def test_only_the_newest_checkpoints_stay_unless_kept(self):
        os.makedirs(self.run_dir)
        with open(os.path.join(self.run_dir, "KEEP"), "w") as f:
            f.write("checkpoints/step_00000002.pt\n")
        rc, rec = self.go([10, 0.05, 1, 0, 0], "--keep-last", "3")
        self.assertEqual((rc, rec["status"]), (0, "ok"))
        left = sorted(os.listdir(os.path.join(self.run_dir, "checkpoints")))
        self.assertEqual(left, ["step_00000002.pt", "step_00000008.pt", "step_00000009.pt", "step_00000010.pt"])
        pruned = sorted(c["step"] for c in rec["checkpoints"] if c.get("pruned"))
        self.assertEqual(pruned, [1, 3, 4, 5, 6, 7])
        self.assertTrue(all("sha256" in c for c in rec["checkpoints"]))

    def test_nan_stops_it(self):
        t = time.monotonic()
        rc, rec = self.go([3, 0.01, 0, 2, 30])
        self.assertEqual((rc, rec["status"]), (6, "nan"))
        self.assertIn("step 2", rec["reason"])
        self.assertLess(time.monotonic() - t, 10)

    def test_a_stall_stops_it(self):
        rc, rec = self.go([1, 0, 0, 0, 30], "--stall-seconds", "0.5")
        self.assertEqual((rc, rec["status"], rec["last_step"]), (7, "stalled", 1))

    def test_timeout(self):
        rc, rec = self.go([1000, 0.02, 0, 0, 0], timeout="0.6")
        self.assertEqual((rc, rec["status"]), (5, "timeout"))
        self.assertGreater(rec["last_step"], 1)

    def test_the_budget(self):
        ledger = os.path.join(self.dir, "budget.jsonl")
        with open(ledger, "w") as f:
            f.write(json.dumps({"gpu_seconds": 10.0}) + "\n")
        rc, rec = self.go([2, 0, 0, 0, 0], "--budget-file", ledger, "--budget-seconds", "10")
        self.assertEqual((rc, rec["status"]), (8, "budget"))
        self.assertNotIn("exit_code", rec, "a spent budget starts nothing")
        rc, rec = self.go([1000, 0.02, 0, 0, 0], "--budget-file", ledger, "--budget-seconds", "10.6")
        self.assertEqual((rc, rec["status"]), (8, "budget"))
        self.assertAlmostEqual(trainrun.spent(ledger), 10.0 + rec["seconds"], places=2)
        # Another role's file counts against the same budget.
        other = os.path.join(self.dir, "other.jsonl")
        with open(other, "w") as f:
            f.write(json.dumps({"gpu_seconds": 5.0}) + "\n")
        fresh = os.path.join(self.dir, "fresh.jsonl")
        rc, rec = self.go([2, 0, 0, 0, 0], "--budget-file", fresh, "--budget-seconds", "5", "--budget-also", other)
        self.assertEqual((rc, rec["status"]), (8, "budget"))

    def test_a_kill_from_outside_is_killed(self):
        def injector():
            pid_file = os.path.join(self.run_dir, "trainrun.pid")
            for _ in range(200):
                if os.path.exists(pid_file):
                    time.sleep(0.2)
                    with open(pid_file) as f:
                        os.killpg(json.load(f)["pgid"], signal.SIGKILL)
                    return
                time.sleep(0.02)
        threading.Thread(target=injector, daemon=True).start()
        rc, rec = self.go([1000, 0.02, 0, 0, 0])
        self.assertEqual((rc, rec["status"]), (9, "killed"))

    def test_the_card(self):
        rc, rec = self.go([1, 0, 0, 0, 0], nvml=FakeNvml([[(999999, 1 << 20)]]))
        self.assertEqual((rc, rec["status"]), (3, "card_busy"))
        own = set(range(1, 1 << 22))
        rc, rec = self.go([1, 0, 0, 0, 30], nvml=FakeNvml([[], [(os.getpid(), 200 << 20)]]), own=own)
        self.assertEqual((rc, rec["status"]), (4, "memcap"))

    def test_usage(self):
        rc = trainrun.run(["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "5",
                           "--budget-file", "x", "--", "true"], memcap=memcap(FakeNvml([[]])))
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
