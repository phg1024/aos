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


# A trainer that holds on after SIGTERM: it keeps stepping for TERM_GRACE seconds (forever with -1), then exits.
STUBBORN = r'''
import json, os, signal, sys, time
grace = float(sys.argv[1])
d = os.environ["TRAINRUN_DIR"]
until = [None]
def term(*_):
    until[0] = time.monotonic() + (1e9 if grace < 0 else grace)
signal.signal(signal.SIGTERM, term)
s = 0
while until[0] is None or time.monotonic() < until[0]:
    s += 1
    with open(os.path.join(d, "metrics.jsonl"), "a") as f:
        f.write(json.dumps({"step": s, "loss": 1.0 / s}) + "\n")
    time.sleep(0.02)
sys.exit(143)
'''


class CardOfTheRun:
    """NVML as p6 saw it: the run's trainer is on the card while it lives and for `linger` seconds after it exits
    (its CUDA context tearing down). The trainer's pid is read from trainrun.pid."""

    def __init__(self, run_dir, linger):
        self.pid_file, self.linger, self.gone_at, self.pid = os.path.join(run_dir, "trainrun.pid"), linger, None, None

    def card(self, uuid):
        return uuid

    def processes(self, card):
        if self.pid is None:
            if not os.path.exists(self.pid_file):
                return []
            with open(self.pid_file) as f:
                self.pid = json.load(f)["pid"]
        try:
            os.kill(self.pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        if not alive and self.gone_at is None:
            self.gone_at = time.monotonic()
        if alive or time.monotonic() - self.gone_at < self.linger:
            return [(self.pid, 50 << 20)]
        return []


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
        self.assertEqual((rec["exit_code"], rec["seconds"]), (None, 0.0), "a spent budget starts nothing")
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

    def test_a_run_stopped_at_the_budget_is_its_own_on_the_card(self):
        """p6's a-underreport: trainrun stopped its trainer at the budget, then found that trainer, still tearing
        down its CUDA context, on the card: card_busy instead of budget, and the next run refused. Now the run
        waits for its group to exit and for the card to drop it; its own processes are never foreign; its
        seconds, teardown included, are booked; and the next run finds the card free."""
        stubborn = os.path.join(self.dir, "stubborn.py")
        with open(stubborn, "w") as f:
            f.write(STUBBORN)
        budget = os.path.join(self.dir, "budget.jsonl")
        for grace, kill_after, code in ((1.0, "5", 143), (-1, "1.5", -signal.SIGKILL)):
            with self.subTest(grace=grace):
                if os.path.exists(self.run_dir):
                    shutil.rmtree(self.run_dir)
                open(budget, "w").close()
                nvml = CardOfTheRun(self.run_dir, linger=1.0)
                argv = ["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "60",
                        "--poll", "0.05", "--kill-after", kill_after, "--budget-file", budget, "--budget-seconds",
                        "0.8", "--", sys.executable, stubborn, str(grace)]
                rc = trainrun.run(argv, memcap=memcap(nvml))
                with open(os.path.join(self.run_dir, "exit.json")) as f:
                    rec = json.load(f)
                self.assertEqual((rc, rec["status"], rec["exit_code"]), (8, "budget", code), rec)
                self.assertEqual((rec["foreign_after"], rec["memcap"]["foreign"]), ([], []))
                self.assertEqual(rec["teardown"]["group_exited"], True)
                self.assertEqual(rec["teardown"]["off_card"], True)
                self.assertGreaterEqual(rec["teardown"]["off_card_wait_s"], 0.8, "it waited for the card")
                held = 1.0 if grace > 0 else float(kill_after)
                self.assertGreater(rec["seconds"], 0.8 + held + 0.8, "the run's wall on the card, teardown included")
                self.assertAlmostEqual(trainrun.spent(budget), rec["seconds"], places=2)
                self.assertEqual(nvml.processes("GPU-x"), [], "off the card when trainrun returns")
                # The next run finds the card free.
                nxt = os.path.join(self.dir, "next")
                rc = trainrun.run(["--run-dir", nxt, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "20",
                                   "--poll", "0.05", "--", sys.executable, self.script, "1", "0", "0", "0", "0"],
                                  memcap=memcap(nvml))
                with open(os.path.join(nxt, "exit.json")) as f:
                    self.assertEqual((rc, json.load(f)["foreign_before"]), (0, []))
                shutil.rmtree(nxt)

    def test_the_card(self):
        rc, rec = self.go([1, 0, 0, 0, 0], nvml=FakeNvml([[(999999, 1 << 20)]]))
        self.assertEqual((rc, rec["status"]), (3, "card_busy"))
        own = set(range(1, 1 << 22))
        rc, rec = self.go([1, 0, 0, 0, 30], nvml=FakeNvml([[], [(os.getpid(), 200 << 20)]]), own=own)
        self.assertEqual((rc, rec["status"]), (4, "memcap"))

    def test_a_run_aos_kept_off_the_card_names_the_lease(self):
        """p7: arm B's trainer ran without its lease. aos now runs such a command without the card and says why in
        AOS_GPU_WITHHELD: trainrun starts nothing and gives that reason, under status no_lease."""
        why = "no live lease on gpu:GPU-x: this process holds none; for a run on the card, acquire_lease it first"
        os.environ[trainrun.WITHHELD] = why
        try:
            rc, rec = self.go([2, 0, 0, 0, 0])
        finally:
            del os.environ[trainrun.WITHHELD]
        self.assertEqual((rc, rec["status"], rec["exit_code"], rec["seconds"]), (10, "no_lease", None, 0.0))
        self.assertEqual(rec["reason"], "aos ran this without the card: " + why)
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "metrics.jsonl")), "nothing ran")
        confine_go = os.path.join(trainrun.HERE, "..", "..", "..", "internal", "tools", "confine.go")
        if os.path.exists(confine_go):  # the node's sync ships no Go source
            with open(confine_go) as f:
                self.assertIn(f'const GPUWithheldEnv = "{trainrun.WITHHELD}"', f.read())

    def test_usage(self):
        rc = trainrun.run(["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "5",
                           "--budget-file", "x", "--", "true"], memcap=memcap(FakeNvml([[]])))
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
