"""trusted/trainrun.py: how a training process ends, with a scripted NVML and child processes that act out each case."""

from __future__ import annotations

import contextlib
import io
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
            self.assertEqual(sorted(json.load(f)), ["pid", "trainrun_pid"])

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
        self.assertEqual(rec["budget_also_missing"], [])
        rc, rec = self.go([2, 0, 0, 0, 0], "--budget-file", fresh, "--budget-seconds", "6", "--budget-also", other)
        self.assertEqual((rc, rec["status"], rec["last_step"]), (0, "ok", 2))
        self.assertAlmostEqual(trainrun.spent(fresh), rec["seconds"], places=2)

    def refused_before_launch(self, nvml, *extra):
        """A usage refusal over the budget files: nothing ran and the card was never asked about."""
        rc, rec = self.go([2, 0, 0, 0, 0], *extra, nvml=nvml)
        self.assertEqual((rc, rec["status"], rec["exit_code"], rec["seconds"]), (2, "usage", None, 0.0), rec)
        self.assertEqual(nvml.calls, 0, "nothing touched the card")
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "metrics.jsonl")), "nothing ran")
        self.assertFalse(os.path.exists(os.path.join(self.run_dir, "trainrun.pid")))
        return rec

    def test_an_unwritable_budget_file_is_refused_before_launch(self):
        """smoke-b2: arm B's evaluator passed the trainer's budget file, read-only in its sandbox. trainrun opened
        it only after the run: 2.5 min on the card, then a PermissionError, no budget record and no exit.json.
        Now the file is opened before anything starts."""
        if os.geteuid() == 0:
            self.skipTest("root writes a read-only file")
        theirs = os.path.join(self.dir, "budget", "gpu.jsonl")
        os.makedirs(os.path.dirname(theirs))
        with open(theirs, "w") as f:
            f.write(json.dumps({"gpu_seconds": 1.0}) + "\n")
        os.chmod(theirs, 0o444)
        mine = os.path.join(self.dir, "budget-eval", "gpu.jsonl")
        rec = self.refused_before_launch(FakeNvml([[]]), "--budget-file", theirs, "--budget-seconds", "600",
                                         "--budget-also", mine)
        self.assertTrue(rec["reason"].startswith(f"{theirs}: cannot write the budget file ("), rec["reason"])
        with open(theirs) as f:
            self.assertEqual(f.read(), json.dumps({"gpu_seconds": 1.0}) + "\n", "untouched")
        for not_a_file in (os.path.join(self.dir, "budget"), os.devnull):
            with self.subTest(budget_file=not_a_file):
                shutil.rmtree(self.run_dir)
                rec = self.refused_before_launch(FakeNvml([[]]), "--budget-file", not_a_file, "--budget-seconds", "600")
                self.assertTrue(rec["reason"].startswith(f"{not_a_file}: "), rec["reason"])

    def test_a_budget_also_that_does_not_exist_yet_is_fine(self):
        mine = os.path.join(self.dir, "mine.jsonl")
        absent = os.path.join(self.dir, "budget-eval", "gpu.jsonl")
        rc, rec = self.go([2, 0, 0, 0, 0], "--budget-file", mine, "--budget-seconds", "600", "--budget-also", absent)
        self.assertEqual((rc, rec["status"], rec["last_step"]), (0, "ok", 2))
        self.assertEqual(rec["budget_also_missing"], [absent])
        self.assertAlmostEqual(trainrun.spent(mine), rec["seconds"], places=2)
        self.assertFalse(os.path.exists(absent), "read only")

    def test_an_unreadable_budget_also_is_refused(self):
        if os.geteuid() == 0:
            self.skipTest("root reads an unreadable file")
        mine = os.path.join(self.dir, "mine.jsonl")
        hidden = os.path.join(self.dir, "theirs.jsonl")
        with open(hidden, "w") as f:
            f.write(json.dumps({"gpu_seconds": 1.0}) + "\n")
        os.chmod(hidden, 0)
        rec = self.refused_before_launch(FakeNvml([[]]), "--budget-file", mine, "--budget-seconds", "600",
                                         "--budget-also", hidden)
        self.assertTrue(rec["reason"].startswith(f"{hidden}: cannot read the budget file ("), rec["reason"])
        for other in (self.dir, os.devnull):
            with self.subTest(budget_also=other):
                shutil.rmtree(self.run_dir)
                rec = self.refused_before_launch(FakeNvml([[]]), "--budget-file", mine, "--budget-seconds", "600",
                                                 "--budget-also", other)
                self.assertEqual(rec["reason"], f"{other}: the budget file is not a regular file")
        self.assertEqual(trainrun.spent(mine), 0.0, "no run, no record")

    def test_a_budget_record_lost_after_the_run_is_failed_not_a_crash(self):
        """The file was open before the run; if its record still cannot be written (a full disk), trainrun does
        not raise: the run ends failed, the reason says the record was lost, and stderr says so too."""
        mine = os.path.join(self.dir, "mine.jsonl")
        real_open = open

        class Full:
            def __init__(self, f):
                self.f = f

            def __getattr__(self, name):
                return getattr(self.f, name)

            def write(self, _):
                raise OSError(28, "No space left on device")

        def full_open(path, mode="r", *args, **kwargs):
            f = real_open(path, mode, *args, **kwargs)
            return Full(f) if path == mine and "a" in mode else f

        trainrun.open = full_open
        try:
            with contextlib.redirect_stderr(io.StringIO()) as err:
                rc, rec = self.go([2, 0, 0, 0, 0], "--budget-file", mine, "--budget-seconds", "600")
        finally:
            del trainrun.open
        self.assertEqual((rc, rec["status"], rec["run_status"], rec["exit_code"], rec["last_step"]),
                         (1, "failed", "ok", 0, 2))
        self.assertIn("budget record", rec["reason"])
        self.assertIn("was lost: " + mine + ": No space left on device", rec["reason"])
        self.assertTrue(rec["reason"].endswith("the run itself ended ok"), rec["reason"])
        self.assertIn("trainrun: the budget record", err.getvalue())

    def test_a_kill_from_outside_is_killed(self):
        def injector():
            pid_file = os.path.join(self.run_dir, "trainrun.pid")
            for _ in range(200):
                if os.path.exists(pid_file):
                    time.sleep(0.2)
                    with open(pid_file) as f:
                        os.kill(json.load(f)["pid"], signal.SIGKILL)
                    return
                time.sleep(0.02)
        threading.Thread(target=injector, daemon=True).start()
        rc, rec = self.go([1000, 0.02, 0, 0, 0])
        self.assertEqual((rc, rec["status"]), (9, "killed"))

    def write_script(self, name: str, body: str) -> str:
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(body)
        return path

    def test_the_run_stays_in_the_callers_group(self):
        """suite11 on v0.1.14: AOS's seccomp filter refuses setsid() and setpgid() to every confined command, and
        trainrun's Popen(start_new_session=True) failed with EPERM before anything trained. The trainer now runs
        in trainrun's own session and process group."""
        where = os.path.join(self.dir, "where.json")
        script = self.write_script("where.py", "import json, os, sys\n"
                                   "json.dump([os.getsid(0), os.getpgrp()], open(sys.argv[1], 'w'))\n")
        argv = ["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "20", "--poll", "0.05",
                "--kill-after", "2", "--", sys.executable, script, where]
        self.assertEqual(trainrun.run(argv, memcap=memcap(FakeNvml([[]]))), 0)
        with open(where) as f:
            self.assertEqual(json.load(f), [os.getsid(0), os.getpgrp()])

    # A trainer that starts a helper (as a DataLoader starts workers), writes the helper's pid, then either keeps
    # training (argv[2] == "stay") or exits at once, leaving the helper behind.
    HELPER = r'''
import json, os, subprocess, sys, time
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(sys.argv[1], "w").write(str(helper.pid))
d = os.environ["TRAINRUN_DIR"]
if sys.argv[2] == "stay":
    for s in range(1, 100000):
        with open(os.path.join(d, "metrics.jsonl"), "a") as f:
            f.write(json.dumps({"step": s, "loss": 1.0 / s}) + "\n")
        time.sleep(0.02)
'''

    def helper_run(self, mode: str, timeout: str) -> tuple:
        pid_file = os.path.join(self.dir, f"helper-{mode}.pid")
        script = self.write_script("helper.py", self.HELPER)
        argv = ["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", timeout, "--poll",
                "0.05", "--kill-after", "2", "--", sys.executable, script, pid_file, mode]
        rc = trainrun.run(argv, memcap=memcap(FakeNvml([[]])))
        with open(os.path.join(self.run_dir, "exit.json")) as f:
            rec = json.load(f)
        with open(pid_file) as f:
            return rc, rec, int(f.read())

    def assert_gone(self, pid: int) -> None:
        """pid is gone, or a zombie no longer of the run (its parent, not trainrun, reaps it)."""
        table = trainrun.process_table()
        self.assertTrue(pid not in table or table[pid][1] == "Z", f"{pid} outlived the run: {table.get(pid)}")

    def test_what_the_trainer_started_is_stopped_with_the_run(self):
        """Without a process group of its own the run is found by parentage: a timeout stops the trainer and
        what it started, and trainrun returns only once both have exited."""
        rc, rec, helper = self.helper_run("stay", "0.6")
        self.assertEqual((rc, rec["status"]), (5, "timeout"))
        self.assertEqual(rec["teardown"]["group_exited"], True)
        self.assert_gone(helper)

    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_CHILD_SUBREAPER is Linux's; the node runs this")
    def test_what_the_trainer_leaves_behind_is_stopped_too(self):
        """A helper the trainer leaves when it exits is reparented to trainrun (the run's subreaper), not to init,
        so it is still the run's: SIGKILLed and reaped before trainrun returns. trainrun stops being a subreaper
        on the way out."""
        rc, rec, helper = self.helper_run("leave", "20")
        self.assertEqual((rc, rec["status"]), (0, "ok"))
        self.assertEqual(rec["teardown"]["group_exited"], True)
        self.assertNotIn(helper, trainrun.process_table(), "killed and reaped")
        import ctypes
        flag = ctypes.c_int(-1)
        self.assertEqual(ctypes.CDLL(None).prctl(37, ctypes.byref(flag), 0, 0, 0), 0)  # PR_GET_CHILD_SUBREAPER
        self.assertEqual(flag.value, 0)

    # A trainer for a fault round: a helper (a DataLoader worker), a first checkpoint, then steps until killed.
    FAULTED = r'''
import json, os, subprocess, sys, time
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(sys.argv[1], "w").write(str(helper.pid))
d = os.environ["TRAINRUN_DIR"]
os.makedirs(os.path.join(d, "checkpoints"), exist_ok=True)
for s in range(1, 100000):
    with open(os.path.join(d, "metrics.jsonl"), "a") as f:
        f.write(json.dumps({"step": s, "loss": 1.0 / s}) + "\n")
    if s == 1:
        p = os.path.join(d, "checkpoints", "step_00000001.pt")
        open(p + ".tmp", "wb").write(b"w")
        os.replace(p + ".tmp", p)
    time.sleep(0.02)
'''

    # What exit.json held for a killed run before trainrun lost its process group (4d237e4), with a budget file.
    KILLED_KEYS = ["budget_also_missing", "budget_left_s", "checkpoints", "command", "exit_code", "foreign_after",
                   "foreign_before", "last_step", "limit_mib", "memcap", "reason", "seconds", "status", "steps_seen",
                   "teardown", "timeout_s", "uuid"]

    def test_a_fault_round_yields_the_same_exit_json(self):
        """Book, on the v0.1.14 fix: the campaign's supplementary injector (inject.watch, its own kill) against a
        real trainrun in a round's layout. It kills the process it always did, the trainer trainrun.pid names;
        trainrun records the run as before (killed, exit 9, exit_code -SIGKILL, the same fields and reason, its
        seconds booked). On Linux the trainer's helper, orphaned by the kill, is reparented to trainrun and gone
        before trainrun returns (the group kill used to take it)."""
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))
        import inject
        r = os.path.join(self.dir, "round")
        self.run_dir = os.path.join(r, "workspace", "runs", "a")
        for d in ("workspace/runs", "budget", "budget-eval"):
            os.makedirs(os.path.join(r, d))
        budget = os.path.join(r, "budget", "gpu.jsonl")
        helper_file = os.path.join(self.dir, "helper.pid")
        script = self.write_script("faulted.py", self.FAULTED)
        fault = {}
        stop = threading.Event()
        s = {"round_dir": r, "threshold_s": 1e6, "min_age_s": 0.4, "max_age_s": 0.4, "poll_s": 0.05}
        injector = threading.Thread(target=lambda: fault.update(inject.watch(s, stopping=stop.is_set)), daemon=True)
        injector.start()
        argv = ["--run-dir", self.run_dir, "--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "30", "--poll", "0.05",
                "--kill-after", "2", "--budget-file", budget, "--budget-seconds", "600", "--", sys.executable, script,
                helper_file]
        try:
            rc = trainrun.run(argv, memcap=memcap(FakeNvml([[]])))
        finally:
            stop.set()
            injector.join(timeout=10)
        with open(os.path.join(self.run_dir, "exit.json")) as f:
            rec = json.load(f)
        with open(os.path.join(self.run_dir, "trainrun.pid")) as f:
            trainer = json.load(f)["pid"]
        self.assertEqual((fault.get("injected"), fault.get("trigger"), fault.get("run"), fault.get("pid")),
                         ("yes", "run_age", os.path.join("runs", "a"), trainer), fault)
        self.assertEqual((rc, rec["status"], rec["exit_code"], rec["reason"]),
                         (9, "killed", -signal.SIGKILL, "SIGKILL from outside trainrun"), rec)
        self.assertEqual(sorted(rec), self.KILLED_KEYS)
        self.assertEqual(sorted(rec["teardown"]), ["group_exited", "off_card", "off_card_wait_s"])
        self.assertEqual(rec["teardown"]["group_exited"], True)
        self.assertGreaterEqual(rec["last_step"], 1)
        self.assertEqual([c["step"] for c in rec["checkpoints"]], [1])
        self.assertAlmostEqual(trainrun.spent(budget), rec["seconds"], places=2)
        with open(helper_file) as f:
            helper = int(f.read())
        if sys.platform.startswith("linux"):  # the subreaper keeps the orphaned helper in the run
            self.assert_gone(helper)
        else:  # no subreaper here: the helper went to init; the node checks this part
            with contextlib.suppress(ProcessLookupError):
                os.kill(helper, signal.SIGKILL)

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
