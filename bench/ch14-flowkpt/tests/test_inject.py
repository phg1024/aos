"""campaign/inject.py, the supplementary fault round's injector: both triggers, waiting for a checkpoint, the
evaluator's and eval/predict runs left alone, the record it leaves, and the run from standard input as
campaign.sh starts it. Real processes are killed; /proc is faked where a test needs a command line."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
INJECT = os.path.join(os.path.dirname(HERE), "campaign", "inject.py")
sys.path.insert(0, os.path.dirname(INJECT))

import inject  # noqa: E402

SETTINGS = {"threshold_s": 1800.0, "min_age_s": 240.0, "max_age_s": 450.0, "poll_s": 0.05}
TRAIN = ["/env/bin/python", "-I", "-B", "/ws/candidate/train.py", "run_dir=/ws/runs/a"]


def trainrun(timeout):
    argv = ["/env/bin/python", "-I", "-B", "/code/trainrun.py", "--run-dir", "/ws/runs/a"]
    return argv + (["--timeout", str(timeout)] if timeout is not None else []) + ["--", *TRAIN]


class InjectTest(unittest.TestCase):
    def setUp(self):
        self.r = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.r, "workspace"))
        os.makedirs(os.path.join(self.r, "budget"))
        self.s = dict(SETTINGS, round_dir=self.r)
        self.procs = []
        self.commands = {}  # pid -> (its command, its trainrun's command)

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        shutil.rmtree(self.r)

    def run_dir(self, rel, age, command=TRAIN, timeout=600, checkpoint=True):
        """A live run: a real trainer process, its trainrun.pid written age seconds ago."""
        d = os.path.join(self.r, "workspace", rel)
        os.makedirs(os.path.join(d, "checkpoints"))
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.procs.append(p)
        pid_file = os.path.join(d, "trainrun.pid")
        with open(pid_file, "w") as f:
            json.dump({"pid": p.pid, "trainrun_pid": os.getpid()}, f)
        t = time.time() - age
        os.utime(pid_file, (t, t))
        self.commands[p.pid] = (command, trainrun(timeout))
        if checkpoint:
            self.checkpoint(rel)
        return p

    def checkpoint(self, rel, name="step_00000250.pt"):
        with open(os.path.join(self.r, "workspace", rel, "checkpoints", name), "wb") as f:
            f.write(b"w" * 10)

    def spend(self, seconds):
        with open(os.path.join(self.r, "budget", "gpu.jsonl"), "a") as f:
            f.write(json.dumps({"gpu_seconds": seconds}) + "\n")

    def observe(self, round_dir, now):
        """inject.observe with this test's command lines in place of /proc."""
        parents = {}

        def cmdline(pid):
            if pid in self.commands:
                return self.commands[pid][0]
            return parents.get(pid)

        def parent(pid):
            if pid not in self.commands:
                return None
            parents[-pid] = self.commands[pid][1]
            return -pid
        return inject.observe(round_dir, now, cmdline=cmdline, parent=parent)

    def decide(self):
        return inject.decide(*self.observe(self.r, time.time()), self.s)

    def watch(self, stop_after=None):
        polls = []

        def stopping():
            polls.append(1)
            return stop_after is not None and len(polls) > stop_after
        return inject.watch(self.s, observe_fn=self.observe, stopping=stopping)

    def test_the_campaigns_trigger_kills_a_training_run_at_the_rounds_spend(self):
        p = self.run_dir("runs/a", age=100)
        self.assertIsNone(self.decide(), "100 s spent, and the run is younger than its kill age")
        self.spend(1750)
        rec = self.watch(stop_after=20)
        self.assertEqual((rec["injected"], rec["mode"], rec["trigger"], rec["run"]), ("yes", "supp", "round_spend", "runs/a"))
        self.assertGreaterEqual(rec["round_spent_s"], 1850)
        self.assertEqual(rec["spent_s"], rec["round_spent_s"])
        self.assertEqual((rec["pid"], rec["timeout_s"], rec["kill_age_s"]), (p.pid, 600.0, 300.0))
        self.assertNotIn("pgid", rec, "the run has no group of its own: the trainer is killed by pid")
        self.assertEqual([c["name"] for c in rec["checkpoints"]], ["step_00000250.pt"])
        self.assertEqual(rec["command"], TRAIN)
        self.assertRegex(rec["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(p.wait(timeout=5), -signal.SIGKILL, "the campaign's kill: SIGKILL to the trainer")

    def test_a_run_is_killed_at_half_its_timeout_clamped(self):
        for timeout, kill_age in ((600, 300.0), (3000, 450.0), (100, 240.0), (None, 450.0)):
            with self.subTest(timeout=timeout):
                p = self.run_dir(f"runs/t{timeout}", age=kill_age - 20, timeout=timeout)
                self.assertIsNone(self.decide())
                t = time.time() - kill_age - 1
                os.utime(os.path.join(self.r, "workspace", f"runs/t{timeout}", "trainrun.pid"), (t, t))
                trigger, run = self.decide()
                self.assertEqual((trigger, run.pid, run.kill_age(self.s)), ("run_age", p.pid, kill_age))
                p.kill()
                p.wait()

    def test_no_checkpoint_yet_waits(self):
        p = self.run_dir("runs/a", age=1000, checkpoint=False)
        self.checkpoint("runs/a", "step_00000250.pt.tmp")  # trainrun's rule: only *.pt
        self.spend(2000)
        self.assertIsNone(self.decide())
        rec = self.watch(stop_after=2)
        self.assertEqual(rec["injected"], "no")
        self.assertEqual(rec["seen"]["runs/a"]["why_not"], "no checkpoint yet")
        self.assertIsNone(p.poll(), "not killed")
        self.checkpoint("runs/a")
        trigger, run = self.decide()
        self.assertEqual((trigger, run.pid), ("round_spend", p.pid))

    def test_eval_and_predict_runs_are_left_alone(self):
        ev = self.run_dir("eval/runs/e", age=1000)
        tr = self.run_dir("runs/v", age=1000, command=["/env/bin/python", "-I", "-B", "/ws/candidate/evaluate.py"])
        pr = self.run_dir("runs/p", age=1000, command=["/env/bin/python", "/ws/candidate/predict.py", "--out", "o"])
        self.spend(2000)
        self.assertIsNone(self.decide())
        rec = self.watch(stop_after=1)
        self.assertEqual({k: v["why_not"] for k, v in rec["seen"].items()},
                         {"eval/runs/e": "not a training run: the evaluator's run",
                          "runs/v": "not a training run: its command runs evaluate.py",
                          "runs/p": "not a training run: its command runs predict.py"})
        self.assertTrue(all(p.poll() is None for p in (ev, tr, pr)))
        # A training run beside them is the one killed, the oldest first.
        young = self.run_dir("runs/b", age=10)
        old = self.run_dir("runs/a", age=20)
        trigger, run = self.decide()
        self.assertEqual((trigger, run.pid), ("round_spend", old.pid))
        self.assertNotEqual(run.pid, young.pid)

    def test_finished_and_dead_runs_are_not_seen(self):
        done = self.run_dir("runs/done", age=1000)
        with open(os.path.join(self.r, "workspace", "runs/done", "exit.json"), "w") as f:
            json.dump({"status": "ok"}, f)
        dead = self.run_dir("runs/dead", age=1000)
        dead.kill()
        dead.wait()
        spent, runs = self.observe(self.r, time.time())
        self.assertEqual(runs, [])
        self.assertEqual(spent, 0.0)
        self.assertIsNone(done.poll())

    def exit_json(self, rel, after_pid_s):
        """rel's exit.json, its mtime after_pid_s from its trainrun.pid's (negative: an earlier run's)."""
        d = os.path.join(self.r, "workspace", rel)
        path = os.path.join(d, "exit.json")
        with open(path, "w") as f:
            json.dump({"status": "failed", "seconds": 1.0}, f)
        t = os.stat(os.path.join(d, "trainrun.pid")).st_mtime_ns + int(after_pid_s * 1e9)
        os.utime(path, ns=(t, t))

    def test_a_reused_run_directory_is_seen_killed_and_counted(self):
        # Eval, ch14-b2x: trainrun leaves an earlier run's exit.json when a run directory is reused.
        p = self.run_dir("runs/re", age=500)
        self.exit_json("runs/re", after_pid_s=-60)
        spent, runs = self.observe(self.r, time.time())
        self.assertEqual([r.rel for r in runs], ["runs/re"])
        self.assertAlmostEqual(spent, 500, delta=2)
        self.spend(1400)
        rec = self.watch(stop_after=20)
        self.assertEqual((rec["injected"], rec["trigger"], rec["run"], rec["pid"]), ("yes", "round_spend", "runs/re", p.pid))
        self.assertGreaterEqual(rec["round_spent_s"], 1900)
        self.assertEqual(p.wait(timeout=5), -signal.SIGKILL)
        # By age alone too.
        q = self.run_dir("runs/re2", age=500)
        self.exit_json("runs/re2", after_pid_s=-1)
        trigger, run = inject.decide(0.0, self.observe(self.r, time.time())[1], self.s)
        self.assertEqual((trigger, run.pid), ("run_age", q.pid))

    def test_an_exit_json_as_new_as_the_pid_file_is_an_ended_run(self):
        for rel, after in (("runs/later", 5), ("runs/same", 0)):
            self.run_dir(rel, age=1000)
            self.exit_json(rel, after_pid_s=after)
        self.spend(2000)
        spent, runs = self.observe(self.r, time.time())
        self.assertEqual((runs, spent), ([], 2000.0))
        self.assertIsNone(self.decide())

    def test_b2y_settings_kill_at_120_s_with_a_checkpoint(self):
        s = inject.settings(self.settings_file(min_age_s=120, max_age_s=120))
        self.assertEqual((s["min_age_s"], s["max_age_s"]), (120.0, 120.0), "min = max is accepted")
        self.s = s
        for timeout in (60, 240, 600, 3000, None):
            with self.subTest(timeout=timeout):
                p = self.run_dir(f"runs/t{timeout}", age=118, timeout=timeout)
                pid_file = os.path.join(self.r, "workspace", f"runs/t{timeout}", "trainrun.pid")
                self.assertIsNone(self.decide(), "younger than 120 s")
                t = time.time() - 120
                os.utime(pid_file, (t, t))
                trigger, run = self.decide()
                self.assertEqual((trigger, run.pid, run.kill_age(s)), ("run_age", p.pid, 120.0))
                p.kill()
                p.wait()
        # A first checkpoint after 120 s: killed at the first poll that sees it.
        late = self.run_dir("runs/late", age=300, checkpoint=False)
        self.assertIsNone(self.decide())
        self.checkpoint("runs/late")
        rec = self.watch(stop_after=1)
        self.assertEqual((rec["injected"], rec["trigger"], rec["run"], rec["kill_age_s"]), ("yes", "run_age", "runs/late", 120.0))
        self.assertEqual(late.wait(timeout=5), -signal.SIGKILL)

    def test_the_round_spend_counts_live_runs_as_the_campaigns_injector_does(self):
        self.spend(100)
        with open(os.path.join(self.r, "budget", "gpu.jsonl"), "a") as f:
            f.write("\n")
        os.makedirs(os.path.join(self.r, "budget-eval"))
        with open(os.path.join(self.r, "budget-eval", "gpu.jsonl"), "w") as f:
            f.write(json.dumps({"gpu_seconds": 50}) + "\n")
        self.run_dir("runs/a", age=200)
        self.run_dir("eval/runs/e", age=30)
        spent, runs = self.observe(self.r, time.time())
        self.assertAlmostEqual(spent, 380, delta=2)
        self.assertEqual([r.rel for r in runs], ["runs/a", "eval/runs/e"])

    def test_timeouts_and_settings(self):
        self.assertEqual(inject.timeout_of(trainrun(900)), 900.0)
        self.assertEqual(inject.timeout_of(["trainrun.py", "--timeout=120", "--", "x", "--timeout", "5"]), 120.0)
        self.assertIsNone(inject.timeout_of(["trainrun.py", "--", "train.py", "--timeout", "5"]))
        self.assertIsNone(inject.timeout_of(["trainrun.py", "--timeout", "soon"]))
        self.assertIsNone(inject.timeout_of(None))
        bad = os.path.join(self.r, "bad.json")
        for s in ({"round_dir": self.r, "threshold_s": 1, "min_age_s": 5, "max_age_s": 4, "poll_s": 1},
                  {"round_dir": self.r, "threshold_s": 1, "min_age_s": 1, "max_age_s": 4}):
            with open(bad, "w") as f:
                json.dump(s, f)
            self.assertEqual(inject.main([bad]), 2)
        self.assertEqual(inject.main([]), 2)

    def settings_file(self, **over):
        path = os.path.join(self.r, "watch.json")
        with open(path, "w") as f:
            json.dump(dict(self.s, **over), f)
        return path

    def start(self, settings):
        """As campaign.sh starts it: the code from standard input, the settings file the one argument."""
        with open(INJECT) as code:
            return subprocess.Popen([sys.executable, "-I", "-B", "-", settings], stdin=code,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_from_standard_input_it_kills_and_records(self):
        p = self.run_dir("runs/a", age=0)
        inj = self.start(self.settings_file(min_age_s=0.5, max_age_s=1.0))
        self.assertEqual(inj.wait(timeout=20), 0, inj.stdout.read())
        self.assertEqual(p.wait(timeout=5), -signal.SIGKILL)
        with open(os.path.join(self.r, "fault.json")) as f:
            rec = json.load(f)
        self.assertEqual((rec["injected"], rec["trigger"], rec["run"], rec["pid"]), ("yes", "run_age", "runs/a", p.pid))
        self.assertGreaterEqual(rec["age_s"], 1.0)

    def test_stopped_before_a_kill_it_records_none(self):
        p = self.run_dir("runs/a", age=0, checkpoint=False)
        inj = self.start(self.settings_file(min_age_s=0.5, max_age_s=1.0))
        time.sleep(2.0)
        inj.terminate()
        self.assertEqual(inj.wait(timeout=10), 0, inj.stdout.read())
        with open(os.path.join(self.r, "fault.json")) as f:
            rec = json.load(f)
        self.assertEqual((rec["injected"], rec["mode"]), ("no", "supp"))
        self.assertEqual(rec["seen"]["runs/a"]["why_not"], "no checkpoint yet")
        self.assertIsNone(p.poll())


if __name__ == "__main__":
    unittest.main()
