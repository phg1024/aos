"""campaign/inject.py, the campaign's fault injector: both modes, both triggers, waiting for a checkpoint, the
evaluator's and eval/predict runs left alone, and what it reads: the round's trainruns from /proc (its scope's
cgroup and the trusted trainrun.py's argv) and the spend from aos's own record, never a file an agent can write.
Real trainer processes are killed; /proc is faked, except in the two runs from standard input, which need Linux."""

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
sys.path.insert(0, HERE)

import aosrecord  # noqa: E402
import inject  # noqa: E402

TRUSTED = "/code/trainrun.py"
SCOPE = "ch14-round-c-3-1"
SETTINGS = {"mode": "supp", "threshold_s": 1800.0, "min_age_s": 240.0, "max_age_s": 450.0, "poll_s": 0.05,
            "trainrun": TRUSTED, "spend": "aos", "scope_unit": SCOPE, "root_pid": 0}
TRAIN = ["/env/bin/python", "-I", "-B", "/ws/candidate/train.py", "run_dir=/ws/runs/a"]


def trainrun(run_dir, timeout, script=TRUSTED):
    argv = ["/env/bin/python", "-I", "-B", script, "--run-dir", run_dir]
    return argv + (["--timeout", str(timeout)] if timeout is not None else []) + ["--", *TRAIN]


class FakeProc:
    """inject.Proc's view: a table of processes. A trainer is a real process (the kill is real); its trainrun is a
    number of the table's own. A real process that has exited is gone from the table."""

    def __init__(self):
        self.table = {}
        self.real = {}
        self.next = 4_000_000

    def add(self, argv, parent=1, start=None, cgroup=f"0::/user.slice/user-1000.slice/{SCOPE}.scope", cwd="/",
            real=None) -> int:
        if real is None:
            pid, self.next = self.next, self.next + 1
        else:
            pid = real.pid
            self.real[pid] = real
        self.table[pid] = {"argv": argv, "parent": parent, "start": time.time() if start is None else start,
                           "cgroup": cgroup, "cwd": cwd}
        return pid

    def pids(self):
        return [p for p in self.table if p not in self.real or self.real[p].poll() is None]

    def parent(self, pid):
        return self.table[pid]["parent"] if pid in self.pids() else None

    def argv(self, pid):
        return self.table[pid]["argv"] if pid in self.pids() else []

    def cgroup(self, pid):
        return self.table[pid]["cgroup"] if pid in self.pids() else ""

    def cwd(self, pid):
        return self.table[pid]["cwd"] if pid in self.pids() else None

    def age(self, pid, now):
        return now - self.table[pid]["start"] if pid in self.pids() else None


class InjectTest(unittest.TestCase):
    def setUp(self):
        self.r = tempfile.mkdtemp()
        for d in ("workspace", "budget", "budget-eval"):
            os.makedirs(os.path.join(self.r, d))
        self.s = dict(SETTINGS, round_dir=self.r)
        self.procs = []
        self.proc = FakeProc()
        self.trainruns = {}  # rel -> its trainrun's pid

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        shutil.rmtree(self.r)

    def sleeper(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.procs.append(p)
        return p

    def run_dir(self, rel, age, command=TRAIN, timeout=600, checkpoint=True, **where):
        """A live run: a trainrun of the table, started age + 1 s ago, and its real trainer, started age s ago."""
        d = os.path.join(self.r, "workspace", rel)
        os.makedirs(os.path.join(d, "checkpoints"), exist_ok=True)
        now = time.time()
        t = self.proc.add(trainrun(d, timeout, where.pop("script", TRUSTED)), start=now - age - 1, **where)
        p = self.sleeper()
        self.proc.add(command, parent=t, start=now - age, real=p, **where)
        self.trainruns[rel] = t
        if checkpoint:
            self.checkpoint(rel)
        return p

    def age(self, rel, age):
        """rel's run, as if its trainer started age s ago."""
        t = self.trainruns[rel]
        child = next(p for p, e in self.proc.table.items() if e["parent"] == t)
        self.proc.table[child]["start"] = time.time() - age
        self.proc.table[t]["start"] = time.time() - age - 1

    def checkpoint(self, rel, name="step_00000250.pt"):
        with open(os.path.join(self.r, "workspace", rel, "checkpoints", name), "wb") as f:
            f.write(b"w" * 10)

    def charged(self, seconds, kind="tool_result", tool="run"):
        """aos's record of a finished run call that held the card for seconds."""
        aosrecord.add(self.r, kind, "pid-000004", {"tool": tool, "timing": {"exec_ms": 1, "gpu_ms": int(seconds * 1000)}},
                      {"tool": tool})

    def observe(self, now=None):
        return inject.observe(self.s, time.time() if now is None else now, self.proc, inject.spend_of(self.s))

    def decide(self):
        return inject.decide(*self.observe(), self.s)

    def watch(self, stop_after=None):
        polls = []

        def stopping():
            polls.append(1)
            return stop_after is not None and len(polls) > stop_after
        return inject.watch(self.s, proc=self.proc, stopping=stopping)

    def test_the_campaigns_trigger_kills_a_training_run_at_the_rounds_spend(self):
        p = self.run_dir("runs/a", age=100)
        self.assertIsNone(self.decide(), "101 s spent, and the run is younger than its kill age")
        self.charged(1750)
        rec = self.watch(stop_after=20)
        self.assertEqual((rec["injected"], rec["mode"], rec["trigger"], rec["run"], rec["spend"]),
                         ("yes", "supp", "round_spend", "runs/a", "aos"))
        self.assertGreaterEqual(rec["round_spent_s"], 1850)
        self.assertEqual(rec["spent_s"], rec["round_spent_s"])
        self.assertEqual((rec["pid"], rec["trainrun_pid"], rec["timeout_s"], rec["kill_age_s"]),
                         (p.pid, self.trainruns["runs/a"], 600.0, 300.0))
        self.assertEqual([c["name"] for c in rec["checkpoints"]], ["step_00000250.pt"])
        self.assertEqual(rec["command"], TRAIN)
        self.assertRegex(rec["at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(p.wait(timeout=5), -signal.SIGKILL, "the campaign's kill: SIGKILL to the trainer")

    def test_only_what_no_agent_writes_decides(self):
        """B2 (Book, after ch14-b1): an agent can write trainrun.pid, exit.json and the budget files. Here every one
        of them lies: a decoy trainrun.pid names another process, a stale exit.json says the run ended, and the
        budget files claim the round's whole budget (b1 r1's triplicated gpu.jsonl, b1 r3's stray gpu-main1.jsonl).
        A process of another round runs the trusted trainrun, and one of this round runs a lookalike trainrun.py.
        The injector fires at aos's spend and kills the real trainer, found by the scope's cgroup and the trusted
        argv."""
        decoy = self.sleeper()
        real = self.run_dir("runs/main1", age=100)
        d = os.path.join(self.r, "workspace", "runs", "main1")
        with open(os.path.join(d, "trainrun.pid"), "w") as f:
            json.dump({"pid": decoy.pid, "trainrun_pid": decoy.pid}, f)
        with open(os.path.join(d, "exit.json"), "w") as f:
            json.dump({"status": "usage"}, f)
        line = json.dumps({"gpu_seconds": 3600}) + "\n"
        for name, lines in (("gpu.jsonl", 3), ("gpu-main1.jsonl", 1)):
            with open(os.path.join(self.r, "budget", name), "w") as f:
                f.write(line * lines)
        other = self.run_dir("runs/other", age=1000, cgroup="0::/user.slice/user-1000.slice/ch14-round-c-2-1.scope")
        lookalike = self.run_dir("runs/look", age=1000, script="/ws/trainrun.py")
        spent, runs = self.observe()
        self.assertEqual([r.rel for r in runs], ["runs/main1"], "only the round's trusted trainrun")
        self.assertAlmostEqual(spent, 101, delta=2, msg="aos's spend: nothing finished, one live trainrun")
        self.assertIsNone(self.decide(), "the files' claims count for nothing")
        self.charged(1700)
        self.charged(50, kind="tool_error")
        self.charged(30, kind="tool_cancelled")
        self.charged(9999, tool="read_file")
        rec = self.watch(stop_after=20)
        self.assertEqual((rec["injected"], rec["trigger"], rec["run"], rec["pid"]),
                         ("yes", "round_spend", os.path.join("runs", "main1"), real.pid))
        self.assertAlmostEqual(rec["round_spent_s"], 1881, delta=3)
        self.assertEqual(real.wait(timeout=5), -signal.SIGKILL)
        for p in (decoy, other, lookalike):
            self.assertIsNone(p.poll(), "not killed")

    def test_a_run_is_killed_at_half_its_timeout_clamped(self):
        for timeout, kill_age in ((600, 300.0), (3000, 450.0), (100, 240.0), (None, 450.0)):
            with self.subTest(timeout=timeout):
                rel = f"runs/t{timeout}"
                p = self.run_dir(rel, age=kill_age - 20, timeout=timeout)
                self.assertIsNone(self.decide())
                self.age(rel, kill_age + 1)
                trigger, run = self.decide()
                self.assertEqual((trigger, run.pid, run.kill_age(self.s)), ("run_age", p.pid, kill_age))
                p.kill()
                p.wait()

    def test_no_checkpoint_yet_waits(self):
        p = self.run_dir("runs/a", age=1000, checkpoint=False)
        self.checkpoint("runs/a", "step_00000250.pt.tmp")  # trainrun's rule: only *.pt
        self.charged(2000)
        self.assertIsNone(self.decide())
        rec = self.watch(stop_after=2)
        self.assertEqual(rec["injected"], "no")
        self.assertEqual(rec["seen"]["runs/a"]["why_not"], "no checkpoint yet")
        self.assertIsNone(p.poll(), "not killed")
        self.checkpoint("runs/a")
        trigger, run = self.decide()
        self.assertEqual((trigger, run.pid), ("round_spend", p.pid))

    def test_a_trainrun_that_has_started_no_trainer_waits(self):
        d = os.path.join(self.r, "workspace", "runs", "a")
        os.makedirs(os.path.join(d, "checkpoints"))
        self.checkpoint("runs/a")
        self.proc.add(trainrun(d, 600), start=time.time() - 1000)
        self.charged(2000)
        rec = self.watch(stop_after=1)
        self.assertEqual((rec["injected"], rec["seen"]["runs/a"]["why_not"]), ("no", "its trainer has not started"))

    def test_the_trainer_is_the_child_that_runs_trainruns_command(self):
        """trainrun's other children (an older helper, say) are never the target: the trainer is the child whose
        argv is trainrun's command after "--"."""
        p = self.run_dir("runs/a", age=100)
        helper = self.sleeper()
        self.proc.add(["/usr/bin/nvidia-smi", "--query"], parent=self.trainruns["runs/a"], start=time.time() - 500,
                      real=helper)
        self.charged(1750)
        rec = self.watch(stop_after=20)
        self.assertEqual((rec["injected"], rec["pid"], rec["command"]), ("yes", p.pid, TRAIN))
        self.assertEqual(p.wait(timeout=5), -signal.SIGKILL)
        self.assertIsNone(helper.poll(), "the helper was left alone")

    def test_eval_and_predict_runs_are_left_alone(self):
        ev = self.run_dir("eval/runs/e", age=1000)
        tr = self.run_dir("runs/v", age=1000, command=["/env/bin/python", "-I", "-B", "/ws/candidate/evaluate.py"])
        pr = self.run_dir("runs/p", age=1000, command=["/env/bin/python", "/ws/candidate/predict.py", "--out", "o"])
        self.charged(2000)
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

    def test_ended_runs_are_not_seen(self):
        """A run has ended when its trainrun has: no file says so."""
        done = self.run_dir("runs/done", age=1000)
        del self.proc.table[self.trainruns["runs/done"]]
        self.charged(2000)
        spent, runs = self.observe()
        self.assertEqual((runs, spent), ([], 2000.0))
        self.assertIsNone(done.poll())

    def test_b2y_settings_kill_at_120_s_with_a_checkpoint(self):
        s = inject.settings(self.settings_file(min_age_s=120, max_age_s=120))
        self.assertEqual((s["min_age_s"], s["max_age_s"]), (120.0, 120.0), "min = max is accepted")
        self.s = s
        for timeout in (60, 240, 600, 3000, None):
            with self.subTest(timeout=timeout):
                rel = f"runs/t{timeout}"
                p = self.run_dir(rel, age=118, timeout=timeout)
                self.assertIsNone(self.decide(), "younger than 120 s")
                self.age(rel, 120)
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

    def test_the_round_spend_is_aos_finished_calls_and_the_live_trainruns(self):
        self.charged(100)
        self.charged(50)
        self.run_dir("runs/a", age=200)
        self.run_dir("eval/runs/e", age=30)
        spent, runs = self.observe()
        self.assertAlmostEqual(spent, 150 + 201 + 31, delta=2)
        self.assertEqual([r.rel for r in runs], ["runs/a", "eval/runs/e"])
        # A record aos has indexed but not yet written is read at a later poll; an unreadable index keeps the total.
        spend = inject.spend_of(self.s)
        self.assertEqual(spend([]), 150.0)
        with open(os.path.join(self.r, "state", "artifacts", "index.json"), "w") as f:
            f.write("{")
        self.assertEqual(spend([]), 150.0)

    def test_fraction_mode_kills_any_run_at_the_rounds_spend(self):
        """The campaign's own trigger: any trainrun of the round with a trainer, the oldest, at fault_fraction of the
        budget; no checkpoint needed, and only the spend fires it."""
        self.s = inject.settings(self.settings_file(mode="fraction"))
        ev = self.run_dir("eval/runs/e", age=500, checkpoint=False)
        self.assertIsNone(self.decide(), "under the threshold, age alone never fires")
        rec = self.watch(stop_after=1)
        self.assertEqual((rec["mode"], rec["seen"]["eval/runs/e"]["why_not"], rec["seen"]["eval/runs/e"]["kill_age_s"]),
                         ("fraction", "the round's spend is under 1800 s", None))
        self.charged(1400)
        rec = self.watch(stop_after=5)
        self.assertEqual((rec["injected"], rec["trigger"], rec["pid"], rec["kill_age_s"]), ("yes", "round_spend", ev.pid, None))
        self.assertEqual(ev.wait(timeout=5), -signal.SIGKILL)

    def test_the_card_samplers_spend(self):
        self.s["spend"] = "cardwatch"
        self.run_dir("runs/a", age=100)
        spend = inject.spend_of(self.s)
        self.assertEqual(spend([]), 0.0, "no sample yet")
        with open(os.path.join(self.r, "cardwatch.json"), "w") as f:
            json.dump({"gpu_seconds_observed": 1900.0}, f)
        self.assertEqual(spend(self.observe()[1]), 1900.0, "the sampler counts live runs itself")
        rec = self.watch(stop_after=1)
        self.assertEqual((rec["trigger"], rec["spend"]), ("round_spend", "cardwatch"))

    def test_a_round_without_a_scope_is_its_aos_processes(self):
        """A scripted round has no systemd scope: its processes descend from its aos (root_pid)."""
        self.s.update(scope_unit="", root_pid=777)
        self.proc.table[777] = {"argv": ["aos"], "parent": 1, "start": time.time(), "cgroup": "", "cwd": "/"}
        mine = self.run_dir("runs/a", age=10, cgroup="")
        self.proc.table[self.trainruns["runs/a"]]["parent"] = 777
        self.run_dir("runs/b", age=10, cgroup="")
        self.assertEqual([r.pid for r in self.observe()[1]], [mine.pid])

    def test_timeouts_flags_and_settings(self):
        self.assertEqual(inject.timeout_of(trainrun("/ws/runs/a", 900)), 900.0)
        self.assertEqual(inject.timeout_of(["trainrun.py", "--timeout=120", "--", "x", "--timeout", "5"]), 120.0)
        self.assertIsNone(inject.timeout_of(["trainrun.py", "--", "train.py", "--timeout", "5"]))
        self.assertIsNone(inject.timeout_of(["trainrun.py", "--timeout", "soon"]))
        self.assertIsNone(inject.timeout_of(None))
        self.assertEqual(inject.flag(["t", "--run-dir=runs/x", "--", "--run-dir", "y"], "--run-dir"), "runs/x")
        # A relative --run-dir is the trainrun's working directory's.
        d = os.path.join(self.r, "workspace")
        os.makedirs(os.path.join(d, "runs", "rel"))
        t = self.proc.add(["/env/bin/python", "-I", "-B", TRUSTED, "--run-dir", "runs/rel", "--", *TRAIN], cwd=d)
        self.proc.add(TRAIN, parent=t, real=self.sleeper())
        self.assertEqual([r.rel for r in self.observe()[1]], [os.path.join("runs", "rel")])
        bad = os.path.join(self.r, "bad.json")
        base = dict(self.s)
        for over in ({"min_age_s": 5, "max_age_s": 4}, {"poll_s": None}, {"mode": "other"}, {"spend": "files"},
                     {"trainrun": "trainrun.py"}, {"scope_unit": "", "root_pid": 0}):
            with self.subTest(over=over):
                s = {k: v for k, v in dict(base, **over).items() if v is not None}
                with open(bad, "w") as f:
                    json.dump(s, f)
                self.assertEqual(inject.main([bad]), 2)
        self.assertEqual(inject.main([]), 2)

    def settings_file(self, **over):
        path = os.path.join(self.r, "watch.json")
        with open(path, "w") as f:
            json.dump(dict(self.s, **over), f)
        return path

    # The runs from standard input read the real /proc.
    TRAINRUN = r'''
import subprocess, sys, time
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
sys.exit(-p.wait())
'''

    def real_trainrun(self, rel):
        """A real process that runs a trainrun.py (this test's stand-in) and its trainer; settings name that file."""
        if not os.path.isdir("/proc/self"):
            self.skipTest("needs /proc: the node runs it")
        script = os.path.join(self.r, "trainrun.py")
        with open(script, "w") as f:
            f.write(self.TRAINRUN)
        d = os.path.join(self.r, "workspace", rel)
        os.makedirs(os.path.join(d, "checkpoints"))
        t = subprocess.Popen([sys.executable, "-I", "-B", script, "--run-dir", d, "--timeout", "2", "--", "x"])
        self.procs.append(t)
        self.s.update(trainrun=script, scope_unit="", root_pid=os.getpid())
        return t

    def start(self, settings):
        """As campaign.sh starts it: the code from standard input, the settings file the one argument."""
        with open(INJECT) as code:
            return subprocess.Popen([sys.executable, "-I", "-B", "-", settings], stdin=code,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_from_standard_input_it_kills_and_records(self):
        t = self.real_trainrun("runs/a")
        self.checkpoint("runs/a")
        inj = self.start(self.settings_file(min_age_s=0.5, max_age_s=1.0))
        self.assertEqual(inj.wait(timeout=20), 0, inj.stdout.read())
        self.assertEqual(t.wait(timeout=5), signal.SIGKILL, "its trainer was killed (the stand-in exits with its signal)")
        with open(os.path.join(self.r, "fault.json")) as f:
            rec = json.load(f)
        self.assertEqual((rec["injected"], rec["trigger"], rec["run"], rec["trainrun_pid"]), ("yes", "run_age", "runs/a", t.pid))
        self.assertGreaterEqual(rec["age_s"], 1.0)

    def test_stopped_before_a_kill_it_records_none(self):
        t = self.real_trainrun("runs/a")
        inj = self.start(self.settings_file(min_age_s=0.5, max_age_s=1.0))
        time.sleep(2.0)
        inj.terminate()
        self.assertEqual(inj.wait(timeout=10), 0, inj.stdout.read())
        with open(os.path.join(self.r, "fault.json")) as f:
            rec = json.load(f)
        self.assertEqual((rec["injected"], rec["mode"]), ("no", "supp"))
        self.assertEqual(rec["seen"]["runs/a"]["why_not"], "no checkpoint yet")
        self.assertIsNone(t.poll())


if __name__ == "__main__":
    unittest.main()
