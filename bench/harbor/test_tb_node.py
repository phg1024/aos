"""Tests for tb_node.py, standard library only.

Run with: python3 -I -m unittest discover -s bench/harbor -p 'test_tb_node.py'
"""

import datetime
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tb_node  # noqa: E402

PT = tb_node.pacific()

TASKS = [
    {"task": "fix-git", "agent_timeout_s": 900.0, "verifier_timeout_s": 900.0, "memory_mb": 2048},
    {"task": "distribution-search", "agent_timeout_s": 3600.0, "verifier_timeout_s": 3600.0, "memory_mb": 2048},
    {"task": "regex-log", "agent_timeout_s": 900.0, "verifier_timeout_s": 900.0, "memory_mb": 2048},
]
ARMS = {
    "A": {"harbor_args": ["--ak", "time_budget=strict"]},
    "B": {"harbor_args": ["--ak", "time_budget=strict", "--ak", "reasoning=budget:512"]},
    "C": {"harbor_args": ["--ak", "time_budget=strict", "--ak", "reasoning=off"]},
}


def sched(k=2):
    return {"dataset": "terminal-bench@2.0", "tasks": TASKS, "arms": ARMS,
            "smoke": {"task": "fix-git", "arm": "A"}, "trials": tb_node.make_schedule(TASKS, ARMS, k, 7)}


def at(h, m, day=8):
    return datetime.datetime(2026, 12, day, h, m, tzinfo=PT)


class WindowTest(unittest.TestCase):
    def test_conflicts(self):
        self.assertIsNone(tb_node.window_conflict(at(10, 0), 3000))
        self.assertEqual(tb_node.window_conflict(at(5, 30), 3000), at(6, 0))
        self.assertEqual(tb_node.window_conflict(at(6, 30), 60), at(6, 0))  # inside a window
        self.assertIsNone(tb_node.window_conflict(at(7, 0), 6900))  # 07:00 + 1 h 55 m = 08:55 exactly
        self.assertEqual(tb_node.window_conflict(at(7, 0), 6901), at(8, 55))
        self.assertEqual(tb_node.window_conflict(at(23, 0), 8 * 3600), at(6, 0, day=9))  # next day
        self.assertIsNone(tb_node.window_conflict(at(9, 10), 3000))


class ScheduleTest(unittest.TestCase):
    def test_every_rep_runs_every_task_in_every_arm_back_to_back(self):
        trials = tb_node.make_schedule(TASKS, ARMS, 5, 20261207)
        self.assertEqual(len(trials), 5 * 3 * 3)
        self.assertEqual([t["seq"] for t in trials], list(range(1, 46)))
        for i in range(0, len(trials), 3):
            group = trials[i:i + 3]
            self.assertEqual(len({(t["rep"], t["task"]) for t in group}), 1)
            self.assertEqual(sorted(t["arm"] for t in group), ["A", "B", "C"])
        for rep in range(1, 6):
            self.assertEqual(sorted({t["task"] for t in trials if t["rep"] == rep}), sorted(x["task"] for x in TASKS))
        self.assertEqual(len({t["job"] for t in trials}), len(trials))

    def test_arm_order_rotates_per_task(self):
        trials = tb_node.make_schedule(TASKS, ARMS, 3, 1)
        for task in ("fix-git", "regex-log"):
            firsts = [t["arm"] for t in trials if t["task"] == task][0::3]
            self.assertEqual(sorted(firsts), ["A", "B", "C"])

    def test_seeded(self):
        self.assertEqual(tb_node.make_schedule(TASKS, ARMS, 5, 3), tb_node.make_schedule(TASKS, ARMS, 5, 3))
        self.assertNotEqual(tb_node.make_schedule(TASKS, ARMS, 5, 3), tb_node.make_schedule(TASKS, ARMS, 5, 4))

    def test_worst_case(self):
        t = next(t for t in tb_node.make_schedule(TASKS, ARMS, 1, 1) if t["task"] == "distribution-search")
        self.assertEqual(t["worst_s"], 3600 + 3600 + tb_node.SETUP_MARGIN_S)


class CommandTest(unittest.TestCase):
    def test_arm_flags_and_limits(self):
        s = sched()
        t = next(t for t in s["trials"] if t["arm"] == "C")
        cmd = tb_node.harbor_command(t, s, "/scratch/jobs", "172.17.0.1", "harbor")
        joined = " ".join(cmd)
        self.assertIn("--ak reasoning=off", joined)
        self.assertIn("--allow-agent-host 172.17.0.1", joined)
        self.assertIn("--cpus limit --memory limit", joined)
        self.assertIn("--n-concurrent 1", joined)
        self.assertIn(f"--job-name {t['job']}", joined)
        self.assertEqual(cmd[cmd.index("-i") + 1], t["task"])
        a = next(t for t in s["trials"] if t["arm"] == "A")
        self.assertNotIn("reasoning=", " ".join(tb_node.harbor_command(a, s, "/j", "172.17.0.1")))


class FakeHarbor:
    """Makes each job's directory and result.json, as Harbor does."""

    def __init__(self, clock=None, reward=1.0, step_s=0):
        self.calls = []
        self.clock = clock
        self.reward = reward
        self.step_s = step_s

    def __call__(self, cmd, log_path):
        jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
        job, task = cmd[cmd.index("--job-name") + 1], cmd[cmd.index("-i") + 1]
        self.calls.append(job)
        d = jobs / job / f"{task}__abc"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": self.reward}},
                                                   "exception_info": None}))
        if self.clock:
            self.clock.advance(self.step_s)
        return 0


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += datetime.timedelta(seconds=s)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.jobs = Path(self.dir.name) / "jobs"

    def runner(self, s, clock, fake):
        return tb_node.Runner(s, self.jobs, "172.17.0.1", "harbor", now_fn=clock, execute=fake, out=io.StringIO())

    def records(self, name="results.jsonl"):
        return [json.loads(l) for l in (self.jobs / name).read_text().splitlines()]

    def test_runs_all_in_order_and_records(self):
        s = sched(k=1)
        fake = FakeHarbor()
        code = self.runner(s, Clock(at(10, 0)), fake).run()
        self.assertEqual(code, 0)
        self.assertEqual(fake.calls, [t["job"] for t in s["trials"]])
        recs = self.records()
        self.assertEqual([r["seq"] for r in recs], [1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(recs[0]["harbor_exit"], 0)
        self.assertEqual(recs[0]["trials"][0]["reward"], 1.0)

    def test_stops_before_a_window_and_resumes_after(self):
        s = sched(k=1)
        clock = Clock(at(4, 0))
        fake = FakeHarbor(clock, step_s=1200)
        code = self.runner(s, clock, fake).run()
        self.assertEqual(code, tb_node.EXIT_WINDOW)
        first = list(fake.calls)
        self.assertTrue(first)
        # No trial started whose worst case could reach 06:00.
        self.assertLess(len(first), len(s["trials"]))
        recs = self.records()
        for r in recs:
            start = datetime.datetime.fromisoformat(r["started"])
            self.assertLessEqual(start + datetime.timedelta(seconds=r["worst_s"]), at(6, 0))
        clock.t = at(9, 10)
        fake2 = FakeHarbor(clock, step_s=600)
        self.runner(s, clock, fake2).run()
        self.assertFalse(set(first) & set(fake2.calls))
        self.assertEqual(sorted(r["seq"] for r in self.records()), list(range(1, 10)))

    def test_never_reruns_and_records_interrupted(self):
        s = sched(k=1)
        (self.jobs / s["trials"][0]["job"]).mkdir(parents=True)  # a chunk killed mid-trial
        fake = FakeHarbor()
        self.runner(s, Clock(at(10, 0)), fake).run()
        self.assertNotIn(s["trials"][0]["job"], fake.calls)
        recs = self.records()
        self.assertTrue(recs[0]["interrupted"])
        self.assertEqual(len(recs), 9)
        fake2 = FakeHarbor()
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake2).run(), 0)
        self.assertEqual(fake2.calls, [])
        self.assertEqual(len(self.records()), 9)

    def test_max_trials(self):
        s = sched(k=1)
        fake = FakeHarbor()
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake).run(max_trials=4), tb_node.EXIT_MAX_TRIALS)
        self.assertEqual(len(fake.calls), 4)

    def test_parallel_runs_all_and_memory_cap(self):
        s = sched(k=2)
        fake = FakeHarbor()
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake).run(parallel=3), 0)
        self.assertEqual(sorted(fake.calls), sorted(t["job"] for t in s["trials"]))
        with self.assertRaises(SystemExit):
            self.runner(s, Clock(at(10, 0)), FakeHarbor()).run(parallel=10)

    def test_smoke_is_uncounted_and_never_reuses_a_name(self):
        s = sched(k=1)
        fake = FakeHarbor()
        r = self.runner(s, Clock(at(10, 0)), fake)
        self.assertEqual(r.smoke(), 0)
        self.assertEqual(r.smoke(), 0)
        self.assertEqual(fake.calls, ["smoke1-A-fix-git", "smoke2-A-fix-git"])
        self.assertFalse((self.jobs / "results.jsonl").exists())
        self.assertEqual([x["seq"] for x in self.records("smoke.jsonl")], [0, 0])

    def test_status(self):
        s = sched(k=1)
        self.runner(s, Clock(at(10, 0)), FakeHarbor()).run(max_trials=3)
        st = tb_node.status(s, self.jobs, at(5, 50))
        self.assertEqual(sum(r["done"] for r in st["arms"].values()), 3)
        self.assertEqual(st["next"]["seq"], 4)
        self.assertFalse(st["next_fits_now"])


class ArmcheckTest(unittest.TestCase):
    EXPECT = {"A": {"reasoning_budget_tokens": 2048, "chat_template_kwargs": None},
              "C": {"reasoning_budget_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}}}

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.jobs = Path(self.dir.name)
        self.sched = {"arms": {k: {"harbor_args": [], "expect": v} for k, v in self.EXPECT.items()}}
        self.relay, self.results = [], []

    def trial(self, seq, arm, calls):
        job = f"{arm}-r1-t{seq}"
        led = self.jobs / job / "t__x" / "agent" / "aos-state" / "run"
        led.mkdir(parents=True)
        lines = []
        for i, (sha, fields, status) in enumerate(calls):
            lines.append(json.dumps({"seq": 2 * i + 1, "phase": "start", "request_sha256": sha}))
            lines.append(json.dumps({"seq": 2 * i + 2, "phase": "outcome", "start": 2 * i + 1}))
            if fields is not None:
                self.relay.append({"method": "POST", "body_sha256": sha, "status": status, "fields": fields})
        (led / "calls.jsonl").write_text("\n".join(lines) + "\n")
        self.results.append({"seq": seq, "arm": arm, "job": job})

    def check(self):
        self.relay.append({"method": "GET", "path": "/v1/models", "status": 200})
        (self.jobs / "relay.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.relay))
        (self.jobs / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.results))
        return tb_node.armcheck(self.sched, self.jobs)

    def test_matching_arms_pass(self):
        self.trial(1, "A", [("a1", {"reasoning_budget_tokens": 2048, "max_tokens": 8000}, 200),
                            ("a2", {"reasoning_budget_tokens": 2048}, 200)])
        self.trial(2, "C", [("c1", {"reasoning_budget_tokens": 2048,
                                    "chat_template_kwargs": {"enable_thinking": False}}, 200)])
        res = self.check()
        self.assertTrue(res["ok"], res)
        self.assertEqual((res["arms"]["A"]["calls"], res["arms"]["A"]["in_relay"]), (2, 2))

    def test_wrong_fields_missing_calls_and_errors_fail(self):
        self.trial(1, "A", [("a1", {"reasoning_budget_tokens": 2048}, 200)])
        self.trial(2, "C", [("c1", {"reasoning_budget_tokens": 2048}, 200),  # thinking not switched off
                            ("c2", None, 200),  # never reached the relay
                            ("c3", {"reasoning_budget_tokens": 2048,
                                    "chat_template_kwargs": {"enable_thinking": False}}, 502)])
        res = self.check()
        self.assertFalse(res["ok"])
        c = res["arms"]["C"]
        self.assertEqual((c["field_mismatch"], c["missing"], c["not_200"]), (1, 1, 1))
        self.assertEqual(c["examples"][0]["sent"], {"chat_template_kwargs": None})


class ScheduleCliTest(unittest.TestCase):
    def test_writes_the_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            plan = Path(d) / "plan.json"
            plan.write_text(json.dumps({"dataset": "terminal-bench@2.0", "tasks": TASKS, "arms": ARMS,
                                        "smoke": {"task": "fix-git", "arm": "A"}}))
            out = Path(d) / "schedule.json"
            with unittest.mock.patch("sys.stdout", io.StringIO()):
                tb_node.main(["schedule", "--plan", str(plan), "--k", "5", "--seed", "11", "--out", str(out)])
            s = json.loads(out.read_text())
            self.assertEqual((s["k"], s["seed"], len(s["trials"])), (5, 11, 45))


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
