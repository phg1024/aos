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
    """Makes each job's directory and result.json, as Harbor does, and one
    model call: in the trial's AOS ledger and, unless the job is in
    UNRELAYED, in the relay's record. Jobs in BAD exit 1 with no reward."""

    def __init__(self, clock=None, reward=1.0, step_s=0, unrelayed=(), bad=None):
        self.calls = []
        self.clock = clock
        self.reward = reward
        self.step_s = step_s
        self.unrelayed = set(unrelayed)
        self.bad = bad if bad is not None else (lambda job: False)

    def __call__(self, cmd, log_path):
        jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
        job, task = cmd[cmd.index("--job-name") + 1], cmd[cmd.index("-i") + 1]
        self.calls.append(job)
        d = jobs / job / f"{task}__abc"
        led = d / "agent" / "aos-state" / "run"
        led.mkdir(parents=True)
        led.joinpath("calls.jsonl").write_text(
            json.dumps({"seq": 1, "phase": "start", "time": "2026-12-08T18:00:00Z", "request_sha256": job}) + "\n" +
            json.dumps({"seq": 2, "phase": "outcome", "start": 1, "time": "2026-12-08T18:00:05Z"}) + "\n")
        if job not in self.unrelayed:
            with open(jobs / "relay.jsonl", "a") as f:
                f.write(json.dumps({"method": "POST", "body_sha256": job, "status": 200, "fields": {}}) + "\n")
        bad = self.bad(job)
        (d / "result.json").write_text(json.dumps({"verifier_result": None if bad else {"rewards": {"reward": self.reward}},
                                                   "exception_info": None}))
        if self.clock:
            self.clock.advance(self.step_s)
        return 1 if bad else 0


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

    def test_armcheck_runs_between_repeats_and_stops_before_the_next(self):
        s = sched(k=2)
        rep1 = [t["job"] for t in s["trials"] if t["rep"] == 1]
        fake = FakeHarbor(unrelayed={rep1[4]})
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake).run(), tb_node.EXIT_ARMCHECK)
        self.assertEqual(fake.calls, rep1)  # every trial of repeat 1 ran to its end; none of repeat 2 started
        res = json.loads((self.jobs / "armcheck-r1.json").read_text())
        self.assertFalse(res["ok"])
        # The failure holds for every later chunk until it is accepted.
        again = FakeHarbor()
        self.assertEqual(self.runner(s, Clock(at(10, 0)), again).run(), tb_node.EXIT_ARMCHECK)
        self.assertEqual(again.calls, [])
        r = tb_node.Runner(s, self.jobs, "172.17.0.1", now_fn=Clock(at(10, 0)), execute=again, out=io.StringIO(),
                           accept_armcheck_through=1)
        self.assertEqual(r.run(), 0)
        self.assertEqual(len(again.calls), 9)
        self.assertTrue(json.loads((self.jobs / "armcheck-r2.json").read_text())["ok"])

    def test_armcheck_of_the_last_repeat_runs_at_the_chunk_end(self):
        s = sched(k=1)
        fake = FakeHarbor(unrelayed={s["trials"][-1]["job"]})
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake).run(), tb_node.EXIT_ARMCHECK)
        self.assertEqual(len(fake.calls), 9)

    def test_a_repeat_finished_as_a_chunk_ends_is_checked_then(self):
        s = sched(k=2)
        clock = Clock(at(10, 0))
        self.assertEqual(self.runner(s, clock, FakeHarbor()).run(max_trials=9), tb_node.EXIT_MAX_TRIALS)
        self.assertTrue(json.loads((self.jobs / "armcheck-r1.json").read_text())["ok"])

    def test_a_bad_streak_stops_between_trials(self):
        s = sched(k=2)
        fake = FakeHarbor(bad=lambda job: True)
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake).run(), tb_node.EXIT_STREAK)
        self.assertEqual(len(fake.calls), 3)
        again = FakeHarbor(bad=lambda job: True)
        self.assertEqual(self.runner(s, Clock(at(10, 0)), again).run(), tb_node.EXIT_STREAK)
        self.assertEqual(again.calls, [])
        r = tb_node.Runner(s, self.jobs, "172.17.0.1", now_fn=Clock(at(10, 0)), execute=again, out=io.StringIO(),
                           accept_streak_through=3)
        self.assertEqual(r.run(), tb_node.EXIT_STREAK)
        self.assertEqual(len(again.calls), 3)

    def test_a_good_or_interrupted_trial_breaks_no_streak_rule(self):
        s = sched(k=1)
        jobs = [t["job"] for t in s["trials"]]
        (self.jobs / jobs[2]).mkdir(parents=True)  # interrupted: left out, not a reset
        bad = {jobs[0], jobs[1], jobs[4], jobs[5]}  # bad, bad, (interrupted), good, bad, bad, good...
        fake = FakeHarbor(bad=lambda job: job in bad)
        self.assertEqual(self.runner(s, Clock(at(10, 0)), fake).run(), 0)
        bad2 = {jobs[0], jobs[1], jobs[3]}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "jobs" / jobs[2]).mkdir(parents=True)
            r = tb_node.Runner(s, Path(d) / "jobs", "172.17.0.1", now_fn=Clock(at(10, 0)),
                               execute=FakeHarbor(bad=lambda job: job in bad2), out=io.StringIO())
            self.assertEqual(r.run(), tb_node.EXIT_STREAK)  # 1, 2, (3 interrupted), 4: a streak of three

    def test_records_carry_the_trials_context(self):
        s = sched(k=1)
        self.runner(s, Clock(at(10, 0)), FakeHarbor()).run(max_trials=1)
        (rec,) = self.records()
        self.assertEqual((rec["context"]["compacted"], rec["context"]["context_refusals"]), (0, 0))

    def test_status_counts_compactions_and_the_largest_prompt_per_arm(self):
        s = sched(k=1)
        self.runner(s, Clock(at(10, 0)), FakeHarbor()).run(max_trials=3)
        first = s["trials"][0]
        write_context(self.jobs / first["job"], events=["memory.compacted", "memory.compaction_forced"],
                      outcomes=[(5000, None), (0, REFUSED)])
        row = tb_node.status(s, self.jobs, at(10, 0))["arms"][first["arm"]]
        self.assertEqual((row["compacted"], row["compaction_forced"], row["max_prompt_tokens"], row["context_refusals"]),
                         (1, 1, 5000, 1))

    def test_status(self):
        s = sched(k=1)
        self.runner(s, Clock(at(10, 0)), FakeHarbor()).run(max_trials=3)
        st = tb_node.status(s, self.jobs, at(5, 50))
        self.assertEqual(sum(r["done"] for r in st["arms"].values()), 3)
        self.assertEqual(st["next"]["seq"], 4)
        self.assertFalse(st["next_fits_now"])
        self.assertEqual((st["relay"]["rows"], st["relay"]["ok"], st["relay"]["stop"]), (3, 3, 0))

    def test_status_counts_relay_kinds_and_lists_only_stops(self):
        rows = [{"t": "a", "src": "172.20.0.2", "method": "POST", "path": "/v1/chat/completions", "status": 200},
                {"t": "b", "method": "POST", "status": 200, "client_error": "BrokenPipeError",
                 "upstream_complete": False, "resp_bytes": 992},
                {"t": "c", "method": "POST", "status": 502, "error": "BrokenPipeError", "resp_bytes": 992},
                {"t": "d", "src": "192.0.2.71", "method": "GET", "path": "/v1/models", "status": 403,
                 "refused": "source outside the docker bridges"},
                {"t": "e", "method": "POST", "status": 502, "error": "ConnectionRefusedError", "resp_bytes": 0},
                {"t": "f", "method": "POST", "status": 502, "error": "BrokenPipeError", "resp_bytes": 0}]
        self.assertEqual([tb_node.relay_kind(r) for r in rows],
                         ["ok", "client_error", "legacy_client_gone", "stop", "stop", "stop"])
        self.jobs.mkdir(parents=True, exist_ok=True)
        (self.jobs / "relay.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        rel = tb_node.status(sched(k=1), self.jobs, at(10, 0))["relay"]
        self.assertEqual({k: rel[k] for k in ("rows", "ok", "stop", "client_error", "legacy_client_gone")},
                         {"rows": 6, "ok": 1, "stop": 3, "client_error": 1, "legacy_client_gone": 1})
        self.assertEqual([r["t"] for r in rel["stop_rows"]], ["d", "e", "f"])
        self.assertNotIn("src", json.dumps(rel))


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


    C_FIELDS = {"reasoning_budget_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}}

    def test_client_gone_rows_are_accepted_and_listed(self):
        self.trial(1, "C", [("c1", self.C_FIELDS, 200)])
        self.relay.append({"method": "POST", "body_sha256": "c1", "status": 200, "fields": self.C_FIELDS,
                           "client_error": "BrokenPipeError", "upstream_complete": False, "resp_bytes": 992,
                           "t": "2026-12-08T06:20:16+00:00"})
        self.trial(2, "C", [("c2", None, None)])  # only the legacy row below
        self.relay.append({"method": "POST", "body_sha256": "c2", "status": 502, "error": "BrokenPipeError",
                           "resp_bytes": 992, "fields": self.C_FIELDS, "t": "2026-12-08T06:21:00+00:00"})
        res = self.check()
        self.assertTrue(res["ok"], res)
        c = res["arms"]["C"]
        self.assertEqual((c["client_error"], c["legacy_client_gone"], c["not_200"]), (1, 1, 0))
        new, old = res["client_gone"]
        self.assertEqual((new["kind"], new["status"], new["client_error"], new["job"], new["accepted"]),
                         ("client_error", 200, "BrokenPipeError", "C-r1-t1", True))
        self.assertNotIn("note", new)
        self.assertEqual((old["kind"], old["job"], old["accepted"], old["note"]),
                         ("legacy_client_gone", "C-r1-t2", True, "legacy client-gone, upstream status not recorded"))

    def test_a_legacy_row_with_wrong_fields_fails(self):
        self.trial(1, "C", [("c1", self.C_FIELDS, 200), ("c2", None, None)])
        self.relay.append({"method": "POST", "body_sha256": "c2", "status": 502, "error": "BrokenPipeError",
                           "resp_bytes": 992, "fields": {"reasoning_budget_tokens": 2048}})
        res = self.check()
        self.assertFalse(res["ok"])
        self.assertEqual(res["arms"]["C"]["not_200"], 1)
        self.assertFalse(res["client_gone"][0]["accepted"])

    def test_a_client_gone_row_outside_every_ledger_is_placed_by_time(self):
        # The agent was killed mid-call, so its ledger never got the call.
        self.trial(1, "C", [("c1", self.C_FIELDS, 200)])
        self.results[-1].update(started="2026-12-07T22:05:43-08:00", ended="2026-12-07T22:20:49-08:00")
        self.relay.append({"method": "POST", "body_sha256": "zz", "status": 502, "error": "BrokenPipeError",
                           "resp_bytes": 992, "fields": self.C_FIELDS, "t": "2026-12-08T06:20:16.500000+00:00"})
        res = self.check()
        self.assertTrue(res["ok"], res)
        (row,) = res["client_gone"]
        self.assertEqual((row["job"], row["arm"], row["in_ledger"], row["accepted"]), ("C-r1-t1", "C", False, True))
        # The same row with the wrong arm's fields fails the check.
        self.relay[-2]["fields"] = {"reasoning_budget_tokens": 2048}
        res = self.check()
        self.assertFalse(res["ok"])

    def test_a_client_error_on_a_non_200_answer_is_not_accepted(self):
        self.trial(1, "A", [("a1", {"reasoning_budget_tokens": 2048}, None)])
        self.relay.append({"method": "POST", "body_sha256": "a1", "status": 500, "client_error": "BrokenPipeError",
                           "upstream_complete": True, "resp_bytes": 10, "fields": {"reasoning_budget_tokens": 2048}})
        res = self.check()
        self.assertFalse(res["ok"])
        self.assertEqual(res["arms"]["A"]["not_200"], 1)


    def interrupted_trial(self, seq, arm, entries, interrupted=True, log_mtime=None):
        """A trial whose ledger holds ENTRIES: (sha, start time, outcome) with
        outcome None (none written), "ok" or an error; relayed shas start
        with "r"."""
        job = f"{arm}-r1-t{seq}"
        led = self.jobs / job / "t__x" / "agent" / "aos-state" / "run"
        led.mkdir(parents=True)
        lines, n = [], 0
        for sha, start, outcome in entries:
            n += 1
            lines.append({"seq": n, "phase": "start", "time": start, "request_sha256": sha})
            if outcome is not None:
                n += 1
                end = outcome if isinstance(outcome, tuple) else ("ok", start)
                rec = {"seq": n, "phase": "outcome", "start": n - 1, "time": end[1]}
                if end[0] != "ok":
                    rec["error"] = end[0]
                lines.append(rec)
            if sha.startswith("r"):
                self.relay.append({"method": "POST", "body_sha256": sha, "status": 200, "fields": self.C_FIELDS})
        (led / "calls.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
        rec = {"seq": seq, "rep": 1, "arm": arm, "job": job}
        if interrupted:
            rec["interrupted"] = True
        self.results.append(rec)
        if log_mtime is not None:
            (self.jobs / "logs").mkdir(exist_ok=True)
            log = self.jobs / "logs" / f"{job}.log"
            log.write_text("")
            ts = datetime.datetime.fromisoformat(log_mtime).timestamp()
            import os
            os.utime(log, (ts, ts))

    SIG = "terminated by signal (SIGTERM)"

    def test_an_interrupted_trials_last_call_killed_with_the_relay_is_accepted(self):
        # Seq 22's case: the last start at 22:20:48.47, its signal outcome 1.08 s later.
        self.interrupted_trial(22, "C", [("r1", "2026-12-08T06:20:30.1Z", "ok"),
                                         ("u2", "2026-12-08T06:20:48.470123456Z",
                                          (self.SIG, "2026-12-08T06:20:49.550987654Z"))])
        res = self.check()
        self.assertTrue(res["ok"], res)
        c = res["arms"]["C"]
        self.assertEqual((c["calls"], c["in_relay"], c["interrupted_not_relayed"], c["missing"]), (2, 1, 1, 0))
        (item,) = res["interrupted_not_relayed"]
        self.assertEqual((item["job"], item["note"], item["interrupt_from"], item["outcome"]),
                         ("C-r1-t22", "interrupted, not relayed", "ledger signal outcome", self.SIG))

    def test_with_no_outcome_the_harbor_log_dates_the_interrupt(self):
        self.interrupted_trial(25, "C", [("r1", "2026-12-08T07:00:00Z", "ok"), ("u2", "2026-12-08T07:01:00Z", None)],
                               log_mtime="2026-12-08T07:01:04+00:00")
        res = self.check()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["interrupted_not_relayed"][0]["interrupt_from"], "harbor log mtime")

    def test_unrelayed_calls_that_do_not_fit_the_rule_fail(self):
        cases = {
            "started long before the interrupt": dict(entries=[("u1", "2026-12-08T07:00:00Z", None)],
                                                      log_mtime="2026-12-08T07:01:00+00:00"),
            "not the last start": dict(entries=[("u1", "2026-12-08T07:00:00Z", None),
                                                ("r2", "2026-12-08T07:00:01Z", None)],
                                       log_mtime="2026-12-08T07:00:02+00:00"),
            "answered": dict(entries=[("u1", "2026-12-08T07:00:00Z", ("ok", "2026-12-08T07:00:01Z"))],
                             log_mtime="2026-12-08T07:00:02+00:00"),
            "other error": dict(entries=[("u1", "2026-12-08T07:00:00Z", ("context deadline exceeded",
                                                                         "2026-12-08T07:00:01Z"))],
                                log_mtime="2026-12-08T07:00:02+00:00"),
            "no evidence of the interrupt time": dict(entries=[("u1", "2026-12-08T07:00:00Z", None)]),
            "a trial that completed": dict(entries=[("u1", "2026-12-08T07:00:00Z",
                                                     (self.SIG, "2026-12-08T07:00:01Z"))], interrupted=False),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                self.setUp()
                self.interrupted_trial(30, "C", **kw)
                res = self.check()
                self.assertFalse(res["ok"], res)
                self.assertEqual(res["arms"]["C"]["missing"], 1)
                self.assertEqual(res["interrupted_not_relayed"], [])

    CTX = ("400 Bad Request: invalid_request_error: request exceeds the context window: prompt (262846 tokens) "
           "leaves no room to answer in the context (262144); requests are never truncated")

    def refusal_trial(self, seq, arm, calls):
        """A trial whose ledger holds CALLS: (sha, outcome error or None for
        an answer, relay status, relay fields), in order."""
        job = f"{arm}-r2-t{seq}"
        led = self.jobs / job / "t__x" / "agent" / "aos-state" / "run"
        led.mkdir(parents=True)
        lines = []
        for i, (sha, err, status, fields) in enumerate(calls):
            t = f"2026-12-08T08:36:{10 + i:02d}.5Z"
            lines.append({"seq": 2 * i + 1, "phase": "start", "time": t, "request_sha256": sha})
            out = {"seq": 2 * i + 2, "phase": "outcome", "start": 2 * i + 1, "time": t}
            if err:
                out.update(error=err, error_status=400, error_final=True)
            lines.append(out)
            self.relay.append({"t": t, "method": "POST", "body_sha256": sha, "status": status, "fields": fields})
        (led / "calls.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
        self.results.append({"seq": seq, "rep": 2, "arm": arm, "job": job})

    def test_a_final_context_window_refusal_is_accepted_and_listed(self):
        # Seq 46's case: the trial's last call, a 400 with arm C's fields.
        self.refusal_trial(46, "C", [("c1", None, 200, self.C_FIELDS), ("c2", self.CTX, 400, self.C_FIELDS)])
        res = self.check()
        self.assertTrue(res["ok"], res)
        c = res["arms"]["C"]
        self.assertEqual((c["calls"], c["in_relay"], c["context_refusal"], c["not_200"]), (2, 2, 1, 0))
        (item,) = res["context_refusal"]
        self.assertEqual((item["job"], item["seq"], item["status"], item["note"], item["prompt_tokens"]),
                         ("C-r2-t46", 46, 400, "context-window refusal", 262846))

    def test_a_refusal_without_a_token_count_is_listed_without_one(self):
        self.refusal_trial(46, "C", [("c1", "request exceeds the context window", 400, self.C_FIELDS)])
        res = self.check()
        self.assertTrue(res["ok"], res)
        self.assertNotIn("prompt_tokens", res["context_refusal"][0])

    def test_non_200_answers_that_are_not_a_final_refusal_fail(self):
        other = "400 Bad Request: invalid_request_error: tools[0] has no name"
        cases = {
            "another 400": [("c1", other, 400, self.C_FIELDS)],
            "a refusal relayed as another status": [("c1", self.CTX, 500, self.C_FIELDS)],
            "a mismatching field": [("c1", self.CTX, 400, {"reasoning_budget_tokens": 2048})],
            "not the last call": [("c1", self.CTX, 400, self.C_FIELDS), ("c2", None, 200, self.C_FIELDS)],
            "a 400 the ledger records as answered": [("c1", None, 400, self.C_FIELDS)],
        }
        for name, calls in cases.items():
            with self.subTest(name):
                self.setUp()
                self.refusal_trial(46, "C", calls)
                res = self.check()
                self.assertFalse(res["ok"], res)
                self.assertEqual((res["arms"]["C"]["not_200"], res["arms"]["C"]["context_refusal"]), (1, 0))
                self.assertEqual(res["context_refusal"], [])

    def test_status_counts_context_refusals_per_arm(self):
        self.refusal_trial(1, "C", [("c1", None, 200, self.C_FIELDS), ("c2", self.CTX, 400, self.C_FIELDS)])
        self.refusal_trial(2, "A", [("a1", None, 200, {"reasoning_budget_tokens": 2048})])
        self.check()
        s = dict(self.sched, trials=[{"seq": 1, "arm": "C", "job": "C-r2-t1"},
                                     {"seq": 2, "arm": "A", "job": "A-r2-t2"}])
        st = tb_node.status(s, self.jobs, datetime.datetime(2026, 12, 8, 10, 0, tzinfo=datetime.timezone.utc))
        self.assertEqual((st["arms"]["C"]["context_refusals"], st["arms"]["A"]["context_refusals"]), (1, 0))

    def test_go_times_parse(self):
        t = tb_node._when("2026-12-08T06:20:48.470123456Z")
        self.assertEqual(t, datetime.datetime(2026, 12, 8, 6, 20, 48, 470123, tzinfo=datetime.timezone.utc))
        self.assertEqual(tb_node._when("2026-12-07T22:20:49-08:00").utcoffset(), datetime.timedelta(hours=-8))
        self.assertIsNone(tb_node._when("2026-12-07T22:20:49"))
        self.assertIsNone(tb_node._when(None))


class PerTaskKTest(unittest.TestCase):
    def test_a_task_with_its_own_k_is_in_its_first_k_repeats_only(self):
        tasks = [dict(TASKS[1]), dict(TASKS[2], k=3)]
        trials = tb_node.make_schedule(tasks, {"C": ARMS["C"]}, 5, 20261208)
        self.assertEqual(sorted(t["rep"] for t in trials if t["task"] == "regex-log"), [1, 2, 3])
        self.assertEqual(sorted(t["rep"] for t in trials if t["task"] == "distribution-search"), [1, 2, 3, 4, 5])
        self.assertEqual([t["seq"] for t in trials], list(range(1, 9)))

    def test_run_2s_schedule_regenerates_unchanged(self):
        root = HERE.parent.parent / "reports" / "terminal-bench" / "ch15-reasoning-node"
        plan = json.loads((root / "plan.json").read_text())
        frozen = json.loads((root / "schedule.json").read_text())
        self.assertEqual(tb_node.make_schedule(plan["tasks"], plan["arms"], frozen["k"], frozen["seed"]), frozen["trials"])


def write_context(job_dir, events=(), outcomes=()):
    """A trial's kernel events.json (event types) and ledger outcomes
    ((prompt_tokens, error) pairs) under JOB_DIR."""
    state = Path(job_dir) / "t__x" / "agent" / "aos-state"
    (state / "kernel").mkdir(parents=True, exist_ok=True)
    (state / "kernel" / "events.json").write_text(json.dumps([{"id": str(i), "type": e} for i, e in enumerate(events)]))
    (state / "run").mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (tokens, error) in enumerate(outcomes):
        lines.append({"seq": 2 * i + 1, "phase": "start", "request_sha256": f"h{i}", "prompt_tokens": 0})
        out = {"seq": 2 * i + 2, "phase": "outcome", "start": 2 * i + 1, "prompt_tokens": tokens}
        if error:
            out["error"] = error
        lines.append(out)
    (state / "run" / "calls.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))


REFUSED = ("400 Bad Request: invalid_request_error: request exceeds the context window: prompt (262846 tokens) "
           "leaves no room to answer in the context (262144); requests are never truncated")


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.jobs = Path(self.dir.name)

    def test_trial_context_counts_events_prompts_and_refusals(self):
        write_context(self.jobs / "j", events=["run.started", "memory.handoff", "memory.compacted", "memory.handoff",
                                               "memory.compaction_forced", "memory.compacted", "tool.started"],
                      outcomes=[(1200, None), (261423, None), (0, REFUSED), (0, "context deadline exceeded")])
        self.assertEqual(tb_node.trial_context(self.jobs / "j"), {
            "compacted": 2, "compaction_forced": 1, "handoffs": 2, "answered": 2, "max_prompt_tokens": 261423,
            "context_refusals": 1, "max_refused_prompt_tokens": 262846})

    def test_a_job_without_aos_state_has_an_empty_context(self):
        (self.jobs / "j").mkdir()
        ctx = tb_node.trial_context(self.jobs / "j")
        self.assertEqual((ctx["compacted"], ctx["max_prompt_tokens"], ctx["context_refusals"]), (0, None, 0))

    def report(self, trials):
        """Records for TRIALS: (seq, context kwargs, interrupted)."""
        s = {"arms": {"C": {}}, "trials": []}
        recs = []
        for seq, ctx, interrupted in trials:
            job = f"C-r{seq}-distribution-search"
            s["trials"].append({"seq": seq, "rep": seq, "task": "distribution-search", "arm": "C", "job": job})
            write_context(self.jobs / job, **ctx)
            rec = {"seq": seq, "arm": "C", "job": job, "harbor_exit": 0, "wall_s": 100.0, "trials": [{"reward": 1.0}]}
            if interrupted:
                rec["interrupted"] = True
            recs.append(rec)
        (self.jobs / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        return tb_node.report(s, self.jobs, 262144)

    def test_report_verdicts(self):
        compacted = dict(events=["memory.handoff", "memory.compacted"], outcomes=[(150000, None), (210500, None), (90000, None)])
        small = dict(outcomes=[(30000, None)])
        cases = {
            "validated": [(1, compacted, False), (2, small, False)],
            "inconclusive": [(1, small, False), (2, small, False)],
            "failed": [(1, compacted, False), (2, dict(outcomes=[(200000, None), (0, REFUSED)]), False)],
        }
        for verdict, trials in cases.items():
            with self.subTest(verdict):
                self.setUp()
                res = self.report(trials)
                self.assertEqual(res["summary"]["verdict"], verdict, res["summary"])
        res = self.report([(1, compacted, False), (2, small, False)])
        self.assertEqual((res["summary"]["max_prompt_tokens"], res["summary"]["compactions"], res["rows"][0]["reward"]),
                         (210500, 1, 1.0))

    def test_a_prompt_at_the_window_fails_and_an_interrupted_trial_is_not_counted(self):
        res = self.report([(1, dict(events=["memory.compacted"], outcomes=[(262144, None)]), False)])
        self.assertEqual((res["summary"]["verdict"], res["summary"]["at_or_over_window"]),
                         ("failed", ["C-r1-distribution-search"]))
        self.setUp()
        res = self.report([(1, dict(events=["memory.compacted"], outcomes=[(100000, None)]), False),
                           (2, dict(outcomes=[(0, REFUSED)]), True)])
        self.assertEqual((res["summary"]["verdict"], res["summary"]["counted"], res["summary"]["recorded"]),
                         ("validated", 1, 2))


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
