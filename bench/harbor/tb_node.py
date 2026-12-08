"""Driver for Terminal-Bench runs on a Linux node (run-tb-node.sh calls it).

It runs a frozen schedule of trials, one Harbor job per trial, in schedule
order, in chunks that never span the node's quiet windows:

- Before it starts a trial it checks that the trial's worst case (agent
  timeout + verifier timeout + a setup margin) ends before the next quiet
  window (06:00-07:00 and 08:55-09:10 Pacific). If not, it starts nothing
  more, waits for the trials already running, and exits 10. The Ray job
  ends with it, and the next chunk is submitted after the window.
- A trial whose job directory exists has started before and is never run
  again; one that has no record (a chunk killed mid-trial) is recorded as
  interrupted. So any chunk can be resubmitted and resumes where the last
  one stopped.
- --max-trials ends a chunk after that many trials (exit 11).

Each finished trial appends one line to <jobs>/results.jsonl: the trial's
identity, its Harbor exit, wall time, and each Harbor trial's reward and
exception type from its result.json. Smoke trials go to smoke.jsonl.

    python3 -I tb_node.py schedule --tasks-file T --arms-file A --k 5 --seed S --out schedule.json
    python3 -I tb_node.py run    --schedule F --jobs-dir D --agent-host G [--parallel N] [--max-trials M]
    python3 -I tb_node.py smoke  --schedule F --jobs-dir D --agent-host G
    python3 -I tb_node.py status --schedule F --jobs-dir D
    python3 -I tb_node.py armcheck --schedule F --jobs-dir D [--smoke]

armcheck checks what each arm sent: every model call in a recorded trial's
AOS ledger (calls.jsonl, by request_sha256) must appear in the relay's
record (by body_sha256) with status 200 and with the arm's "expect" fields
exactly (a null expect means the field was not sent).
"""

import argparse
import datetime
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

PACIFIC = "America/Los_Angeles"
# The node's quiet windows, Pacific: no job may be running inside them.
QUIET_WINDOWS = (((6, 0), (7, 0)), ((8, 55), (9, 10)))
SETUP_MARGIN_S = 600
# Memory the driver, Harbor and the relay need beside the task containers.
HOST_MEMORY_MB = 2048
MEMORY_CAP_MB = 20 * 1024
EXIT_WINDOW = 10
EXIT_MAX_TRIALS = 11


def pacific():
    from zoneinfo import ZoneInfo
    return ZoneInfo(PACIFIC)


def now_pacific():
    return datetime.datetime.now(pacific())


def window_conflict(now, worst_s, windows=QUIET_WINDOWS):
    """The start of the first quiet window that [now, now + worst_s) touches,
    or None. now must be timezone-aware in Pacific time."""
    end = now + datetime.timedelta(seconds=worst_s)
    for days in range(0, 3):
        day = (now + datetime.timedelta(days=days)).date()
        for (h0, m0), (h1, m1) in windows:
            lo = datetime.datetime(day.year, day.month, day.day, h0, m0, tzinfo=now.tzinfo)
            hi = datetime.datetime(day.year, day.month, day.day, h1, m1, tzinfo=now.tzinfo)
            if now < hi and end > lo:
                return lo
    return None


def make_schedule(tasks, arms, k, seed):
    """Trials in run order. Each repeat runs every task once in every arm, the
    arms of one task back to back (so drift over time falls on all arms
    alike). The task order is shuffled per repeat; each task's arm order
    rotates from repeat to repeat."""
    names = [t["task"] for t in tasks]
    by_name = {t["task"]: t for t in tasks}
    arm_names = list(arms)
    rng = random.Random(seed)
    trials = []
    for rep in range(1, k + 1):
        order = names[:]
        rng.shuffle(order)
        for task in order:
            shift = (rep - 1 + names.index(task)) % len(arm_names)
            for arm in arm_names[shift:] + arm_names[:shift]:
                t = by_name[task]
                trials.append({
                    "seq": len(trials) + 1, "rep": rep, "task": task, "arm": arm,
                    "job": f"{arm}-r{rep}-{task}",
                    "worst_s": int(t["agent_timeout_s"] + t["verifier_timeout_s"] + SETUP_MARGIN_S),
                    "memory_mb": t["memory_mb"],
                })
    return trials


def harbor_command(trial, sched, jobs_dir, agent_host, harbor="harbor", job=None):
    arm = sched["arms"][trial["arm"]]
    return [harbor, "run",
            "--dataset", sched["dataset"],
            "--agent", "aos_agent:AOSAgent",
            *arm["harbor_args"],
            "--n-concurrent", "1",
            "--allow-agent-host", agent_host,
            "--cpus", "limit", "--memory", "limit",
            "--jobs-dir", str(jobs_dir),
            "--job-name", job or trial["job"],
            "-i", trial["task"],
            "--yes"]


def trial_outcomes(job_dir):
    """Each Harbor trial's reward and exception type, from its result.json."""
    out = []
    for res in sorted(Path(job_dir).glob("*/result.json")):
        try:
            d = json.loads(res.read_text())
        except (OSError, ValueError):
            out.append({"trial": res.parent.name, "reward": None, "exception": "unreadable result.json"})
            continue
        rewards = (d.get("verifier_result") or {}).get("rewards") or {}
        exc = d.get("exception_info")
        out.append({"trial": res.parent.name, "reward": rewards.get("reward"),
                    "exception": (exc or {}).get("exception_type") if isinstance(exc, dict) else (exc and str(exc)[:200])})
    return out


def load_records(path):
    if not path.exists():
        return {}
    recs = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["seq"]] = r
    return recs


class Runner:
    def __init__(self, sched, jobs_dir, agent_host, harbor="harbor", now_fn=now_pacific, execute=None,
                 out=sys.stdout):
        self.sched = sched
        self.jobs = Path(jobs_dir)
        self.agent_host = agent_host
        self.harbor = harbor
        self.now = now_fn
        self.execute = execute or self._execute
        self.out = out
        self.lock = threading.Lock()
        (self.jobs / "logs").mkdir(parents=True, exist_ok=True)

    def say(self, msg):
        with self.lock:
            print(f"{self.now().strftime('%F %T %Z')} {msg}", file=self.out, flush=True)

    def _execute(self, cmd, log_path):
        with open(log_path, "w") as log:
            return subprocess.call(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

    def append(self, name, rec):
        with self.lock:
            with open(self.jobs / name, "a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")

    def one(self, trial, job, results):
        started = self.now()
        t0 = time.monotonic()
        cmd = harbor_command(trial, self.sched, self.jobs, self.agent_host, self.harbor, job)
        code = self.execute(cmd, self.jobs / "logs" / f"{job}.log")
        rec = dict(trial, job=job, started=started.isoformat(), ended=self.now().isoformat(),
                   wall_s=round(time.monotonic() - t0, 1), harbor_exit=code,
                   trials=trial_outcomes(self.jobs / job))
        self.append(results, rec)
        self.say(f"done seq {trial['seq']} {trial['task']} {trial['arm']}: exit {code}, "
                 f"rewards {[t['reward'] for t in rec['trials']]}")
        return rec

    def mark_interrupted(self):
        done = load_records(self.jobs / "results.jsonl")
        for t in self.sched["trials"]:
            if t["seq"] not in done and (self.jobs / t["job"]).exists():
                self.append("results.jsonl", dict(t, interrupted=True, trials=trial_outcomes(self.jobs / t["job"])))
                self.say(f"seq {t['seq']} {t['job']} started before but has no record: recorded as interrupted, not rerun")

    def pending(self):
        done = load_records(self.jobs / "results.jsonl")
        return [t for t in self.sched["trials"] if t["seq"] not in done and not (self.jobs / t["job"]).exists()]

    def run(self, parallel=1, max_trials=None):
        check_memory(self.sched, parallel)
        self.mark_interrupted()
        todo = self.pending()
        slots = threading.Semaphore(parallel)
        threads, started, code = [], 0, 0
        for trial in todo:
            if max_trials is not None and started >= max_trials:
                code = EXIT_MAX_TRIALS
                self.say(f"chunk ends: {max_trials} trials started")
                break
            slots.acquire()
            hit = window_conflict(self.now(), trial["worst_s"])
            if hit is not None:
                slots.release()
                code = EXIT_WINDOW
                self.say(f"chunk ends before seq {trial['seq']}: its worst case ({trial['worst_s']} s) "
                         f"would reach the quiet window at {hit.strftime('%F %H:%M %Z')}")
                break
            self.say(f"start seq {trial['seq']} rep {trial['rep']} {trial['task']} {trial['arm']}")

            def work(t=trial):
                try:
                    self.one(t, t["job"], "results.jsonl")
                finally:
                    slots.release()
            th = threading.Thread(target=work)
            th.start()
            threads.append(th)
            started += 1
        for th in threads:
            th.join()
        left = len(self.pending())
        self.say(f"chunk over: {started} trials run, {left} left")
        return code if left else 0

    def smoke(self):
        sm = self.sched["smoke"]
        trial = next(t for t in self.sched["trials"] if t["task"] == sm["task"] and t["arm"] == sm["arm"])
        trial = dict(trial, seq=0, rep=0)
        n = 1
        while (self.jobs / f"smoke{n}-{sm['arm']}-{sm['task']}").exists():
            n += 1
        job = f"smoke{n}-{sm['arm']}-{sm['task']}"
        hit = window_conflict(self.now(), trial["worst_s"])
        if hit is not None:
            self.say(f"smoke not started: its worst case would reach the quiet window at {hit.strftime('%H:%M %Z')}")
            return EXIT_WINDOW
        self.say(f"smoke {job}")
        rec = self.one(trial, job, "smoke.jsonl")
        return 0 if rec["harbor_exit"] == 0 else 1


def check_memory(sched, parallel):
    worst = max(t["memory_mb"] for t in sched["trials"])
    need = parallel * worst + HOST_MEMORY_MB
    if need > MEMORY_CAP_MB:
        raise SystemExit(f"tb_node: {parallel} trials at {worst} MiB each plus {HOST_MEMORY_MB} MiB "
                         f"is {need} MiB, over the {MEMORY_CAP_MB} MiB cap")


def status(sched, jobs_dir, now):
    jobs = Path(jobs_dir)
    done = load_records(jobs / "results.jsonl")
    rows = {}
    for t in sched["trials"]:
        r = rows.setdefault(t["arm"], {"trials": 0, "done": 0, "interrupted": 0, "reward_1": 0})
        r["trials"] += 1
        rec = done.get(t["seq"])
        if rec:
            r["done"] += 1
            r["interrupted"] += bool(rec.get("interrupted"))
            r["reward_1"] += any(x.get("reward") == 1.0 for x in rec.get("trials", []))
    nxt = next((t for t in sched["trials"] if t["seq"] not in done and not (jobs / t["job"]).exists()), None)
    out = {"arms": rows, "next": nxt and {k: nxt[k] for k in ("seq", "task", "arm", "worst_s")}}
    if nxt:
        hit = window_conflict(now, nxt["worst_s"])
        out["next_fits_now"] = hit is None
        if hit is not None:
            out["blocked_by_window_at"] = hit.isoformat()
    return out


def ledger_hashes(job_dir):
    """The request_sha256 of every call in a job's AOS ledgers."""
    out = []
    for led in sorted(Path(job_dir).glob("*/agent/aos-state/run/calls.jsonl")):
        seen = set()
        for line in led.read_text().splitlines():
            try:
                h = json.loads(line).get("request_sha256")
            except ValueError:
                continue
            if h and h not in seen:
                seen.add(h)
                out.append(h)
    return out


def armcheck(sched, jobs_dir, smoke=False):
    jobs = Path(jobs_dir)
    relay = {}
    for line in (jobs / "relay.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("method") == "POST" and r.get("body_sha256"):
            relay.setdefault(r["body_sha256"], []).append(r)
    if smoke:  # smoke records all have seq 0
        recs = {i: json.loads(l) for i, l in enumerate((jobs / "smoke.jsonl").read_text().splitlines())}
    else:
        recs = load_records(jobs / "results.jsonl")
    arms = {}
    for rec in recs.values():
        expect = sched["arms"][rec["arm"]].get("expect", {})
        row = arms.setdefault(rec["arm"], {"trials": 0, "calls": 0, "in_relay": 0, "not_200": 0,
                                           "field_mismatch": 0, "missing": 0, "examples": []})
        row["trials"] += 1
        for h in ledger_hashes(jobs / rec["job"]):
            row["calls"] += 1
            hits = relay.get(h)
            if not hits:
                row["missing"] += 1
                continue
            row["in_relay"] += 1
            if any(x.get("status") != 200 for x in hits):
                row["not_200"] += 1
            fields = hits[0].get("fields") or {}
            bad = {k: fields.get(k) for k, v in expect.items() if fields.get(k) != v}
            if bad:
                row["field_mismatch"] += 1
                if len(row["examples"]) < 3:
                    row["examples"].append({"job": rec["job"], "sent": bad})
    ok = bool(arms) and all(r["calls"] and not (r["missing"] or r["not_200"] or r["field_mismatch"])
                            for r in arms.values())
    return {"ok": ok, "arms": arms}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule")
    s.add_argument("--plan", required=True, help="JSON with dataset, tasks, arms, smoke")
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", required=True)
    for name in ("run", "smoke", "status", "armcheck"):
        p = sub.add_parser(name)
        p.add_argument("--schedule", required=True)
        p.add_argument("--jobs-dir", required=True)
        if name == "armcheck":
            p.add_argument("--smoke", action="store_true", help="check smoke.jsonl's trials")
        if name in ("run", "smoke"):
            p.add_argument("--agent-host", required=True, help="the relay's address as the containers see it")
            p.add_argument("--harbor", default=os.environ.get("HARBOR", "harbor"))
        if name == "run":
            p.add_argument("--parallel", type=int, default=1)
            p.add_argument("--max-trials", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "schedule":
        plan = json.loads(Path(a.plan).read_text())
        sched = dict(plan, k=a.k, seed=a.seed, trials=make_schedule(plan["tasks"], plan["arms"], a.k, a.seed))
        Path(a.out).write_text(json.dumps(sched, indent=1) + "\n")
        print(f"{len(sched['trials'])} trials -> {a.out}")
        return 0
    sched = json.loads(Path(a.schedule).read_text())
    if a.cmd == "armcheck":
        res = armcheck(sched, a.jobs_dir, a.smoke)
        print(json.dumps(res, indent=1))
        return 0 if res["ok"] else 1
    if a.cmd == "status":
        print(json.dumps(status(sched, a.jobs_dir, now_pacific()), indent=1))
        return 0
    runner = Runner(sched, a.jobs_dir, a.agent_host, a.harbor)
    if a.cmd == "smoke":
        return runner.smoke()
    return runner.run(a.parallel, a.max_trials)


if __name__ == "__main__":
    sys.exit(main())
