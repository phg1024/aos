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
- Between trials, never during one, it applies two stop rules. Once every
  trial of a repeat has a record, it runs armcheck over that repeat
  (written to armcheck-r<rep>.json) before it starts another trial; on a
  failure it starts nothing more and exits 12. If the last 3 recorded
  trials (interrupted ones skipped) each had a nonzero Harbor exit or a
  missing reward, it starts nothing more and exits 13. A failure stops
  every chunk after it too, until it is cleared on the command line:
  --accept-armcheck-through R skips the check for repeats 1..R, and
  --accept-streak-through S leaves trials with seq <= S out of the streak.

Each finished trial appends one line to <jobs>/results.jsonl: the trial's
identity, its Harbor exit, wall time, each Harbor trial's reward and
exception type from its result.json, and what its AOS state says about its
context ("context", trial_context): memory.compacted, memory.compaction_forced
and memory.handoff event counts from the kernel's events.json, and from the
model-call ledger the largest prompt the server counted for an answered
call and the context-window refusals. Smoke trials go to smoke.jsonl.

A task in the plan may carry its own "k", below the run's: it is in
repeats 1..k only. A plan without one schedules as before.

report prints one row per recorded trial with its reward, wall and context,
and a compaction verdict: "validated" when some counted trial compacted and
none was refused for its context or sent a prompt of --window tokens or
more, "inconclusive" when none was refused or reached the window but none
compacted either, "failed" otherwise.

    python3 -I tb_node.py schedule --tasks-file T --arms-file A --k 5 --seed S --out schedule.json
    python3 -I tb_node.py run    --schedule F --jobs-dir D --agent-host G [--parallel N] [--max-trials M]
    python3 -I tb_node.py smoke  --schedule F --jobs-dir D --agent-host G
    python3 -I tb_node.py status --schedule F --jobs-dir D
    python3 -I tb_node.py armcheck --schedule F --jobs-dir D [--smoke]
    python3 -I tb_node.py report --schedule F --jobs-dir D [--window 262144]

armcheck checks what each arm sent: every model call in a recorded trial's
AOS ledger (calls.jsonl, by request_sha256) must appear in the relay's
record (by body_sha256) with status 200 and with the arm's "expect" fields
exactly (a null expect means the field was not sent).

Relay rows are of four kinds (relay_kind): "stop" (status 403 or 502: the
run's stop rule), "client_error" (the client went away while the answer
was written back, e.g. an agent killed at its timeout; status is Strata's),
"legacy_client_gone" (the same case as the relay logged it before the
client/upstream split: status 502, error BrokenPipeError, resp_bytes > 0;
its upstream status was not recorded), and "ok". Client-gone rows are not
stops. status counts the kinds and lists the stop rows; armcheck accepts a
client_error row with status 200, and a legacy row only if its fields
match the arm's expect, and lists both by name.

armcheck accepts one non-200 answer: a context-window refusal. Every
non-200 row for the call is a 400 with the arm's expect fields, and the
ledger holds the call as its last start with an outcome containing
"request exceeds the context window" (Strata refuses a prompt that leaves
no room to answer; AOS stops there). It lists them as "context-window
refusal" with the prompt's tokens where the outcome gives them; status
counts them per arm.
"""

import argparse
import datetime
import json
import os
import random
import re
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
EXIT_ARMCHECK = 12
EXIT_STREAK = 13
# The bad-streak rule: this many recorded trials in a row, each with a
# nonzero Harbor exit or a missing reward.
BAD_STREAK = 3
# A call of an interrupted trial may be missing from the relay only if it
# started this close to the interrupt (see armcheck).
INTERRUPT_WINDOW_S = 10
SIGNAL_OUTCOME = "terminated by signal"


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
        order = [n for n in names if rep <= by_name[n].get("k", k)]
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


def trial_context(job_dir):
    """What a job's AOS state says about its context: the memory.compacted,
    memory.compaction_forced and memory.handoff events in its kernel log
    (events.json), and from its model-call ledger the answered calls, the
    largest prompt the server counted for one, and the context-window
    refusals with the largest refused prompt their errors give."""
    out = {"compacted": 0, "compaction_forced": 0, "handoffs": 0, "answered": 0, "max_prompt_tokens": None,
           "context_refusals": 0, "max_refused_prompt_tokens": None}
    kinds = {"memory.compacted": "compacted", "memory.compaction_forced": "compaction_forced",
             "memory.handoff": "handoffs"}
    for path in sorted(Path(job_dir).glob("*/agent/aos-state/kernel/events.json")):
        try:
            events = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for e in events if isinstance(events, list) else []:
            if isinstance(e, dict) and e.get("type") in kinds:
                out[kinds[e["type"]]] += 1
    for led in sorted(Path(job_dir).glob("*/agent/aos-state/run/calls.jsonl")):
        for line in led.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("phase") == "start":
                continue
            error = r.get("error") or ""
            if CONTEXT_REFUSAL in error:
                out["context_refusals"] += 1
                m = _PROMPT_TOKENS.search(error)
                if m:
                    out["max_refused_prompt_tokens"] = max(out["max_refused_prompt_tokens"] or 0, int(m.group(1)))
            elif not error and r.get("prompt_tokens"):
                out["answered"] += 1
                out["max_prompt_tokens"] = max(out["max_prompt_tokens"] or 0, r["prompt_tokens"])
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
                 out=sys.stdout, accept_armcheck_through=0, accept_streak_through=0):
        self.sched = sched
        self.jobs = Path(jobs_dir)
        self.agent_host = agent_host
        self.harbor = harbor
        self.now = now_fn
        self.execute = execute or self._execute
        self.out = out
        self.lock = threading.Lock()
        self.accept_armcheck_through = accept_armcheck_through
        self.accept_streak_through = accept_streak_through
        self.checked = set()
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
                   trials=trial_outcomes(self.jobs / job), context=trial_context(self.jobs / job))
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

    def check_repeats(self, before):
        """armcheck over each finished repeat below BEFORE not yet checked in
        this run. Exit code, or None."""
        done = load_records(self.jobs / "results.jsonl")
        for r in sorted({t["rep"] for t in self.sched["trials"]}):
            if r >= before or r in self.checked:
                continue
            if not all(t["seq"] in done for t in self.sched["trials"] if t["rep"] == r):
                continue
            self.checked.add(r)
            if r <= self.accept_armcheck_through:
                self.say(f"armcheck for repeat {r} skipped (accepted through repeat {self.accept_armcheck_through})")
                continue
            res = armcheck(self.sched, self.jobs, reps={r})
            (self.jobs / f"armcheck-r{r}.json").write_text(json.dumps(res, indent=1) + "\n")
            if not res["ok"]:
                self.say(f"armcheck for repeat {r} failed (armcheck-r{r}.json): starting nothing more")
                return EXIT_ARMCHECK
            self.say(f"armcheck for repeat {r} passed")
        return None

    def bad_streak(self):
        """The seqs of the last BAD_STREAK recorded trials if each was bad (a
        nonzero Harbor exit or a missing reward), else None. Interrupted
        trials and those at or below --accept-streak-through are left out."""
        recs = []
        path = self.jobs / "results.jsonl"
        if path.exists():
            recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        recs = [r for r in recs if not r.get("interrupted") and r["seq"] > self.accept_streak_through]
        last = recs[-BAD_STREAK:]
        bad = lambda r: r.get("harbor_exit") != 0 or not r.get("trials") or any(
            t.get("reward") is None for t in r["trials"])
        if len(last) == BAD_STREAK and all(bad(r) for r in last):
            return [r["seq"] for r in last]
        return None

    def gate(self, trial):
        """The between-trial stop rules, before TRIAL starts. Exit code, or None."""
        code = self.check_repeats(trial["rep"])
        if code is not None:
            return code
        streak = self.bad_streak()
        if streak:
            self.say(f"bad streak: seqs {streak} each had a nonzero Harbor exit or no reward: starting nothing more")
            return EXIT_STREAK
        return None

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
            if threads and trial["rep"] != threads[-1][1]:
                for th, _ in threads:  # a repeat's trials all end before its armcheck
                    th.join()
            slots.acquire()
            stop = self.gate(trial)
            if stop is not None:
                slots.release()
                code = stop
                break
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
            threads.append((th, trial["rep"]))
            started += 1
        for th, _ in threads:
            th.join()
        if code not in (EXIT_ARMCHECK, EXIT_STREAK):
            # The trials of this chunk count too: a repeat it finished is
            # checked now, not at the next chunk's first trial.
            code = self.gate({"rep": float("inf")}) or code
        left = len(self.pending())
        self.say(f"chunk over: {started} trials run, {left} left")
        if code in (EXIT_ARMCHECK, EXIT_STREAK):
            return code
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


STOP_STATUSES = (403, 502)
LEGACY_NOTE = "legacy client-gone, upstream status not recorded"
CONTEXT_REFUSAL = "request exceeds the context window"
CONTEXT_NOTE = "context-window refusal"
_PROMPT_TOKENS = re.compile(r"prompt \((\d+) tokens\)")


def relay_kind(r):
    """stop, client_error, legacy_client_gone or ok, for one relay.jsonl row."""
    if "client_error" in r:
        return "client_error"
    if r.get("status") == 502 and r.get("error") == "BrokenPipeError" and (r.get("resp_bytes") or 0) > 0:
        return "legacy_client_gone"
    if r.get("status") in STOP_STATUSES:
        return "stop"
    return "ok"


def relay_rows(jobs):
    path = Path(jobs) / "relay.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def relay_summary(rows):
    """Counts by kind, and the stop rows (without the source address)."""
    out = {"rows": len(rows), "ok": 0, "stop": 0, "client_error": 0, "legacy_client_gone": 0, "stop_rows": []}
    for r in rows:
        kind = relay_kind(r)
        out[kind] += 1
        if kind == "stop" and len(out["stop_rows"]) < 10:
            out["stop_rows"].append({k: r[k] for k in ("t", "method", "path", "status", "refused", "error") if k in r})
    return out


def status(sched, jobs_dir, now):
    jobs = Path(jobs_dir)
    done = load_records(jobs / "results.jsonl")
    rows = {}
    for t in sched["trials"]:
        r = rows.setdefault(t["arm"], {"trials": 0, "done": 0, "interrupted": 0, "reward_1": 0,
                                       "context_refusals": 0, "compacted": 0, "compaction_forced": 0,
                                       "max_prompt_tokens": None})
        r["trials"] += 1
        rec = done.get(t["seq"])
        if rec:
            r["done"] += 1
            r["interrupted"] += bool(rec.get("interrupted"))
            r["reward_1"] += any(x.get("reward") == 1.0 for x in rec.get("trials", []))
            ctx = trial_context(jobs / rec["job"])
            r["context_refusals"] += ctx["context_refusals"]
            r["compacted"] += ctx["compacted"]
            r["compaction_forced"] += ctx["compaction_forced"]
            if ctx["max_prompt_tokens"] is not None:
                r["max_prompt_tokens"] = max(r["max_prompt_tokens"] or 0, ctx["max_prompt_tokens"])
    nxt = next((t for t in sched["trials"] if t["seq"] not in done and not (jobs / t["job"]).exists()), None)
    out = {"arms": rows, "next": nxt and {k: nxt[k] for k in ("seq", "task", "arm", "worst_s")},
           "relay": relay_summary(relay_rows(jobs))}
    if nxt:
        hit = window_conflict(now, nxt["worst_s"])
        out["next_fits_now"] = hit is None
        if hit is not None:
            out["blocked_by_window_at"] = hit.isoformat()
    return out


def ledger_calls(job_dir):
    """Each call in a job's AOS ledgers, in order: its request_sha256, start
    time, whether it is its ledger's last start, and its outcome (None if
    none was written, else the error or "ok") with that outcome's time."""
    out = []
    for led in sorted(Path(job_dir).glob("*/agent/aos-state/run/calls.jsonl")):
        starts, outcomes = [], {}
        for line in led.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("phase") == "outcome":
                outcomes[r.get("start")] = r
            elif r.get("request_sha256"):
                starts.append(r)
        for i, st in enumerate(starts):
            o = outcomes.get(st.get("seq")) if st.get("phase") == "start" else st  # a one-line record is both
            out.append({"sha": st["request_sha256"], "time": st.get("time"), "last": i == len(starts) - 1,
                        "outcome": None if o is None else (o.get("error") or "ok"),
                        "outcome_time": o and o.get("time")})
    return out


def ledger_hashes(job_dir):
    """The request_sha256 of every call in a job's AOS ledgers, once each."""
    out = []
    for c in ledger_calls(job_dir):
        if c["sha"] not in out:
            out.append(c["sha"])
    return out


_ISO = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)$")


def _when(text):
    """An aware datetime from an ISO string (Python's, or Go's with Z and
    nanoseconds), or None; a time without a zone is None."""
    m = _ISO.match(text) if isinstance(text, str) else None
    if not m:
        return None
    base, frac, zone = m.groups()
    zone = "+00:00" if zone == "Z" else zone
    try:
        return datetime.datetime.fromisoformat(f"{base}.{((frac or '') + '000000')[:6]}{zone}")
    except ValueError:
        return None


def interrupt_time(jobs, rec, call):
    """When an interrupted trial was stopped, and the evidence: the ledger's
    signal outcome for CALL, else the last write to the trial's Harbor log."""
    if call["outcome"] and SIGNAL_OUTCOME in call["outcome"]:
        t = _when(call["outcome_time"])
        if t:
            return t, "ledger signal outcome"
    log = Path(jobs) / "logs" / f"{rec['job']}.log"
    if log.exists():
        return datetime.datetime.fromtimestamp(log.stat().st_mtime, datetime.timezone.utc), "harbor log mtime"
    return None, None


def interrupted_not_relayed(jobs, rec, call):
    """The listing for a call of an interrupted trial that is not in the
    relay, if it may be missing: the ledger's last start, with no outcome
    or a signal outcome, started within INTERRUPT_WINDOW_S of the interrupt
    (the stop that killed the trial killed the relay too). Else None."""
    if not rec.get("interrupted") or not call["last"]:
        return None
    if call["outcome"] is not None and SIGNAL_OUTCOME not in call["outcome"]:
        return None
    started = _when(call["time"])
    stopped, source = interrupt_time(jobs, rec, call)
    if started is None or stopped is None or abs((stopped - started).total_seconds()) > INTERRUPT_WINDOW_S:
        return None
    return {"job": rec["job"], "seq": rec.get("seq"), "arm": rec["arm"], "call_start": call["time"],
            "outcome": call["outcome"], "interrupt": stopped.isoformat(), "interrupt_from": source,
            "note": "interrupted, not relayed"}


def _accepted(r, expect):
    """Whether a relay row passes for a call: status 200 (a client_error row
    included), or a legacy client-gone row whose fields match EXPECT."""
    kind = relay_kind(r)
    if kind == "legacy_client_gone":
        fields = r.get("fields") or {}
        return all(fields.get(k) == v for k, v in expect.items())
    return r.get("status") == 200


def context_refusal(rec, calls, sha, hits, expect):
    """The listing for a call whose non-200 relay rows are a context-window
    refusal, else None: every such row is a 400 whose fields match EXPECT,
    and the ledger holds the call as its last start with an outcome naming
    the context window (the server refuses what does not fit rather than
    cut it, and the agent stops there)."""
    call = next((c for c in calls if c["sha"] == sha and c["last"]), None)
    if call is None or CONTEXT_REFUSAL not in (call["outcome"] or ""):
        return None
    for x in hits:
        if _accepted(x, expect):
            continue
        fields = x.get("fields") or {}
        if x.get("status") != 400 or not all(fields.get(k) == v for k, v in expect.items()):
            return None
    m = _PROMPT_TOKENS.search(call["outcome"])
    item = {"job": rec["job"], "seq": rec.get("seq"), "arm": rec["arm"], "call_start": call["time"],
            "status": 400, "note": CONTEXT_NOTE}
    if m:
        item["prompt_tokens"] = int(m.group(1))
    return item


def armcheck(sched, jobs_dir, smoke=False, reps=None):
    jobs = Path(jobs_dir)
    relay = {}
    gone = []
    for r in relay_rows(jobs):
        if r.get("method") == "POST" and r.get("body_sha256"):
            relay.setdefault(r["body_sha256"], []).append(r)
            if relay_kind(r) in ("client_error", "legacy_client_gone"):
                gone.append(r)
    if smoke:  # smoke records all have seq 0
        recs = {i: json.loads(l) for i, l in enumerate((jobs / "smoke.jsonl").read_text().splitlines())}
    else:
        recs = load_records(jobs / "results.jsonl")
    if reps is not None:
        recs = {k: r for k, r in recs.items() if r.get("rep") in reps}
    arms = {}
    unrelayed, refused = [], []
    owner = {}  # body_sha256 -> the trial record whose ledger holds it
    for rec in recs.values():
        expect = sched["arms"][rec["arm"]].get("expect", {})
        row = arms.setdefault(rec["arm"], {"trials": 0, "calls": 0, "in_relay": 0, "not_200": 0,
                                           "client_error": 0, "legacy_client_gone": 0,
                                           "interrupted_not_relayed": 0, "context_refusal": 0,
                                           "field_mismatch": 0, "missing": 0, "examples": []})
        row["trials"] += 1
        seen = set()
        calls = ledger_calls(jobs / rec["job"])
        for call in calls:
            h = call["sha"]
            if h in seen:
                continue
            seen.add(h)
            owner.setdefault(h, rec)
            row["calls"] += 1
            hits = relay.get(h)
            if not hits:
                item = interrupted_not_relayed(jobs, rec, call)
                if item:
                    row["interrupted_not_relayed"] += 1
                    unrelayed.append(item)
                else:
                    row["missing"] += 1
                continue
            row["in_relay"] += 1
            for x in hits:
                kind = relay_kind(x)
                if kind in ("client_error", "legacy_client_gone"):
                    row[kind] += 1
            if not all(_accepted(x, expect) for x in hits):
                item = context_refusal(rec, calls, h, hits, expect)
                if item:
                    row["context_refusal"] += 1
                    refused.append(item)
                else:
                    row["not_200"] += 1
            fields = hits[0].get("fields") or {}
            bad = {k: fields.get(k) for k, v in expect.items() if fields.get(k) != v}
            if bad:
                row["field_mismatch"] += 1
                if len(row["examples"]) < 3:
                    row["examples"].append({"job": rec["job"], "sent": bad})
    # Every client-gone row, by name, whether or not a ledger holds its call
    # (an agent killed mid-call may never have written it): the trial is the
    # ledger's, else the one running at the row's time.
    listed = []
    for r in gone:
        rec = owner.get(r["body_sha256"])
        t = _when(r.get("t"))
        if rec is None and t is not None:
            rec = next((x for x in recs.values() if _when(x.get("started")) and _when(x.get("ended"))
                        and _when(x["started"]) <= t <= _when(x["ended"])), None)
        expect = sched["arms"][rec["arm"]].get("expect", {}) if rec else None
        item = {k: r[k] for k in ("t", "status", "client_error", "upstream_complete", "error", "resp_bytes") if k in r}
        item.update(kind=relay_kind(r), job=rec and rec["job"], arm=rec and rec["arm"],
                    in_ledger=r["body_sha256"] in owner,
                    accepted=expect is not None and _accepted(r, expect))
        if item["kind"] == "legacy_client_gone":
            item["note"] = LEGACY_NOTE
        listed.append(item)
    ok = bool(arms) and all(r["calls"] and not (r["missing"] or r["not_200"] or r["field_mismatch"])
                            for r in arms.values()) and all(x["accepted"] for x in listed if x["job"])
    return {"ok": ok, "arms": arms, "client_gone": listed, "interrupted_not_relayed": unrelayed,
            "context_refusal": refused}


def report(sched, jobs_dir, window):
    """One row per recorded trial, in schedule order, and the compaction
    verdict over the counted (not interrupted) ones."""
    jobs = Path(jobs_dir)
    done = load_records(jobs / "results.jsonl")
    rows = []
    for t in sched["trials"]:
        rec = done.get(t["seq"])
        if rec is None:
            continue
        rewards = [x.get("reward") for x in rec.get("trials", [])]
        rows.append({"seq": t["seq"], "rep": t["rep"], "task": t["task"], "arm": t["arm"], "job": rec["job"],
                     "interrupted": bool(rec.get("interrupted")), "harbor_exit": rec.get("harbor_exit"),
                     "wall_s": rec.get("wall_s"), "reward": rewards[0] if len(rewards) == 1 else rewards,
                     "context": trial_context(jobs / rec["job"])})
    counted = [r for r in rows if not r["interrupted"]]
    prompts = [r["context"]["max_prompt_tokens"] for r in counted if r["context"]["max_prompt_tokens"]]
    refused = sum(r["context"]["context_refusals"] for r in counted)
    reached = [r["job"] for r in counted if (r["context"]["max_prompt_tokens"] or 0) >= window]
    compacted = [r["job"] for r in counted if r["context"]["compacted"]]
    if refused or reached:
        verdict = "failed"
    elif compacted:
        verdict = "validated"
    else:
        verdict = "inconclusive"
    return {"window": window, "rows": rows,
            "summary": {"recorded": len(rows), "counted": len(counted), "context_refusals": refused,
                        "max_prompt_tokens": max(prompts) if prompts else None, "at_or_over_window": reached,
                        "trials_compacted": compacted,
                        "compactions": sum(r["context"]["compacted"] for r in counted),
                        "forced": sum(r["context"]["compaction_forced"] for r in counted),
                        "verdict": verdict}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule")
    s.add_argument("--plan", required=True, help="JSON with dataset, tasks, arms, smoke")
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", required=True)
    for name in ("run", "smoke", "status", "armcheck", "report"):
        p = sub.add_parser(name)
        p.add_argument("--schedule", required=True)
        p.add_argument("--jobs-dir", required=True)
        if name == "report":
            p.add_argument("--window", type=int, default=262144, help="the model's context window, in tokens")
        if name == "armcheck":
            p.add_argument("--smoke", action="store_true", help="check smoke.jsonl's trials")
        if name in ("run", "smoke"):
            p.add_argument("--agent-host", required=True, help="the relay's address as the containers see it")
            p.add_argument("--harbor", default=os.environ.get("HARBOR", "harbor"))
        if name == "run":
            p.add_argument("--parallel", type=int, default=1)
            p.add_argument("--max-trials", type=int)
            p.add_argument("--accept-armcheck-through", type=int, default=0, metavar="REP",
                           help="skip the armcheck stop for repeats 1..REP (after a failure was reviewed)")
            p.add_argument("--accept-streak-through", type=int, default=0, metavar="SEQ",
                           help="leave trials with seq <= SEQ out of the bad-streak rule (after review)")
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
    if a.cmd == "report":
        print(json.dumps(report(sched, a.jobs_dir, a.window), indent=1))
        return 0
    if a.cmd == "smoke":
        return Runner(sched, a.jobs_dir, a.agent_host, a.harbor).smoke()
    runner = Runner(sched, a.jobs_dir, a.agent_host, a.harbor, accept_armcheck_through=a.accept_armcheck_through,
                    accept_streak_through=a.accept_streak_through)
    return runner.run(a.parallel, a.max_trials)


if __name__ == "__main__":
    sys.exit(main())
