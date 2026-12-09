"""The Chapter 16 schedule: which trials run, in what order, and when.

    python3 -I -B schedule.py make --master-seed N --out schedule.json [--k 5]
    python3 -I -B schedule.py run --config C --schedule schedule.json --phase smoke|counted [--max N]

make writes the whole schedule before the first run, with its seed:
- smoke: one trial per arm (S, F3, F1, in that order) on fleet-dev, repeat 0;
- counted: k trials per arm on fleet, interleaved by repeat: for each repeat 1..k one block of the three arms, each
  block's order drawn from the master seed. Every trial's seed comes from (master seed, arm, repeat), and so does
  its fault (common.fault_for).

run takes the phase's trials in order, skipping those the ledger (<trials_dir>/ledger.jsonl) has done, and runs
each with driver.run_trial. Before each it checks the trial's estimated span (trial_estimate_seconds) against the
node's quiet windows, 06:00-07:00 and 08:55-09:10 Pacific: a trial that would cross one waits for the window's end.
A trial whose pre-checks fail, or that ends in an infrastructure error, stops the run; a later run retries it as
attempt 2 (a fresh trial directory), and the ledger keeps both.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
QUIET = ((dt.time(6, 0), dt.time(7, 0)), (dt.time(8, 55), dt.time(9, 10)))
ARMS = ("S", "F3", "F1")


def make(master: int, k: int = 5, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    trials = []
    for arm in ARMS:
        trials.append({"id": f"smoke-{arm}-r0", "phase": "smoke", "fixture": "fleet-dev", "arm": arm, "repeat": 0,
                       "seed": common.trial_seed(master, arm, 0)})
    rng = random.Random(common.trial_seed(master, "order", 0))
    for repeat in range(1, k + 1):
        block = list(ARMS)
        rng.shuffle(block)
        for arm in block:
            trials.append({"id": f"counted-{arm}-r{repeat}", "phase": "counted", "fixture": "fleet", "arm": arm,
                           "repeat": repeat, "seed": common.trial_seed(master, arm, repeat)})
    for t in trials:
        t["fault"] = common.fault_for(t["arm"], t["seed"])
    return {"master_seed": master, "k": k, "created_at": now.astimezone(PT).isoformat(timespec="seconds"),
            "quiet_windows_pt": [f"{a:%H:%M}-{b:%H:%M}" for a, b in QUIET], "trials": trials}


def _windows(day: dt.date):
    for a, b in QUIET:
        yield dt.datetime.combine(day, a, tzinfo=PT), dt.datetime.combine(day, b, tzinfo=PT)


def blocking_window(start: dt.datetime, seconds: float):
    """The first quiet window the span [start, start+seconds) overlaps, or None."""
    end = start + dt.timedelta(seconds=seconds)
    day = start.astimezone(PT).date() - dt.timedelta(days=1)
    last = end.astimezone(PT).date() + dt.timedelta(days=1)
    while day <= last:
        for a, b in _windows(day):
            if start < b and a < end:
                return a, b
        day += dt.timedelta(days=1)
    return None


def earliest_start(now: dt.datetime, seconds: float) -> dt.datetime:
    """The earliest start at or after now whose span crosses no quiet window."""
    start = now
    for _ in range(64):
        w = blocking_window(start, seconds)
        if w is None:
            return start
        start = w[1]
    raise ValueError(f"no start for a {seconds} s trial clears the quiet windows")


def ledger_path(cfg: dict) -> str:
    return os.path.join(cfg["trials_dir"], "ledger.jsonl")


def read_ledger(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_ledger(path: str, entry: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def run(cfg: dict, schedule: dict, phase: str, max_trials: int | None = None, run_trial=None,
        clock=None, sleep=time.sleep) -> list:
    """Run the phase's remaining trials. Returns the ledger entries this call added."""
    if run_trial is None:
        import driver
        run_trial = driver.run_trial
    clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
    os.makedirs(cfg["trials_dir"], exist_ok=True)
    path = ledger_path(cfg)
    added = []
    for t in schedule["trials"]:
        if t["phase"] != phase:
            continue
        past = [e for e in read_ledger(path) if e["entry"] == t["id"]]
        if any(e["status"] == "done" for e in past):
            continue
        if max_trials is not None and len(added) >= max_trials:
            break
        now = clock()
        start = earliest_start(now, cfg["trial_estimate_seconds"])
        if start > now:
            print(f"schedule: {t['id']} waits until {start.astimezone(PT):%Y-%m-%d %H:%M %Z} for a quiet window",
                  file=sys.stderr, flush=True)
            sleep((start - now).total_seconds())
        trial_id = f"{t['id']}-a{len(past) + 1}"
        began = clock()
        try:
            summary = run_trial(cfg, t["arm"], t["fixture"], t["repeat"], t["seed"], trial_id)
            status = summary["status"]
        except Exception as e:  # noqa: BLE001 - any failure is recorded, then stops the run
            summary, status = {"error": f"{type(e).__name__}: {e}"}, "infra_error"
        entry = {"entry": t["id"], "trial": trial_id, "status": status,
                 "started_pt": began.astimezone(PT).isoformat(timespec="seconds"),
                 "ended_pt": clock().astimezone(PT).isoformat(timespec="seconds")}
        if "error" in summary:
            entry["error"] = summary["error"]
        append_ledger(path, entry)
        added.append(entry)
        if status != "done":
            print(f"schedule: {trial_id} ended {status}; the run stops here", file=sys.stderr, flush=True)
            break
    return added


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--master-seed", type=int, required=True)
    m.add_argument("--k", type=int, default=5)
    m.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--schedule", required=True)
    r.add_argument("--phase", required=True, choices=("smoke", "counted"))
    r.add_argument("--max", type=int)
    args = parser.parse_args(argv)
    if args.cmd == "make":
        if os.path.exists(args.out):
            print(f"schedule: {args.out} exists; a schedule is written once", file=sys.stderr)
            return 2
        common.write_json(args.out, make(args.master_seed, args.k))
        return 0
    cfg = common.load_config(args.config)
    with open(args.schedule) as f:
        schedule = json.load(f)
    added = run(cfg, schedule, args.phase, args.max)
    print(json.dumps(added, indent=2))
    return 0 if all(e["status"] == "done" for e in added) else 1


if __name__ == "__main__":
    sys.exit(main())
