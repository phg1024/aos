"""The supplementary fault round's injector (inject mode "supp"): it kills one training trainrun of the round, so
the team's recovery can be measured, whatever the arm does with its budget. Standard library.

    python3 -I -B - SETTINGS < inject.py

campaign.sh starts it from standard input with one argument, SETTINGS, a JSON file in the round directory R (no
agent reads R itself, only R/workspace and the budget directories):

    {"round_dir": R, "threshold_s": T, "min_age_s": A, "max_age_s": B, "poll_s": P}

Why a second injector (Book, after ch14-b2): the campaign's own (mode "fraction", campaign.sh's injector) fires
only when a trainrun is alive as the round's GPU spend reaches fault_fraction x the round's budget. Arm B's
rounds in ch14-b2 never spent that much (at most 1521 of 3600 s), so it never fired there.

**What it watches.** Every R/workspace/**/trainrun.pid whose trainer is alive and whose run has not ended: no
exit.json beside it, or one older than the trainrun.pid. trainrun writes trainrun.pid as its command starts and
exit.json as it ends, and does not remove an old exit.json when a run directory is reused (Eval, after ch14-b2x:
r3-eval9000 ran twice), so the second run of a reused directory is live with the first run's exit.json beside it.
exit.json records no pid, so the test is the two files' mtimes; an exit.json as new as the trainrun.pid is an
ended run. The campaign's injector skips any directory with an exit.json. A run's age is the seconds since its
trainrun.pid was written. The round's spend is the budget files' total plus every live run's age, as before.

**Which runs it may kill: training runs with a checkpoint.** A run is a training run unless it is under
R/workspace/eval (arm B's evaluator) or its command names evaluate.py or predict.py. It is killed only once its
checkpoints/ holds a *.pt (as trainrun counts them), so a resume is possible; until then it waits.

**When (the first that holds, checked every poll_s; one kill per round):**
1. "round_spend", the campaign's own trigger: the round's spend >= threshold_s (fault_fraction x the round's GPU
   budget) while a training run with a checkpoint is alive. The oldest such run is killed;
2. "run_age": a training run with a checkpoint has run kill_age_s, half its own trainrun --timeout clamped to
   [min_age_s, max_age_s] (max_age_s when its timeout cannot be read). The oldest such run is killed. Any
   training run that lasts max_age_s with a checkpoint by then is killed, however the arm splits its budget.

**The kill** is the campaign's: SIGKILL to the run's trainer (trainrun.pid's pid). trainrun then stops the rest
of the run and records it "killed". (The run has no process group of its own: AOS refuses setsid and setpgid to
confined commands, so trainrun finds the run's processes by parentage.)

**fault.json** (R/fault.json, written once, atomically): on a kill, {"injected": "yes", "mode": "supp",
"trigger", "at" (UTC), "round_spent_s", "threshold_s", "run" (relative to R/workspace), "pid", "age_s",
"timeout_s" (null: unreadable), "kill_age_s", "checkpoints" ([{"name", "size", "mtime"}] at the kill),
"command"}, with "pid" and "spent_s" as the campaign's injector writes them. Stopped with SIGTERM before any
kill (the driver does so once aos exits), {"injected": "no", "mode": "supp", "at", "round_spent_s",
"threshold_s", "seen"}: every run it saw alive, with its age, checkpoints, timeout and why it was not killed.
"""

from __future__ import annotations

import glob
import json
import os
import signal
import sys
import time

MODE = "supp"
NOT_TRAINING = ("evaluate.py", "predict.py")


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def proc_cmdline(pid: int):
    """pid's command line, or None (no /proc, or the process is gone)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except OSError:
        return None
    return [a.decode(errors="replace") for a in raw.split(b"\0") if a] or None


def proc_parent(pid: int):
    """pid's parent pid, or None."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            stat = f.read()
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def timeout_of(trainrun_argv) -> float | None:
    """trainrun's --timeout from its command line (the part before "--")."""
    if not trainrun_argv:
        return None
    argv = trainrun_argv[:trainrun_argv.index("--")] if "--" in trainrun_argv else trainrun_argv
    for i, a in enumerate(argv):
        try:
            if a == "--timeout" and i + 1 < len(argv):
                return float(argv[i + 1])
            if a.startswith("--timeout="):
                return float(a.split("=", 1)[1])
        except ValueError:
            return None
    return None


def checkpoints(run_dir: str) -> list:
    d = os.path.join(run_dir, "checkpoints")
    out = []
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not n.endswith(".pt"):
            continue
        try:
            st = os.stat(os.path.join(d, n))
        except OSError:
            continue
        out.append({"name": n, "size": st.st_size, "mtime": round(st.st_mtime, 1)})
    return out


def budget_spent(round_dir: str) -> float:
    total = 0.0
    for f in (os.path.join(round_dir, "budget", "gpu.jsonl"), os.path.join(round_dir, "budget-eval", "gpu.jsonl")):
        if os.path.exists(f):
            with open(f) as fh:
                total += sum(float(json.loads(l).get("gpu_seconds", 0)) for l in fh if l.strip())
    return total


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


class Run:
    def __init__(self, ws: str, pid_file: str, rec: dict, age: float, cmdline, parent_cmdline):
        self.dir = os.path.dirname(pid_file)
        self.rel = os.path.relpath(self.dir, ws)
        self.pid = int(rec["pid"])
        self.age = age
        self.command = cmdline
        self.timeout = timeout_of(parent_cmdline)
        self.checkpoints = checkpoints(self.dir)
        under_eval = self.rel == "eval" or self.rel.startswith("eval" + os.sep)
        names = {os.path.basename(a) for a in cmdline or ()}
        self.not_training = "the evaluator's run" if under_eval else (
            next((f"its command runs {n}" for n in NOT_TRAINING if n in names), ""))

    def kill_age(self, s: dict) -> float:
        half = s["max_age_s"] if self.timeout is None else self.timeout / 2
        return min(max(half, s["min_age_s"]), s["max_age_s"])

    def killable(self) -> bool:
        return not self.not_training and bool(self.checkpoints)


def ended(pid_file: str) -> bool:
    """Whether the run of pid_file has ended: its exit.json is at least as new as pid_file. An exit.json older than
    pid_file is an earlier run's, in a reused run directory."""
    try:
        exit_mtime = os.stat(os.path.join(os.path.dirname(pid_file), "exit.json")).st_mtime_ns
    except FileNotFoundError:
        return False
    return exit_mtime >= os.stat(pid_file).st_mtime_ns


def observe(round_dir: str, now: float, cmdline=proc_cmdline, parent=proc_parent, is_alive=alive) -> tuple:
    """(the round's spend, the live runs, oldest first)."""
    ws = os.path.join(round_dir, "workspace")
    runs = []
    for p in glob.glob(os.path.join(ws, "**", "trainrun.pid"), recursive=True):
        try:
            if ended(p):
                continue
            with open(p) as f:
                rec = json.load(f)
            if not is_alive(int(rec["pid"])):
                continue
            age = now - os.path.getmtime(p)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        ppid = parent(int(rec["pid"]))
        runs.append(Run(ws, p, rec, age, cmdline(int(rec["pid"])), cmdline(ppid) if ppid else None))
    runs.sort(key=lambda r: -r.age)
    return budget_spent(round_dir) + sum(r.age for r in runs), runs


def decide(spent: float, runs: list, s: dict):
    """(trigger, run) to kill now, or None."""
    killable = [r for r in runs if r.killable()]
    if killable and spent >= s["threshold_s"]:
        return "round_spend", killable[0]
    for r in killable:
        if r.age >= r.kill_age(s):
            return "run_age", r
    return None


def why_not(r: Run, spent: float, s: dict) -> str:
    if r.not_training:
        return f"not a training run: {r.not_training}"
    if not r.checkpoints:
        return "no checkpoint yet"
    return f"younger than {r.kill_age(s):.0f} s, with the round's spend under {s['threshold_s']:.0f} s"


def fired(trigger: str, r: Run, spent: float, s: dict, at: str) -> dict:
    return {"injected": "yes", "mode": MODE, "trigger": trigger, "at": at, "round_spent_s": round(spent, 1),
            "spent_s": round(spent, 1), "threshold_s": s["threshold_s"], "run": r.rel, "pid": r.pid,
            "age_s": round(r.age, 1), "timeout_s": r.timeout, "kill_age_s": round(r.kill_age(s), 1),
            "checkpoints": r.checkpoints, "command": r.command}


def utc(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))


def watch(s: dict, clock=time.time, sleep=time.sleep, kill=os.kill, observe_fn=observe, stopping=lambda: False) -> dict:
    """Polls until it kills one run (returns fault.json's record) or stopping() (returns the "no" record)."""
    seen = {}
    spent = 0.0
    while True:
        sleep(s["poll_s"])
        if stopping():
            break
        now = clock()
        spent, runs = observe_fn(s["round_dir"], now)
        for r in runs:
            seen[r.rel] = {"age_s": round(r.age, 1), "checkpoints": len(r.checkpoints), "timeout_s": r.timeout,
                           "kill_age_s": round(r.kill_age(s), 1), "why_not": why_not(r, spent, s)}
        choice = decide(spent, runs, s)
        if choice is None:
            continue
        trigger, r = choice
        try:
            kill(r.pid, signal.SIGKILL)
        except OSError as e:  # gone between the look and the kill: look again
            seen[r.rel]["why_not"] = f"gone before the kill ({type(e).__name__})"
            continue
        return fired(trigger, r, spent, s, utc(now))
    return {"injected": "no", "mode": MODE, "at": utc(clock()), "round_spent_s": round(spent, 1),
            "threshold_s": s["threshold_s"], "seen": seen}


def settings(path: str) -> dict:
    with open(path) as f:
        s = json.load(f)
    out = {"round_dir": str(s["round_dir"])}
    for k in ("threshold_s", "min_age_s", "max_age_s", "poll_s"):
        out[k] = float(s[k])
    if not (0 < out["min_age_s"] <= out["max_age_s"] and out["poll_s"] > 0 and out["threshold_s"] > 0):
        raise ValueError("needs 0 < min_age_s <= max_age_s, and positive threshold_s and poll_s")
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("inject: one argument, the settings file", file=sys.stderr)
        return 2
    try:
        s = settings(argv[0])
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"inject: bad settings: {e}", file=sys.stderr)
        return 2
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    record = watch(s, stopping=lambda: bool(stop))
    write_json(os.path.join(s["round_dir"], "fault.json"), record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
