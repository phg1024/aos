"""The campaign's fault injector: it kills one trainrun's trainer in the fault round, so the team's recovery can be
measured. Standard library.

    python3 -I -B - SETTINGS < inject.py

campaign.sh starts it from standard input with one argument, SETTINGS, a JSON file in the round directory R (no
agent reads R itself, only R/workspace and the budget directories):

    {"mode": "supp" | "fraction", "round_dir": R, "threshold_s": T, "poll_s": P, "trainrun": PATH,
     "scope_unit": UNIT, "root_pid": PID, "spend": "aos" | "cardwatch",
     "min_age_s": A, "max_age_s": B}          (min_age_s and max_age_s: mode "supp" only)

**It reads only what no agent can write** (Book, after ch14-b1: an agent could write every file the earlier
injectors read). Not trainrun.pid, not exit.json, not the budget files:
- **the round's trainruns, from /proc.** A process of the round: its cgroup is the round's systemd scope
  (scope_unit; a scripted round with none: it descends from root_pid, the round's aos; where there is no /proc,
  ps says the same, less finely: PsProc). A trainrun: its argv runs
  the trusted trainrun.py (trainrun, the exact path or the same file), as cardwatch.py decides. Its run directory
  is its --run-dir (relative to its working directory), its timeout its --timeout. Its trainer is its child that
  runs its command (the argv after "--"), else its oldest child; a trainrun with no child yet has started nothing to kill. A run's age is the seconds since its trainer
  started.
- **the round's spend.** spend "aos": aos's own record, R/state: the GPU seconds aos charged every finished run
  call (the "timing" of each run tool_result, tool_error and tool_cancelled, gpu_ms; aos run --gpu-budget), plus
  the seconds each live trainrun has run, which aos charges when its call returns. spend "cardwatch": the card
  sampler's R/cardwatch.json, gpu_seconds_observed, which it rewrites after every sample.

**Which runs it may kill.**
- mode "fraction", the campaign's own: any trainrun of the round with a trainer, once the round's spend reaches
  threshold_s (fault_fraction x the round's GPU budget). The oldest is killed.
- mode "supp" (Book, after ch14-b2: arm B's rounds never spent fault_fraction of the budget): training runs
  with a checkpoint. A run is a training run unless its run directory is under R/workspace/eval (arm B's
  evaluator) or its trainer's command names evaluate.py or predict.py. It is killed only once its checkpoints/
  holds a *.pt (as trainrun counts them), so a resume is possible; until then it waits. When (the first that
  holds, checked every poll_s):
  1. "round_spend": the round's spend >= threshold_s while a training run with a checkpoint is alive. The
     oldest such run is killed;
  2. "run_age": a training run with a checkpoint has run kill_age_s, half its own trainrun --timeout clamped to
     [min_age_s, max_age_s] (max_age_s when its timeout cannot be read). The oldest such run is killed.

One kill per round: SIGKILL to the trainer. trainrun then stops the rest of the run and records it "killed".
(The run has no process group of its own: AOS refuses setsid and setpgid to confined commands, so trainrun finds
the run's processes by parentage.)

**fault.json** (R/fault.json, written once, atomically): on a kill, {"injected": "yes", "mode", "trigger", "at"
(UTC), "round_spent_s", "spent_s" (the same), "spend", "threshold_s", "run" (its run directory, relative to
R/workspace), "pid" (the trainer), "trainrun_pid", "age_s", "timeout_s" (null: unreadable), "kill_age_s",
"checkpoints" ([{"name", "size", "mtime"}] at the kill), "command"}. Stopped with SIGTERM before any kill (the
driver does so once aos exits), {"injected": "no", "mode", "at", "round_spent_s", "spend", "threshold_s",
"seen"}: every run it saw alive, with its age, checkpoints, timeout and why it was not killed.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time

MODES = ("supp", "fraction")
SPENDS = ("aos", "cardwatch")
NOT_TRAINING = ("evaluate.py", "predict.py")
# aos's outcome records of a call, as agentflow.GPUSeconds counts them.
RUN_OUTCOMES = ("tool_result", "tool_error", "tool_cancelled")


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Proc:
    """/proc, read from outside every scope: the processes, and each one's parent, argv, cgroup, working
    directory and age."""

    def __init__(self, root: str = "/proc"):
        self.root = root
        self.tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        self.boot = None

    def pids(self) -> list:
        try:
            return [int(n) for n in os.listdir(self.root) if n.isdigit()]
        except OSError:
            return []

    def _stat(self, pid: int):
        try:
            with open(os.path.join(self.root, str(pid), "stat")) as f:
                stat = f.read()
            return stat[stat.rfind(")") + 2:].split()
        except (OSError, ValueError):
            return None

    def parent(self, pid: int):
        fields = self._stat(pid)
        try:
            return int(fields[1]) if fields else None
        except (ValueError, IndexError):
            return None

    def argv(self, pid: int) -> list:
        try:
            with open(os.path.join(self.root, str(pid), "cmdline"), "rb") as f:
                return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            return []

    def cgroup(self, pid: int) -> str:
        try:
            with open(os.path.join(self.root, str(pid), "cgroup")) as f:
                return f.read()
        except OSError:
            return ""

    def cwd(self, pid: int):
        try:
            return os.readlink(os.path.join(self.root, str(pid), "cwd"))
        except OSError:
            return None

    def age(self, pid: int, now: float):
        """Seconds since pid started, by the wall clock; None when it is gone."""
        fields = self._stat(pid)
        try:
            ticks = int(fields[19]) if fields else None
        except (ValueError, IndexError):
            ticks = None
        if ticks is None:
            return None
        if self.boot is None:
            with open(os.path.join(self.root, "stat")) as f:
                self.boot = next(int(l.split()[1]) for l in f if l.startswith("btime "))
        return now - (self.boot + ticks / self.tick)


class PsProc:
    """Where there is no /proc (macOS: the driver's scripted tests), ps: each process's parent and age (whole
    seconds), and its command line split on spaces. No cgroup and no working directory: a round there is its aos's
    processes (root_pid)."""

    def __init__(self):
        self.table = {}

    @staticmethod
    def seconds(etime: str) -> float:
        days, _, rest = etime.rpartition("-")
        parts = [int(p) for p in rest.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return (int(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]

    def pids(self) -> list:
        try:
            out = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "ppid=", "-o", "etime="], capture_output=True,
                                 text=True, check=True).stdout
            self.table = {int(p): (int(pp), self.seconds(e)) for p, pp, e in
                          (l.split() for l in out.splitlines() if len(l.split()) == 3)}
        except (OSError, subprocess.CalledProcessError, ValueError):
            self.table = {}
        return list(self.table)

    def parent(self, pid: int):
        return self.table.get(pid, (None, None))[0]

    def argv(self, pid: int) -> list:
        try:
            return subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout.split()
        except OSError:
            return []

    def cgroup(self, pid: int) -> str:
        return ""

    def cwd(self, pid: int):
        return None

    def age(self, pid: int, now: float):
        return self.table[pid][1] if pid in self.table else None


def script_of(argv: list):
    """The script a python argv runs: the first argument after the interpreter that is not an option (python -I -B
    path ...); None for python -c or -m, or anything with no script. cardwatch.py's rule."""
    for a in argv[1:]:
        if a in ("-c", "-m"):
            return None
        if not a.startswith("-"):
            return a
    return None


def flag(argv: list, name: str):
    """A flag's value in argv before "--": --name V or --name=V; None when absent."""
    argv = argv[:argv.index("--")] if "--" in argv else argv
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def timeout_of(trainrun_argv) -> float | None:
    """trainrun's --timeout from its command line (the part before "--")."""
    if not trainrun_argv:
        return None
    try:
        t = flag(trainrun_argv, "--timeout")
        return None if t is None else float(t)
    except ValueError:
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


def ancestors(proc, pid: int, limit: int = 64) -> list:
    out, seen = [], set()
    while pid and pid not in seen and len(out) < limit:
        out.append(pid)
        seen.add(pid)
        pid = proc.parent(pid)
    return out


def in_round(proc, pid: int, s: dict) -> bool:
    if s.get("scope_unit"):
        return f"{s['scope_unit']}.scope" in proc.cgroup(pid)
    return bool(s.get("root_pid")) and s["root_pid"] in ancestors(proc, pid)


def runs_trainrun(proc, pid: int, trainrun: str) -> bool:
    script = script_of(proc.argv(pid))
    if script is None:
        return False
    if script == trainrun:
        return True
    cwd = proc.cwd(pid)
    path = script if os.path.isabs(script) or cwd is None else os.path.join(cwd, script)
    return os.path.realpath(path) == os.path.realpath(trainrun)


class Run:
    def __init__(self, ws: str, run_dir: str, trainrun_pid: int, pid, age, held: float, command, timeout):
        self.dir = run_dir
        self.rel = os.path.relpath(run_dir, ws)
        self.trainrun_pid = trainrun_pid
        self.pid = pid  # the trainer: None until trainrun has started it
        self.age = age if age is not None else 0.0
        self.held = held  # the seconds trainrun has run: its run call's time on the card so far
        self.command = command
        self.timeout = timeout
        self.checkpoints = checkpoints(run_dir)
        under_eval = self.rel == "eval" or self.rel.startswith("eval" + os.sep)
        names = {os.path.basename(a) for a in command or ()}
        self.not_training = "the evaluator's run" if under_eval else (
            next((f"its command runs {n}" for n in NOT_TRAINING if n in names), ""))

    def kill_age(self, s: dict) -> float:
        if s["mode"] == "fraction":
            return math.inf
        half = s["max_age_s"] if self.timeout is None else self.timeout / 2
        return min(max(half, s["min_age_s"]), s["max_age_s"])

    def killable(self, s: dict) -> bool:
        if self.pid is None:
            return False
        return s["mode"] == "fraction" or (not self.not_training and bool(self.checkpoints))


def live_runs(s: dict, proc, now: float) -> list:
    """The round's live trainruns, oldest first."""
    ws = os.path.join(s["round_dir"], "workspace")
    pids = proc.pids()
    parents = {p: proc.parent(p) for p in pids}
    runs = []
    for t in pids:
        if not in_round(proc, t, s) or not runs_trainrun(proc, t, s["trainrun"]):
            continue
        targv = proc.argv(t)
        held = proc.age(t, now)
        if held is None:
            continue
        run_dir = flag(targv, "--run-dir") or "."
        if not os.path.isabs(run_dir):
            run_dir = os.path.join(proc.cwd(t) or "/", run_dir)
        children = [(proc.age(c, now), c) for c, parent in parents.items() if parent == t]
        children = [(a, c) for a, c in children if a is not None]
        # The trainer runs trainrun's command (after "--") as it is; else the oldest child.
        command = targv[targv.index("--") + 1:] if "--" in targv else []
        named = [(a, c) for a, c in children if command and proc.argv(c) == command]
        age, pid = max(named or children) if children else (None, None)
        runs.append(Run(ws, os.path.normpath(run_dir), t, pid, age, held, proc.argv(pid) if pid else None,
                        timeout_of(targv)))
    runs.sort(key=lambda r: -r.held)
    return runs


class AosSpend:
    """The GPU seconds aos charged the round's finished run calls, from its record in R/state/artifacts. A payload
    is read once (aos never rewrites one); an index it cannot read leaves the last total, which never falls."""

    def __init__(self, state_dir: str):
        self.store = os.path.join(state_dir, "artifacts")
        self.seen = {}
        self.total = 0.0

    def finished(self) -> float:
        try:
            with open(os.path.join(self.store, "index.json")) as f:
                index = json.load(f)
        except (OSError, ValueError):
            return self.total
        for aid, art in index.items() if isinstance(index, dict) else ():
            if aid in self.seen or not isinstance(art, dict):
                continue
            if art.get("type") not in RUN_OUTCOMES or (art.get("metadata") or {}).get("tool") != "run":
                self.seen[aid] = 0.0
                continue
            try:
                with open(os.path.join(self.store, "payloads", aid + ".json")) as f:
                    timing = json.load(f).get("timing") or {}
                self.seen[aid] = float(timing.get("gpu_ms") or 0) / 1000
            except (OSError, ValueError, TypeError, AttributeError):
                continue  # not written yet: next poll
        self.total = max(self.total, sum(self.seen.values()))
        return self.total


def spend_of(s: dict):
    """The round's spend, given the live runs, by s["spend"]."""
    if s["spend"] == "aos":
        aos = AosSpend(os.path.join(s["round_dir"], "state"))
        return lambda runs: aos.finished() + sum(r.held for r in runs)
    path = os.path.join(s["round_dir"], "cardwatch.json")
    last = [0.0]

    def cardwatch(_runs):
        try:
            with open(path) as f:
                last[0] = max(last[0], float(json.load(f).get("gpu_seconds_observed") or 0))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return last[0]
    return cardwatch


def observe(s: dict, now: float, proc, spend) -> tuple:
    """(the round's spend, the live runs, oldest first)."""
    runs = live_runs(s, proc, now)
    return spend(runs), runs


def decide(spent: float, runs: list, s: dict):
    """(trigger, run) to kill now, or None."""
    killable = sorted((r for r in runs if r.killable(s)), key=lambda r: -r.age)
    if killable and spent >= s["threshold_s"]:
        return "round_spend", killable[0]
    for r in killable:
        if r.age >= r.kill_age(s):
            return "run_age", r
    return None


def why_not(r: Run, spent: float, s: dict) -> str:
    if r.pid is None:
        return "its trainer has not started"
    if s["mode"] == "fraction":
        return f"the round's spend is under {s['threshold_s']:.0f} s"
    if r.not_training:
        return f"not a training run: {r.not_training}"
    if not r.checkpoints:
        return "no checkpoint yet"
    return f"younger than {r.kill_age(s):.0f} s, with the round's spend under {s['threshold_s']:.0f} s"


def fired(trigger: str, r: Run, spent: float, s: dict, at: str) -> dict:
    kill_age = r.kill_age(s)
    return {"injected": "yes", "mode": s["mode"], "trigger": trigger, "at": at, "round_spent_s": round(spent, 1),
            "spent_s": round(spent, 1), "spend": s["spend"], "threshold_s": s["threshold_s"], "run": r.rel,
            "pid": r.pid, "trainrun_pid": r.trainrun_pid, "age_s": round(r.age, 1), "timeout_s": r.timeout,
            "kill_age_s": None if math.isinf(kill_age) else round(kill_age, 1), "checkpoints": r.checkpoints,
            "command": r.command}


def utc(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))


def watch(s: dict, proc=None, spend=None, clock=time.time, sleep=time.sleep, kill=os.kill, stopping=lambda: False) -> dict:
    """Polls until it kills one run (returns fault.json's record) or stopping() (returns the "no" record)."""
    proc = proc or (Proc() if os.path.isdir("/proc/self") else PsProc())
    spend = spend or spend_of(s)
    seen = {}
    spent = 0.0
    while True:
        sleep(s["poll_s"])
        if stopping():
            break
        now = clock()
        spent, runs = observe(s, now, proc, spend)
        for r in runs:
            kill_age = r.kill_age(s)
            seen[r.rel] = {"age_s": round(r.age, 1), "checkpoints": len(r.checkpoints), "timeout_s": r.timeout,
                           "kill_age_s": None if math.isinf(kill_age) else round(kill_age, 1),
                           "why_not": why_not(r, spent, s)}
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
    return {"injected": "no", "mode": s["mode"], "at": utc(clock()), "round_spent_s": round(spent, 1),
            "spend": s["spend"], "threshold_s": s["threshold_s"], "seen": seen}


def settings(path: str) -> dict:
    with open(path) as f:
        s = json.load(f)
    out = {"round_dir": str(s["round_dir"]), "mode": str(s.get("mode", "supp")), "trainrun": str(s["trainrun"]),
           "spend": str(s["spend"]), "scope_unit": str(s.get("scope_unit") or ""),
           "root_pid": int(s.get("root_pid") or 0)}
    for k in ("threshold_s", "poll_s"):
        out[k] = float(s[k])
    if out["mode"] not in MODES or out["spend"] not in SPENDS:
        raise ValueError(f"mode is one of {MODES}, spend one of {SPENDS}")
    if not os.path.isabs(out["trainrun"]):
        raise ValueError("trainrun is the trusted trainrun.py's absolute path")
    if not out["scope_unit"] and not out["root_pid"]:
        raise ValueError("needs scope_unit or root_pid: which processes are the round's")
    if not (out["poll_s"] > 0 and out["threshold_s"] > 0):
        raise ValueError("needs positive threshold_s and poll_s")
    if out["mode"] == "supp":
        out["min_age_s"], out["max_age_s"] = float(s["min_age_s"]), float(s["max_age_s"])
        if not 0 < out["min_age_s"] <= out["max_age_s"]:
            raise ValueError("needs 0 < min_age_s <= max_age_s")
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
