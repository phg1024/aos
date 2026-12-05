"""The driver's card sampler: what the round really ran on the card, measured outside every agent's scope. Standard library.

    python3 -I -B cardwatch.py --uuid GPU-... --round-dir R --root-pid PID --trainrun PATH [--scope-unit UNIT]
        [--interval 5] --out R/cardwatch.json

The round's GPU seconds in its budget files are the agents' own account, and agents can write those files.
This is the number they cannot touch (Book's S4 review). Every --interval seconds, until SIGTERM, it asks NVML
(Ch 13's memcap: the compute processes on the card the UUID names, the same list
`nvidia-smi --query-compute-apps` gives) which processes hold the card. For each one it decides:
- **in the round:** its cgroup is the round's systemd scope (--scope-unit), or it descends from --root-pid
  (the round's aos process; how a scripted round with no scope is followed);
- **tracked:** it descends from a trainrun process: one whose argv names the trusted trainrun.py (--trainrun,
  the exact path, as an argument of its own), not a script that only has the name in it. That covers the
  moment before trainrun.pid is written.

R/cardwatch.json (outside every agent's mount: the round directory itself is not mounted) holds:
- samples;
- active_samples: samples with any round process on the card;
- gpu_seconds_observed: active_samples x interval;
- untracked: up to 50 sightings of a round process on the card that no trainrun started, with pid, MiB and
  command line;
- untracked_count;
- error: NVML unavailable, for example.

It is rewritten after every sample, and once more when SIGTERM stops it. Processes outside the round
(another job's) are neither counted nor untracked: the gate's own card-busy check covers them.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MEMCAP_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "tet-campaign", "reference"))
MAX_SIGHTINGS = 50


class Proc:
    """/proc, read as the driver sees it: parent, command line and cgroup of a pid."""

    def __init__(self, root: str = "/proc"):
        self.root = root

    def parent(self, pid: int):
        try:
            with open(os.path.join(self.root, str(pid), "stat")) as f:
                stat = f.read()
            return int(stat[stat.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            return None

    def argv(self, pid: int) -> list:
        try:
            with open(os.path.join(self.root, str(pid), "cmdline"), "rb") as f:
                return [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            return []

    def cmdline(self, pid: int) -> str:
        return " ".join(self.argv(pid))

    def cgroup(self, pid: int) -> str:
        try:
            with open(os.path.join(self.root, str(pid), "cgroup")) as f:
                return f.read()
        except OSError:
            return ""


def ancestors(proc, pid: int, limit: int = 64) -> list:
    """pid and its ancestors, nearest first."""
    out, seen = [], set()
    while pid and pid not in seen and len(out) < limit:
        out.append(pid)
        seen.add(pid)
        pid = proc.parent(pid)
    return out


def classify(proc, pid: int, root_pid: int, scope_unit: str, trainrun: str) -> tuple:
    """(in the round, tracked by a trainrun)."""
    chain = ancestors(proc, pid)
    in_round = (bool(scope_unit) and f"{scope_unit}.scope" in proc.cgroup(pid)) or root_pid in chain
    tracked = any(script_of(proc.argv(p)) == trainrun for p in chain)
    return in_round, tracked


def script_of(argv: list):
    """The script a python argv runs: the first argument after the interpreter that is not an option (python -I -B
    path ...); None for python -c or -m, or anything with no script."""
    for a in argv[1:]:
        if a in ("-c", "-m"):
            return None
        if not a.startswith("-"):
            return a
    return None


class Watch:
    def __init__(self, sample, proc, root_pid: int, scope_unit: str, interval: float, out: str, trainrun: str = ""):
        self.sample, self.proc, self.trainrun = sample, proc, trainrun
        self.root_pid, self.scope_unit, self.interval, self.out = root_pid, scope_unit, interval, out
        self.rec = {"interval_s": interval, "samples": 0, "active_samples": 0, "gpu_seconds_observed": 0.0,
                    "untracked": [], "untracked_count": 0, "error": None, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    def once(self) -> None:
        try:
            procs = self.sample()
        except Exception as e:  # NVML gone mid-round: say so; the ledger treats a missing count as infrastructure
            self.rec["error"] = f"{type(e).__name__}: {e}"
            return
        self.rec["samples"] += 1
        active = False
        for pid, used in procs:
            in_round, tracked = classify(self.proc, pid, self.root_pid, self.scope_unit, self.trainrun)
            if not in_round:
                continue
            active = True
            if not tracked:
                self.rec["untracked_count"] += 1
                if len(self.rec["untracked"]) < MAX_SIGHTINGS:
                    self.rec["untracked"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pid": pid,
                                                  "mib": None if used is None else round(used / 2**20),
                                                  "cmd": self.proc.cmdline(pid)[:200]})
        if active:
            self.rec["active_samples"] += 1
            self.rec["gpu_seconds_observed"] = round(self.rec["active_samples"] * self.interval, 1)

    def write(self) -> None:
        tmp = self.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.rec, f, indent=1, sort_keys=True)
        os.replace(tmp, self.out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--root-pid", type=int, required=True)
    ap.add_argument("--scope-unit", default="")
    ap.add_argument("--trainrun", required=True, help="the trusted trainrun.py's absolute path")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    try:
        if MEMCAP_DIR not in sys.path:
            sys.path.insert(0, MEMCAP_DIR)
        import memcap
        nvml = memcap.Nvml()
        card = nvml.card(a.uuid)
        sample = lambda: nvml.processes(card)  # noqa: E731
    except Exception as e:
        w = Watch(lambda: [], Proc(), a.root_pid, a.scope_unit, a.interval, a.out, a.trainrun)
        w.rec["error"] = f"{type(e).__name__}: {e}"
        w.write()
        return 1
    w = Watch(sample, Proc(), a.root_pid, a.scope_unit, a.interval, a.out, a.trainrun)
    w.write()
    while not stop["now"]:
        t0 = time.monotonic()
        w.once()
        w.write()
        while not stop["now"] and time.monotonic() - t0 < a.interval:
            time.sleep(0.2)
    w.rec["stopped"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    w.write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
