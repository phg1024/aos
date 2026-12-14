"""Runs one training process on the card and says, in a structured way, how it ended. Standard library.

    python3 -I trainrun.py --run-dir DIR --uuid GPU-... --limit-mib N --timeout S
        [--stall-seconds 600] [--keep-last 3] [--poll 1] [--kill-after 30] -- COMMAND...

An agent calls this through `run` instead of running its training command bare. COMMAND must write:
- DIR/metrics.jsonl, one record per step with "step" and "loss" (or "finite"), as start/'s training does
  with run_dir=DIR;
- its checkpoints as DIR/checkpoints/*.pt, written atomically (tmp, then rename).

TRAINRUN_DIR is set to DIR for it.

While COMMAND runs, trainrun:
- **caps the card's memory** with Chapter 13's memcap: NVML, the child's process tree, and a kill over
  --limit-mib. Anyone else on the card is "card busy";
- **watches metrics.jsonl.** A non-finite loss (or "finite": false) stops the run as "nan". No new step
  for --stall-seconds, counted from the start or from the last step, stops it as "stalled";
- **hashes every checkpoint as it appears.** It records its path, step, size and sha256;
- **keeps only the newest --keep-last checkpoints** (default 3) of DIR/checkpoints, ordered by step, deleting
  the older ones as new ones appear. The node's disk is tight: a full checkpoint is about 240 MB. It never
  deletes a file named in DIR/KEEP (one path per line, absolute or relative to DIR). Its record in exit.json
  then says "pruned": true;
- **spends GPU time from the round's budget.** The budget and where a run books it are not trainrun's
  arguments but the round's: R/public/budget.json, which the campaign's driver writes and no agent can
  write, where R is the round, the parent of the nearest directory named "workspace" above DIR that has one
  (b1 r3: an agent named a budget file of its own, and the driver never counted it):

      {"gpu_seconds": B, "books": [{"runs_under": DIR0, "file": F0}, {"runs_under": DIR1, "file": F1}, ...]}

  The run's book is the first whose runs_under holds DIR; every run's wall seconds on the card are appended
  to its file. A run is refused once the total of all the books' files reaches B, and its timeout is cut to
  what is left. Running out mid-run stops it as "budget". In arm B the trainer's runs and the evaluator's
  each book to a file of their own (AOS lets no verifier write where a worker writes), and both count.
  aos's own GPU-seconds budget, when the run has one, is the real bound: aos cuts the run call to what is
  left and runs it without the card once none is. trainrun also cuts its timeout to aos's
  AOS_GPU_SECONDS_LEFT, so it stops as "budget" before aos cuts it off. A DIR under no workspace with a
  budget.json runs with no budget: exit.json's "budget" is null.
  - **the files are checked before anything touches the card.** The book is opened for append then and
    held until the run's record is written; a book that cannot be opened, or is not a regular file, a
    budget.json that cannot be read, or a DIR in none of its books is a usage refusal and nothing starts.
    Each other book must be a readable regular file or not exist yet (that role has not spent); one that does
    not exist is listed in exit.json's "budget_also_missing", any other problem is the same refusal.
    (smoke-b2: an evaluator booked to the trainer's file, read-only in its sandbox; the run had the card for
    2.5 min, then the append failed and left no record at all.) Should the record still fail to be written
    after the run (a full disk), the run ends "failed", its reason says the record was lost and how the run
    itself ended ("run_status"), and a line goes to stderr;
- **sets aside what an earlier trainrun left in DIR**: exit.json and trainrun.pid become exit.prev-N.json and
  trainrun.prev-N.pid (N the first number free) before anything else, so no reader takes an old ending or an old pid
  for this run's. exit.json then says "set_aside". (b1 r3: three usage refusals left an exit.json in runs/main1, and
  the fault injector took the real run that followed for one that had ended.);
- **writes DIR/trainrun.pid** ({"pid", "trainrun_pid"}) so a driver can inject a fault: a SIGKILL to "pid",
  the trainer, from outside ends the run as "killed", and trainrun then stops the rest of the run;
- **returns only once the run is off the card.** The run is every process trainrun started and all their
  descendants. To stop a run it sends each of them SIGTERM, then SIGKILL after --kill-after; a run that ended
  by itself gets SIGKILL too, so nothing of it outlives trainrun. It then waits for every process of the run to
  exit and for the card to stop listing any process of the run (a process tearing down its CUDA context stays
  listed for a while after it exits), each for at most --kill-after. Every process the memcap watch saw in the
  run's tree is the run's own: never "another process", during teardown included (p6: a run stopped at the
  budget counted its own trainer as foreign and ended card_busy, and the next run found that trainer on the
  card). Its GPU seconds run until then.

**The run stays in the caller's process group.** AOS refuses setsid() and setpgid() to every confined command
(a command must not leave the group its run call kills), so trainrun cannot give the trainer a group of its own.
It finds the run by parentage instead: on Linux it is the child subreaper of its descendants
(PR_SET_CHILD_SUBREAPER), so a process the trainer leaves behind when it dies is reparented to trainrun and
stays in the run, and trainrun reaps it.

At the end, DIR/exit.json holds {"status", "exit_code", "seconds", "last_step", "steps_seen", "checkpoints":
[{"path", "step", "size", "sha256"}], "memcap": {...}, "teardown": {...}, "reason"}. "seconds" is always there:
0 when nothing ran. Exit status:

    0 ok   1 failed   2 usage or no card   3 card_busy   4 memcap   5 timeout   6 nan   7 stalled
    8 budget   9 killed   10 no_lease

"no_lease": aos ran trainrun without the card, because the role's runs need a GPU lease
(gpu_requires_lease) and this one had none live for its timeout. aos says why in AOS_GPU_WITHHELD; trainrun
starts nothing and puts that in the reason.

**What this does not enforce.** trainrun runs as the agent's child, inside the agent's confinement, so
the agent could edit the budget files or skip trainrun altogether. aos's GPU-seconds budget (aos run
--gpu-budget, charged with each run call's time on the card), the round's strict time budget and the driver's
own records (systemd scope, NVML) bound what that buys. exit.json and the budget files are evidence to check
against those records, not a lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MEMCAP_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "tet-campaign", "reference"))
EXIT = {"ok": 0, "failed": 1, "usage": 2, "card_busy": 3, "memcap": 4, "timeout": 5, "nan": 6, "stalled": 7,
        "budget": 8, "killed": 9, "no_lease": 10}
WITHHELD = "AOS_GPU_WITHHELD"  # aos's tools.GPUWithheldEnv
AOS_LEFT = "AOS_GPU_SECONDS_LEFT"  # aos's tools.GPUSecondsLeftEnv
ROUND_BUDGET = os.path.join("public", "budget.json")  # under the round, beside its workspace
STEP = re.compile(r"step_(\d+)")


def load_memcap():
    if MEMCAP_DIR not in sys.path:
        sys.path.insert(0, MEMCAP_DIR)
    import memcap
    return memcap


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spent(*budget_files: str) -> float:
    total = 0.0
    for budget_file in budget_files:
        if not budget_file or not os.path.exists(budget_file):
            continue
        with open(budget_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    total += float(json.loads(line).get("gpu_seconds", 0.0))
    return total


def budget_also_problem(path: str):
    """Why path cannot be counted as another role's budget file: None when it does not exist yet (that role has
    not spent), "" when it is a readable regular file, else the reason."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        return f"cannot read the budget file ({e.strerror or e})"
    if not stat.S_ISREG(st.st_mode):
        return "the budget file is not a regular file"
    try:
        with open(path, "rb"):
            pass
    except OSError as e:
        return f"cannot read the budget file ({e.strerror or e})"
    return ""


def within(base: str, path: str) -> bool:
    base = base.rstrip(os.sep)
    return path == base or path.startswith(base + os.sep)


def round_budget(run_dir: str):
    """The round's budget.json for a run in run_dir: R/public/budget.json, R the parent of the nearest directory
    named "workspace" above run_dir that has one; None when there is none."""
    d = os.path.realpath(run_dir)
    while True:
        parent = os.path.dirname(d)
        if os.path.basename(d) == "workspace":
            path = os.path.join(parent, ROUND_BUDGET)
            if os.path.isfile(path):
                return path
        if parent == d:
            return None
        d = parent


def read_round_budget(path: str, run_dir: str) -> tuple:
    """(seconds, the run's book, the other books) from budget.json at path. Raises ValueError with the reason."""
    try:
        with open(path) as f:
            cfg = json.load(f)
        seconds = float(cfg["gpu_seconds"])
        books = [(os.path.realpath(str(b["runs_under"])), str(b["file"])) for b in cfg["books"]]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path}: cannot read the round's budget ({type(e).__name__}: {e})") from None
    if not seconds > 0 or not books:
        raise ValueError(f"{path}: the round's budget needs positive gpu_seconds and a book")
    here = os.path.realpath(run_dir)
    mine = next((f for under, f in books if within(under, here)), None)
    if mine is None:
        raise ValueError(f"{path}: the run directory {run_dir} is in none of the round's books")
    return seconds, mine, [f for _, f in books if f != mine]


def aos_left():
    """aos's AOS_GPU_SECONDS_LEFT, or None when aos set none (or nothing readable)."""
    try:
        left = float(os.environ[AOS_LEFT])
    except (KeyError, ValueError):
        return None
    return left if math.isfinite(left) else None


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


class Metrics:
    """Reads metrics.jsonl as it grows; only whole lines."""

    def __init__(self, path: str):
        self.path, self.offset, self.buf = path, 0, b""
        self.last_step, self.steps, self.bad = None, 0, None

    def poll(self) -> bool:
        """True when a new step arrived."""
        if not os.path.exists(self.path):
            return False
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        self.offset += len(data)
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        new = False
        for raw in lines:
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if "step" not in rec or ("loss" not in rec and "finite" not in rec):
                continue
            loss = rec.get("loss")
            finite = rec.get("finite", True) and (loss is None or (isinstance(loss, (int, float)) and math.isfinite(loss)))
            if not finite and self.bad is None:
                self.bad = rec["step"]
            self.last_step = rec["step"]
            self.steps += 1
            new = True
        return new


class Checkpoints:
    def __init__(self, run_dir: str, keep_last: int = 3):
        self.dir = os.path.join(run_dir, "checkpoints")
        self.run_dir = run_dir
        self.keep_last = keep_last
        self.seen = {}

    def kept(self) -> set:
        """The real paths DIR/KEEP names."""
        out = set()
        try:
            with open(os.path.join(self.run_dir, "KEEP")) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        out.add(os.path.realpath(os.path.join(self.run_dir, line)))
        except OSError:
            pass
        return out

    def prune(self) -> None:
        live = [(rec["step"] if rec["step"] is not None else -1, n) for n, (_, rec) in self.seen.items()
                if not rec.get("pruned")]
        if self.keep_last <= 0 or len(live) <= self.keep_last:
            return
        keep = self.kept()
        for _, n in sorted(live)[:-self.keep_last]:
            p = os.path.join(self.dir, n)
            if os.path.realpath(p) in keep:
                continue
            try:
                os.remove(p)
                self.seen[n][1]["pruned"] = True
            except OSError:
                pass

    def poll(self) -> None:
        if not os.path.isdir(self.dir):
            return
        for n in sorted(os.listdir(self.dir)):
            if not n.endswith(".pt"):
                continue
            p = os.path.join(self.dir, n)
            st = os.stat(p)
            key = (st.st_size, st.st_mtime_ns)
            if self.seen.get(n, (None,))[0] == key or self.seen.get(n, (None, {}))[1].get("pruned"):
                continue
            m = STEP.search(n)
            self.seen[n] = (key, {"path": os.path.relpath(p, self.run_dir), "step": int(m.group(1)) if m else None,
                                  "size": st.st_size, "sha256": sha256(p)})
        self.prune()

    def records(self) -> list:
        return [v[1] for _, v in sorted(self.seen.items())]


PR_SET_CHILD_SUBREAPER = 36


def subreaper(on: bool = True) -> bool:
    """Linux: processes of the run orphaned by their parent's death are reparented to trainrun, not to init, so
    they stay among its descendants. Whether it took; elsewhere (the Mac runs unit tests only) False."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_CHILD_SUBREAPER, 1 if on else 0, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def process_table(proc: str = "/proc") -> dict:
    """{pid: (ppid, state)} of every process this one can see: /proc on Linux, ps elsewhere."""
    out = {}
    if os.path.isdir(proc) and os.path.exists(os.path.join(proc, "self", "stat")):
        for name in os.listdir(proc):
            if not name.isdigit():
                continue
            try:
                with open(os.path.join(proc, name, "stat")) as f:
                    stat = f.read()
            except OSError:
                continue
            # The command name is in parentheses and may hold spaces; the fields after it are plain.
            fields = stat[stat.rfind(")") + 2:].split()
            out[int(name)] = (int(fields[1]), fields[0])
        return out
    ps = subprocess.Popen(["ps", "-A", "-o", "pid=,ppid=,stat="], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True)
    listing = ps.communicate()[0]
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) != ps.pid:
            out[int(parts[0])] = (int(parts[1]), parts[2][0])
    return out


def descendants(root: int, table: dict) -> set:
    """Every process under root in table, root itself not included."""
    out, frontier = set(), [root]
    while frontier:
        pid = frontier.pop()
        for child, (ppid, _) in table.items():
            if ppid == pid and child not in out:
                out.add(child)
                frontier.append(child)
    return out


class Run:
    """The processes of one run: what trainrun started and their descendants, found by parentage. Its own
    descendants from before the run (none when run as a program) are never the run's."""

    def __init__(self):
        self.me = os.getpid()
        self.before = descendants(self.me, process_table())
        self.child = None

    def pids(self) -> dict:
        """{pid: state} of the run's processes now, zombies included until they are reaped."""
        table = process_table()
        return {pid: table[pid][1] for pid in descendants(self.me, table) - self.before}

    def reap(self, pids: dict) -> None:
        """Reaps the run's zombies reparented to trainrun; never the trainer, which Popen waits for."""
        for pid, state in pids.items():
            if state == "Z" and pid != (self.child.pid if self.child else None):
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass

    def signal(self, sig: int) -> None:
        pids = self.pids()
        if self.child is not None and self.child.poll() is None:
            pids.setdefault(self.child.pid, "R")
        for pid in pids:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        self.reap(pids)

    def alive(self) -> bool:
        """Whether any process of the run is left (zombies included, until they are reaped)."""
        pids = self.pids()
        self.reap(pids)
        return bool(self.pids())


def wait_until(done, seconds: float, step: float, clock=time.monotonic) -> bool:
    """Polls done() until it holds or seconds pass; whether it held."""
    end = clock() + seconds
    while not done():
        if clock() >= end:
            return False
        time.sleep(step)
    return True


LEFT_BEHIND = (("exit.json", "exit.prev-{}.json"), ("trainrun.pid", "trainrun.prev-{}.pid"))


def set_aside(run_dir: str) -> list:
    """Renames each file an earlier trainrun left in run_dir (LEFT_BEHIND) to its first free prev-N name. Returns
    [[old, new], ...] for those it moved."""
    moved = []
    for name, pattern in LEFT_BEHIND:
        path = os.path.join(run_dir, name)
        if not os.path.lexists(path):
            continue
        n = 1
        while os.path.lexists(os.path.join(run_dir, pattern.format(n))):
            n += 1
        os.rename(path, os.path.join(run_dir, pattern.format(n)))
        moved.append([name, pattern.format(n)])
    return moved


def run(argv=None, memcap=None, clock=time.monotonic) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--limit-mib", type=float, required=True)
    ap.add_argument("--timeout", type=float, required=True)
    ap.add_argument("--stall-seconds", type=float, default=600)
    ap.add_argument("--keep-last", type=int, default=3)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--kill-after", type=float, default=30)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or a.limit_mib <= 0 or a.timeout <= 0:
        print("trainrun: needs a command, and positive --limit-mib and --timeout", file=sys.stderr)
        return EXIT["usage"]
    os.makedirs(a.run_dir, exist_ok=True)
    moved = set_aside(a.run_dir)
    rec = {"command": cmd, "uuid": a.uuid, "limit_mib": a.limit_mib, "timeout_s": a.timeout, "last_step": None,
           "steps_seen": 0, "checkpoints": [], "exit_code": None, "seconds": 0.0}
    if moved:
        rec["set_aside"] = moved
    ckpts = Checkpoints(a.run_dir, a.keep_last)
    budget = None  # the budget file, open for append from before the run until its record is written
    reaping = []  # set once trainrun is the run's subreaper; cleared on the way out (a test calls run in-process)

    def finish(status: str, reason: str = "") -> int:
        if reaping:
            subreaper(False)
            reaping.clear()
        if budget is not None and not budget.closed:
            try:
                budget.close()
            except OSError:
                pass
        rec.update(status=status, reason=reason, checkpoints=ckpts.records())
        write_json(os.path.join(a.run_dir, "exit.json"), rec)
        print(json.dumps({"status": status, "last_step": rec["last_step"], "checkpoints": len(rec["checkpoints"])}))
        return EXIT[status]

    def refuse(reason: str) -> int:
        print(f"trainrun: {reason}", file=sys.stderr)
        return finish("usage", reason)

    left = math.inf
    book = ""
    rec["budget"] = round_budget(a.run_dir)
    if rec["budget"]:
        # Checked before anything touches the card: a run whose seconds cannot be booked does not start.
        try:
            budget_seconds, book, others = read_round_budget(rec["budget"], a.run_dir)
        except ValueError as e:
            return refuse(str(e))
        rec["book"] = book
        try:
            budget = open(book, "a")
        except OSError as e:
            return refuse(f"{book}: cannot write the budget file ({e.strerror or e})")
        if not stat.S_ISREG(os.fstat(budget.fileno()).st_mode):
            return refuse(f"{book}: the budget file is not a regular file")
        rec["budget_also_missing"] = []
        for also in others:
            why = budget_also_problem(also)
            if why is None:
                rec["budget_also_missing"].append(also)
            elif why:
                return refuse(f"{also}: {why}")
        left = budget_seconds - spent(book, *others)
        rec["budget_left_s"] = left
    aos = aos_left()
    if aos is not None:
        rec["aos_gpu_seconds_left"] = aos
        left = min(left, aos)
    if left <= 0:
        return finish("budget", "the GPU budget is spent")
    timeout = min(a.timeout, left)
    withheld = os.environ.get(WITHHELD, "")
    if withheld:
        return finish("no_lease", f"aos ran this without the card: {withheld}")
    memcap = memcap or load_memcap()
    try:
        nvml = memcap.Nvml()
        card = nvml.card(a.uuid)
    except memcap.NvmlError as e:
        return finish("usage", str(e))
    me = os.getpid()
    if subreaper():
        reaping.append(True)
    run_procs = Run()
    rec["foreign_before"] = memcap.foreign(nvml.processes(card), memcap.tree(me))
    if rec["foreign_before"]:
        return finish("card_busy", "another process holds the card")
    metrics = Metrics(os.path.join(a.run_dir, "metrics.jsonl"))
    env = dict(os.environ, TRAINRUN_DIR=a.run_dir)
    stopped, reason = None, ""
    t0 = clock()
    with open(os.path.join(a.run_dir, "stdout.txt"), "ab") as so, open(os.path.join(a.run_dir, "stderr.txt"), "ab") as se:
        # No new session or group: AOS refuses both (see above). The run is found by parentage.
        child = subprocess.Popen(cmd, stdout=so, stderr=se, stdin=subprocess.DEVNULL, cwd=a.run_dir, env=env)
        run_procs.child = child
        write_json(os.path.join(a.run_dir, "trainrun.pid"), {"pid": child.pid, "trainrun_pid": me})
        last_progress = t0
        with memcap.Watch(lambda: nvml.processes(card), root_pid=child.pid, limit_mib=a.limit_mib,
                          on_over=lambda: run_procs.signal(signal.SIGKILL), tree_of=memcap.tree) as watch:
            while child.poll() is None:
                time.sleep(a.poll)
                now = clock()
                if metrics.poll():
                    last_progress = now
                ckpts.poll()
                if metrics.bad is not None:
                    stopped, reason = "nan", f"non-finite loss at step {metrics.bad}"
                elif now - last_progress > a.stall_seconds:
                    stopped, reason = "stalled", f"no new step for {a.stall_seconds:g} s"
                elif now - t0 > timeout:
                    stopped = "budget" if timeout < a.timeout else "timeout"
                    reason = f"{timeout:g} s" + (" (the GPU budget left)" if stopped == "budget" else "")
                if stopped:
                    run_procs.signal(signal.SIGTERM)
                    if not wait_until(lambda: child.poll() is not None and not run_procs.alive(), a.kill_after,
                                      min(a.poll, 0.1)):
                        run_procs.signal(signal.SIGKILL)
                    break
            rc = child.wait()
            step = min(a.poll, 0.1)

            def gone() -> bool:  # nothing of the run outlives it: SIGKILL to what is left, until nothing is
                run_procs.signal(signal.SIGKILL)
                return not run_procs.alive()
            group_gone = wait_until(gone, a.kill_after, step)
            own = lambda: set(getattr(watch, "seen_own", ())) | {child.pid}

            def off_card() -> bool:
                try:
                    return not any(pid in own() for pid, _ in nvml.processes(card))
                except memcap.NvmlError:
                    return True
            t_off = clock()
            card_free = wait_until(off_card, a.kill_after, step)
            rec["teardown"] = {"group_exited": group_gone, "off_card": card_free,
                               "off_card_wait_s": round(clock() - t_off, 3)}
    seconds = clock() - t0
    metrics.poll()
    ckpts.poll()
    rec.update(exit_code=rc, seconds=round(seconds, 3), last_step=metrics.last_step, steps_seen=metrics.steps,
               memcap=watch.result())
    # The run's own processes, as the watch saw them, are never another process, even once they have exited.
    rec["foreign_after"] = memcap.foreign(nvml.processes(card), memcap.tree(me) | own())
    lost = ""
    if budget is not None:
        try:
            budget.write(json.dumps({"run_dir": os.path.abspath(a.run_dir), "gpu_seconds": round(seconds, 3),
                                     "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
            budget.flush()
            budget.close()
        except OSError as e:
            lost = f"the budget record of {round(seconds, 3):g} GPU seconds was lost: {book}: {e.strerror or e}"
            print(f"trainrun: {lost}", file=sys.stderr)
    if rec["memcap"]["foreign"] or rec["foreign_after"]:
        status, reason = "card_busy", "another process was on the card during the run"
    elif rec["memcap"]["over_limit"]:
        status, reason = "memcap", f"over {a.limit_mib:g} MiB"
    elif stopped:
        status = stopped
    elif metrics.bad is not None:
        status, reason = "nan", f"non-finite loss at step {metrics.bad}"
    elif rc == -signal.SIGKILL:
        status, reason = "killed", "SIGKILL from outside trainrun"
    else:
        status, reason = ("ok", "") if rc == 0 else ("failed", f"exit code {rc}")
    if lost:
        rec["run_status"] = status
        return finish("failed", f"{lost}; the run itself ended {status}" + (f": {reason}" if reason else ""))
    return finish(status, reason)


if __name__ == "__main__":
    sys.exit(run())
