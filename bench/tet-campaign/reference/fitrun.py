"""One confined fit, timed by the parent: what gatefit.py and bench.py share. Standard library only.

    run = fitrun.run(argv, read=[...], out=DIR, gpu=UUID, limit=SECONDS, nvml=memcap.Nvml())
    kind, reason = fitrun.classify(run, health)
    checkpoint = fitrun.resumable(run["checkpoints"], out, every)   # after an infrastructure failure only
    result = fitrun.fit(argv, read, out, gpu, nvml, confine, health, limit, every, alloc_conf)  # all of it

run() starts a child (tetloop.py, normally) in a session of its own, confined (landlock.confine: it reads
`read` and the interpreter, writes `out`, a directory the caller made, and opens the card), with a cleared
environment (child_env), and times it with the parent's clock alone: from just before it starts to its
exit. Anything the child prints is kept, but only as the child's word.

While it runs, the parent:
- polls NVML (memcap.Watch): the child's peak, any foreign compute process, and a kill over LIMIT_MIB;
- waits on the card's critical Xid events, where the driver lets it;
- watches `out` for checkpoints: each checkpoint-NNNNNN.pt is hashed the first time it is seen, with
  the order and the moment it appeared (tetloop writes them whole, by rename).
The parent is a child subreaper (Linux), so a process the child left behind, even one that called
setsid, becomes the parent's own: after the child exits, any descendant still alive is killed and the run
fails ("leftover process").

classify() sorts a run that did not end well from parent-side signals only, never from what the child
printed:
- infrastructure: a foreign process on the card, an Xid event, a signal the parent did not send, or the
  node's health check failing right after;
- refused: anything else (a traceback, a CUDA error, an assertion, memcap, the time limit, a leftover).
Only an infrastructure failure may be resumed, once (the caller's rule), and only from a checkpoint
resumable() accepts: one the parent hashed in this run, unchanged since, and every earlier one seen
before it, in order.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import landlock
import memcap

LIMIT_MIB = 8000
POLL_SECONDS = 5.0
MIN_RESUME_SECONDS = 60.0
XID_WAIT_MS = 200
CHECKPOINT = re.compile(r"^checkpoint-(\d{6})\.pt$")
PR_SET_CHILD_SUBREAPER = 36


def subreaper() -> bool:
    """Makes this process a child subreaper (Linux), so that orphans of its children become its own."""
    if platform.system() != "Linux":
        return False
    return ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0


def child_env(out: Path, alloc_conf: str) -> dict:
    # NUMPY_MADVISE_HUGEPAGE=0: numpy otherwise marks every array of 4 MiB or more MADV_HUGEPAGE, and under the
    # node's THP defrag=madvise each first touch of such an array tries direct compaction in the caller, which on
    # a fragmented host mostly fails, in kernel time (S10 dry2's refspeed). The driver exports it with the rest
    # (campaign.sh), so the gate's parents and every agent run as its children do. No timed frame allocates with
    # numpy (renderchild's loop renders on the card; the start packages' renders are torch).
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "CUDA_VISIBLE_DEVICES", "LANG")}
    env.update(PYTORCH_CUDA_ALLOC_CONF=alloc_conf, HOME=str(out), TMPDIR=str(out), CUDA_CACHE_PATH=str(out / ".nv"),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="8", NUMPY_MADVISE_HUGEPAGE="0")
    return env


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


class Checkpoints:
    """Polls a directory for checkpoints, hashing each once, when first seen."""

    def __init__(self, out: Path, interval: float = POLL_SECONDS, start: float | None = None):
        self.out, self.interval = Path(out), interval
        self.start = time.monotonic() if start is None else start
        self.seen = []  # [{"name", "iteration", "sha256", "size", "at"}] in the order seen
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def poll(self) -> None:
        known = {c["name"] for c in self.seen}
        try:
            names = sorted(os.listdir(self.out))
        except OSError:
            return
        for name in names:
            m = CHECKPOINT.match(name)
            path = self.out / name
            if not m or name in known or path.is_symlink() or not path.is_file():
                continue
            try:
                self.seen.append({"name": name, "iteration": int(m.group(1)), "sha256": file_sha256(path),
                                  "size": path.stat().st_size, "at": round(time.monotonic() - self.start, 3)})
            except OSError:
                continue

    def _run(self):
        while not self._stop.wait(self.interval):
            self.poll()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.poll()
        return False


def descendants() -> set:
    """This process's live descendants (orphans included, as a subreaper)."""
    try:
        return memcap.tree(os.getpid()) - {os.getpid()}
    except OSError:
        return set()


def run(argv: list, read: list, out: Path, gpu: str | None, limit: float, nvml=None, confine=landlock.confine,
        alloc_conf: str = "expandable_segments:True", poll: float | None = None) -> dict:
    out = Path(out)
    preexec = confine(read=[str(p) for p in read], out=str(out), gpu=gpu)
    card = nvml.card(gpu) if nvml is not None and gpu else None
    result = {"argv_tail": [str(a) for a in argv[2:]], "killed_by_parent": None, "xid": [], "leftovers": []}
    if card is not None:
        result["card_before"] = nvml.snapshot(card)
    n = sum(1 for _ in out.glob(".fit-*.stdout"))  # a resumed fit runs in the same directory
    stdout, stderr = out / f".fit-{n}.stdout", out / f".fit-{n}.stderr"
    start = time.monotonic()
    with open(stdout, "xb") as fo, open(stderr, "xb") as fe, \
            Checkpoints(out, POLL_SECONDS if poll is None else poll, start) as checkpoints:
        proc = subprocess.Popen([str(a) for a in argv], env=child_env(out, alloc_conf), stdin=subprocess.DEVNULL,
                                stdout=fo, stderr=fe, preexec_fn=preexec, start_new_session=True, cwd=str(out))

        def kill(why: str):
            if result["killed_by_parent"] is None:
                result["killed_by_parent"] = why
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        watch, xid_stop, xid_thread = None, threading.Event(), None
        if card is not None:
            watch = memcap.Watch(lambda: nvml.processes(card), root_pid=proc.pid, limit_mib=LIMIT_MIB,
                                 on_over=lambda: kill("memcap"))
            watch.__enter__()
            events = nvml.xid_events(card)
            result["xid_watch"] = events is not None
            if events is not None:
                def xids():
                    while not xid_stop.is_set():
                        try:
                            result["xid"] += nvml.wait_xid(events, XID_WAIT_MS)
                        except memcap.NvmlError as e:
                            result.setdefault("xid_errors", []).append(str(e))
                            xid_stop.wait(1.0)
                xid_thread = threading.Thread(target=xids, daemon=True)
                xid_thread.start()
        try:
            status = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            kill("timeout")
            status = proc.wait()
        result["seconds"] = round(time.monotonic() - start, 3)
        if watch is not None:
            watch.__exit__(None, None, None)
            result["nvml"] = watch.result()
        if xid_thread is not None:
            xid_stop.set()
            xid_thread.join()
    result["checkpoints"] = checkpoints.seen
    result["status"] = status
    result["signal"] = -status if status < 0 else None
    time.sleep(0.2)
    left = descendants()
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    result["leftovers"] = sorted(left)
    if card is not None:
        result["card_after"] = nvml.snapshot(card)
    result["stdout_tail"] = stdout.read_bytes()[-4000:].decode("utf-8", "replace")
    result["stderr_tail"] = stderr.read_bytes()[-4000:].decode("utf-8", "replace")
    return result


def summary(run_: dict):
    """The child's last JSON line on stdout (tetloop's summary), or None: its word, for the record."""
    for line in reversed(run_.get("stdout_tail", "").splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def classify(run_: dict, health=lambda: True) -> tuple:
    """("ok" | "infrastructure" | "refused", reason) from parent-side signals only."""
    nvml = run_.get("nvml") or {}
    if nvml.get("foreign"):
        return "infrastructure", f"card busy: compute process {nvml['foreign']} beside the fit"
    if run_.get("xid"):
        return "infrastructure", f"Xid {run_['xid'][:4]} during the fit"
    if run_.get("killed_by_parent") == "memcap":
        return "refused", f"memcap: over {LIMIT_MIB} MiB"
    if run_.get("killed_by_parent") == "timeout":
        return "refused", "timeout"
    if run_.get("leftovers"):
        return "refused", f"leftover process {run_['leftovers'][:4]} after the fit"
    if run_["status"] == 0:
        return "ok", ""
    if run_.get("signal") is not None:
        return "infrastructure", f"killed by signal {run_['signal']}, not by the parent"
    if not health():
        return "infrastructure", f"exit status {run_['status']} and the node check failed right after"
    return "refused", f"exit status {run_['status']}: {run_.get('stderr_tail', '')[-600:]}"


def resumable(seen: list, out: Path, every: int):
    """(path, None) of the newest checkpoint the parent hashed, still unchanged, with every earlier one seen
    before it in order; or (None, why)."""
    for i in range(len(seen) - 1, -1, -1):
        c = seen[i]
        path = Path(out) / c["name"]
        if c["iteration"] % every or not path.is_file() or path.is_symlink():
            continue
        if file_sha256(path) != c["sha256"]:
            continue
        earlier = [s for s in seen[:i]]
        want = list(range(every, c["iteration"], every))
        if [s["iteration"] for s in earlier] != want or any(b["at"] < a["at"] for a, b in zip(earlier, earlier[1:] + [c])):
            continue
        return path, None
    return None, "no checkpoint the parent hashed, unchanged, with every earlier one seen before it"


def fit(argv: list, read: list, out: Path, gpu, nvml, confine, health, limit: float, every: int,
        alloc_conf: str, min_resume: float = MIN_RESUME_SECONDS) -> dict:
    """The fit, with the one resume: {"kind", "reason", "wall_seconds", "runs", "resumed", "resumed_from",
    "first_failure", "summary"}."""
    first = run(argv, read, out, gpu, limit, nvml, confine, alloc_conf)
    kind, reason = classify(first, health)
    runs, resumed, resumed_from, first_failure = [first], False, None, None
    if kind == "infrastructure":
        first_failure = reason
        checkpoint, why = resumable(first["checkpoints"], out, every)
        left = limit - first["seconds"]
        if checkpoint is None:
            reason = f"{reason}; no resume: {why}"
        elif left < min_resume:
            reason = f"{reason}; no resume: {left:.0f} s left"
        else:
            second = run(argv + ["--resume", str(checkpoint)], read, out, gpu, left, nvml, confine, alloc_conf)
            runs.append(second)
            resumed, resumed_from = True, int(checkpoint.name[11:17])
            kind, reason = classify(second, health)
    return {"kind": kind, "reason": reason, "wall_seconds": round(sum(r["seconds"] for r in runs), 3),
            "runs": runs, "resumed": resumed, "resumed_from": resumed_from, "first_failure": first_failure,
            "summary": summary(runs[-1])}
