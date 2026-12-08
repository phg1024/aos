"""The render campaign's confined children, run and timed by the trusted parent (bench.py, renderqual.py):
a candidate's prepare (preparechild.py), its frames over the pipe (renderchild.py), and a batch of frames.
Standard library only; memcap and fitrun's confined runner beneath.

    run = childrun.prepare(python, spec, read, out, gpu, nvml, confine, limit)  # prepare, limit seconds
    run = childrun.frames(python, spec, read, out, poses, gpu, nvml, confine) # each pose timed
    kind, reason = childrun.batch(python, spec, read, out, gpu, nvml, confine, health)

Each child runs in a session of its own, confined (landlock.confine: it reads `read`, writes `out` and
what the spec names under it, and opens the card), with a cleared environment (fitrun.child_env), and is
timed by the parent's clock alone. With AOS_TET_CARD_LOCK naming a file (prepare_all.py: the four scenes' prepares
at once), a piped child holds an exclusive lock on it from before it starts until it is reaped and its watch stopped,
so parents run side by side but their children take the card one at a time; the wait is outside the child's clock.
Over the pipe the parent sends a nonce of its own and times from its line
to the child's answer carrying it; the answers come on a copy of stdout taken before candidate code is
imported (the child moves fd 1 to a file), so nothing a candidate prints is read as one. memcap watches the
card (fitrun.LIMIT_MIB); a process left behind is killed and named.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import select
import signal
import subprocess
import time
from pathlib import Path

import fitrun
import memcap
import stagetimes

HERE = Path(__file__).resolve().parent
ALLOC_CONF = "expandable_segments:True"
# Part 2 (decision 13): a prepare is one-time work per model, outside the frame time, capped and reported. It may
# simplify, re-mesh or re-fit, for up to an hour at the gate; an agent's run (the writer's quick check, the
# benchmarker's bench, the verifier's renderqual) grants a short budget, since its whole run has an hour.
GATE_PREPARE_SECONDS = 3600.0
AGENT_PREPARE_SECONDS = 180.0
SETUP_SECONDS = 300.0  # torch and the candidate imported, the model or artifact on the card
SAVE_SECONDS = 300.0
RESPONSE_SECONDS = 60.0
WARMUP = 3
CARD_LOCK = "AOS_TET_CARD_LOCK"


def card_lock(script: str) -> int | None:
    """The card lock's descriptor, held exclusively (it blocks until free), or None when AOS_TET_CARD_LOCK is unset.
    Close-on-exec: no child inherits it."""
    path = os.environ.get(CARD_LOCK)
    if not path:
        return None
    lap = stagetimes.laps(part="card_lock", script=script)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise
    lap("wait")
    return fd


def card_unlock(fd: int | None) -> None:
    if fd is not None:
        os.close(fd)  # the lock goes with the last descriptor


def read_line(stream, deadline: float) -> str:
    """One line from a child's pipe, or "" at its end; TimeoutError past the deadline."""
    buf = b""
    fd = stream.fileno()
    while not buf.endswith(b"\n"):
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            raise TimeoutError("no answer from the child")
        chunk = os.read(fd, 1)
        if not chunk:
            return buf.decode(errors="replace")
        buf += chunk
    return buf.decode(errors="replace").rstrip("\n")


class Piped:
    """A confined child with a pipe to its stdin and from its stdout, watched by memcap."""

    def __init__(self, python: str, script: str, spec: dict, read: list, out: Path, gpu, nvml, confine):
        preexec = confine(read=[str(p) for p in read], out=str(out), gpu=gpu)
        self.lock = card_lock(script)
        try:
            self.out, self.err = out, open(out / "stderr.txt", "xb")
            self.proc = subprocess.Popen([python, "-I", str(HERE / script), json.dumps(spec)],
                                         env=fitrun.child_env(out, ALLOC_CONF), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=self.err, preexec_fn=preexec,
                                         start_new_session=True, cwd=str(out))
        except BaseException:
            card_unlock(self.lock)
            raise
        self.result = {"error": None, "killed_by_parent": None}
        self.start = time.monotonic()
        self.watch = None
        if nvml is not None and gpu:
            card = nvml.card(gpu)
            self.watch = memcap.Watch(lambda: nvml.processes(card), root_pid=self.proc.pid,
                                      limit_mib=fitrun.LIMIT_MIB, on_over=lambda: self.kill("memcap"))
            self.watch.__enter__()

    def kill(self, why: str) -> None:
        if self.result["killed_by_parent"] is None:
            self.result["killed_by_parent"] = why
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # the group gone, or only its zombie left (macOS)
            pass

    def send(self, line: str) -> None:
        self.proc.stdin.write(line.encode())
        self.proc.stdin.flush()

    def line(self, deadline: float) -> str:
        return read_line(self.proc.stdout, deadline)

    def finish(self, error: Exception | None, deadline: float) -> dict:
        if error is None:
            try:
                self.proc.stdin.close()
                self.result["status"] = self.proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as e:
                error = e
        if error is not None:
            self.result["error"] = f"{type(error).__name__}: {error}"
            self.kill(self.result["killed_by_parent"] or "error")
            self.result["status"] = self.proc.wait()
        if self.watch is not None:
            self.watch.__exit__(None, None, None)
            self.result["nvml"] = self.watch.result()
        self.err.close()
        self.proc.stdout.close()
        try:
            self.proc.stdin.close()
        except OSError:  # a pipe the child left unread
            pass
        self.result["seconds"] = round(time.monotonic() - self.start, 3)
        left = fitrun.descendants()
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.result["leftovers"] = sorted(left)
        card_unlock(self.lock)
        self.lock = None
        self.result["stderr_tail"] = (self.out / "stderr.txt").read_bytes()[-2000:].decode("utf-8", "replace")
        if (self.out / "error.txt").exists():
            self.result["child_error"] = (self.out / "error.txt").read_text()[-2000:]
        return self.result


def prepare(python: str, spec: dict, read: list, out: Path, gpu, nvml, confine, limit: float) -> dict:
    """preparechild.py: {"prepare_seconds" (from the parent's line to the answer), "status", "error",
    "killed_by_parent", "nvml", "leftovers", ...}. The child's prepare is told `limit` (model["seconds"]); past
    it, the child is killed ("prepare over N s")."""
    child = Piped(python, "preparechild.py", dict(spec, seconds=limit), read, out, gpu, nvml, confine)
    error = None
    deadline = child.start + SETUP_SECONDS
    try:
        if child.line(deadline) != "ready":
            raise RuntimeError("the prepare child did not set up")
        nonce = secrets.token_hex(8)
        t0 = time.monotonic()
        child.send(nonce + "\n")
        try:
            answer = child.line(t0 + limit)
        except TimeoutError:
            child.kill(f"prepare over {limit:g} s")
            raise
        child.result["prepare_seconds"] = round(time.monotonic() - t0, 3)
        if answer != f"prepared {nonce}":
            raise RuntimeError(f"the prepare child's answer {answer[:60]!r} is not its own")
        deadline = time.monotonic() + SAVE_SECONDS
        if child.line(deadline) != "saved":
            raise RuntimeError("the prepare child did not save the artifact")
    except (TimeoutError, RuntimeError, OSError, ValueError) as e:
        error = e
    return child.finish(error, deadline)


def frames(python: str, spec: dict, read: list, out: Path, poses: list, gpu, nvml, confine,
           limit: float, warmup: int = WARMUP) -> dict:
    """renderchild.py over the pipe: {"setup_seconds", "warmup_ms", "ms", "status", "error", ...}: the child
    set up, then each pose timed from its line to the answer, which must carry the pose's nonce."""
    child = Piped(python, "renderchild.py", spec, read, out, gpu, nvml, confine)
    child.result.update(warmup_ms=[], ms=[])
    error = None
    deadline = child.start + limit
    try:
        if child.line(min(deadline, child.start + SETUP_SECONDS)) != "ready":
            raise RuntimeError("the render child did not set up")
        child.result["setup_seconds"] = round(time.monotonic() - child.start, 3)
        for i, camera in enumerate(poses):
            nonce = secrets.token_hex(8)
            t0 = time.monotonic()
            child.send(json.dumps({"i": i, "nonce": nonce, "camera": camera}) + "\n")
            answer = child.line(min(deadline, time.monotonic() + RESPONSE_SECONDS))
            ms = (time.monotonic() - t0) * 1000
            if answer != f"done {i} {nonce}":
                raise RuntimeError(f"pose {i}: the answer {answer[:60]!r} is not the child's")
            (child.result["warmup_ms"] if i < warmup else child.result["ms"]).append(round(ms, 3))
        child.send('{"end": true}\n')
        if child.line(deadline) != "saved":
            raise RuntimeError("the render child did not save its images")
    except (TimeoutError, RuntimeError, OSError, ValueError) as e:
        error = e
    return child.finish(error, deadline)


def classify(run: dict, health=lambda: True) -> tuple:
    """("ok" | "infrastructure" | "refused", reason) of a piped child, from parent-side signals only."""
    nvml = run.get("nvml") or {}
    if nvml.get("foreign"):
        return "infrastructure", f"card busy: compute process {nvml['foreign']} beside the child"
    if run.get("killed_by_parent") == "memcap":
        return "refused", f"memcap: over {fitrun.LIMIT_MIB} MiB"
    if run.get("leftovers"):
        return "refused", f"leftover process {run['leftovers'][:4]}"
    if run.get("error") is None and run.get("status") == 0:
        return "ok", ""
    why = run.get("killed_by_parent") if run.get("killed_by_parent") not in (None, "error") else run.get("error")
    if run.get("status") is not None and run["status"] < 0 and run.get("killed_by_parent") is None:
        return "infrastructure", f"killed by signal {-run['status']}, not by the parent"
    if run.get("killed_by_parent") is None and not health():
        return "infrastructure", f"exit status {run.get('status')} and the node check failed right after"
    detail = run.get("child_error") or run.get("stderr_tail") or ""
    return "refused", f"{why or 'exit status ' + str(run.get('status'))}: {detail[-600:]}"


def batch(python: str, spec: dict, read: list, out: Path, gpu, nvml, confine, health, limit: float) -> tuple:
    """(kind, reason) of renderchild's batch mode, fitrun.classify's: ("ok", "") when it ran through."""
    run = fitrun.run([python, "-I", str(HERE / "renderchild.py"), json.dumps(spec)], read, out, gpu, limit,
                     nvml, confine, ALLOC_CONF)
    return fitrun.classify(run, health)
