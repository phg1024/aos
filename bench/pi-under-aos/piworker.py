"""The pi-under-AOS adapter: runs pi once as an AOS worker's `run` command and leaves a record of how it ended.

    python3 -I -B piworker.py --pi BIN --models FILE --workspace DIR --task FILE

Standard library only. The worker (a scripted AOS agent, shim.py) runs this with `run`; it is AOS's whole view
of pi: a command in a process group, its exit, its output and the files it changed. AOS sees nothing of pi's
model calls or tool calls.

What it does:
- Keeps pi's state in the workspace, so it outlives a kill of the runner: DIR/.piworker/ holds pi's config
  (models.json copied from FILE, and what pi writes beside it), its session directory, its temp directory and
  each segment's json output.
- A first segment runs pi on the task text (FILE). If the session directory already has a session, the
  segment resumes the newest with `--session <file>` and CONTINUE, the same text the alone arm's restart
  sends (common.CONTINUE).
- Runs pi with Ch 12's flags (common.pi_argv) and environment (no network but the model's), in the workspace,
  with stdin closed. message_update events (streaming deltas) are dropped from the saved output; the session
  file has every finished message.
- When pi ends, writes DIR/.piworker/exit.json and prints the same JSON:
  status ok (pi exited 0 and its output ended with agent_end), failed (any other exit), or killed (a signal);
  pi's exit code or signal; the segment number; whether it resumed; the session id and file, its message
  count and pi's usage summed from the session's assistant messages; and pi's last assistant text, cut to
  2,000 characters. pi's "done" is only reported: the checker and AOS's gate decide the verdict.
- Exits 0 if the status is ok, else 1. A SIGTERM is passed on to pi; the record is still written.

It sets no timeout of its own: the time budget is AOS's (the run call's timeout, clamped by the grant's
max_run_seconds and the run's budget), which kills the whole group, this adapter included. It cannot start
pi in a group or session of its own (the sandbox denies setsid and setpgid), so pi and everything pi's bash
tool starts stay in the run call's group, which AOS stops when the call returns, times out, or, after a
killed runner, when `aos reap` runs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402

LAST_MESSAGE_CHARS = 2000
# pi's streaming deltas, dropped from the saved output.
STREAMING = re.compile(rb'"type"\s*:\s*"message_update"')


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def newest_session(session_dir: Path) -> Path | None:
    files = sorted(session_dir.glob("*.jsonl"), key=lambda p: (p.stat().st_mtime, p.name)) if session_dir.is_dir() else []
    return files[-1] if files else None


def segment_number(state: Path) -> int:
    return 1 + sum(1 for _ in state.glob("pi-*.jsonl"))


def summarize_session(path: Path | None) -> dict:
    """The session's id, message count, usage and last assistant text, from pi's session file."""
    out = {"session_id": None, "session_file": str(path) if path else None, "messages": 0,
           "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "assistant_messages": 0},
           "last_message": ""}
    if path is None:
        return out
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("type") == "session":
            out["session_id"] = rec.get("id")
        if rec.get("type") != "message":
            continue
        msg = rec.get("message") or {}
        out["messages"] += 1
        if msg.get("role") != "assistant":
            continue
        usage = msg.get("usage") or {}
        out["usage"]["assistant_messages"] += 1
        for key in ("input", "output", "cacheRead", "cacheWrite"):
            if isinstance(usage.get(key), int):
                out["usage"][key] += usage[key]
        text = " ".join(part.get("text", "") for part in msg.get("content") or []
                        if isinstance(part, dict) and part.get("type") == "text").strip()
        if text:
            out["last_message"] = text[:LAST_MESSAGE_CHARS]
    return out


def ended_with_agent_end(output: Path) -> bool:
    try:
        lines = output.read_text(errors="replace").splitlines()
    except OSError:
        return False
    for line in reversed(lines):
        try:
            kind = json.loads(line).get("type")
        except (ValueError, AttributeError):
            continue
        if kind in ("agent_end", "agent_settled"):
            return True
    return False


def run(args) -> dict:
    ws = Path(args.workspace).resolve()
    state = ws / common.STATE_DIR
    config, sessions, tmp = state / "config", state / "sessions", state / "tmp"
    for d in (config, sessions, tmp):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.models, config / "models.json")
    os.chmod(config / "models.json", 0o600)
    previous = newest_session(sessions)
    n = segment_number(state)
    output = state / f"pi-{n}.jsonl"
    if previous is not None:
        prompt, resume = common.CONTINUE, str(previous)
    else:
        prompt, resume = Path(args.task).read_text(), None
    model = common.model_of(json.loads((config / "models.json").read_text()))
    argv = common.pi_argv(args.pi, model, str(sessions), prompt, session=resume)
    env = common.pi_env(config, home=state / "home", tmp=tmp)
    (state / "home").mkdir(exist_ok=True)
    rec = {"segment": n, "resumed": previous is not None, "resumed_from": str(previous) if previous else None,
           "started_at": now(), "pid": os.getpid()}
    proc = subprocess.Popen(argv, cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    rec["pi_pid"] = proc.pid

    def forward(signum, _frame):
        try:
            proc.send_signal(signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    with open(output, "wb") as out:
        for line in proc.stdout:
            if not STREAMING.search(line):
                out.write(line)
                out.flush()
    code = proc.wait()
    rec["ended_at"] = now()
    if code < 0:
        rec.update(status="killed", pi_exit=None, pi_signal=signal.Signals(-code).name)
    else:
        rec.update(status="ok" if code == 0 and ended_with_agent_end(output) else "failed", pi_exit=code)
    rec["output"] = str(output)
    rec.update(summarize_session(newest_session(sessions)))
    tmp_rec = state / "exit.json.tmp"
    tmp_rec.write_text(json.dumps(rec, indent=2) + "\n")
    os.replace(tmp_rec, state / "exit.json")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pi", required=True, help="the pi binary (the pinned bundle's pi)")
    ap.add_argument("--models", required=True, help="pi's models.json: the relay and the trial token")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--task", required=True, help="the task text, sent on a first segment")
    rec = run(ap.parse_args(argv))
    print(json.dumps(rec, indent=2))
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
