"""A stand-in for pi in the adapter's tests: takes pi's flags, appends a session file as pi does, prints json
events. Each call's argv, working directory and environment names are appended to ../argv.jsonl (beside the
workspace it runs in). FAKE_PI_EXIT sets its exit code; FAKE_PI_SIGNAL makes it kill itself with that signal.
The test's wrapper script sets those two, since the adapter passes pi no variable of its caller."""

import json
import os
import signal
import sys
import uuid
from pathlib import Path

argv = sys.argv[1:]
env = sorted(k for k in os.environ if not k.startswith("FAKE_PI_"))
with open(Path(os.getcwd()).parent / "argv.jsonl", "a") as f:
    f.write(json.dumps({"argv": argv, "cwd": os.getcwd(), "env": env}) + "\n")
session_dir = Path(argv[argv.index("--session-dir") + 1])
session_dir.mkdir(parents=True, exist_ok=True)
prompt = argv[-1]
if "--session" in argv:
    path = Path(argv[argv.index("--session") + 1])
else:
    sid = str(uuid.uuid4())
    path = session_dir / f"2026-12-12T00-00-00-000Z_{sid}.jsonl"
    path.write_text(json.dumps({"type": "session", "version": 3, "id": sid}) + "\n")


def message(role, content, usage=None):
    msg = {"role": role, "content": content}
    if usage:
        msg["usage"] = usage
    with path.open("a") as f:
        f.write(json.dumps({"type": "message", "message": msg}) + "\n")


message("user", [{"type": "text", "text": prompt}])
print(json.dumps({"type": "agent_start"}), flush=True)
print(json.dumps({"type": "message_update", "delta": "x"}), flush=True)
if os.environ.get("FAKE_PI_SIGNAL"):
    os.kill(os.getpid(), getattr(signal, os.environ["FAKE_PI_SIGNAL"]))
message("assistant", [{"type": "text", "text": "done: " + prompt[:20]}],
        {"input": 100, "output": 7, "cacheRead": 50, "cacheWrite": 0})
print(json.dumps({"type": "agent_end"}), flush=True)
sys.exit(int(os.environ.get("FAKE_PI_EXIT", "0")))
