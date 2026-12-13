"""The scripted model that plays the AOS arm's three agents (supervisor, worker, checker), so no LLM drives AOS.

    python3 -I -B shim.py --script FILE [--port N] [--log FILE]     # prints "port=<n>" once it listens

Standard library only. It is Ch 14's scripted model (bench/ch14-flowkpt/campaign/scripted14.py over Ch 13's
scripted_model.py): stateless, steps read back from the notes of the agent's own last reply ("script <role>
<n>"), the role from aos's task header, {"exit_if_ok": reason} exiting from the status in the tool result
just before it, 127.0.0.1 only. One rule is added:

**Redo an interrupted call.** When the messages since the agent's last reply hold a tool_interrupted note
(AOS's record of a call whose runner died during it, internal/runtime/intent.go), the agent repeats the step
that call was, instead of stepping on. A live model may or may not repeat it; the script does, so the arm's
behaviour after a kill is fixed before any trial.

Every reply is logged (--log, one JSON line): its notes (role and step, and "(redo of an interrupted call)"
for a redo), the time, and the first 4,000 characters of each message since the agent's last reply.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CH14 = os.path.normpath(os.path.join(HERE, "..", "ch14-flowkpt", "campaign"))
if CH14 not in sys.path:
    sys.path.insert(0, CH14)

import scripted14  # noqa: E402,F401  (patches scripted_model)
import scripted_model  # noqa: E402

INTERRUPTED = "tool_interrupted name="
_action = scripted_model.Script.action


def redo_messages(messages: list, role: str) -> list | None:
    """MESSAGES with the agent's last step number lowered by one, so the step is played again; None if the agent
    has no step yet."""
    at = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    if at < 0:
        return None
    content = str(messages[at].get("content") or "")
    found = [m for m in scripted_model.NOTES.finditer(content) if m.group(1) == role]
    if not found:
        return None
    last = found[-1]
    n = int(last.group(2))
    new = content[:last.start()] + (f"script {role} {n - 1}" if n > 0 else "") + content[last.end():]
    return [*messages[:at], {**messages[at], "content": new}, *messages[at + 1:]]


def action(self, messages: list) -> dict:
    since = scripted14.since_last_reply(messages)
    if INTERRUPTED in since:
        try:
            role = scripted_model.role_of(messages)
        except scripted_model.Unfillable:
            role = None
        redo = redo_messages(messages, role) if role else None
        if redo is not None:
            act = _action(self, redo)
            return {**act, "notes": f"{act.get('notes', '')} (redo of an interrupted call)"}
    return _action(self, messages)


scripted_model.Script.action = action


def make_server(script: dict, port: int = 0, log_path: str | None = None):
    """The shim's server on 127.0.0.1, not yet serving. server.log lists the replies; with LOG_PATH each is also
    appended there as it is made."""
    lock = threading.Lock()

    class Log(list):
        def append(self, rec):
            rec = {**rec, "t": time.time()}
            super().append(rec)
            if log_path:
                with lock, open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")

    log = Log()
    server = scripted_model.ThreadingHTTPServer((scripted_model.HOST, port),
                                                scripted_model.handler_for(scripted_model.Script(script), log))
    server.daemon_threads = True
    server.log = log
    return server


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--script", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    with open(a.script) as f:
        server = make_server(json.load(f), a.port, a.log)
    print(f"port={server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
