"""Ch 13's scripted model (bench/tet-campaign/campaign/scripted_model.py), with placeholders for Chapter 14's rounds.

    python3 -I -B scripted14.py --script FILE [--port N]

The model is Ch 13's: steps from the notes, "<role>@<MARKER>" keys, read_all, 127.0.0.1 only. Two things
change.

**The role.** `aos run --workflow` sends its agentflow transcript (internal/agentflow/backend.go,
PromptMessages): the system prompt, then a task header, "Here is your task context." and a JSON object
whose "agent_id" is the agent's id in the workflow. It sends no "Process role=" line; that line is the plain
vLLM backend's. Ch 13's model found its roles by falling back on its prompts' own first words ("You are the
coordinator"), which Chapter 14's prompts do not share. Preflight p1 failed at the first request for that
reason. So the role here is the header's agent_id, and Ch 13's ways only follow it.

**The placeholders.** A Chapter 14 script needs these from the transcript, because a role without run (arm
B's supervisor) cannot compute a checkpoint's hash:
- {model_artifact}: the id of the latest published model artifact the transcript mentions (never the
  runtime records a delegate_result names as checkpoint= or result_artifact=);
- {source_sha256} and {source_path}: the latest source_sha256 and source_path a tool result showed
  (read_artifact or list_artifacts on a reference);
- {source_rel}: source_path relative to the round's workspace (from "<round>/workspace/").

**A verdict from evidence** (Book, after p8: both evaluation runs failed, and the scripted evaluator still
exited 0). A step {"exit_if_ok": "<reason>"} is an exit whose code comes from the tool result just before it,
as a live evaluator's should: the exit.json of its validation run, read with read_file. "status": "ok" exits
0 with the reason; any other status, or none, exits 1 and says which.
"""

from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CH13 = os.path.normpath(os.path.join(HERE, "..", "..", "tet-campaign", "campaign"))
if CH13 not in sys.path:
    sys.path.insert(0, CH13)

import scripted_model  # noqa: E402

ARTIFACT = re.compile(r"art-\d{6}")
AGENT_ID = re.compile(r'"agent_id":\s*"([A-Za-z0-9_-]+)"')
HEADER = "Here is your task context."
_base_context = scripted_model.context
_base_role_of = scripted_model.role_of
_base_action = scripted_model.Script.action
STATUS = re.compile(r'\\?"status\\?"\s*:\s*\\?"([a-z_]+)')


def role_of(messages: list) -> str:
    """The agent's id from aos's task header, else Ch 13's ways. Only the header is read: the system prompt's
    action schema also holds "agent_id" (a delegation's, "..."), and a delegation's goal could name another."""
    for m in messages[:3]:
        content = str(m.get("content") or "")
        if m.get("role") == "user" and content.startswith(HEADER):
            found = AGENT_ID.search(content)
            if found:
                return found.group(1)
    return _base_role_of(messages)


def latest(pattern: str, text: str):
    found = re.findall(pattern, text)
    return found[-1] if found else None


def context(messages: list) -> dict:
    ctx = _base_context(messages)
    text = scripted_model.text_of(messages)
    at = text.rfind("published.model")
    if at >= 0:
        window = text[max(0, at - 400):at + 400]
        ids = [(abs(m.start() - min(at, 400)), m.group(0)) for m in ARTIFACT.finditer(window)]
        if ids:
            ctx["model_artifact"] = min(ids)[1]
    if "model_artifact" not in ctx:  # a delegation names the artifact without its type: the latest id mentioned
        # never a delegate_result's own records (checkpoint=, result_artifact=): p7's supervisor read one
        found = [m.group(0) for m in ARTIFACT.finditer(text)
                 if not re.search(r"(checkpoint|result_artifact)=$", text[max(0, m.start() - 20):m.start()])]
        if found:
            ctx["model_artifact"] = found[-1]
    sha = latest(r'"?source_sha256"?\s*[:=]\s*"?([0-9a-f]{64})', text)
    if sha:
        ctx["source_sha256"] = sha
    path = latest(r'"?source_path"?\s*[:=]\s*"?(/[^"\s,}]+)', text)
    if path:
        ctx["source_path"] = path
        ws = re.match(r"(/\S+?/workspace)/(.+)", path)
        if ws:
            ctx["source_rel"] = ws.group(2)
    return ctx


def since_last_reply(messages: list) -> str:
    """The tool results this request carries: everything after the last assistant message."""
    out = []
    for m in reversed(messages):
        if m.get("role") == "assistant":
            break
        out.append(str(m.get("content") or ""))
    return "\n".join(reversed(out))


def action(self, messages: list) -> dict:
    act = _base_action(self, messages)
    if "exit_if_ok" not in act:
        return act
    status = STATUS.findall(since_last_reply(messages))
    if status[:1] == ["ok"]:
        return {**scripted_model.exit_action(0, act["exit_if_ok"]), "notes": act["notes"]}
    said = f"status {status[0]}" if status else "no exit.json status in the last tool result"
    return {**scripted_model.exit_action(1, f"the validation run did not end ok: {said}"), "notes": act["notes"]}


scripted_model.context = context  # Script.action looks these up in its module at each request
scripted_model.role_of = role_of
scripted_model.Script.action = action

if __name__ == "__main__":
    sys.exit(scripted_model.main())
