"""Ch 13's scripted model (bench/tet-campaign/campaign/scripted_model.py), with placeholders for Chapter 14's rounds.

    python3 -I -B scripted14.py --script FILE [--port N]

The model is Ch 13's, unchanged: roles from "Process role=<agent>", steps from the notes, "<role>@<MARKER>"
keys, read_all, 127.0.0.1 only. This adds what a Chapter 14 script needs from the transcript, because a
role without run (arm B's supervisor) cannot compute a checkpoint's hash:
- {model_artifact}: the id of the latest published model artifact the transcript mentions;
- {source_sha256} and {source_path}: the latest source_sha256 and source_path a tool result showed
  (read_artifact or list_artifacts on a reference);
- {source_rel}: source_path relative to the round's workspace (from "<round>/workspace/").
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
_base_context = scripted_model.context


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
        found = ARTIFACT.findall(text)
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


scripted_model.context = context  # Script.action looks context up in its module at each request

if __name__ == "__main__":
    sys.exit(scripted_model.main())
