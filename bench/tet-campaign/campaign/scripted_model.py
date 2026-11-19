"""The preflight's scripted model: an OpenAI-compatible endpoint that plays each round agent from a script, so
that layer B can drive whole rounds through campaign.sh and AOS with no model. Standard library only.

    python3 -I scripted_model.py --script FILE [--port N]     # prints "port=<n>" once it listens

It binds 127.0.0.1 and nothing else (serve() refuses any other host), and no round's agent mounts it: it
lives in campaign/, which tet-round.json never mounts.

AOS's vLLM backend sends /v1/chat/completions (streamed or not) with the transcript [system, "Process
role=<agent> pid=<pid>", history...] and reads the reply's trailing JSON object as {"action": {...}}. The
model is stateless and deterministic: the role is the process line's, and the step is one past the step
named in the latest assistant message's notes ("script <role> <n>"), or 0. The reply is the script's
action for that role and step, so a retried or replayed request gets the same answer. A step past the
end of the role's script is exit 1 ("script exhausted"): a mis-scripted round fails loudly.

A script is {role: [action, ...]}, and may also hold "<role>@<MARKER>" keys: a process whose transcript
holds MARKER (the coordinator puts one in a delegation's goal) plays that list instead, so a writer delegated
a second time can do something else. Each action as a live model writes it, in the envelope AOS's system
prompt asks for ({"type": "tool", "tool_call": {"name": ..., "args": {...}}}, "delegate", "exit", ...): the
reply is the message content, which AOS parses as it parses any model's (internal/agentflow/backend.go,
parseAction). An unknown type is read as the name of a tool (normalizeGenericAction's default case), so
"tool_call" as a type is a call of a tool named tool_call, which no agent may make (pb-r1c). Placeholders
are filled from the request alone, never from a file:
- {python}, {reference}, {round}: from the bench command the benchmarker's and verifier's prompts spell
  out ("<python> -I <reference>/bench.py --round=<n> > <bench>/record.json"); {bench_command} is that line;
- {round_dir}: from "<round_dir>/workspace/candidate", or the benchmarker's "<round_dir>/bench/record.json";
  {frozen}, {visible}, {hidden}: from the verifier's
  commands (--frozen, --train <visible>/lego, --test <hidden>/lego-test); {scenes} and {photos}, its renderqual's
  --scene arguments and its --photos arguments with the --photo-bar after them, as the prompt gives them;
- {raw_record}: the id of the latest published raw_record the transcript mentions.
An action {"read_all": "<id>"} reads that artifact with read_artifact, repeated from each reply's
next_offset until the artifact has been read to its end, as the verifier's evidence rule requires.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
MODEL = "scripted"
NOTES = re.compile(r"script (\w+) (\d+)")
ARTIFACT = re.compile(r"art-\d{6}")
PLACEHOLDER = re.compile(r"\{(\w+)\}")


class Unfillable(ValueError):
    pass


def text_of(messages: list) -> str:
    return "\n".join(str(m.get("content") or "") for m in messages)


def role_of(messages: list) -> str:
    for m in messages[:3]:
        found = re.search(r"Process role=(\S+)", str(m.get("content") or ""))
        if found:
            return found.group(1)
    found = re.search(r"You are the (coordinator|writer|benchmarker|verifier)\b", text_of(messages))
    if found:
        return found.group(1)
    raise Unfillable("no role in the request")


def last_assistant(messages: list):
    return next((m for m in reversed(messages) if m.get("role") == "assistant"), None)


def last_step(messages: list, role: str):
    m = last_assistant(messages)
    if m is None:
        return None
    found = NOTES.findall(str(m.get("content") or ""))
    found = [int(n) for r, n in found if r == role]
    return found[-1] if found else None


def latest_raw_record(text: str) -> str | None:
    """The artifact id nearest the last mention of a published raw_record."""
    at = text.rfind("raw_record")
    while at >= 0:
        window = text[max(0, at - 400):at + 400]
        ids = [(abs(m.start() - min(at, 400)), m.group(0)) for m in ARTIFACT.finditer(window)]
        if ids:
            return min(ids)[1]
        at = text.rfind("raw_record", 0, at)
    return None


def context(messages: list) -> dict:
    text = text_of(messages)
    ctx = {}
    bench = re.search(r"^\s*((\S+) -I (\S+)/bench\.py --round=(\d+) > \S*record\.json)\s*$", text, re.M)
    if bench:
        ctx.update(bench_command=bench.group(1), python=bench.group(2), reference=bench.group(3),
                   round=bench.group(4))
    for key, pattern in (("round_dir", r"(/\S+?)/workspace/candidate\b"), ("round_dir", r"(/\S+?)/bench/record\.json"),
                         ("frozen", r"--frozen (/\S+)"), ("scenes", r"(--scene \S+(?: --scene \S+)*)"),
                         ("photos", r"(--photos \S+(?: --photos \S+)* --photo-bar /\S+?)\.?(?:\s|$)"),
                         ("visible", r"--train (/\S+)/lego\b"), ("hidden", r"--test (/\S+)/lego-test\b"),
                         ("python", r"(/\S+) -I /\S+/archive\.py"), ("reference", r"(/\S+)/archive\.py"),
                         ("round", r"--round (\d+)")):
        if key not in ctx:
            found = re.search(pattern, text)
            if found:
                ctx[key] = found.group(1)
    record = latest_raw_record(text)
    if record:
        ctx["raw_record"] = record
    return ctx


def fill(value, ctx: dict):
    if isinstance(value, str):
        def one(m):
            if m.group(1) not in ctx:
                raise Unfillable(f"the request has nothing for {{{m.group(1)}}}")
            return ctx[m.group(1)]
        return PLACEHOLDER.sub(one, value)
    if isinstance(value, dict):
        return {k: fill(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, ctx) for v in value]
    return value


def next_offset(messages: list) -> str | None:
    """The next_offset of the latest tool result, if the artifact read there has more."""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return None
        found = re.search(r'"?next_offset"?\s*[:=]\s*"?(\d+)', str(m.get("content") or ""))
        if found:
            return found.group(1)
    return None


def exit_action(code: int, reason: str) -> dict:
    return {"type": "exit", "exit_status": {"code": code, "reason": reason}}


class Script:
    def __init__(self, script: dict):
        self.script = script

    def action(self, messages: list) -> dict:
        """The action for this request, with its notes."""
        try:
            role = role_of(messages)
        except Unfillable as e:
            return {**exit_action(1, f"scripted model: {e}"), "notes": "script unknown 0"}
        text = text_of(messages)
        key = next((k for k in self.script if k.startswith(role + "@") and k.split("@", 1)[1] in text), role)
        steps = self.script.get(key, [])
        last = last_step(messages, role)
        step = 0 if last is None else last + 1
        # A read_all step stays where it is while the artifact has more to read.
        if last is not None and last < len(steps) and "read_all" in steps[last]:
            offset = next_offset(messages)
            if offset is not None:
                step = last
        notes = f"script {role} {step}"
        if step >= len(steps):
            return {**exit_action(1, f"script exhausted: {key} has {len(steps)} steps"), "notes": notes}
        try:
            ctx = context(messages)
            spec = steps[step]
            if "read_all" in spec:
                args = {"id": fill(spec["read_all"], ctx)}
                if last == step:
                    args["offset"] = next_offset(messages)
                action = {"type": "tool", "tool_call": {"name": "read_artifact", "args": args}}
            else:
                action = fill(spec, ctx)
        except Unfillable as e:
            return {**exit_action(1, f"scripted model: step {step}: {e}"), "notes": notes}
        return {**action, "notes": notes}

    def reply(self, messages: list) -> str:
        return json.dumps({"action": self.action(messages)})


def since_reply(messages: list) -> list:
    """The contents of the messages after the last assistant message, oldest first, each cut to 4,000 characters."""
    at = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    return [str(m.get("content") or "")[:4000] for m in messages[at + 1:]]


def completion(content: str) -> dict:
    return {"id": f"scripted-{time.time_ns()}", "object": "chat.completion", "created": int(time.time()),
            "model": MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def chunks(content: str) -> list:
    base = {"id": f"scripted-{time.time_ns()}", "object": "chat.completion.chunk", "created": int(time.time()),
            "model": MODEL}
    return [{**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                  "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}]


def handler_for(script: Script, log: list):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # the access log stays out of the job's output
            pass

        def send(self, status: int, body: bytes, kind: str = "application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self.send(200, json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())
            else:
                self.send(404, b"{}")

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send(404, b"{}")
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                messages = request["messages"]
            except (ValueError, KeyError, TypeError):
                self.send(400, b'{"error": "bad request"}')
                return
            content = script.reply(messages)
            # With the reply, what the agent's last action came back with, for the preflight's cases that judge
            # what an agent could reach: every message after its last reply (the tool result, and the runtime's
            # notes after it, such as the budget line), each in full up to 4,000 characters.
            log.append({"role": json.loads(content)["action"].get("notes"), "at": time.time(),
                        "since": since_reply(messages)})
            if request.get("stream"):
                body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks(content)) + "data: [DONE]\n\n"
                self.send(200, body.encode(), "text/event-stream")
            else:
                self.send(200, json.dumps(completion(content)).encode())
    return Handler


def serve(script: dict, host: str = HOST, port: int = 0) -> ThreadingHTTPServer:
    """A server on 127.0.0.1 (the only host it takes), not yet serving; server.log lists the replies, each with
    the messages since the agent's previous reply (since_reply: the result of its previous action)."""
    if host != HOST:
        raise ValueError(f"the scripted model binds {HOST} only, not {host!r}")
    log = []
    server = ThreadingHTTPServer((HOST, port), handler_for(Script(script), log))
    server.log = log
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--script", required=True)
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args(argv)
    server = serve(json.loads(Path(args.script).read_text()), HOST, args.port)
    print(f"port={server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
