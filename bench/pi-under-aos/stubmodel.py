"""A scripted OpenAI-compatible model for pi, on 127.0.0.1: the study's tests run the real pi build against it.

    python3 -I stubmodel.py --turns FILE [--port N] [--log FILE]     # prints "port=<n>" once it listens

Standard library only. It plays FILE's turns in order, one per POST /v1/chat/completions, streamed as pi's
OpenAI client reads them (the format bench/harbor/pi_plumbing.py's stub uses). A turn is one of:
- {"bash": "<command>"}: a bash tool call;
- {"say": "<text>"}: a final answer, which ends pi's loop;
- {"hang": true}: no answer until the client goes away (for a kill in mid-call).
Every request is logged, one JSON line, with its Authorization header, the number of messages, the last
message's text (cut to 2,000 characters) and the turn played. Past the last turn it answers 404, so a test sees
an unexpected call. GET /v1/models lists the one model.
"""

from __future__ import annotations

import argparse
import http.server
import json
import sys
import threading

MODEL = "stub-model"
USAGE = {"prompt_tokens": 1000, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 0}}


def chunk(delta: dict, finish=None, usage=None) -> bytes:
    body = {"id": "chatcmpl-stub", "object": "chat.completion.chunk", "created": 0, "model": MODEL,
            "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def stream(turn: dict, n: int) -> bytes:
    out = chunk({"role": "assistant"})
    if "bash" in turn:
        call = {"name": "bash", "arguments": json.dumps({"command": turn["bash"]})}
        out += chunk({"tool_calls": [{"index": 0, "id": f"call_{n}", "type": "function", "function": call}]})
        out += chunk({}, finish="tool_calls")
    else:
        out += chunk({"content": turn.get("say", "done")})
        out += chunk({}, finish="stop")
    return out + chunk({}, usage=USAGE) + b"data: [DONE]\n\n"


def text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


class Stub(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, turns: list, log_path: str | None = None, host: str = "127.0.0.1", port: int = 0):
        if host != "127.0.0.1":
            raise ValueError("the stub listens on 127.0.0.1 only")
        self.turns, self.log_path, self.lock, self.calls = turns, log_path, threading.Lock(), []
        super().__init__((host, port), Handler)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        with s.lock:
            n = len(s.calls) + 1
            turn = s.turns[n - 1] if self.path == "/v1/chat/completions" and n <= len(s.turns) else None
            messages = body.get("messages") or []
            rec = {"n": n, "path": self.path, "authorization": self.headers.get("Authorization"),
                   "messages": len(messages), "last": text_of(messages[-1])[:2000] if messages else "",
                   "turn": turn}
            s.calls.append(rec)
            if s.log_path:
                with open(s.log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if turn is None:
            self.send_error(404)
            return
        if turn.get("hang"):
            try:
                while self.rfile.read(1):
                    pass
            except OSError:
                pass
            return
        payload = stream(turn, n)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--turns", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    with open(a.turns) as f:
        server = Stub(json.load(f), a.log, port=a.port)
    print(f"port={server.server_address[1]}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
