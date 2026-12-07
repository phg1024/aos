"""Which request fields shorten a served model's reasoning, without touching the server (Ch 15, intervention 2).

    python3 -I reasoning_probe.py --base-url URL --model ID --key-file PATH [--out PROBE.jsonl] [--timeout S]
    python3 -I reasoning_probe.py --base-url URL --model ID --dry-run

URL is the base AOS takes (AOS_LLM_BASE_URL, without /v1). The key is read from PATH and goes only into the
Authorization header: it is never printed, logged or put in an argument (--no-key for a server without one).

First three GETs that cost no tokens and say what the server is: /v1/models (the entry for ID, whose owned_by
names vLLM or llama.cpp), /version (vLLM's) and /props (llama.cpp's). Then ten chat completions, non-streamed,
at the campaigns' sampling (temperature 0.6, top_p 0.95, max_tokens 4096), each one knob alone against the
baseline (CALLS). For each it records the HTTP status, finish_reason, usage (with completion_tokens_details when
the server sends it), the reasoning text's length in characters (message.reasoning_content, reasoning or
thinking), whether the content holds a <think> tag, the content's length and first 120 characters, for the two
action prompts whether the content is one JSON object with a "type", and the wall seconds. A field the server
does not know may be ignored without an error: the reasoning length against the two baselines says whether it
acted. One JSON line per request goes to --out (default probe.jsonl) and a table to stdout.

Standard library only. Exit status: 0 when every request got an answer (any HTTP status), 2 on usage, 3 when the
server could not be reached.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096}

# A short question the model reasons about before it answers.
REASON = "A shop sells pens at 3 for $2. How much do 18 pens cost, in dollars? Reply with the number only."
# An AOS-shaped turn: one JSON action, so a knob's effect on the reply format shows.
ACTION_SYSTEM = ('Reply with exactly one JSON object and nothing else. To run a shell command: '
                 '{"type": "tool", "tool_call": {"name": "run", "args": {"command": "<command>"}}}. '
                 'To finish: {"type": "exit", "exit_status": {"code": 0, "reason": "<why>"}}.')
ACTION_USER = "Find out how many lines the file notes.txt in the current directory has."

# (name, prompt, the one knob: fields merged into the request body, or a suffix for the user message)
CALLS = [
    ("base-a", "reason", {}),
    ("base-b", "reason", {}),
    ("reasoning_budget_tokens-64", "reason", {"reasoning_budget_tokens": 64}),
    ("thinking_token_budget-64", "reason", {"thinking_token_budget": 64}),
    ("enable_thinking-false", "reason", {"chat_template_kwargs": {"enable_thinking": False}}),
    ("no_think-suffix", "reason", {"_user_suffix": " /no_think"}),
    ("reasoning_effort-low", "reason", {"reasoning_effort": "low"}),
    ("max_tokens-256", "reason", {"max_tokens": 256}),
    ("action-base", "action", {}),
    ("action-enable_thinking-false", "action", {"chat_template_kwargs": {"enable_thinking": False}}),
]


def body(model: str, prompt: str, knob: dict) -> dict:
    """The request body for one call: the baseline with the knob's fields merged in."""
    if prompt == "action":
        messages = [{"role": "system", "content": ACTION_SYSTEM}, {"role": "user", "content": ACTION_USER}]
    else:
        messages = [{"role": "user", "content": REASON}]
    fields = dict(knob)
    suffix = fields.pop("_user_suffix", "")
    if suffix:
        messages[-1] = {**messages[-1], "content": messages[-1]["content"] + suffix}
    return {"model": model, "messages": messages, **SAMPLING, **fields}


def base_of(url: str) -> str:
    base = url.rstrip("/")
    if base.endswith("/v1"):
        raise ValueError(f"{url} ends in /v1: give the base AOS takes, without /v1")
    return base


def request(url: str, key: str | None, payload: dict | None, timeout: float) -> tuple:
    """(status, parsed JSON or None, raw text cut to 2000 chars, seconds); status 0 when unreachable."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="GET" if payload is None else "POST")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except (urllib.error.URLError, OSError) as e:
        return 0, None, f"{type(e).__name__}: {e}"[:300], time.monotonic() - start
    text = raw.decode("utf-8", "replace")
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    return status, parsed, text[:2000], round(time.monotonic() - start, 3)


def is_action(content: str) -> bool:
    try:
        value = json.loads(content.strip())
    except ValueError:
        return False
    return isinstance(value, dict) and isinstance(value.get("type"), str)


def read_reply(name: str, prompt: str, status: int, parsed, text: str, seconds: float) -> dict:
    row = {"call": name, "status": status, "seconds": seconds}
    if status != 200 or not isinstance(parsed, dict) or not parsed.get("choices"):
        row["error"] = text[:300]
        return row
    choice = parsed["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or message.get("thinking") or ""
    usage = parsed.get("usage") or {}
    row.update(finish_reason=choice.get("finish_reason"), prompt_tokens=usage.get("prompt_tokens"),
               completion_tokens=usage.get("completion_tokens"),
               completion_tokens_details=usage.get("completion_tokens_details"),
               reasoning_chars=len(reasoning), think_tag_in_content="<think>" in content or "</think>" in content,
               content_chars=len(content), content_head=content[:120])
    if prompt == "action":
        row["action_json_ok"] = is_action(content)
    return row


def identity(base: str, model: str, key: str | None, timeout: float) -> list:
    rows = []
    for path in ("/v1/models", "/version", "/props"):
        status, parsed, text, seconds = request(base + path, key, None, timeout)
        row = {"get": path, "status": status, "seconds": seconds}
        if path == "/v1/models" and isinstance(parsed, dict):
            entry = next((m for m in parsed.get("data") or [] if m.get("id") == model), None)
            row["entry"] = {k: v for k, v in (entry or {}).items() if k != "created"} or None
        elif status == 200:
            row["body_head"] = text[:300]
        rows.append(row)
    return rows


def table(rows: list) -> str:
    head = f"{'call':30s} {'st':>3s} {'finish':>7s} {'compl':>6s} {'reas_ch':>7s} {'cont_ch':>7s} {'json':>5s} {'s':>6s}"
    lines = [head]
    for r in rows:
        if "call" not in r:
            continue
        lines.append(f"{r['call']:30s} {r['status']:>3} {str(r.get('finish_reason', '-')):>7s} "
                     f"{str(r.get('completion_tokens', '-')):>6s} {str(r.get('reasoning_chars', '-')):>7s} "
                     f"{str(r.get('content_chars', '-')):>7s} {str(r.get('action_json_ok', '')):>5s} {r['seconds']:>6}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-file")
    ap.add_argument("--no-key", action="store_true")
    ap.add_argument("--out", default="probe.jsonl")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--dry-run", action="store_true", help="print the request bodies and send nothing")
    args = ap.parse_args(argv)
    try:
        base = base_of(args.base_url)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if args.dry_run:
        for name, prompt, knob in CALLS:
            print(json.dumps({"call": name, "body": body(args.model, prompt, knob)}))
        return 0
    if bool(args.key_file) == args.no_key:
        print("give --key-file PATH or --no-key", file=sys.stderr)
        return 2
    key = None if args.no_key else Path(args.key_file).read_text().strip()
    rows = identity(base, args.model, key, args.timeout)
    if all(r["status"] == 0 for r in rows):
        print(f"cannot reach {base}", file=sys.stderr)
        return 3
    for name, prompt, knob in CALLS:
        status, parsed, text, seconds = request(base + "/v1/chat/completions", key, body(args.model, prompt, knob),
                                                args.timeout)
        rows.append(read_reply(name, prompt, status, parsed, text, seconds))
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    for row in rows:
        if "get" in row:
            print(json.dumps(row)[:400])
    print(table(rows))
    return 0 if all(r["status"] != 0 for r in rows) else 3


if __name__ == "__main__":
    sys.exit(main())
