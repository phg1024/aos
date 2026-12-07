"""reasoning_probe.py against a fake server on 127.0.0.1: one knob per call, the key only in the header.

    python3 -I -m unittest discover -s bench/ch15-interventions -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import reasoning_probe as probe  # noqa: E402

KEY = "test-key-not-a-secret"


class Fake(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *args):
        pass

    def reply(self, status: int, value) -> None:
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        Fake.seen.append(("GET", self.path, self.headers.get("Authorization"), None))
        if self.path == "/v1/models":
            self.reply(200, {"data": [{"id": "m", "owned_by": "vllm", "created": 1, "max_model_len": 262144}]})
        elif self.path == "/version":
            self.reply(200, {"version": "0.0.test"})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(("POST", self.path, self.headers.get("Authorization"), sent))
        if "reasoning_effort" in sent:
            self.reply(400, {"error": {"message": "unknown field"}})
            return
        off = (sent.get("chat_template_kwargs") or {}).get("enable_thinking") is False
        reasoning = "" if off else "r" * 400
        text = json.dumps(sent["messages"])
        content = '{"type": "tool"}' if "Reply with exactly one JSON" in text else "12"
        if "Start with" in text:
            content = "The final number is 34." if sent.get("reasoning_budget_tokens") is None else "35"
        self.reply(200, {"choices": [{"message": {"content": content, "reasoning_content": reasoning},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 30, "completion_tokens": 5 + len(reasoning) // 4}})


class ProbeTest(unittest.TestCase):
    def setUp(self):
        Fake.seen = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "key").write_text(KEY + "\n")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_probe(self, *extra) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = probe.main(["--base-url", self.base, "--model", "m", "--out", str(self.dir / "p.jsonl"), *extra])
        return code, out.getvalue()

    def test_each_call_is_the_baseline_and_one_knob(self):
        base = probe.body("m", "reason", {})
        self.assertEqual(base, {"model": "m", "messages": [{"role": "user", "content": probe.REASON}],
                                **probe.SAMPLING})
        for name, prompt, knob in probe.CALLS:
            sent = probe.body("m", prompt, knob)
            start = probe.body("m", prompt, {})
            changed = {k for k in set(sent) | set(start) if sent.get(k) != start.get(k)}
            self.assertLessEqual(len(changed), 1, name)
            self.assertEqual(bool(changed), bool(knob), name)
        self.assertEqual(len(probe.CALLS), 10)

    def test_a_run_reads_each_reply_and_keeps_the_key_in_the_header(self):
        code, printed = self.run_probe("--key-file", str(self.dir / "key"))
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in (self.dir / "p.jsonl").read_text().splitlines()]
        calls = {r["call"]: r for r in rows if "call" in r}
        self.assertEqual(list(calls), [c[0] for c in probe.CALLS])
        self.assertEqual(calls["base-a"]["reasoning_chars"], 400)
        self.assertEqual(calls["enable_thinking-false"]["reasoning_chars"], 0)
        self.assertEqual(calls["reasoning_effort-low"]["status"], 400)
        self.assertIn("unknown field", calls["reasoning_effort-low"]["error"])
        self.assertTrue(calls["action-base"]["action_json_ok"])
        self.assertEqual(rows[0]["entry"], {"id": "m", "owned_by": "vllm", "max_model_len": 262144})
        self.assertEqual(len(Fake.seen), 13)
        self.assertTrue(all(auth == "Bearer " + KEY for _, _, auth, _ in Fake.seen))
        self.assertNotIn(KEY, printed)
        self.assertNotIn(KEY, (self.dir / "p.jsonl").read_text())

    def test_dry_run_sends_nothing(self):
        code, printed = self.run_probe("--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual(Fake.seen, [])
        self.assertEqual(len(printed.splitlines()), 10)
        code, printed = self.run_probe("--dry-run", "--long")
        self.assertEqual(len(printed.splitlines()), 6)

    def test_the_long_mode_checks_the_answer(self):
        self.assertEqual(probe.long_answer(), 34)
        self.assertIn("Start with 43.", probe.LONG)
        for name, prompt, knob in probe.LONG_CALLS:
            sent = probe.body("m", prompt, knob)
            self.assertEqual(sent["max_tokens"], probe.LONG_MAX_TOKENS, name)
            self.assertEqual({k: v for k, v in sent.items() if k not in ("reasoning_budget_tokens", "thinking_token_budget")},
                             probe.body("m", "long", {}), name)
        code, _ = self.run_probe("--key-file", str(self.dir / "key"), "--long")
        self.assertEqual(code, 0)
        rows = {r["call"]: r for r in map(json.loads, (self.dir / "p.jsonl").read_text().splitlines()) if "call" in r}
        self.assertEqual(list(rows), [c[0] for c in probe.LONG_CALLS])
        self.assertTrue(rows["long-base-a"]["answer_ok"])
        self.assertFalse(rows["long-reasoning_budget_tokens-256-a"]["answer_ok"])
        self.assertTrue(rows["long-thinking_token_budget-256-b"]["answer_ok"])
        self.assertEqual(rows["long-base-b"]["reasoning_chars"], 400)
        self.assertEqual(len(Fake.seen), 9)
        self.assertEqual(probe.last_integer("1,234 then -5 and 34."), 34)
        self.assertIsNone(probe.last_integer("none"))

    def test_usage(self):
        self.assertEqual(self.run_probe()[0], 2)
        self.assertEqual(probe.main(["--base-url", self.base + "/v1", "--model", "m", "--dry-run"]), 2)


if __name__ == "__main__":
    unittest.main()
