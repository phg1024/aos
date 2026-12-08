"""End-to-end test of run-tb-node.sh with stand-ins for uname, docker, Harbor
and the node's Strata: the relay starts and stops with the script, Harbor and
the agents get no key, the model calls carry the relay's key, and every arm's
flags reach Harbor. Standard library only; runs on the Mac.

Run with: python3 -I -m unittest discover -s bench/harbor -p 'test_*node*.py'
"""

import datetime
import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tb_node  # noqa: E402

KEY = "sk-node-test-fedcba9876543210"
MODEL = "test-model"
ROUTES = ("Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
          "docker0\t0000007F\t00000000\t0001\t0\t0\t0\t000000FF\t0\t0\t0\n")

# The node's case: the listen address's bridge existed before the relay
# (so the loopback client is no bridge source), docker0 is elsewhere, and
# the client's address is one of the host's own.
HOST_ROUTES = ("Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
               "br-0ld0ld0ld0ld\t0000007F\t00000000\t0001\t0\t0\t0\t000000FF\t0\t0\t0\n"
               "docker0\t000011AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n")
HOST_FIB = "Main:\n  +-- 0.0.0.0/0 3 0 5\n     |-- 127.0.0.1\n        /32 host LOCAL\n"

FAKE_HARBOR = textwrap.dedent('''\
    #!/usr/bin/env python3
    import json, os, sys, urllib.request
    from pathlib import Path
    if sys.argv[1:] == ["--version"]:
        print("0.25.0"); sys.exit(0)
    args = sys.argv[1:]
    jobs = Path(args[args.index("--jobs-dir") + 1]); job = args[args.index("--job-name") + 1]
    task = args[args.index("-i") + 1]
    keep = {k: v for k, v in os.environ.items() if k.startswith(("AOS_", "PYTHONPATH")) or "KEY" in k}
    keep["HOME_SEEN"] = os.environ.get("HOME", "")
    with open(os.environ["FAKE_HARBOR_LOG"], "a") as f:
        f.write(json.dumps({"argv": args, "env": keep}) + "\\n")
    body = json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "hi"}],
                       "reasoning_budget_tokens": 2048}).encode()
    req = urllib.request.Request(os.environ["AOS_LLM_BASE_URL"] + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()
    d = jobs / job / f"{task}__x"; d.mkdir(parents=True)
    led = d / "agent" / "aos-state" / "run"; led.mkdir(parents=True)
    import hashlib
    (led / "calls.jsonl").write_text(json.dumps({"seq": 1, "phase": "start", "time": "2026-12-08T18:00:00Z",
                                                 "request_sha256": hashlib.sha256(body).hexdigest()}) + "\\n")
    (d / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}, "exception_info": None}))
''')


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Strata:
    def __init__(self):
        self.seen = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _any(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                outer.seen.append((self.command, self.path, self.headers.get("Authorization")))
                out = json.dumps({"data": [{"id": MODEL}]} if self.path == "/v1/models" else {"choices": []}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = _any

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class RunTbNodeTest(unittest.TestCase):
    def setUp(self):
        if tb_node.window_conflict(tb_node.now_pacific(), 120) is not None:
            self.skipTest("inside a quiet window: the driver would rightly start nothing")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.strata = Strata()
        self.addCleanup(self.strata.close)
        bindir = self.d / "bin"
        bindir.mkdir()
        (bindir / "uname").write_text("#!/bin/sh\necho Linux\n")
        (bindir / "docker").write_text("#!/bin/sh\necho '127.0.0.1 '\n")
        (bindir / "harbor").write_text(FAKE_HARBOR)
        for f in bindir.iterdir():
            f.chmod(0o755)
        dist = self.d / "dist"
        dist.mkdir()
        (dist / "aos-linux-amd64").write_bytes(b"not really aos")
        import hashlib
        (dist / "BUILD.txt").write_text(
            f"version test\ncommit 0\nsha256 {hashlib.sha256(b'not really aos').hexdigest()}\n")
        (self.d / "route").write_text(ROUTES)
        (self.d / "fib_trie").write_text("Main:\n")  # no host addresses unless a test sets them
        keyf = self.d / "strata.key"
        keyf.write_text(KEY + "\n")
        tasks = [{"task": "fix-git", "agent_timeout_s": 10, "verifier_timeout_s": 10, "memory_mb": 2048}]
        arms = {"A": {"harbor_args": ["--ak", "time_budget=strict"]},
                "B": {"harbor_args": ["--ak", "time_budget=strict", "--ak", "reasoning=budget:512"]},
                "C": {"harbor_args": ["--ak", "time_budget=strict", "--ak", "reasoning=off"]}}
        trials = tb_node.make_schedule(tasks, arms, 1, 1)
        for t in trials:
            t["worst_s"] = 60
        self.sched = self.d / "schedule.json"
        self.sched.write_text(json.dumps({"dataset": "terminal-bench@2.0", "tasks": tasks, "arms": arms,
                                          "smoke": {"task": "fix-git", "arm": "A"}, "trials": trials}))
        self.port = free_port()
        self.jobs = self.d / "jobs"
        self.hlog = self.d / "harbor.jsonl"
        env = {k: v for k, v in os.environ.items() if "KEY" not in k}
        env.update(PATH=f"{bindir}:{env['PATH']}", AOS_LLM_KEY_FILE=str(keyf),
                   TB_STRATA_UPSTREAM=f"127.0.0.1:{self.strata.port}", TB_JOBS_DIR=str(self.jobs),
                   AOS_HARBOR_DIST=str(dist), AOS_LLM_MODEL=MODEL, TB_RELAY_PORT=str(self.port),
                   TB_TEST_ROUTE_TABLE=str(self.d / "route"), TB_TEST_FIB_TRIE=str(self.d / "fib_trie"), HARBOR=str(bindir / "harbor"),
                   FAKE_HARBOR_LOG=str(self.hlog), AOS_LLM_API_KEY="must-be-cleared",
                   TB_HARBOR_HOME=str(self.d / "hhome"))
        self.env = env

    def script(self, *args):
        return subprocess.run(["bash", str(HERE / "run-tb-node.sh"), *args], env=self.env,
                              capture_output=True, text=True, timeout=120)

    def test_run_end_to_end(self):
        r = self.script("run", str(self.sched))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = [json.loads(l) for l in self.hlog.read_text().splitlines()]
        self.assertEqual(len(calls), 3)
        for c in calls:
            env = c["env"]
            self.assertNotIn("AOS_LLM_KEY_FILE", env)
            self.assertEqual(env["AOS_LLM_API_KEY"], "")
            self.assertEqual(env["AOS_LLM_BASE_URL"], f"http://127.0.0.1:{self.port}")
            self.assertEqual(env["AOS_LLM_THINKING_BUDGET"], "2048")
            self.assertEqual(env["PYTHONPATH"], str(HERE))
            self.assertEqual(env["HOME_SEEN"], str(self.d / "hhome"))
            argv = " ".join(c["argv"])
            self.assertIn("--allow-agent-host 127.0.0.1", argv)
            self.assertNotIn(KEY, argv + json.dumps(env))
        flags = sorted(" ".join(a for a in c["argv"] if a.startswith(("reasoning=",))) for c in calls)
        self.assertEqual(flags, ["", "reasoning=budget:512", "reasoning=off"])
        chats = [s for s in self.strata.seen if s[1] == "/v1/chat/completions"]
        self.assertEqual(len(chats), 3)
        self.assertTrue(all(s[2] == f"Bearer {KEY}" for s in self.strata.seen))
        models = [s for s in self.strata.seen if s[1] == "/v1/models"]
        self.assertEqual(len(models), 2)  # before and after the chunk
        relay = [json.loads(l) for l in (self.jobs / "relay.jsonl").read_text().splitlines()]
        self.assertEqual(len(relay), 5)
        check = json.loads((self.jobs / "armcheck-r1.json").read_text())  # the driver's own, at the repeat's end
        self.assertTrue(check["ok"], check)
        self.assertEqual(sum(a["in_relay"] for a in check["arms"].values()), 3)
        self.assertEqual(len((self.jobs / "results.jsonl").read_text().splitlines()), 3)
        for p in self.jobs.rglob("*"):
            if p.is_file():
                self.assertNotIn(KEY, p.read_text(errors="replace"), p)
        self.assertNotIn(KEY, r.stdout + r.stderr)
        with socket.socket() as s:  # the relay is gone with the script
            self.assertNotEqual(s.connect_ex(("127.0.0.1", self.port)), 0)

    def test_refuses_a_dist_that_does_not_match_its_build(self):
        (Path(self.env["AOS_HARBOR_DIST"]) / "aos-linux-amd64").write_bytes(b"changed")
        r = self.script("run", str(self.sched))
        self.assertEqual(r.returncode, 2)
        self.assertIn("is not BUILD.txt's", r.stderr)
        self.assertFalse(self.hlog.exists())

    def test_refuses_a_key_where_the_path_belongs(self):
        self.env["AOS_LLM_KEY_FILE"] = KEY
        r = self.script("run", str(self.sched))
        self.assertEqual(r.returncode, 2)
        self.assertNotIn(KEY, r.stdout + r.stderr)
        self.assertFalse(self.hlog.exists())

    def test_backend_check_stops_a_wrong_model(self):
        self.env["AOS_LLM_MODEL"] = "another-model"
        r = self.script("run", str(self.sched))
        self.assertEqual(r.returncode, 2)
        self.assertFalse(self.hlog.exists())
        with socket.socket() as s:
            self.assertNotEqual(s.connect_ex(("127.0.0.1", self.port)), 0)

    def test_backend_check_from_a_host_address(self):
        # Without the host rule the check is refused and the run stops before
        # any trial, as the first node smoke did.
        (self.d / "route").write_text(HOST_ROUTES)
        r = self.script("smoke", str(self.sched))
        self.assertEqual(r.returncode, 2)
        self.assertFalse(self.hlog.exists())
        (rec,) = [json.loads(l) for l in (self.jobs / "relay.jsonl").read_text().splitlines()]
        self.assertEqual((rec["path"], rec["status"]), ("/v1/models", 403))
        # With 127.0.0.1 as a host address the check passes; the agent's POST
        # from the same address is refused and never reaches Strata.
        (self.d / "fib_trie").write_text(HOST_FIB)
        r = self.script("smoke", str(self.sched))
        before, after = [json.loads(l) for l in (self.jobs / "backend.jsonl").read_text().splitlines()[1:]]
        self.assertEqual((before["when"], before["ok"]), ("before", True), r.stdout + r.stderr)
        self.assertEqual((after["when"], after["ok"]), ("after", True))
        self.assertEqual(len(self.hlog.read_text().splitlines()), 1)  # Harbor ran
        relay = [json.loads(l) for l in (self.jobs / "relay.jsonl").read_text().splitlines()[1:]]
        self.assertEqual([(x["method"], x["path"], x["status"], x.get("host")) for x in relay],
                         [("GET", "/v1/models", 200, True), ("POST", "/v1/chat/completions", 403, True),
                          ("GET", "/v1/models", 200, True)])
        self.assertEqual([s[1] for s in self.strata.seen], ["/v1/models", "/v1/models"])


if __name__ == "__main__":
    unittest.main()
