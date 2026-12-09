"""Test helpers for the Chapter 16 driver: a node layout in a temporary directory, a fake Strata server, and a fake
go command. Nothing here reaches the network beyond 127.0.0.1."""

from __future__ import annotations

import http.server
import json
import os
import shutil
import sys
import tempfile
import threading

TESTS = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.dirname(TESTS)
BENCH = os.path.dirname(DRIVER)
FAKES = os.path.join(TESTS, "fakes")
sys.path.insert(0, DRIVER)

import common  # noqa: E402

TEST_KEY = "test-key-not-a-secret-0123456789"

FAKE_GO = r"""#!/bin/sh
# A fake go command: what the driver and the pre-flight ask of go, and nothing else.
case "$1" in
list)
  printf '{"ImportPath":"m/a","Dir":"%s/a"}\n' "$(pwd -P)"
  ;;
telemetry)
  [ "$2" = off ] || exit 2
  mkdir -p "$XDG_CONFIG_HOME/go/telemetry" && printf off > "$XDG_CONFIG_HOME/go/telemetry/mode"
  ;;
env)
  if [ "$(cat "$XDG_CONFIG_HOME/go/telemetry/mode" 2>/dev/null)" = off ]; then echo off; else echo local; fi
  ;;
test)
  case "${FAKE_GO_TEST:-pass}" in
  pass) printf '=== RUN   TestRunCannotLeaveItsProcessGroup\n--- PASS: TestRunCannotLeaveItsProcessGroup (0.01s)\nok  \taos/internal/tools\n--- PASS: TestSocketFilterDecides (0.00s)\n--- PASS: TestSocketFilterDecides/x (0.00s)\n--- PASS: TestDevIsNamedDevicesOnly (0.01s)\n--- PASS: TestConfinedToolsWithNamedDevices (1.70s)\nok  \taos/internal/sandbox\n' ;;
  skip) printf -- '--- SKIP: TestRunCannotLeaveItsProcessGroup (0.00s)\n--- PASS: TestSocketFilterDecides (0.00s)\nok  \taos/internal/tools\n' ;;
  esac
  ;;
*) exit 2 ;;
esac
"""


class Strata:
    """A fake Strata on 127.0.0.1: /v1/models, /props and /v1/chat/completions, each wanting the test key."""

    def __init__(self, timings: bool = True, status: int = 200, n_ctx: int | None = 32768):
        self.timings, self.status, self.requests, self.n_ctx = timings, status, [], n_ctx
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _answer(self, body):
                outer.requests.append((self.command, self.path))
                if self.headers.get("Authorization") != f"Bearer {TEST_KEY}":
                    self.send_response(401)
                    self.end_headers()
                    return
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.end_headers()
                    return
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._answer({"data": [{"id": "m"}]})
                elif self.path == "/props":
                    props = {"total_slots": 1}
                    if outer.n_ctx is not None:
                        props["default_generation_settings"] = {"n_ctx": outer.n_ctx}
                    self._answer(props)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                json.loads(self.rfile.read(length))
                reply = {"choices": [{"message": {"content": "ok"}}]}
                if outer.timings:
                    reply["timings"] = {"prompt_n": 12, "predicted_n": 2}
                self._answer(reply)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()


class Node:
    """A node layout under a temporary directory: scratch with go/, hidden/, scores/, trials/, the fakes as aos, the
    gate and the profiler, and the real fixtures (read where they are, as the node reads its clone's)."""

    def __init__(self, base_url: str = "http://127.0.0.1:9/v1"):
        self._tmp = tempfile.TemporaryDirectory()
        root = os.path.realpath(self._tmp.name)
        self.root = root
        s = os.path.join(root, "scratch")
        goroot = os.path.join(s, "go", "go1.26.3")
        os.makedirs(os.path.join(goroot, "bin"))
        with open(os.path.join(goroot, "bin", "go"), "w") as f:
            f.write(FAKE_GO)
        os.chmod(os.path.join(goroot, "bin", "go"), 0o755)
        os.makedirs(os.path.join(s, "go", "config", "go", "telemetry"))
        with open(os.path.join(s, "go", "config", "go", "telemetry", "mode"), "w") as f:
            f.write("off")
        for name in common.FIXTURE_NAMES:
            os.makedirs(os.path.join(s, "hidden", "ch16", name, "tests"))
        clone = os.path.join(root, "aos")
        os.makedirs(clone)
        key = os.path.join(root, "keys", "strata.key")
        os.makedirs(os.path.dirname(key))
        with open(key, "w") as f:
            f.write(TEST_KEY + "\n")
        self.cfg = common.make_config({
            "scratch": s, "aos_clone": clone,
            "aos_bin": os.path.join(FAKES, "fake_aos.py"), "gate_bin": os.path.join(FAKES, "fake_gate.py"),
            "profile_bin": os.path.join(FAKES, "fake_profile.py"), "key_file": key,
            "base_url": base_url, "model": "m", "disk_path": root, "disk_min_gb": 0,
            "fixtures_root": os.path.join(BENCH, "fixture"),
        })

    def close(self):
        self._tmp.cleanup()

    def files_containing(self, needle: str) -> list:
        """Every file under the node's scratch dir whose bytes contain needle."""
        hits = []
        for dirpath, _, files in os.walk(self.cfg["scratch"]):
            for name in files:
                path = os.path.join(dirpath, name)
                if os.path.islink(path):
                    continue
                with open(path, "rb") as f:
                    if needle.encode() in f.read():
                        hits.append(path)
        return hits


def copy_fixture(name: str, dst: str) -> None:
    shutil.copytree(os.path.join(BENCH, "fixture", name), dst)
