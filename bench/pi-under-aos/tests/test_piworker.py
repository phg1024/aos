import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH))

import common  # noqa: E402


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="piworker-"))
        self.ws = self.d / "ws"
        self.ws.mkdir()
        (self.ws / "TASK.md").write_text("Make out.txt.\n")
        self.models = self.d / "models.json"
        self.models.write_text(json.dumps(common.models_json("http://127.0.0.1:9/v1", "tok", "m-1")))
        self.pi = self.d / "pi"
        self.argv_log = self.d / "argv.jsonl"

    def tearDown(self):
        subprocess.run(["rm", "-rf", str(self.d)])

    def adapter(self, fake=None, **env):
        settings = " ".join(f"{k}={v}" for k, v in (fake or {}).items())
        self.pi.write_text(f"#!/bin/sh\n{settings} exec {sys.executable} -I {HERE / 'fake_pi.py'} \"$@\"\n")
        self.pi.chmod(0o755)
        e = {"PATH": "/usr/bin:/bin", **env}
        r = subprocess.run([sys.executable, "-I", "-B", str(BENCH / "piworker.py"), "--pi", str(self.pi),
                            "--models", str(self.models), "--workspace", str(self.ws), "--task",
                            str(self.ws / "TASK.md")], capture_output=True, text=True, env=e, timeout=60)
        return r, json.loads(r.stdout) if r.stdout.strip() else None

    def calls(self):
        return [json.loads(l) for l in self.argv_log.read_text().splitlines()]

    def test_a_first_segment_runs_the_task_and_records_ok(self):
        r, rec = self.adapter()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((rec["status"], rec["pi_exit"], rec["segment"], rec["resumed"]), ("ok", 0, 1, False))
        self.assertEqual(rec["messages"], 2)
        self.assertEqual(rec["usage"]["input"], 100)
        self.assertEqual(rec["last_message"], "done: Make out.txt.")
        self.assertEqual(json.loads((self.ws / ".piworker" / "exit.json").read_text()), rec)
        argv = self.calls()[0]["argv"]
        self.assertEqual(argv[:4], ["--print", "--mode", "json", "--no-approve"])
        self.assertNotIn("--session", argv)
        self.assertEqual(argv[-3:], ["--model", "m-1", "Make out.txt.\n"])
        self.assertEqual(self.calls()[0]["cwd"], str(self.ws.resolve()))
        out = (self.ws / ".piworker" / "pi-1.jsonl").read_text()
        self.assertIn("agent_end", out)
        self.assertNotIn("message_update", out)
        self.assertEqual(oct((self.ws / ".piworker" / "config" / "models.json").stat().st_mode & 0o777), "0o600")

    def test_pi_gets_no_variable_of_the_caller(self):
        self.adapter(AOS_LLM_API_KEY="secret", HTTPS_PROXY="http://x")
        env = set(self.calls()[0]["env"])
        self.assertEqual(env - {"__CF_USER_TEXT_ENCODING", "LC_CTYPE", "PWD", "SHLVL", "_"},
                         {"PATH", "HOME", "TMPDIR", "LANG", "PI_CODING_AGENT_DIR", "PI_OFFLINE",
                          "PI_SKIP_VERSION_CHECK", "PI_TELEMETRY"})

    def test_a_second_segment_resumes_the_newest_session_with_the_continuation(self):
        self.adapter()
        r, rec = self.adapter()
        self.assertEqual(r.returncode, 0)
        first, second = self.calls()
        session = second["argv"][second["argv"].index("--session") + 1]
        self.assertEqual(Path(session).parent, self.ws.resolve() / ".piworker" / "sessions")
        self.assertEqual(second["argv"][-1], common.CONTINUE)
        self.assertEqual((rec["segment"], rec["resumed"], rec["resumed_from"]), (2, True, session))
        self.assertEqual(rec["messages"], 4)
        self.assertEqual(len(list((self.ws / ".piworker" / "sessions").glob("*.jsonl"))), 1)

    def test_a_failing_pi_is_failed_and_exits_1(self):
        r, rec = self.adapter({"FAKE_PI_EXIT": "3"})
        self.assertEqual((r.returncode, rec["status"], rec["pi_exit"]), (1, "failed", 3))

    def test_a_pi_killed_by_a_signal_is_killed(self):
        r, rec = self.adapter({"FAKE_PI_SIGNAL": "SIGKILL"})
        # The wrapper's exec makes the fake pi the adapter's child itself, so its signal is seen.
        self.assertEqual((r.returncode, rec["status"], rec["pi_signal"]), (1, "killed", "SIGKILL"))


if __name__ == "__main__":
    unittest.main()
