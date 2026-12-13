import json
import sys
import unittest
import urllib.request
import threading
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))

import shim  # noqa: E402
import scripted_model  # noqa: E402

HEADER = 'Here is your task context.\n\n{\n  "agent_id": "worker"\n}'
SCRIPT = {"worker": [{"type": "tool", "tool_call": {"name": "run", "args": {"command": "a"}}},
                     {"type": "tool", "tool_call": {"name": "read_file", "args": {"path": "b"}}},
                     {"exit_if_ok": "fine"}]}


def history(step_notes, result):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": HEADER}]
    if step_notes is not None:
        msgs.append({"role": "assistant", "content": json.dumps({"action": {"notes": step_notes}})})
        msgs.append({"role": "user", "content": result})
    return msgs


class RedoTest(unittest.TestCase):
    def setUp(self):
        self.script = scripted_model.Script(SCRIPT)

    def test_steps_on_after_an_ordinary_result(self):
        act = self.script.action(history("script worker 0", "run:map[exit_code:0]"))
        self.assertEqual((act["tool_call"]["name"], act["notes"]), ("read_file", "script worker 1"))

    def test_an_interrupted_call_is_played_again(self):
        note = "tool_interrupted name=run started_at=2026-12-12T00:00:00Z note=this call started before the process stopped"
        act = self.script.action(history("script worker 0", note))
        self.assertEqual(act["tool_call"], SCRIPT["worker"][0]["tool_call"])
        self.assertEqual(act["notes"], "script worker 0 (redo of an interrupted call)")
        # And after the redo's own result, the script steps on from it.
        act = self.script.action(history(act["notes"], "run:map[exit_code:0]"))
        self.assertEqual(act["notes"], "script worker 1")

    def test_a_first_step_is_played_from_the_start(self):
        act = self.script.action(history(None, None))
        self.assertEqual(act["notes"], "script worker 0")

    def test_exit_if_ok_still_reads_the_status(self):
        ok = self.script.action(history("script worker 1", 'read_file:map[content:{"status": "ok"}]'))
        bad = self.script.action(history("script worker 1", 'read_file:map[content:{"status": "killed"}]'))
        self.assertEqual((ok["exit_status"]["code"], bad["exit_status"]["code"]), (0, 1))

    def test_the_server_logs_each_reply(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "shim.jsonl"
            server = shim.make_server(SCRIPT, 0, str(log))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                body = json.dumps({"messages": history(None, None)}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
                                             data=body, headers={"Content-Type": "application/json"})
                reply = json.loads(urllib.request.urlopen(req, timeout=10).read())
            finally:
                server.shutdown()
            action = json.loads(reply["choices"][0]["message"]["content"])["action"]
            self.assertEqual(action["notes"], "script worker 0")
            self.assertEqual(json.loads(log.read_text())["role"], "script worker 0")

    def test_only_127_0_0_1(self):
        server = shim.make_server(SCRIPT)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        server.server_close()


if __name__ == "__main__":
    unittest.main()
