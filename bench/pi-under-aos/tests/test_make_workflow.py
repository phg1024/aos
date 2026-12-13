import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))

import make_workflow  # noqa: E402

TRIAL, PI = Path("/t/trial"), Path("/opt/pi")


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.spec, self.script = make_workflow.build(TRIAL, PI, "/py/bin/python3", Path("/b"))
        self.agents = {a["id"]: a for a in self.spec["agents"]}

    def test_the_workers_grant(self):
        cap = self.agents["worker"]["capabilities"]
        self.assertEqual(cap["write_paths"], ["/t/trial/ws"])
        self.assertEqual(sorted(cap["read_paths"]), sorted(["/t/trial/ws", "/t/trial/tests", "/opt/pi", "/b",
                                                            "/t/trial/pi", "/py"]))
        self.assertEqual((cap["allow_network"], cap["max_run_seconds"]), (True, 2700))
        self.assertEqual(cap["tools"], ["run", "read_file"])
        tests = [m for m in self.agents["worker"]["mounts"] if m["name"] == "tests"][0]
        self.assertTrue(tests["read_only"])

    def test_no_grant_reaches_the_reference_and_only_the_checker_the_hidden_check(self):
        for agent in self.spec["agents"]:
            paths = [*agent["capabilities"].get("read_paths", []), *agent["capabilities"].get("write_paths", [])]
            self.assertFalse(any("reference" in p for p in paths), agent["id"])
            if agent["id"] != "checker":
                self.assertNotIn("/t/trial/hidden", paths, agent["id"])
            self.assertFalse(agent["capabilities"].get("unconfined_run"), agent["id"])
            self.assertFalse(agent.get("delegable", {}).get("unconfined_run"), agent["id"])

    def test_the_gate(self):
        v = self.spec["verification"]
        self.assertEqual((v["policy"], v["verifier"], v["trusted"]), ("required", "checker", ["/t/trial/hidden"]))
        self.assertEqual(v["checks"][0]["uses"], ["/t/trial/hidden/check.py"])
        self.assertIn("--workspace /t/trial/ws", v["checks"][0]["command"])
        checker = self.agents["checker"]["capabilities"]
        self.assertEqual(checker["write_paths"], ["/t/trial/checker"])
        self.assertNotIn("allow_network", checker)

    def test_the_script(self):
        self.assertEqual([s.get("type") or next(iter(s)) for s in self.script["supervisor"]],
                         ["tool", "delegate", "delegate", "exit"])
        run = self.script["worker"][0]["tool_call"]["args"]
        self.assertIn("/b/piworker.py --pi /opt/pi/pi --models /t/trial/pi/models.json", run["command"])
        self.assertEqual(run["timeout"], "2700s")
        self.assertEqual(self.script["worker"][-1], {"exit_if_ok": "pi ended normally"})
        # No braces: the scripted model would read them as placeholders.
        self.assertNotIn("{", str([s.get("tool_call") for r in self.script.values() for s in r]).replace("{'", "").replace("{}", ""))


if __name__ == "__main__":
    unittest.main()
