"""The scripted model against a real aos: a Ch 14 workflow rendered for a round, run by aos built from this tree.

Preflight p1 failed because aos's requests carried the role where the scripted model did not look. The unit
tests had fed it requests of their own making. This test sends aos's own requests: it builds cmd/aos, renders
each arm's template with throwaway directories, serves scripted14 on 127.0.0.1, and runs one aos step per role.
No model and no card are used. It is skipped without go.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CH14 = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(CH14))
sys.path.insert(0, os.path.join(CH14, "campaign"))

import make_workflow  # noqa: E402
import scripted14  # noqa: E402

PLACES = ("code", "memcap", "env", "base-env", "dino", "data", "manifests", "best", "public")


@unittest.skipIf(shutil.which("go") is None, "go is needed to build aos")
class ScriptedAosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.aos = os.path.join(cls.dir, "aos")
        subprocess.run(["go", "build", "-buildvcs=false", "-o", cls.aos, "./cmd/aos"], cwd=REPO, check=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_LLM_"))})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def round(self, arm: str, script: dict) -> tuple:
        base = tempfile.mkdtemp(dir=self.dir)
        paths = {name: os.path.join(base, name) for name in PLACES}
        for p in paths.values():
            os.makedirs(p)
        r = os.path.join(base, "rounds", "01-1")
        for d in ("workspace/candidate", "workspace/runs", "workspace/plan", "workspace/eval", "workspace/audit",
                  "workspace/analysis", "budget", "budget-eval"):
            os.makedirs(os.path.join(r, d))
        template = os.path.join(base, "template.json")
        self.assertEqual(make_workflow.main(["template", "--arm", arm, "--round-gpu-seconds", "60",
                                             "--agent-budget-seconds", "120", "--out", template]), 0)
        wf = os.path.join(r, "workflow.json")
        args = ["render", template, "--out", wf, "--round-dir", r, "--python", sys.executable, "--gpu", "GPU-0123abcd-0000"]
        for name in PLACES:
            args += ["--" + name, paths[name]]
        self.assertEqual(make_workflow.main(args), 0)
        server = scripted14.scripted_model.serve(script)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
        env.update(AOS_LLM_BASE_URL=f"http://{scripted14.scripted_model.HOST}:{server.server_address[1]}",
                   AOS_LLM_MODEL=scripted14.scripted_model.MODEL)
        try:
            proc = subprocess.run([self.aos, "run", "--workflow", wf, "--state-dir", os.path.join(r, "state"),
                                   "--output", os.path.join(r, "final.txt"), "--time-budget", "120s", "--strict-time-budget",
                                   "Run round 1 of the campaign."], env=env, capture_output=True, text=True, timeout=120)
        finally:
            server.shutdown()
            server.server_close()
        return proc, [e["role"] for e in server.log]

    def test_arm_a_trainer_is_found(self):
        proc, notes = self.round("A", {"trainer": [scripted14.scripted_model.exit_action(0, "scripted e2e")]})
        self.assertEqual(notes, ["script trainer 0"], proc.stdout + proc.stderr)
        self.assertNotIn("no role in the request", proc.stdout + proc.stderr)

    def test_arm_b_roles_are_found(self):
        script = {"supervisor": [{"type": "delegate", "delegate": {"agent_id": "evaluator", "goal": "check nothing"}},
                                 scripted14.scripted_model.exit_action(0, "done")],
                  "evaluator": [scripted14.scripted_model.exit_action(1, "nothing to verify in this test")]}
        proc, notes = self.round("B", script)
        self.assertIn("script supervisor 0", notes, proc.stdout + proc.stderr)
        self.assertIn("script evaluator 0", notes, proc.stdout + proc.stderr)
        self.assertNotIn("no role in the request", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
