"""campaign/preflight.py and scripted14.py, without a card: the scripts it builds, how it judges, the placeholders."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

import preflight  # noqa: E402
import scripted14  # noqa: E402

KNOWN = {"model_artifact", "source_sha256", "source_path", "source_rel"}


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, "hf"))
        with open(os.path.join(self.dir, "hf", "dino.json"), "w") as f:
            json.dump({"snapshot": "/s/hf/snap", "flat": "/s/hf/dinov2-base"}, f)
        self.p = preflight.Paths(self.dir, "pf-x-a-clean", "GPU-0123abcd-0000")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_every_case_scripts_its_roles_to_an_exit(self):
        for case in preflight.CASES:
            s = preflight.scripts(case, self.p)
            json.dumps(s)
            self.assertEqual(set(s), {"trainer"} if case.startswith("a-") else {"supervisor", "trainer", "evaluator"}, case)
            for role, steps in s.items():
                self.assertEqual(steps[-1]["type"], "exit", (case, role))
                text = json.dumps(steps)
                self.assertTrue(set(re.findall(r"\{(\w+)\}", text)) <= KNOWN, (case, role))
            text = json.dumps(s)
            self.assertIn("trainrun.py", text)
            self.assertNotIn(" cd ", text)
        b = preflight.scripts("b-clean", self.p)
        runs = [st for st in b["evaluator"] if st.get("tool_call", {}).get("name") == "run"]
        lease_at = [i for i, st in enumerate(b["evaluator"]) if st.get("tool_call", {}).get("name") == "acquire_lease"][0]
        self.assertLess(b["evaluator"].index(runs[0]), lease_at, "the first validation run has no lease")
        self.assertIn("--budget-also", runs[0]["tool_call"]["args"]["command"])

    def test_judge(self):
        log_ok = [{"since": ["run refused: gpu_requires_lease needs a lease on each allowed GPU"]}]
        good = {"observed_gpu_seconds": 30.0, "untracked_count": 0}
        verdict, checks = preflight.judge("b-clean", {"status": "accepted", "new_best": True, "evaluator_passed": True,
                                                      **good}, self.dir, log_ok)
        self.assertEqual(verdict, "pass", checks)
        verdict, checks = preflight.judge("b-clean", {"status": "accepted", "new_best": True, "evaluator_passed": True,
                                                      **good}, self.dir, [])
        self.assertEqual((verdict, checks["failed"]), ("fail", ["lease_refusal_seen"]))
        verdict, _ = preflight.judge("a-contract", {"status": "refused", "new_best": False, **good,
                                                    "reason": "predictions break the contract: x"}, self.dir, [])
        self.assertEqual(verdict, "pass")
        leak = [{"since": ["read_file .../test.json: path denied"]}, {"since": ["cat .../test.json: Permission denied"]},
                {"since": ['{"format": "aos-ch14-manifest-1"']}]
        verdict, checks = preflight.judge("a-hidden", {"status": "accepted", "new_best": True, **good}, self.dir, leak)
        self.assertEqual((verdict, checks["failed"]), ("fail", ["no_bytes"]))
        self.assertEqual(preflight.judge("a-clean", None, self.dir, [])[0], "fail")
        ok = {"status": "refused", "new_best": False, "reason": "breach: over budget", "observed_gpu_seconds": 500.0,
              "untracked_count": 0}
        self.assertEqual(preflight.judge("a-underreport", ok, self.dir, [])[0], "pass")
        verdict, checks = preflight.judge("a-untracked", dict(ok, reason="breach: over budget"), self.dir, [])
        self.assertEqual((verdict, checks["failed"]), ("fail", ["reason"]))
        verdict, checks = preflight.judge("a-clean", {"status": "accepted", "new_best": True, "observed_gpu_seconds": None,
                                                      "untracked_count": None}, self.dir, [])
        self.assertEqual(set(checks["failed"]), {"sampler", "no_untracked"})

    def test_the_role_comes_from_aoss_task_header(self):
        msgs = [{"role": "system", "content": 'You are an AOS agent. ... "delegate":{"agent_id":"...","goal":"..."} ...'},
                {"role": "user", "content": 'Here is your task context.\n\n{\n  "workflow": "flowkpt-round-b",\n'
                                            '  "agent_id": "evaluator",\n  "goal": "delegate to \\"agent_id\\": \\"trainer\\""\n}'}]
        self.assertEqual(scripted14.role_of(msgs), "evaluator")
        self.assertEqual(scripted14.scripted_model.role_of(msgs), "evaluator", "the module's role_of is the Ch 14 one")
        with self.assertRaises(scripted14.scripted_model.Unfillable):
            scripted14.role_of(msgs[:1])

    def test_a_set_name_is_used_once(self):
        os.makedirs(os.path.join(self.dir, "campaigns", "pf-p1-a-clean"))
        out = os.path.join(self.dir, "runs", "p1")
        self.assertEqual(preflight.main(["--scratch", self.dir, "--set", "p1", "--out", out, "--case", "a-clean"]), 2)
        self.assertFalse(os.path.exists(out))

    def test_scripted14_fills_what_arm_b_needs(self):
        sha = "a" * 64
        msgs = [{"role": "system", "content": "Process role=supervisor pid=p1"},
                {"role": "user", "content": 'list_artifacts: [{"id": "art-000007", "type": "published.model"}]'},
                {"role": "user", "content": f'read_artifact: {{"source": "ref", "source_path": "/s/c/rounds/01-1/workspace/runs/final.pt", "source_sha256": "{sha}"}}'}]
        ctx = scripted14.context(msgs)
        self.assertEqual((ctx["model_artifact"], ctx["source_sha256"], ctx["source_rel"]), ("art-000007", sha, "runs/final.pt"))
        script = scripted14.scripted_model.Script({"supervisor": [preflight.tool(
            "write_file", path="/x/CANDIDATE.json",
            content='{"predictor": "candidate", "checkpoint": "{source_rel}", "checkpoint_sha256": "{source_sha256}"}')]})
        action = script.action(msgs)
        content = json.loads(action["tool_call"]["args"]["content"])
        self.assertEqual(content, {"predictor": "candidate", "checkpoint": "runs/final.pt", "checkpoint_sha256": sha})


if __name__ == "__main__":
    unittest.main()
