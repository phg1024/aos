import json
import os
import shutil
import unittest
from unittest import mock

import common
import helpers
import preflight


class Preflight(unittest.TestCase):
    def setUp(self):
        self.strata = helpers.Strata().__enter__()
        self.node = helpers.Node(self.strata.url)
        self.cfg = self.node.cfg
        # The node's config dir as it is before the pre-flight: telemetry not yet off.
        shutil.rmtree(os.path.join(self.cfg["go_config"], "go"))
        gate = os.path.join(self.node.root, "gate.sh")
        with open(gate, "w") as f:
            f.write('#!/bin/sh\n[ "$1" = selfcheck ] || exit 2\nshift\nwhile [ $# -gt 0 ]; do [ "$1" = -report ] && echo "{}" > "$2"; shift; done\n')
        os.chmod(gate, 0o755)
        self.cfg["gate_bin"] = gate
        self.log = os.path.join(self.node.root, "preflight.jsonl")
        self.work = os.path.join(self.node.root, "pf")

    def tearDown(self):
        self.strata.__exit__()
        self.node.close()

    def logged(self):
        with open(self.log) as f:
            return [json.loads(line) for line in f]

    def test_all_pass_in_order(self):
        self.assertTrue(preflight.run(self.cfg, self.log, self.work))
        steps = self.logged()
        self.assertEqual([s["step"] for s in steps], ["telemetry_off", "telemetry_is_off", "sandbox_tests",
                                                      "selfcheck_fleet", "selfcheck_fleet-dev", "strata_timings"])
        self.assertTrue(all(s["ok"] for s in steps))
        self.assertTrue(steps[-1]["detail"].startswith("context window 32768 (default_generation_settings.n_ctx)"))
        with open(os.path.join(self.cfg["go_config"], "go", "telemetry", "mode")) as f:
            self.assertEqual(f.read(), "off")
        self.assertIn(("GET", "/props"), self.strata.requests)
        self.assertIn(("POST", "/v1/chat/completions"), self.strata.requests)
        self.assertEqual(self.node.files_containing(helpers.TEST_KEY), [])
        with open(self.log) as f:
            self.assertNotIn(helpers.TEST_KEY, f.read())

    def test_first_failure_stops(self):
        with mock.patch.object(preflight, "step_telemetry_off", return_value=(True, "skipped on purpose")):
            self.assertFalse(preflight.run(self.cfg, self.log, self.work))
        steps = self.logged()
        self.assertEqual([(s["step"], s["ok"]) for s in steps], [("telemetry_off", True), ("telemetry_is_off", False)])
        self.assertEqual(steps[1]["detail"], "GOTELEMETRY=local")

    def test_a_skipped_sandbox_test_fails(self):
        with mock.patch.dict(os.environ, {"FAKE_GO_TEST": "skip"}):
            env = preflight._env(self.cfg)
        self.assertNotIn("FAKE_GO_TEST", env)  # the go commands get only what go_env passes
        out = "--- SKIP: TestRunCannotLeaveItsProcessGroup (0.00s)\n--- PASS: TestSocketFilterDecides (0.00s)\n"
        ok, detail = preflight.judge_test_output(out)
        self.assertFalse(ok)
        self.assertIn("skipped ['TestRunCannotLeaveItsProcessGroup']", detail)

    def test_judge_test_output(self):
        good = ("--- PASS: TestRunCannotLeaveItsProcessGroup (0.0s)\n--- PASS: TestSocketFilterDecides (0.0s)\n"
                "    --- PASS: TestSocketFilterDecides/case (0.0s)\n--- PASS: TestDevIsNamedDevicesOnly (0.0s)\n"
                "--- PASS: TestConfinedToolsWithNamedDevices (1.7s)\n")
        self.assertTrue(preflight.judge_test_output(good)[0])
        for name in preflight.REQUIRED_TESTS:  # each Linux-only test is required
            self.assertFalse(preflight.judge_test_output(good.replace(name, "TestOther"))[0], name)
        self.assertIn("NamedDevices", preflight.TEST_PATTERN)
        self.assertFalse(preflight.judge_test_output("--- PASS: TestSocketFilterDecides (0.0s)\n")[0])  # not on Linux
        self.assertFalse(preflight.judge_test_output(good + "--- FAIL: TestSocketFilterHelper (0.0s)\n")[0])
        self.assertFalse(preflight.judge_test_output("ok  \taos/internal/tools\t0.1s [no tests to run]\n")[0])

    def test_no_timings_fails(self):
        with helpers.Strata(timings=False) as plain:
            ok, detail = preflight.step_strata(dict(self.cfg, base_url=plain.url))
        self.assertFalse(ok)
        self.assertIn("timings None", detail)

    def test_no_context_window_fails(self):
        with helpers.Strata(n_ctx=None) as plain:
            ok, detail = preflight.step_strata(dict(self.cfg, base_url=plain.url))
        self.assertFalse(ok)
        self.assertIn("context window not found", detail)

    def test_root_url(self):
        self.assertEqual(common.strata_root("http://192.0.2.1:8080/v1/"), "http://192.0.2.1:8080")
        self.assertEqual(common.strata_root("http://192.0.2.1:8080"), "http://192.0.2.1:8080")

    def test_context_window_keys(self):
        self.assertEqual(common.context_window({"default_generation_settings": {"n_ctx": 65536}, "n_ctx": 1}),
                         (65536, "default_generation_settings.n_ctx"))
        self.assertEqual(common.context_window({"n_ctx": 8192}), (8192, "n_ctx"))
        for bad in (None, [], {}, {"n_ctx": 0}, {"n_ctx": "8192"}, {"n_ctx": True},
                    {"default_generation_settings": {"n_ctx": -1}}):
            self.assertEqual(common.context_window(bad), (0, ""), bad)


if __name__ == "__main__":
    unittest.main()
