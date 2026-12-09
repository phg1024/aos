import copy
import json
import os
import unittest

import helpers
import common
import driver
import make_workflow as mw


def problems_of(found, check):
    return [p["problem"] for p in found if p["check"] == check]


class Prechecks(unittest.TestCase):
    """Each refusal on its own, then the clean case. A trial is prepared for real (fake go) and its rendered
    workflow is bent one way at a time."""

    def setUp(self):
        self.strata = helpers.Strata().__enter__()
        self.node = helpers.Node(self.strata.url)
        self.cfg = self.node.cfg
        self.pins = driver.load_pins()
        self.trial = os.path.join(self.cfg["trials_dir"], "t1")
        os.makedirs(self.cfg["trials_dir"])
        self.spec = driver.prepare(self.cfg, "F3", "fleet-dev", self.trial, self.pins)
        self.fixture = os.path.join(self.cfg["fixtures_root"], "fleet-dev")

    def tearDown(self):
        self.strata.__exit__()
        self.node.close()

    def run_checks(self, spec=None, cfg=None, pins=None):
        return driver.prechecks(spec or self.spec, cfg or self.cfg, self.trial, self.fixture, "fleet-dev",
                                self.pins if pins is None else pins)

    def test_clean(self):
        self.assertEqual(self.run_checks(), [])
        s = driver.prepare(self.cfg, "S", "fleet-dev", os.path.join(self.cfg["trials_dir"], "t2"), self.pins)
        self.assertEqual(driver.check_grants(s, self.cfg, os.path.join(self.cfg["trials_dir"], "t2")), [])

    def bend(self, fn):
        spec = copy.deepcopy(self.spec)
        fn(spec)
        return problems_of(self.run_checks(spec), "grants")

    def test_grant_reaching_the_aos_clone(self):
        clone = self.cfg["aos_clone"]
        got = self.bend(lambda s: s["agents"][1]["capabilities"]["read_paths"].append(clone))
        self.assertTrue(any("aos clone" in p for p in got), got)
        # A grant that contains the clone counts too.
        got = self.bend(lambda s: s["agents"][1]["mounts"].append(mw.mount("up", os.path.dirname(clone), True)))
        self.assertTrue(any("aos clone" in p for p in got), got)

    def test_grant_reaching_the_hidden_root_or_a_hidden_path(self):
        hidden = os.path.join(self.cfg["hidden_root"], "fleet-dev")
        got = self.bend(lambda s: s["integration"]["capabilities"]["read_paths"].append(hidden))
        self.assertTrue(any("hidden root" in p for p in got), got)
        elsewhere = os.path.join(self.trial, "hidden")
        os.makedirs(elsewhere)
        got = self.bend(lambda s: s["agents"][0]["capabilities"]["read_paths"].append(elsewhere))
        self.assertTrue(any("is a hidden/ path" in p for p in got), got)

    def test_grant_reaching_the_scores_or_the_key(self):
        got = self.bend(lambda s: s["agents"][0]["delegable"]["read_paths"].append(self.cfg["scores_dir"]))
        self.assertTrue(any("scores dir" in p for p in got), got)
        key_dir = os.path.dirname(self.cfg["key_file"])
        got = self.bend(lambda s: s["agents"][1]["mounts"].append(mw.mount("keys", key_dir, True)))
        self.assertTrue(any("key file" in p for p in got), got)

    def test_grant_outside_the_trial(self):
        got = self.bend(lambda s: s["agents"][1]["capabilities"]["read_paths"].append("/etc"))
        self.assertTrue(any("outside the trial directory" in p for p in got), got)
        got = self.bend(lambda s: s["agents"][1]["capabilities"]["read_paths"].append(self.trial))
        self.assertTrue(any("whole trial directory" in p for p in got), got)

    def test_landlock_rules(self):
        # A read-only mount inside a writable grant, and a write path the driver has not made.
        def nest(s):
            sup = s["agents"][0]
            sup["mounts"].append(mw.mount("inner", os.path.join(self.trial, "tree", "orders"), True))
            sup["delegable"]["write_paths"].append(os.path.join(self.trial, "tree", "nowhere"))
        got = self.bend(nest)
        self.assertTrue(any("cannot carve out" in p or "inside writable" in p for p in got), got)
        self.assertTrue(any("does not exist" in p for p in got), got)

    def test_strata_down_or_refusing(self):
        cfg = dict(self.cfg, base_url="http://127.0.0.1:9/v1")
        self.assertTrue(problems_of(self.run_checks(cfg=cfg), "strata"))
        with helpers.Strata(status=503) as bad:
            got = problems_of(self.run_checks(cfg=dict(self.cfg, base_url=bad.url)), "strata")
        self.assertEqual(got, ["Strata: GET /models answered 503"])
        wrong_key = os.path.join(self.node.root, "other.key")
        with open(wrong_key, "w") as f:
            f.write("another-test-key\n")
        got = problems_of(self.run_checks(cfg=dict(self.cfg, key_file=wrong_key)), "strata")
        self.assertEqual(got, ["Strata: GET /models answered 401"])

    def test_fixture_hash(self):
        got = problems_of(self.run_checks(pins=dict(self.pins, **{"fleet-dev": "0" * 64})), "fixture")
        self.assertTrue(got and "is not its pin" in got[0], got)
        got = problems_of(self.run_checks(pins={}), "fixture")
        self.assertEqual(got, ["fixture fleet-dev has no pin in fixtures.json"])

    def test_disk(self):
        got = problems_of(self.run_checks(cfg=dict(self.cfg, disk_min_gb=10**9)), "disk")
        self.assertTrue(got and "GB free" in got[0], got)

    def test_a_graph_naming_the_private_copy_is_refused(self):
        script = os.path.join(self.node.root, "gate-leaky.sh")
        with open(script, "w") as f:
            f.write('#!/bin/sh\nwhile [ $# -gt 0 ]; do case "$1" in -tree) t=$2;; -out) o=$2;; esac; shift; done\n'
                    'printf \'{"dir": "%s"}\' "$t" > "$o"\n')
        os.chmod(script, 0o755)
        with self.assertRaises(RuntimeError):
            driver.prepare(dict(self.cfg, gate_bin=script), "S", "fleet-dev",
                           os.path.join(self.cfg["trials_dir"], "leaky"), self.pins)

    def test_every_check_runs(self):
        cfg = dict(self.cfg, base_url="http://127.0.0.1:9/v1", disk_min_gb=10**9)
        checks = {p["check"] for p in self.run_checks(cfg=cfg, pins={})}
        self.assertEqual(checks, {"strata", "context_window", "fixture", "disk"})

    def test_prepare(self):
        t = self.trial
        self.assertEqual(common.tree_hash(os.path.join(t, "tree")), self.pins["fleet-dev"])
        for sub in ("workers", "graph/graph.json", "goconfig/go/telemetry/mode", "bin/ch16gate", "workflow.json"):
            self.assertTrue(os.path.exists(os.path.join(t, sub)), sub)
        with open(os.path.join(t, "graph", "graph.json")) as f:
            graph = json.load(f)
        with open(os.path.join(self.fixture, "CONTRACT.json")) as f:
            self.assertEqual([p["dir"] for p in graph["packages"]], json.load(f)["allowed"])
        self.assertNotIn("deps.json", os.listdir(os.path.join(t, "graph")))
        with self.assertRaises(FileExistsError):
            driver.prepare(self.cfg, "F3", "fleet-dev", t, self.pins)
        with self.assertRaises(common.TreeError):
            driver.prepare(self.cfg, "S", "fleet-dev", os.path.join(self.cfg["trials_dir"], "t3"), {"fleet-dev": "0"})


class EndToEnd(unittest.TestCase):
    """The dry run: driver.run_trial with fake aos, gate and profiler, a fake go, and a fake Strata."""

    def setUp(self):
        self.strata = helpers.Strata().__enter__()
        self.node = helpers.Node(self.strata.url)
        self.cfg = self.node.cfg

    def tearDown(self):
        self.strata.__exit__()
        self.node.close()

    def check_trial(self, arm, fixture, seed):
        summary = driver.run_trial(self.cfg, arm, fixture, 1, seed, f"{fixture}-{arm}")
        trial, scores = summary["paths"]["trial"], summary["paths"]["scores"]
        self.assertEqual(summary["status"], "done", summary)
        self.assertEqual(summary["prechecks"], [])
        self.assertEqual(summary["fault"], common.fault_for(arm, seed))
        self.assertEqual(summary["gate"]["status"], "fail")
        self.assertEqual(summary["gate"]["failed"], ["hidden_tests"])
        self.assertEqual(summary["recovery"]["status"], "pass", summary["recovery"])
        self.assertEqual(summary["profile"]["model_slot"]["calls"], 9)
        self.assertEqual(summary["profile"]["wall_s"], 12.5)  # the profile's round.wall_s (null in ch16-smoke-2)
        self.assertEqual((summary["context_window"], summary["context_window_key"]),
                         (32768, "default_generation_settings.n_ctx"))
        self.assertEqual((summary["compaction"]["context_window"], summary["compaction"]["compaction_source"],
                          summary["compaction"]["ok"]), ("32768", "configured", True))
        with open(os.path.join(trial, "trial.json")) as f:
            self.assertEqual(json.load(f), json.loads(json.dumps(summary)))
        # Quality and hidden numbers are in the scores dir only.
        public = json.dumps(summary)
        for word in ("hidden_tests_failed", "diff_ratio", "widened", "scope_violations", "p.TestA"):
            self.assertNotIn(word, public)
        with open(os.path.join(scores, "quality.json")) as f:
            q = json.load(f)
        self.assertEqual((q["hidden_tests_failed"], q["diff_ratio"], q["widened"], q["scope_violations"]), (2, 2.0, True, 0))
        self.assertTrue(os.path.exists(os.path.join(scores, "scores.json")))
        self.assertFalse(os.path.commonpath([trial, scores]) == trial)
        # What aos was given.
        with open(os.path.join(trial, "fake-aos.json")) as f:
            seen = json.load(f)
        self.assertTrue(seen["has_key"])
        self.assertFalse(seen["key_file_in_env"])
        self.assertEqual((seen["slots"], seen["fault"], seen["toolchain"]), ("1", summary["fault"], "local"))
        self.assertEqual(seen["xdg"], os.path.join(trial, "goconfig"))
        self.assertEqual((seen["context_window"], seen["compact_ratio"]), ("32768", None))
        self.assertTrue(seen["path"].startswith(self.cfg["goroot"] + "/bin:"))
        self.assertIn("--strict-time-budget", seen["argv"])
        self.assertEqual(seen["argv"][seen["argv"].index("--time-budget") + 1], "3600s")
        # The gate judged the final tree with the hidden dir; the shared config was not written.
        with open(os.path.join(scores, "scores.json")) as f:
            gate_args = json.load(f)["gate_args"]
        self.assertEqual(gate_args["-tree"], driver.final_tree(trial, arm))
        self.assertEqual(gate_args["-hidden"], os.path.join(self.cfg["hidden_root"], fixture))
        return summary

    def test_s_and_f(self):
        self.check_trial("S", "fleet-dev", 11)
        f = self.check_trial("F3", "fleet", 12)
        self.assertTrue(f["recovery"]["retried"])
        self.assertEqual(f["recovery"]["dead_files"], [])
        self.check_trial("F1", "fleet-dev", 13)
        # The key is in no file the driver or the fakes wrote.
        self.assertEqual(self.node.files_containing(helpers.TEST_KEY), [])

    def test_smoke_schedule(self):
        """The smoke phase as Eval will run it: schedule.run with the real driver, one trial per arm."""
        import datetime as dt
        import schedule

        def no_sleep(seconds):
            raise AssertionError("no quiet window at 10:00")
        sched = schedule.make(21)
        clock = lambda: dt.datetime(2026, 12, 9, 10, 0, tzinfo=schedule.PT)  # noqa: E731
        added = schedule.run(self.cfg, sched, "smoke", clock=clock, sleep=no_sleep)
        self.assertEqual([(e["trial"], e["status"]) for e in added],
                         [("smoke-S-r0-a1", "done"), ("smoke-F3-r0-a1", "done"), ("smoke-F1-r0-a1", "done")])
        for e in added:
            with open(os.path.join(self.cfg["trials_dir"], e["trial"], "trial.json")) as f:
                t = json.load(f)
            self.assertEqual((t["fixture"], t["recovery"]["status"]), ("fleet-dev", "pass"))
        self.assertEqual(self.node.files_containing(helpers.TEST_KEY), [])

    def test_an_aos_that_never_started_is_an_infra_error(self):
        """ch16-smoke-1: aos exited 1 in 3 ms with an empty state/. No gate, no "done", and the schedule stops."""
        import datetime as dt
        import schedule
        cfg = dict(self.cfg, aos_bin=os.path.join(helpers.FAKES, "fake_aos_fail.py"))
        summary = driver.run_trial(cfg, "S", "fleet-dev", 0, 1, "nostart")
        self.assertEqual(summary["status"], "infra_error")
        self.assertEqual(summary["aos"]["exit_code"], 1)
        self.assertIn("no kernel log", summary["error"])
        self.assertNotIn("gate", summary)
        self.assertFalse(os.path.exists(summary["paths"]["scores"]))
        with open(os.path.join(summary["paths"]["trial"], "run.log")) as f:
            self.assertIn("No medium found", f.read())
        clock = lambda: dt.datetime(2026, 12, 9, 10, 0, tzinfo=schedule.PT)  # noqa: E731
        added = schedule.run(cfg, schedule.make(5), "smoke", clock=clock, sleep=lambda s: None)
        self.assertEqual([(e["trial"], e["status"]) for e in added], [("smoke-S-r0-a1", "infra_error")])

    def test_a_profile_without_a_kernel_log_is_an_infra_error(self):
        script = os.path.join(self.node.root, "profile.sh")
        with open(script, "w") as f:
            f.write("#!/bin/sh\necho 'profile: x has no kernel log and no artifact index' >&2\nexit 1\n")
        os.chmod(script, 0o755)
        summary = driver.run_trial(dict(self.cfg, profile_bin=script), "S", "fleet-dev", 0, 1, "noprofile")
        self.assertEqual((summary["status"], summary["error"]), ("infra_error", "aos-profile found no kernel log"))

    def test_systemd_scope_is_refused(self):
        raw = {k: self.cfg[k] for k in common.REQUIRED}
        with self.assertRaises(common.ConfigError):
            common.make_config(dict(raw, systemd_scope=False))
        self.assertNotIn("systemd_scope", common.make_config(raw))
        with open(os.path.join(helpers.DRIVER, "config.example.json")) as f:
            self.assertNotIn("systemd_scope", json.load(f))

    def test_a_trial_never_reuses_a_directory(self):
        driver.run_trial(self.cfg, "S", "fleet-dev", 1, 1, "same")
        with self.assertRaises(common.TreeError):
            driver.run_trial(self.cfg, "S", "fleet-dev", 1, 1, "same")

    def test_no_context_window_stops_before_aos(self):
        with helpers.Strata(n_ctx=None) as plain:
            summary = driver.run_trial(dict(self.cfg, base_url=plain.url), "S", "fleet-dev", 1, 1, "nowindow")
        self.assertEqual(summary["status"], "precheck_failed")
        self.assertEqual([p["check"] for p in summary["prechecks"]], ["context_window"])
        self.assertFalse(os.path.exists(os.path.join(summary["paths"]["trial"], "fake-aos.json")))

    def test_a_default_compaction_is_an_infra_error(self):
        """ch16-smoke-2: run.started showed context_window "unknown" and compaction_source "default". An aos that
        ignores the window is judged but does not count."""
        script = os.path.join(self.node.root, "aos-nowindow.sh")
        with open(script, "w") as f:
            f.write("#!/bin/sh\nunset AOS_LLM_CONTEXT_WINDOW\nexec " + os.path.join(helpers.FAKES, "fake_aos.py") + ' "$@"\n')
        os.chmod(script, 0o755)
        summary = driver.run_trial(dict(self.cfg, aos_bin=script), "S", "fleet-dev", 1, 1, "unknownwindow")
        self.assertEqual(summary["status"], "infra_error")
        self.assertEqual((summary["compaction"]["context_window"], summary["compaction"]["ok"]), ("unknown", False))
        self.assertIn("compaction_source 'default'", summary["error"])
        self.assertIn("gate", summary)

    def test_precheck_failure_stops_before_aos(self):
        cfg = dict(self.cfg, disk_min_gb=10**9)
        summary = driver.run_trial(cfg, "F3", "fleet-dev", 1, 1, "nodisk")
        self.assertEqual(summary["status"], "precheck_failed")
        self.assertEqual([p["check"] for p in summary["prechecks"]], ["disk"])
        trial = summary["paths"]["trial"]
        self.assertFalse(os.path.exists(os.path.join(trial, "fake-aos.json")))
        self.assertFalse(os.path.exists(summary["paths"]["scores"]))

    def test_main_exit_codes(self):
        path = os.path.join(self.node.root, "config.json")
        with open(path, "w") as f:
            json.dump(dict(self.cfg, disk_min_gb=10**9), f)
        args = ["trial", "--config", path, "--arm", "S", "--fixture", "fleet-dev", "--repeat", "0", "--seed", "1"]
        self.assertEqual(driver.main(args + ["--id", "m1"]), 3)
        self.assertEqual(driver.main(args + ["--id", "m1"]), 2)  # its directory exists


if __name__ == "__main__":
    unittest.main()
