import json
import os
import tempfile
import unittest

import helpers  # noqa: F401  (puts the driver on sys.path)
import make_workflow as mw

FIXTURES = os.path.join(helpers.BENCH, "fixture")
TESTDATA = os.path.join(helpers.DRIVER, "testdata")
TRIAL, GOROOT = "/srv/ch16/trials/t1", "/srv/go/go1.26.3"


def allowed(name):
    with open(os.path.join(FIXTURES, name, "CONTRACT.json")) as f:
        return json.load(f)["allowed"]


class Templates(unittest.TestCase):
    def test_shared_settings(self):
        for arm in mw.ARMS:
            spec = mw.template(arm, os.path.join(FIXTURES, "fleet"))
            self.assertEqual(spec["max_run_steps"], 150)
            self.assertTrue(spec["allow_faults"])
            self.assertEqual(spec["verification"], {"policy": "none"})
            for agent in spec["agents"]:
                self.assertEqual(agent["reasoning"], {"mode": "budget", "budget_tokens": 2048}, arm)
                self.assertIn("150 model steps", agent["system_prompt"])
                self.assertIn("60 minutes", agent["system_prompt"])
                self.assertIn(mw.CHECK, agent["system_prompt"])
                # Every agent of every arm is told of the package graph and can read it.
                self.assertIn(f"{mw.GRAPH}/graph.json", agent["system_prompt"])
                self.assertIn(mw.mount("graph", mw.GRAPH, True), agent["mounts"])
                self.assertIn(mw.GRAPH, agent["capabilities"]["read_paths"])

    def test_s(self):
        spec = mw.template("S", os.path.join(FIXTURES, "fleet"))
        (agent,) = spec["agents"]
        self.assertEqual(agent["id"], spec["entry_agent"])
        self.assertEqual(agent["max_steps"], 150)
        self.assertEqual(agent["restart"], {"max": 1})
        self.assertEqual(agent["capabilities"]["write_paths"], [f"{mw.WS}/{p}" for p in allowed("fleet")])
        self.assertNotIn("delegable", agent)
        self.assertNotIn("workers", spec)
        self.assertNotIn("max_parallel", spec)

    def test_f(self):
        f3 = mw.template("F3", os.path.join(FIXTURES, "fleet"))
        f1 = mw.template("F1", os.path.join(FIXTURES, "fleet"))
        self.assertEqual((f3["max_parallel"], f1["max_parallel"]), (3, 1))
        sup, worker = f3["agents"]
        self.assertEqual((sup["id"], sup["max_steps"], worker["id"], worker["max_steps"]), ("supervisor", 50, "worker", 50))
        self.assertEqual(sup["capabilities"].get("write_paths"), None)
        self.assertEqual(sup["delegable"]["write_paths"], [f"{mw.TREE}/{p}" for p in allowed("fleet")])
        self.assertEqual(f3["workers"], {"agent": "worker", "copy_from": mw.TREE, "root": mw.WORKERS})
        self.assertEqual(f3["integration"]["check"], mw.CHECK)
        self.assertNotIn("restart", sup)
        # F3 and F1 differ in k only.
        norm = json.dumps(f1).replace("ch16-migration-f1", "X").replace("arm F1", "arm F").replace("at most 1 at once", "K").replace(
            "At most 1 worker run", "R")
        norm3 = json.dumps(f3).replace("ch16-migration-f3", "X").replace("arm F3", "arm F").replace("at most 3 at once", "K").replace(
            "At most 3 workers run", "R").replace('"max_parallel": 3', '"max_parallel": 1')
        self.assertEqual(norm, norm3)

    def test_supervisor_is_told_how_its_tools_behave(self):
        """ch16-smoke-2: F3's supervisor looked for patches with list_artifacts while its workers ran, decided there
        were none, and exited, which cancelled the live worker. The prompt states the tools' facts."""
        sup = mw.template("F3", os.path.join(FIXTURES, "fleet"))["agents"][0]["system_prompt"]
        for fact in ("A worker's patch exists only once the worker has exited",
                     "await_agents (pids; mode all, the default, or any) is how you wait for workers",
                     "When you exit, every worker still running is cancelled",
                     "A worker that ended without a patch (it failed, or was killed) leaves its assignment open",
                     "You are done when every worker you spawned has ended, verify passes, and its search shows no "
                     "allowed package still using the deprecated API"):
            self.assertIn(fact, sup)
        self.assertNotIn("deps.json", sup)

    def test_task_text_is_shared(self):
        s = mw.template("S", os.path.join(FIXTURES, "fleet"))["agents"][0]["system_prompt"]
        sup, worker = (a["system_prompt"] for a in mw.template("F3", os.path.join(FIXTURES, "fleet"))["agents"])
        self.assertIn(mw.task(mw.WS), s)
        self.assertIn(mw.task(mw.TREE), sup)
        self.assertIn(mw.task("your copy of it"), worker)

    def test_bad_contract(self):
        with tempfile.TemporaryDirectory() as d:
            for allowed_paths in ([], ["../x"], ["/abs"], ["missing"]):
                with open(os.path.join(d, "CONTRACT.json"), "w") as f:
                    json.dump({"allowed": allowed_paths}, f)
                with self.assertRaises(ValueError):
                    mw.template("S", d)
        with self.assertRaises(ValueError):
            mw.template("F2", os.path.join(FIXTURES, "fleet"))


class Render(unittest.TestCase):
    def test_fills_every_placeholder(self):
        spec = mw.render(mw.template("F3", os.path.join(FIXTURES, "fleet")), TRIAL, GOROOT)
        text = json.dumps(spec)
        for p in mw.PLACEHOLDERS:
            self.assertNotIn(p, text)
        self.assertEqual(spec["integration"]["check"], f"{TRIAL}/bin/ch16gate visible")

    def test_refuses_bad_roots(self):
        tmpl = mw.template("S", os.path.join(FIXTURES, "fleet"))
        for trial in ("relative/t", "/a/../t", "/a/t/", "/a b", "/a'b", "/a$b"):
            with self.assertRaises(ValueError, msg=trial):
                mw.render(tmpl, trial, GOROOT)

    def test_grants_cover_workers_and_integration(self):
        spec = mw.render(mw.template("F3", os.path.join(FIXTURES, "fleet")), TRIAL, GOROOT)
        g = mw.grants(spec)
        for want in (f"{TRIAL}/tree", f"{TRIAL}/workers", f"{TRIAL}/graph", f"{TRIAL}/bin", GOROOT,
                     f"{TRIAL}/tree/{allowed('fleet')[0]}"):
            self.assertIn(want, g)

    def test_testdata_is_a_fresh_render(self):
        """internal/agentflow's TestCh16* load these files into aos's own spec; they must be what render makes."""
        for name in ("fleet", "fleet-dev"):
            for arm in mw.ARMS:
                with open(os.path.join(TESTDATA, f"{name}-{arm}.json")) as f:
                    on_disk = json.load(f)
                self.assertEqual(on_disk, mw.render(mw.template(arm, os.path.join(FIXTURES, name)), TRIAL, GOROOT),
                                 f"{name}-{arm}: run make_workflow template+render with --trial {TRIAL} --goroot {GOROOT}")


if __name__ == "__main__":
    unittest.main()
