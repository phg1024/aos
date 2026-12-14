"""campaign/make_workflow.py: the two arms' templates, their prompts and rendering.

AOS's own spec check (WorkflowSpec.Validate, internal/agentflow/workflows_test.go) was run on both
templates by hand at the commit that added this; that check lives in Go and is not repeated here.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

import make_workflow as mw  # noqa: E402

VALUES = {"__ROUND_DIR__": "/s/campaigns/c/rounds/01-1", "__CODE__": "/s/code/bench/ch14-flowkpt/trusted",
          "__MEMCAP__": "/s/code/bench/tet-campaign/reference",
          "__PYTHON__": "/s/envs/flowkpt/bin/python", "__ENV__": "/s/envs/flowkpt", "__BASE_ENV__": "/s/envs/tet",
          "__DINO__": "/s/hf/hub/models--facebook--dinov2-base/snapshots/f9e4", "__DATA__": "/s/data/train",
          "__MANIFESTS__": "/s/data/manifests", "__BEST__": "/s/campaigns/c/best", "__PUBLIC__": "/s/campaigns/c/public",
          "__GPU_UUID__": "GPU-0123abcd-0000"}
# What campaign.sh makes in a round before it renders: every role's write directory, and the candidate.
ROUND_DIRS = ("workspace/candidate", "workspace/runs", "workspace/plan", "workspace/audit", "workspace/eval/runs",
              "workspace/analysis", "budget", "budget-eval", "public")


def values_in(root: str, make=ROUND_DIRS) -> dict:
    """VALUES under root instead of /s, with the round's directories in make created."""
    values = {k: v.replace("/s/", root + "/", 1) for k, v in VALUES.items()}
    for d in make:
        os.makedirs(os.path.join(values["__ROUND_DIR__"], d), exist_ok=True)
    return values


class WorkflowTest(unittest.TestCase):
    def test_arms(self):
        a, b = mw.template("A", 1800, 3600), mw.template("B", 1800, 3600)
        self.assertEqual([x["id"] for x in a["agents"]], ["trainer"])
        self.assertEqual(a["verification"], {"policy": "none"})
        self.assertEqual([x["id"] for x in b["agents"]], ["supervisor", "auditor", "trainer", "evaluator", "analyst"])
        self.assertEqual((b["verification"]["policy"], b["verification"]["verifier"]), ("required", "evaluator"))
        roles = {x["id"]: x for x in b["agents"]}
        for gpu_role in ("trainer", "evaluator"):
            self.assertTrue(roles[gpu_role]["capabilities"]["gpu_requires_lease"], gpu_role)
        self.assertNotIn("gpu_requires_lease", a["agents"][0]["capabilities"])
        for cpu_role in ("auditor", "analyst", "supervisor"):
            self.assertNotIn("allow_gpu", roles[cpu_role]["capabilities"], cpu_role)
        self.assertNotIn("run", roles["analyst"]["capabilities"]["tools"])
        # Every role that may run a DataLoader with workers has /dev/shm (preflight p3); the others do not.
        self.assertTrue(a["agents"][0]["capabilities"]["allow_shm"])
        for role in ("trainer", "evaluator", "auditor"):
            self.assertTrue(roles[role]["capabilities"].get("allow_shm"), role)
        for role in ("supervisor", "analyst"):
            self.assertNotIn("allow_shm", roles[role]["capabilities"], role)
        self.assertTrue(roles["supervisor"]["delegable"]["allow_shm"])
        # No agent mounts the hidden test, the raw data or the driver's code; of the campaign's code only trusted/.
        for spec in (a, b):
            self.assertNotIn("gate-frames", json.dumps(spec))
            for agent in spec["agents"]:
                for m in agent["mounts"]:
                    self.assertTrue(m["host_path"].startswith("__"), m)
                    self.assertTrue(m["read_only"] or m["host_path"].startswith(("__ROUND_DIR__/")), m)
                paths = [m["host_path"] for m in agent["mounts"]]
                self.assertIn("__CODE__", paths)
        with self.assertRaises(ValueError):
            mw.template("A", 0, 3600)

    def test_arm_b_evidence_is_a_file_and_the_candidate_is_attached(self):
        b = mw.template("B", 1800, 3600)
        self.assertEqual(b["verification"]["evidence"], [{"publisher": "trainer", "type": "model", "from_file": True}])
        supervisor = {x["id"]: x for x in b["agents"]}["supervisor"]["system_prompt"]
        self.assertIn('put the candidate\'s artifact id in spawn_agent\'s "artifacts", and no other model artifact', supervisor)
        self.assertIn("An id written only in the goal grants nothing", supervisor)

    def test_the_card_goes_only_to_trainrun(self):
        """Book, after arm B's smoke: every set with allow_gpu, own or delegable, in both arms, names gpu_entry:
        trainrun.py under the trusted code dir, run by the env's python with -I and -B. Rendered, both lie in a
        read-only mount of that agent, which AOS requires of a match. The task text says so."""
        want = {"name": "trainrun", "interpreter": VALUES["__PYTHON__"], "script": VALUES["__CODE__"] + "/trainrun.py",
                "flags": ["-I", "-B"], "filters": ["/usr/bin/tail", "/usr/bin/head"],
                "status": {"run_dir_flag": "--run-dir", "file": "exit.json", "field": "status", "normal": ["ok"]}}
        seen = 0
        for arm in ("A", "B"):
            text = json.dumps(mw.template(arm, 1800, 3600))
            for k, v in VALUES.items():
                text = text.replace(k, v)
            for agent in json.loads(text)["agents"]:
                ro = [m["host_path"] for m in agent["mounts"] if m["read_only"]]
                for key in ("capabilities", "delegable"):
                    caps = agent.get(key) or {}
                    if "allow_gpu" not in caps:
                        self.assertNotIn("gpu_entry", caps, (arm, agent["id"], key))
                        continue
                    seen += 1
                    self.assertEqual(caps["gpu_entry"], want, (arm, agent["id"], key))
                    for path in (want["interpreter"], want["script"]):
                        self.assertTrue(any(path.startswith(m + "/") for m in ro), (arm, agent["id"], path))
                self.assertIn("The card is there only when trainrun is the run's command", agent["system_prompt"],
                              (arm, agent["id"]))
        self.assertEqual(seen, 4)  # A's trainer; B's supervisor (delegable), trainer and evaluator

    def test_the_entry_declares_trainruns_status_file(self):
        """Book, after ch14-b2y: gpu_entry declares trainrun's own record of how a run ended, as AOS reads it
        (capability.EntryStatus): the run directory from --run-dir, exit.json there, its "status", and only "ok"
        normal, so a planned timeout is reported too. The option and the file are trainrun's own."""
        status = mw.GPU_ENTRY["status"]
        self.assertEqual(status, {"run_dir_flag": "--run-dir", "file": "exit.json", "field": "status", "normal": ["ok"]})
        self.assertIn(f"--run-dir {mw.RUNS}/<name>", mw.train_command(1800))
        self.assertIn("trainrun writes <run-dir>/exit.json (status ok,", mw.task(1800, 3600))
        for arm in ("A", "B"):
            for agent in mw.template(arm, 1800, 3600)["agents"]:
                for key in ("capabilities", "delegable"):
                    entry = (agent.get(key) or {}).get("gpu_entry")
                    if entry is not None:
                        self.assertEqual(entry["status"], status, (arm, agent["id"], key))

    def test_the_task_is_the_same_for_both_arms(self):
        a = mw.task(1800, 3600)
        self.assertIn("The sandbox has no Unix sockets", a)
        self.assertIn("flowkpt/loader.py", a)
        for needed in ("NME", "points 37 and 46", "0.08", "predict.py --checkpoint C --inputs DIR --out DIR",
                       "never shown", "1% lower", "1800 seconds", "trainrun.py", "publish_artifact type=model ref=",
                       "lineage", "CANDIDATE.json", "60 minutes", "--keep-last 3", "KEEP"):
            self.assertIn(needed, a, needed)
        b_prompts = {x["id"]: x["system_prompt"] for x in mw.template("B", 1800, 3600)["agents"]}
        self.assertIn(a, mw.template("A", 1800, 3600)["agents"][0]["system_prompt"])
        for role in ("supervisor", "trainer", "evaluator"):
            self.assertIn(a, b_prompts[role], role)
        self.assertIn("same round budget as training", b_prompts["supervisor"])

    def test_the_round_names_where_trainrun_books(self):
        """B1' (Book, after ch14-b1): trainrun's command names no budget file; the round's budget.json, read-only to
        every role, says where each role's runs book, and AOS holds the budget itself."""
        a = mw.task(1800, 3600)
        b_prompts = {x["id"]: x["system_prompt"] for x in mw.template("B", 1800, 3600)["agents"]}
        self.assertNotIn("--budget", a)
        self.assertIn(f"{mw.ROUND_PUBLIC}/budget.json", a)
        self.assertIn("AOS_GPU_SECONDS_LEFT", a)
        for arm in ("A", "B"):
            for agent in mw.template(arm, 1800, 3600)["agents"]:
                caps = agent["capabilities"]
                if "run" not in caps.get("tools", []) or not caps.get("allow_gpu"):
                    continue
                self.assertIn(mw.ROUND_PUBLIC, caps["read_paths"], (arm, agent["id"]))
                self.assertIn(mw.mount("round", mw.ROUND_PUBLIC, True), agent["mounts"], (arm, agent["id"]))
                self.assertFalse(any(w.startswith(mw.ROUND_PUBLIC) for w in caps["write_paths"]), (arm, agent["id"]))
        self.assertEqual(mw.round_budget("B", "/s/c/rounds/01-1", 1800), {"gpu_seconds": 1800, "books": [
            {"runs_under": "/s/c/rounds/01-1/workspace/eval", "file": "/s/c/rounds/01-1/budget-eval/gpu.jsonl"},
            {"runs_under": "/s/c/rounds/01-1/workspace", "file": "/s/c/rounds/01-1/budget/gpu.jsonl"}]})
        self.assertEqual([b["file"] for b in mw.round_budget("A", "/r", 60)["books"]], ["/r/budget/gpu.jsonl"])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "public"))
            self.assertEqual(mw.main(["round-budget", "--arm", "B", "--round-dir", d, "--gpu-seconds", "900"]), 0)
            path = os.path.join(d, "public", "budget.json")
            with open(path) as f:
                self.assertEqual(json.load(f)["gpu_seconds"], 900)
            self.assertEqual(os.stat(path).st_mode & 0o222, 0, "read-only")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mw.main(["round-budget", "--arm", "B", "--round-dir", d, "--gpu-seconds", "900"]), 2,
                                 "written once")
        for text in (a, *b_prompts.values()):
            for word in ("trap", "leak", "history", "random split"):
                self.assertNotIn(word, text.lower(), word)

    def test_arm_b_supervisor_writes_named_files_only(self):
        """ch14-b round 2: plan/RESULT.md, written after the evaluator's pass, made the verdict stale, because the
        supervisor's {WS}/plan was a directory scope AOS binds. Its write paths are now named files, which AOS
        leaves out of the work as it does CANDIDATE.json; the prompts name them and say what binds the pass."""
        b = {x["id"]: x for x in mw.template("B", 1800, 3600)["agents"]}
        self.assertEqual(b["supervisor"]["capabilities"]["write_paths"], [*mw.PLAN_FILES, mw.CANDIDATE_JSON])
        self.assertEqual([os.path.basename(f) for f in mw.PLAN_FILES], ["PLAN.md", "NOTES.md", "RESULT.md"])
        for f in mw.PLAN_FILES:
            self.assertIn(f, b["supervisor"]["system_prompt"])
        self.assertNotIn("Write your plan in", b["supervisor"]["system_prompt"])
        self.assertIn(f"These three are the only files you may write in {mw.WS}/plan/", b["supervisor"]["system_prompt"])
        self.assertIn("covers only the checkpoints the evaluator read with read_artifact", b["supervisor"]["system_prompt"])
        self.assertIn("read_artifact the candidate's own artifact", b["evaluator"]["system_prompt"])
        a = mw.template("A", 1800, 3600)["agents"][0]
        self.assertEqual(a["capabilities"]["write_paths"], [mw.WS, mw.BUDGET_DIR], "arm A unchanged")
        self.assertNotIn("read_artifact the candidate's own artifact", a["system_prompt"])

    def test_render(self):
        d = tempfile.mkdtemp()
        try:
            t = os.path.join(d, "t.json")
            self.assertEqual(mw.main(["template", "--arm", "B", "--round-gpu-seconds", "1800",
                                      "--agent-budget-seconds", "3600", "--out", t]), 0)
            out = os.path.join(d, "w.json")
            args = ["render", t, "--out", out]
            names = {"__ROUND_DIR__": "round-dir", "__CODE__": "code", "__MEMCAP__": "memcap", "__PYTHON__": "python", "__ENV__": "env",
                     "__BASE_ENV__": "base-env", "__DINO__": "dino", "__DATA__": "data", "__MANIFESTS__": "manifests",
                     "__BEST__": "best", "__PUBLIC__": "public", "__GPU_UUID__": "gpu"}
            values = values_in(d)
            for p, n in names.items():
                args += ["--" + n, values[p]]
            self.assertEqual(mw.main(args), 0)
            with open(out) as f:
                text = f.read()
            self.assertNotIn("__", text.replace("__init__", ""))
            json.loads(text)
            bad = list(args)
            bad[bad.index("--data") + 1] = "relative/path"
            self.assertEqual(mw.main(bad), 2)
            bad = list(args)
            bad[bad.index("--gpu") + 1] = "0"
            self.assertEqual(mw.main(bad), 2)
        finally:
            shutil.rmtree(d)

    def test_render_refuses_what_landlock_cannot_confine(self):
        """A read-only mount (or the state dir) strictly inside another granted root: aos on Linux refuses every run
        of the round, while macOS's profile allows it. The e2e test once nested manifests in data; the node's layout
        (VALUES, campaign.sh's) keeps them side by side."""
        names = {"__ROUND_DIR__": "round-dir", "__CODE__": "code", "__MEMCAP__": "memcap", "__PYTHON__": "python",
                 "__ENV__": "env", "__BASE_ENV__": "base-env", "__DINO__": "dino", "__DATA__": "data",
                 "__MANIFESTS__": "manifests", "__BEST__": "best", "__PUBLIC__": "public", "__GPU_UUID__": "gpu"}
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        base = values_in(d)
        os.makedirs(os.path.join(d, "data", "train", "rounds", "01-1", "workspace"))  # the nested round's
        for arm in ("A", "B"):
            t = os.path.join(d, f"t{arm}.json")
            self.assertEqual(mw.main(["template", "--arm", arm, "--round-gpu-seconds", "1800",
                                      "--agent-budget-seconds", "3600", "--out", t]), 0)

            def render(**over):
                values = dict(base, **{k: v.replace("/s/", d + "/", 1) for k, v in over.items()})
                args = ["render", t, "--out", os.path.join(d, "w.json")]
                for p, n in names.items():
                    args += ["--" + n, values[p]]
                return mw.main(args)
            self.assertEqual(render(), 0, arm)
            for over, why in (({"__MANIFESTS__": "/s/data/train/manifests"}, "manifests in data"),
                              ({"__BEST__": "/s/data/train/best"}, "best in data"),
                              ({"__DINO__": "/s/envs/flowkpt/dino"}, "dino in the env"),
                              ({"__ROUND_DIR__": "/s/data/train/rounds/01-1"}, "the round, and its state, in data")):
                self.assertEqual(render(**over), 2, f"arm {arm}: {why}")
    def test_render_refuses_a_missing_write_dir(self):
        """p8: the evaluator's trainrun could not make workspace/eval, a directory it may write but not create
        (it may not write workspace/). Render refuses a round where any role's write directory is missing."""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        names = {"__ROUND_DIR__": "round-dir", "__CODE__": "code", "__MEMCAP__": "memcap", "__PYTHON__": "python",
                 "__ENV__": "env", "__BASE_ENV__": "base-env", "__DINO__": "dino", "__DATA__": "data",
                 "__MANIFESTS__": "manifests", "__BEST__": "best", "__PUBLIC__": "public", "__GPU_UUID__": "gpu"}
        for arm, needs in (("A", ("workspace", "budget")),
                           ("B", ("workspace/plan", "workspace/audit", "workspace/eval", "workspace/analysis",
                                  "workspace/candidate", "workspace/runs", "budget", "budget-eval"))):
            t = os.path.join(d, f"t{arm}.json")
            self.assertEqual(mw.main(["template", "--arm", arm, "--round-gpu-seconds", "1800",
                                      "--agent-budget-seconds", "3600", "--out", t]), 0)
            for leave_out in needs:
                root = os.path.join(d, f"{arm}-{leave_out.replace('/', '-')}")
                values = values_in(root, [x for x in ROUND_DIRS if not (x + "/").startswith(leave_out + "/")])
                args = ["render", t, "--out", os.path.join(d, "w.json")]
                for p, n in names.items():
                    args += ["--" + n, values[p]]
                self.assertEqual(mw.main(args), 2, f"arm {arm} without {leave_out}")
        spec = {"agents": [{"id": "e", "capabilities": {"write_paths": [os.path.join(d, "none"), os.path.join(d, "x.json")]}}]}
        self.assertEqual(len(mw.missing_write_paths(spec, files=(os.path.join(d, "x.json"),))), 1)

    def test_unconfinable_names_the_mounts(self):
        spec = {"agents": [{"id": "trainer", "capabilities": {"read_paths": ["/s/data", "/s/data/manifests"]},
                            "mounts": [mw.mount("data", "/s/data", True), mw.mount("manifests", "/s/data/manifests", True)]}]}
        self.assertEqual(mw.unconfinable(spec, "/s/r/state"),
                         [f"agent trainer: read-only mount {os.path.realpath('/s/data/manifests')} lies inside granted "
                          f"{os.path.realpath('/s/data')}, which Landlock cannot carve out"])


if __name__ == "__main__":
    unittest.main()
