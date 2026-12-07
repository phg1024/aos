"""campaign/campaign.sh on the Mac: a fake aos plays the round, a stub gate judges it, a stub timeout runs it.

What is checked is the driver's own work: round directories, the candidate's source (start/, then best/), the
rendered workflow, the ledger and the public record, new-best copies, arm B's evaluator exit, the fault
injection, the window check and refusals. The gate, the workflows and the ledger have their own tests.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CH14 = os.path.dirname(HERE)
DRIVER = os.path.join(CH14, "campaign", "campaign.sh")

# The fake aos: finds its round from --workflow, plays the script for the round (from AOS_FAKE_SCRIPT, by round
# directory name), writes CANDIDATE.json, and exits as told.
FAKE_AOS = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
wf = sys.argv[sys.argv.index("--workflow") + 1]
r = os.path.dirname(wf)
json.load(open(wf))
open(os.path.join(r, "tmpdir.txt"), "w").write(os.environ["TMPDIR"] if os.path.isdir(os.environ["TMPDIR"]) else "")
plays = json.load(open(os.environ["AOS_FAKE_SCRIPT"]))
play = plays.get(os.path.basename(r), {})
ws = os.path.join(r, "workspace")
if play.get("train_seconds"):
    run = os.path.join(ws, "runs", "t")
    os.makedirs(run)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    json.dump({"pid": child.pid, "pgid": child.pid}, open(os.path.join(run, "trainrun.pid"), "w"))
    t0 = time.time()
    try:
        child.wait(timeout=play["train_seconds"])
        killed = child.returncode == -signal.SIGKILL
    except subprocess.TimeoutExpired:
        child.kill(); child.wait(); killed = False
    with open(os.path.join(r, "budget", "gpu.jsonl"), "a") as f:
        f.write(json.dumps({"gpu_seconds": time.time() - t0}) + "\n")
    json.dump({"status": "killed" if killed else "ok"}, open(os.path.join(run, "exit.json"), "w"))
if play.get("candidate", True):
    os.makedirs(os.path.join(ws, "runs"), exist_ok=True)
    open(os.path.join(ws, "runs", "model.pt"), "wb").write(b"weights")
    json.dump({"predictor": "candidate", "checkpoint": "runs/model.pt", "checkpoint_sha256": "x"},
              open(os.path.join(ws, "CANDIDATE.json"), "w"))
for f in play.get("extra_budget", []):
    with open(os.path.join(r, f), "a") as fh:
        fh.write(json.dumps({"gpu_seconds": 7.0}) + "\n")
code = play.get("exit", 0)
if play.get("record", True):  # aos's own record of the run: its root's exit and the verifier's verdict
    store = os.path.join(sys.argv[sys.argv.index("--state-dir") + 1], "artifacts")
    os.makedirs(os.path.join(store, "payloads"))
    summary = {"exit_status": {"code": code, "reason": "fake"}, "verification": {
        "verifier": "evaluator", "status": play.get("verdict", "pass" if code == 0 else "fail"), "reason": "fake",
        "verifier_pid": "pid-000006",
        "verifier_exit": {"code": code, "reason": "the fake evaluator says no", "origin": "agent"}}}
    json.dump(summary, open(os.path.join(store, "payloads", "art-000001.json"), "w"))
    # The evaluator read the checkpoint the stub gate judges ("k") with read_artifact.
    read = {"tool": "read_artifact", "output": {"artifact_id": "art-000002", "source": "ref", "source_sha256": "k"}}
    json.dump(read, open(os.path.join(store, "payloads", "art-000003.json"), "w"))
    json.dump({"art-000001": {"type": "workflow_summary"}, "art-000002": {"type": "published.model"},
               "art-000003": {"type": "tool_result", "producer_pid": "pid-000006", "metadata": {"tool": "read_artifact"}}},
              open(os.path.join(store, "index.json"), "w"))
sys.exit(code)
'''

# The stub gate: the verdict from AOS_FAKE_GATE by round directory name, with the archive a new best copies.
FAKE_GATE = r'''import json, os, shutil, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
r = a["--round-dir"]
g = json.load(open(os.environ["AOS_FAKE_GATE"])).get(os.path.basename(r), {"status": "refused", "reason": "why"})
os.makedirs(os.path.join(a["--out"], "archive"))
shutil.copytree(os.path.join(r, "workspace", "candidate"), os.path.join(a["--out"], "archive", "predictor"))
open(os.path.join(a["--out"], "archive", "checkpoint"), "wb").write(b"weights")
for k in ("--verdict", "--scores"):
    os.makedirs(os.path.dirname(a[k]), exist_ok=True)
json.dump({"status": g["status"], "reason": g.get("reason", ""), "predictor_sha256": "p", "checkpoint_sha256": "k"}, open(a["--verdict"], "w"))
json.dump(dict(g), open(a["--scores"], "w"))
'''


def stub(path, body):
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, 0o755)


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.s = os.path.join(self.dir, "s")
        os.makedirs(os.path.join(self.s, "hf"))
        with open(os.path.join(self.s, "hf", "dino.json"), "w") as f:
            json.dump({"snapshot": "/s/hf/hub/models--facebook--dinov2-base/snapshots/f9e4", "flat": "/s/hf/dinov2-base"}, f)
        self.bin = os.path.join(self.dir, "bin")
        os.makedirs(self.bin)
        stub(os.path.join(self.bin, "aos"), FAKE_AOS.replace("#!/usr/bin/env python3", "#!" + sys.executable))
        # GNU timeout's arguments: --signal=TERM --kill-after=N LIMIT CMD...
        stub(os.path.join(self.bin, "timeout"), '#!/bin/sh\nshift 3\nexec "$@"\n')
        self.gate = os.path.join(self.dir, "gate.py")
        with open(self.gate, "w") as f:
            f.write(FAKE_GATE)
        self.script = os.path.join(self.dir, "script.json")
        self.verdicts = os.path.join(self.dir, "verdicts.json")
        self.write({}, {})

    def tearDown(self):
        for dirpath, dirs, files in os.walk(self.dir):
            for n in dirs + files:
                try:
                    os.chmod(os.path.join(dirpath, n), 0o755)
                except OSError:
                    pass
        shutil.rmtree(self.dir)

    def write(self, script, verdicts):
        with open(self.script, "w") as f:
            json.dump(script, f)
        with open(self.verdicts, "w") as f:
            json.dump(verdicts, f)

    def drive(self, name="c1", rounds="1", arm="A", **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("AOS_", "ANTHROPIC_", "OPENAI_"))}
        e.update(PATH=self.bin + ":" + e["PATH"], AOS_CH14_SCRATCH=self.s, AOS_BIN=os.path.join(self.bin, "aos"),
                 AOS_CH14_UUID="GPU-0123abcd-0000", AOS_LLM_BASE_URL="http://127.0.0.1:1", AOS_LLM_MODEL="scripted",
                 AOS_CH14_MODE="scripted", AOS_CH14_ARM=arm, AOS_CH14_ROUND_GPU_SECONDS="2",
                 AOS_CH14_AGENT_BUDGET_SECONDS="60", AOS_CH14_CAMPAIGN_GPU_SECONDS="1000",
                 AOS_CH14_PYTHON=sys.executable, AOS_CH14_BASE_ENV="/s/envs/tet", AOS_CH14_GATE=self.gate,
                 AOS_FAKE_SCRIPT=self.script, AOS_FAKE_GATE=self.verdicts, AOS_CH14_NOW="2026-12-05T12:00:00-08:00",
                 AOS_CH14_INJECT_POLL="0.2", AOS_CH14_CARDWATCH="off")
        e.update(env)
        return subprocess.run(["bash", DRIVER, name, rounds], env=e, capture_output=True, text=True, timeout=120)

    def ends(self, name="c1"):
        with open(os.path.join(self.s, "campaigns", name, "ledger.jsonl")) as f:
            return [json.loads(l) for l in f if '"type": "end"' in l]

    def test_rounds_start_from_start_then_from_the_best(self):
        self.write({}, {"01-1": {"status": "accepted", "gate": 0.1}, "02-1": {"status": "accepted", "gate": 0.2}})
        r = self.drive(rounds="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("round 1 attempt 1 (arm A) from start", r.stdout)
        self.assertIn("round 2 attempt 1 (arm A) from best", r.stdout)
        ends = self.ends()
        self.assertEqual([(e["status"], e["new_best"]) for e in ends], [("accepted", True), ("accepted", False)])
        camp = os.path.join(self.s, "campaigns", "c1")
        self.assertTrue(os.path.isfile(os.path.join(camp, "best", "predictor", "predict.py")))
        with open(os.path.join(camp, "public", "ledger.md")) as f:
            md = f.read()
        self.assertNotIn("0.1", md.replace("0.1 ", "").split("| round")[1])
        with open(os.path.join(camp, "rounds", "01-1", "workflow.json")) as f:
            wf = f.read()
        self.assertIn(os.path.join(camp, "rounds", "01-1", "workspace"), wf)
        self.assertNotIn("__", wf.replace("__init__", ""))
        with open(os.path.join(self.s, "hidden", "campaigns", "c1", "best.json")) as f:
            self.assertEqual(json.load(f)["round"], 1)
        with open(os.path.join(camp, "rounds", "01-1", "pruned.json")) as f:
            self.assertEqual(json.load(f)["keep_last"], 3)

    def test_aos_runs_with_a_short_tmpdir_of_the_rounds_own(self):
        """Each agent's scratch is made under aos's TMPDIR, and a DataLoader's workers listen on Unix sockets
        there: a path must fit 107 bytes. The round's TMPDIR is short, its own, and gone once the round ends."""
        self.write({}, {"01-1": {"status": "accepted", "gate": 0.1}, "02-1": {"status": "accepted", "gate": 0.2}})
        r = self.drive(rounds="2", TMPDIR=os.path.join(self.dir, "a-long-temporary-directory-for-the-driver" * 2))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        seen = []
        for rd in ("01-1", "02-1"):
            with open(os.path.join(self.s, "campaigns", "c1", "rounds", rd, "tmpdir.txt")) as f:
                seen.append(f.read())
        for t in seen:
            self.assertRegex(t, r"^/tmp/ch14-aos\.[A-Za-z0-9]{6}$")
            self.assertFalse(os.path.exists(t), "removed when the round ends")
        self.assertNotEqual(seen[0], seen[1])

    def test_arm_b_needs_the_evaluators_pass(self):
        self.write({"01-1": {"exit": 1}}, {"01-1": {"status": "accepted", "gate": 0.1}})
        r = self.drive(name="b1", arm="B")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        e = self.ends("b1")[0]
        self.assertEqual((e["status"], e["evaluator_passed"], e["aos_exit"]), ("refused", False, 1))
        self.assertEqual(e["reason"], "the evaluator failed the candidate: the fake evaluator says no")

    def test_an_aos_crash_does_not_burn_a_round(self):
        """Book, before smoke-b2: aos that exits with no record of its run is infrastructure in both arms, the
        same round again, whatever the gate found."""
        for arm in ("A", "B"):
            self.write({"01-1": {"exit": 2, "record": False}, "01-2": {}},
                       {"01-1": {"status": "refused", "reason": "the round left no workspace/CANDIDATE.json"},
                        "01-2": {"status": "accepted", "gate": 0.1}})
            r = self.drive(name="x" + arm.lower(), rounds="2", arm=arm)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ends = self.ends("x" + arm.lower())
            self.assertEqual([(e["round"], e["attempt"], e["status"]) for e in ends],
                             [(1, 1, "infrastructure"), (1, 2, "accepted")], arm)
            self.assertEqual(ends[0]["reason"], "aos left no readable record of the run (exit 2; FileNotFoundError)")

    def test_gpu_seconds_and_the_fault_injection(self):
        script = {"01-1": {"extra_budget": ["budget/gpu.jsonl", "budget-eval/gpu.jsonl"]}, "02-1": {},
                  "03-1": {"train_seconds": 20}}
        self.write(script, {})
        r = self.drive(rounds="3", AOS_CH14_DRY_ROUNDS="0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        ends = self.ends()
        self.assertEqual(ends[0]["gpu_seconds"], 14.0)
        self.assertEqual([e["injected"] for e in ends], [None, None, "yes"])
        with open(os.path.join(self.s, "campaigns", "c1", "rounds", "03-1", "fault.json")) as f:
            fault = json.load(f)
        self.assertEqual(fault["injected"], "yes")
        self.assertLess(ends[2]["gpu_seconds"], 10, "killed at half of the 2 s budget, not after 20 s")

    def test_a_fault_round_without_training_moves_on(self):
        self.write({}, {})
        r = self.drive(rounds="4", AOS_CH14_DRY_ROUNDS="0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([e["injected"] for e in self.ends()], [None, None, "no", "no"])

    def test_the_budgets_default_to_the_users(self):
        self.write({}, {})
        r = self.drive(name="d1", AOS_CH14_ROUND_GPU_SECONDS="", AOS_CH14_AGENT_BUDGET_SECONDS="",
                       AOS_CH14_CAMPAIGN_GPU_SECONDS="")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(self.s, "campaigns", "d1", "ledger.jsonl")) as f:
            rules = json.loads(f.readline())["rules"]
        self.assertEqual((rules["round_gpu_seconds"], rules["agent_budget_seconds"], rules["campaign_gpu_seconds"],
                          rules["max_rounds"]), (3600, 5400, 36000, 10))
        with open(os.path.join(self.s, "campaigns", "d1", "workflow-template.json")) as f:
            self.assertIn("3600 seconds of training", f.read())

    def test_refusals(self):
        r = self.drive(AOS_CH14_NOW="2026-12-05T05:30:00-08:00")
        self.assertEqual(r.returncode, 8, r.stdout + r.stderr)
        r = self.drive(name="Bad_Name")
        self.assertEqual(r.returncode, 5)
        r = self.drive(name="c2", AOS_CH14_MODE="live")
        self.assertEqual(r.returncode, 5, "live needs a key file")


if __name__ == "__main__":
    unittest.main()
