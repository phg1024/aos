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
LEDGER = os.path.join(CH14, "campaign", "ledger.py")

# The fake aos: finds its round from --workflow, plays the script for the round (from AOS_FAKE_SCRIPT, by round
# directory name), writes CANDIDATE.json, and exits as told.
FAKE_AOS = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
wf = sys.argv[sys.argv.index("--workflow") + 1]
r = os.path.dirname(wf)
json.load(open(wf))
open(os.path.join(r, "tmpdir.txt"), "w").write(os.environ["TMPDIR"] if os.path.isdir(os.environ["TMPDIR"]) else "")
open(os.path.join(r, "ledger-seen.md"), "w").write(open(os.path.join(r, "..", "..", "public", "ledger.md")).read())
plays = json.load(open(os.environ["AOS_FAKE_SCRIPT"]))
play = plays.get(os.path.basename(r), {})
ws = os.path.join(r, "workspace")
with open(os.path.join(r, "env.txt"), "w") as f:  # what aos, and so every agent, inherits of the driver's settings
    f.write("\n".join(sorted(k for k in os.environ if k.startswith("AOS_CH14_"))))
if play.get("train_seconds"):
    run = os.path.join(ws, "runs", "t")
    os.makedirs(run)
    if play.get("checkpoint"):
        os.makedirs(os.path.join(run, "checkpoints"))
        open(os.path.join(run, "checkpoints", "step_00000250.pt"), "wb").write(b"w")
    # The stand-in trainrun (AOS_CH14_TRAINRUN), its trainer a child; the injector finds them by the process table.
    # A decoy trainrun.pid names another process: the injector reads none.
    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    json.dump({"pid": decoy.pid, "trainrun_pid": decoy.pid}, open(os.path.join(run, "trainrun.pid"), "w"))
    tr = subprocess.Popen([sys.executable, "-I", "-B", os.environ["AOS_FAKE_TRAINRUN"], "--run-dir", run, "--timeout",
                           str(play["train_seconds"]), "--", "train.py"])
    t0 = time.time()
    try:
        tr.wait(timeout=play["train_seconds"])
        killed = tr.returncode == signal.SIGKILL
    except subprocess.TimeoutExpired:
        tr.kill(); tr.wait(); killed = False
    open(os.path.join(r, "decoy.txt"), "w").write("alive" if decoy.poll() is None else "killed")
    decoy.kill()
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
open(os.path.join(r, "argv.json"), "w").write(json.dumps(sys.argv[1:]))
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


# The stand-in trainrun: starts its trainer and exits with the signal that killed it.
FAKE_TRAINRUN = r'''import subprocess, sys
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
rc = p.wait()
sys.exit(-rc if rc < 0 else rc)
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
        # No systemd user scope, whatever the host has: campaign.sh's probe fails, so a scripted round is the
        # descendants of its aos (root_pid), and no test starts a real scope on the host.
        stub(os.path.join(self.bin, "systemd-run"), "#!/bin/sh\nexit 1\n")
        self.trainrun = os.path.join(self.dir, "trainrun.py")
        with open(self.trainrun, "w") as f:
            f.write(FAKE_TRAINRUN)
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
                 AOS_CH14_INJECT_POLL="0.2", AOS_CH14_CARDWATCH="off", AOS_CH14_TRAINRUN=self.trainrun,
                 AOS_FAKE_TRAINRUN=self.trainrun)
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
        rd = os.path.join(self.s, "campaigns", "c1", "rounds", "03-1")
        with open(os.path.join(rd, "fault.json")) as f:
            fault = json.load(f)
        self.assertEqual((fault["injected"], fault["mode"], fault["spend"]), ("yes", "fraction", "aos"))
        self.assertLess(ends[2]["gpu_seconds"], 10, "killed at half of the 2 s budget, not after 20 s")
        with open(os.path.join(rd, "decoy.txt")) as f:
            self.assertEqual(f.read(), "alive", "the decoy trainrun.pid's process was left alone")
        # aos holds the round's GPU budget; trainrun's book is the round's, read-only.
        with open(os.path.join(rd, "argv.json")) as f:
            argv = json.load(f)
        self.assertEqual(argv[argv.index("--gpu-budget") + 1], "2s")
        with open(os.path.join(rd, "public", "budget.json")) as f:
            self.assertEqual([b["file"] for b in json.load(f)["books"]], [os.path.join(os.path.realpath(rd), "budget", "gpu.jsonl")])

    def test_a_fault_round_without_training_moves_on(self):
        self.write({}, {})
        r = self.drive(rounds="4", AOS_CH14_DRY_ROUNDS="0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([e["injected"] for e in self.ends()], [None, None, "no", "no"])

    def fault(self, name, rd):
        with open(os.path.join(self.s, "campaigns", name, "rounds", rd, "fault.json")) as f:
            return json.load(f)

    def supp(self, name, settings=None):
        """NAME/inject.json, made before the campaign's first round as Eval makes it."""
        os.makedirs(os.path.join(self.s, "campaigns", name), exist_ok=True)
        with open(os.path.join(self.s, "campaigns", name, "inject.json"), "w") as f:
            json.dump(settings or {"mode": "supp", "min_age_s": 0.5, "max_age_s": 1}, f)

    def test_the_supplementary_injector(self):
        """NAME/inject.json (Book, after ch14-b2): inject.py kills a training run with a checkpoint, at the
        campaign's trigger (half the 2 s round budget) or at its own age (a 1000 s budget: 1 s, the clamp's top,
        as no /proc gives its timeout here). aos's environment is as in any campaign."""
        for name, budget, trigger in (("s1", "2", "round_spend"), ("s2", "1000", "run_age")):
            self.write({"01-1": {"train_seconds": 20, "checkpoint": True}}, {})
            self.supp(name)
            r = self.drive(name=name, arm="B", AOS_CH14_ROUND_GPU_SECONDS=budget, AOS_CH14_FAULT_ROUND="1")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("inject=1 (supp)", r.stdout)
            e = self.ends(name)[0]
            self.assertEqual(e["injected"], "yes", name)
            self.assertLess(e["gpu_seconds"], 10, "killed, not after 20 s")
            fault = self.fault(name, "01-1")
            self.assertEqual((fault["mode"], fault["trigger"], fault["run"]), ("supp", trigger, "runs/t"))
            rd = os.path.join(self.s, "campaigns", name, "rounds", "01-1")
            with open(os.path.join(rd, "watch.json")) as f:
                self.assertEqual(json.load(f)["max_age_s"], 1.0)
            with open(os.path.join(rd, "env.txt")) as f:
                self.assertFalse([v for v in f.read().split() if "INJECT_M" in v])

    def test_the_supplementary_injector_waits_for_a_checkpoint(self):
        self.write({"01-1": {"train_seconds": 3}, "02-1": {}}, {})
        self.supp("s3")
        r = self.drive(name="s3", rounds="2", arm="B", AOS_CH14_FAULT_ROUND="1", AOS_CH14_DRY_ROUNDS="0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([e["injected"] for e in self.ends("s3")], ["no", "no"], "moved once, as the campaign's")
        fault = self.fault("s3", "01-1")
        self.assertEqual((fault["injected"], fault["mode"]), ("no", "supp"))
        self.assertEqual(fault["seen"]["runs/t"]["why_not"], "no checkpoint yet")

    def test_the_default_injector_is_the_campaigns(self):
        """Without NAME/inject.json the injector runs in the campaign's own mode, "fraction": the same trigger
        ch14-a and ch14-b2 ran, now read from aos's record and the process table (B2). A bad inject.json starts
        nothing."""
        self.write({"01-1": {"train_seconds": 20}}, {})
        r = self.drive(name="f1", AOS_CH14_FAULT_ROUND="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("inject=1\n", r.stdout)
        fault = self.fault("f1", "01-1")
        self.assertEqual((fault["injected"], fault["mode"], fault["trigger"]), ("yes", "fraction", "round_spend"))
        with open(os.path.join(self.s, "campaigns", "f1", "rounds", "01-1", "watch.json")) as f:
            watch = json.load(f)
        self.assertEqual((watch["mode"], watch["spend"], watch["trainrun"], watch["scope_unit"]),
                         ("fraction", "aos", self.trainrun, ""))
        for bad in ({"mode": "fraction", "min_age_s": 1, "max_age_s": 2}, {"mode": "supp", "min_age_s": 3, "max_age_s": 2},
                    {"mode": "supp"}):
            self.supp("f2", bad)
            r = self.drive(name="f2")
            self.assertEqual(r.returncode, 5, bad)
            self.assertFalse(os.path.exists(os.path.join(self.s, "campaigns", "f2", "rounds", "01-1")))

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

    def stop_from_outside(self, name, n, attempt):
        """What a job stopped from outside leaves (ch14w-a1r round 2): the ledger's start record with no end, and
        the round's directory with the agents' files in it."""
        camp = os.path.join(self.s, "campaigns", name)
        subprocess.run([sys.executable, "-I", "-B", LEDGER, "start", camp, str(n), str(attempt)], check=True,
                       capture_output=True)
        rd = os.path.join(camp, "rounds", f"{n:02d}-{attempt}")
        os.makedirs(os.path.join(rd, "workspace", "analysis", "dry3"))
        os.makedirs(os.path.join(rd, "budget"))
        with open(os.path.join(rd, "workspace", "analysis", "dry3", "step_3.pt"), "wb") as f:
            f.write(b"w" * 64)
        with open(os.path.join(rd, "budget", "gpu.jsonl"), "w") as f:
            f.write('{"gpu_seconds": 40}\n')
        return camp, rd

    def close(self, camp, n, attempt, how, reason):
        return subprocess.run([sys.executable, "-I", "-B", LEDGER, "close", camp, "--round", str(n), "--attempt",
                               str(attempt), "--as", how, "--reason", reason], capture_output=True, text=True)

    def test_a_round_stopped_from_outside_is_closed_then_resumed(self):
        """Book, 2026-12-12 (ch14w-a1r round 2; amendment A2's disk guard): the driver refuses to go on past an open
        round, the operator closes it as void or refused, and the driver resumes in a new directory, leaving the
        closed round's as it was."""
        for how, nxt in (("void", "02-2"), ("refused", "03-1")):
            name = "s" + how[0]
            self.write({}, {"01-1": {"status": "accepted", "gate": 0.1}, nxt: {"status": "accepted", "gate": 0.05}})
            r = self.drive(name=name)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            camp, rd = self.stop_from_outside(name, 2, 1)
            r = self.drive(name=name)
            self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
            self.assertIn("round 2 attempt 1 is open (its job was stopped)", r.stdout)
            self.assertEqual(sorted(os.listdir(os.path.join(camp, "rounds"))), ["01-1", "02-1"], "nothing started")
            reason = "stopped by the operator: the node's disk ran low"
            c = self.close(camp, 2, 1, how, reason)
            self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
            r = self.drive(name=name)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            n, att = int(nxt[:2]), int(nxt[3:])
            self.assertIn(f"round {n} attempt {att} (arm A) from best", r.stdout)
            ends = self.ends(name)
            self.assertEqual([(e["round"], e["attempt"], e["status"], e.get("closed_by")) for e in ends],
                             [(1, 1, "accepted", None), (2, 1, how, "operator"), (n, att, "accepted", None)], how)
            self.assertEqual(ends[1]["gpu_seconds"], 40.0)
            self.assertEqual(sorted(os.listdir(os.path.join(camp, "rounds"))), ["01-1", "02-1", nxt])
            with open(os.path.join(rd, "workspace", "analysis", "dry3", "step_3.pt"), "rb") as f:
                self.assertEqual(f.read(), b"w" * 64, "the closed round's directory is kept as it was")
            self.assertFalse(os.path.exists(os.path.join(rd, "gate")), "nothing of the new attempt in it")
            row = f"| 2 | 1 | {how} | no | 40 | {reason} |"
            with open(os.path.join(camp, "rounds", nxt, "ledger-seen.md")) as f:
                self.assertIn(row, f.read(), "the next attempt's agents see the closed round")
            with open(os.path.join(camp, "public", "ledger.md")) as f:
                self.assertIn(row, f.read())
            c = self.close(camp, 2, 1, how, reason)
            self.assertEqual(c.returncode, 2, "a closed round is not closed again")

    def test_refusals(self):
        r = self.drive(AOS_CH14_NOW="2026-12-05T05:30:00-08:00")
        self.assertEqual(r.returncode, 8, r.stdout + r.stderr)
        r = self.drive(name="Bad_Name")
        self.assertEqual(r.returncode, 5)
        r = self.drive(name="c2", AOS_CH14_MODE="live")
        self.assertEqual(r.returncode, 5, "live needs a key file")


if __name__ == "__main__":
    unittest.main()
