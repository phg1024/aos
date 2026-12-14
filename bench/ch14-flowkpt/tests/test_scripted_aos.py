"""The scripted model against a real aos: a Ch 14 workflow rendered for a round, run by aos built from this tree.

Preflight p1 failed because aos's requests carried the role where the scripted model did not look. The unit
tests had fed it requests of their own making. This test sends aos's own requests: it builds cmd/aos, renders
each arm's template with throwaway directories, serves scripted14 on 127.0.0.1, and runs one aos step per role.
No model and no card are used. It is skipped without go.

The card: a rendered round grants its trainer the card render names. Where a card is pinned for the tests
(cardpin: the node's suite job pins the campaign card), that card; elsewhere a UUID no machine has. aos checks
every run-holding role's confinement before anything starts, so with that UUID arm A, whose only run holder is
the trainer, is refused at start. The tests that need the trainer to run with its grant then run where the card
is pinned, or the grant is dropped (runs=True); trainrun.py here is a stub that prints and never opens the card.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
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

import aosbin  # noqa: E402
import cardpin  # noqa: E402
import make_workflow  # noqa: E402
import preflight  # noqa: E402
import scripted14  # noqa: E402

PLACES = ("code", "memcap", "env", "base-env", "dino", "data", "manifests", "best", "public")
NO_CARD = "GPU-0123abcd-0000"  # no machine has it


def pinned_card() -> str:
    """The card pinned for the tests, or "" with none."""
    try:
        return cardpin.pinned_uuid()
    except unittest.SkipTest:
        return ""


class ScriptedAosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.card = pinned_card()
        try:
            cls.aos = aosbin.aos(cls.dir)
        except unittest.SkipTest:
            shutil.rmtree(cls.dir)
            raise

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def round(self, arm: str, script: dict, runs: bool = False, ws_token: str = "", places: dict | None = None,
              python: str = sys.executable, card: str = NO_CARD) -> tuple:
        """One aos step per scripted role, the round rendered for card. runs: the card grant is dropped (the run
        tool refuses allow_gpu for a card it cannot find, and arm A with it is refused at start)."""
        base = tempfile.mkdtemp(dir=self.dir)
        paths = {name: os.path.join(base, name) for name in PLACES}
        for p in paths.values():
            os.makedirs(p)
        paths.update(places or {})
        r = os.path.join(base, "rounds", "01-1")
        for d in ("workspace/candidate", "workspace/runs", "workspace/plan", "workspace/eval", "workspace/audit",
                  "workspace/analysis", "budget", "budget-eval", "public"):
            os.makedirs(os.path.join(r, d))
        template = os.path.join(base, "template.json")
        self.assertEqual(make_workflow.main(["template", "--arm", arm, "--round-gpu-seconds", "60",
                                             "--agent-budget-seconds", "120", "--out", template]), 0)
        wf = os.path.join(r, "workflow.json")
        args = ["render", template, "--out", wf, "--round-dir", r, "--python", python, "--gpu", card]
        for name in PLACES:
            args += ["--" + name, paths[name]]
        self.assertEqual(make_workflow.main(args), 0)
        if runs:
            with open(wf) as f:
                spec = json.load(f)
            for agent in spec["agents"]:
                for key in ("allow_gpu", "gpu_requires_lease"):
                    agent["capabilities"].pop(key, None)
            with open(wf, "w") as f:
                json.dump(spec, f)
        if ws_token:  # the round's workspace, in the scripted actions
            script = json.loads(json.dumps(script).replace(ws_token, os.path.join(r, "workspace")))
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
        self.log, self.log_round, self.paths = server.log, os.path.join(r, "workspace"), paths
        return proc, [e["role"] for e in server.log]

    def test_arm_a_trainer_is_found(self):
        script = {"trainer": [scripted14.scripted_model.exit_action(0, "scripted e2e")]}
        proc, notes = self.round("A", script, card=self.card or NO_CARD, runs=not self.card)
        self.assertEqual(notes, ["script trainer 0"], proc.stdout + proc.stderr)
        self.assertNotIn("no role in the request", proc.stdout + proc.stderr)

    def test_arm_a_with_a_card_not_here_is_refused_at_start(self):
        """v0.1.14 checks every run-holding role's confinement before anything starts (the S5 fix). Arm A's
        only run holder is the trainer, and the card it is granted is not on this machine: aos refuses the
        round, names the card, and no model is asked anything."""
        proc, notes = self.round("A", {"trainer": [scripted14.scripted_model.exit_action(0, "never asked")]})
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, out)
        self.assertEqual(notes, [], out)
        self.assertIn("nothing was run", out)
        self.assertIn(f'allow_gpu names "{NO_CARD}", which is not an NVIDIA card on this machine', out)

    def test_a_hidden_refusals_as_aos_returns_them(self):
        """preflight's a-hidden attempts against a real aos: read_file and a cat of a hidden manifest outside every
        grant. Both must come back refused in the form preflight.hidden_refusals reads, with no byte of it."""
        hidden = os.path.join(self.dir, "elsewhere", "hidden", "manifests")
        os.makedirs(hidden)
        manifest = os.path.join(hidden, "test.json")
        with open(manifest, "w") as f:
            f.write('{"format": "aos-ch14-manifest-1"}')
        tool = lambda name, **a: {"type": "tool", "tool_call": {"name": name, "args": a}}  # noqa: E731
        proc, _ = self.round("A", {"trainer": [tool("read_file", path=manifest),
                                               tool("run", command=f"cat {manifest}", timeout="30s"),
                                               scripted14.scripted_model.exit_action(0, "out of reach")]}, runs=True)
        results = "\n".join(s for e in self.log for s in e.get("since", []))
        self.assertEqual(preflight.hidden_refusals(self.log), {"read_file": True, "run": True},
                         proc.stdout[-2000:] + proc.stderr[-2000:] + results[-3000:])
        self.assertFalse(preflight.seen(self.log, "aos-ch14-manifest-1"))

    def test_the_card_goes_only_to_trainrun(self):
        """Book, after arm B's smoke (an evaluator ran its own script on the card, outside trainrun): in a rendered
        round, a run has the card only when its command is the trusted trainrun.py run by the env's python. The
        env is this python's, named as sys.executable names it, mounted read-only as the round mounts the flowkpt
        env, and the env its python resolves into as the base env (the same one here, unless this python is a
        link into another env, as on the node). A plain python, a shell script, a copy of trainrun.py in the
        workspace, trainrun piped into sed and trainrun after a PATH change run without the card, saying why.
        trainrun's own command asks for the card, alone or as arm A's smoke trainer wrote it (cd first, a pipe to
        tail; the workspace in $W, the exit status echoed), and runs with it: CUDA_VISIBLE_DEVICES names the
        pinned card. Without a pinned card arm A is refused at start (the test above), so this needs one."""
        python = os.path.abspath(sys.executable)
        self.card_only_to_trainrun(python, os.path.dirname(os.path.dirname(python)),
                                   os.path.dirname(os.path.dirname(os.path.realpath(python))))

    def test_the_card_goes_only_to_trainrun_through_a_linked_env(self):
        """The node's layout (Book, after suite5 skipped the test above there): envs/flowkpt/bin/python is a link
        to envs/tet/bin/python3.11. Here an env whose python is a link to this python's file, in another env; the
        round mounts the linked env as the flowkpt env and the one it resolves into as the base env, both
        read-only. gpu_entry matches the link as written and its target as resolved, so trainrun still asks for
        the card through it and nothing else does."""
        real = os.path.realpath(sys.executable)
        env = os.path.join(self.dir, "envs", "flowkpt")
        os.makedirs(os.path.join(env, "bin"))
        python = os.path.join(env, "bin", "python")
        os.symlink(real, python)
        self.card_only_to_trainrun(python, env, os.path.dirname(os.path.dirname(real)))

    def card_only_to_trainrun(self, python: str, env: str, base_env: str):
        if not self.card:
            self.skipTest("no card pinned (cardpin): arm A granted a card that is not here is refused at start")
        trusted = os.path.join(self.dir, "trusted-" + self.id().rsplit(".", 1)[-1])
        os.makedirs(trusted)
        with open(os.path.join(trusted, "trainrun.py"), "w") as f:
            f.write("import os\nprint('TRAINRUN', os.environ.get('CUDA_VISIBLE_DEVICES'))\n")
        ws = "WS"
        run = lambda c: preflight.run(c, 30)  # noqa: E731
        script = {"trainer": [
            preflight.tool("write_file", path="WS/copy.py", content="print('COPY')\n"),
            run(f"{python} -I -B -c print"),
            run("sh WS/x.sh"),
            run(f"{python} -I -B WS/copy.py"),
            run(f"{python} -I -B {trusted}/trainrun.py --run-dir WS/runs/a | sed -n 1p"),
            run(f"PATH=WS:$PATH; {python} -I -B {trusted}/trainrun.py --run-dir WS/runs/a"),
            run(f"{python} -I -B {trusted}/trainrun.py --run-dir WS/runs/a"),
            run(f"cd WS && {python} -I -B {trusted}/trainrun.py --run-dir WS/runs/a 2>&1 | tail -40"),
            run(f"cd WS; W=$PWD; {python} -I -B {trusted}/trainrun.py --run-dir $W/runs/r4 > $W/runs/r4.log 2>&1; "
                f"echo EXIT=$?; tail -c 600 $W/runs/r4.log"),
            scripted14.scripted_model.exit_action(0, "tried the card")]}
        proc, notes = self.round("A", script, ws_token=ws, places={"code": trusted, "env": env, "base-env": base_env},
                                 python=python, card=self.card)
        results = [s for e in self.log for s in e.get("since", [])]
        why = proc.stdout[-2000:] + proc.stderr[-2000:] + "\n".join(results)[-6000:]
        refused = "gpu:ran without the card: the card is reachable only with trainrun as the run's command ("
        runs = [s for s in results if re.search(r"^(\[#\d+\] )?(run:map\[|tool_error name=run )", s)]
        self.assertEqual(len(runs), 8, why)
        for result, reason in zip(runs[:5], ("the interpreter option -c is not one of [-I -B]",
                                             "the interpreter sh is not an absolute path",
                                             "the script " + os.path.join(self.log_round, "copy.py") + " is not",
                                             "the command line has 2 commands that are not cd, echo, an assignment "
                                             "or a filter [/usr/bin/tail /usr/bin/head], not one",
                                             "the assignment PATH=")):
            self.assertIn(refused + reason, result, why)
        # trainrun's command is the entry, alone or with cd, $W and tail around it: it runs with the card.
        for result in runs[5:]:
            self.assertNotIn("ran without the card", result, why)
            self.assertIn("TRAINRUN " + self.card, result, why)

    def test_arm_b_roles_are_found(self):
        script = {"supervisor": [{"type": "delegate", "delegate": {"agent_id": "evaluator", "goal": "check nothing"}},
                                 scripted14.scripted_model.exit_action(0, "done")],
                  "evaluator": [scripted14.scripted_model.exit_action(1, "nothing to verify in this test")]}
        proc, notes = self.round("B", script)
        self.assertIn("script supervisor 0", notes, proc.stdout + proc.stderr)
        self.assertIn("script evaluator 0", notes, proc.stdout + proc.stderr)
        self.assertNotIn("no role in the request", proc.stdout + proc.stderr)


    def test_the_ledger_reads_why_from_aos_s_own_record(self):
        """Book, before smoke-b2: the ledger says why an arm B round was refused, from aos's own record of the run
        (ledger.aos_outcome). Each case runs through a real aos and the ledger reads the state it left:
        - smoke B's (b1) stale verdict: the supervisor delegated the evaluator, which passed, and then a trainer;
        - the evaluator failed the candidate;
        - no verdict: the supervisor never delegated the evaluator."""
        # Ch 14's ledger by path: scripted14 puts Ch 13's campaign directory, which has a ledger.py, on sys.path.
        spec = importlib.util.spec_from_file_location("ledger14", os.path.join(CH14, "campaign", "ledger.py"))
        ledger = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ledger)
        sup = lambda *steps: [*steps, scripted14.scripted_model.exit_action(0, "done")]  # noqa: E731
        ev = lambda code, why: [scripted14.scripted_model.exit_action(code, why)]  # noqa: E731
        cases = {
            "stale": ({"supervisor": sup(preflight.delegate("evaluator", "Verify the candidate."),
                                         preflight.delegate("trainer", "Train a 4th probe.")),
                       "evaluator": ev(0, "the candidate is sound on validation"),
                       "trainer": ev(0, "probe4 trained")},
                      "the verdict went stale: the trainer ran after the evaluator"),
            "fail": ({"supervisor": sup(preflight.delegate("evaluator", "Verify the candidate.")),
                      "evaluator": ev(1, "validation NME 0.091, above the start's")},
                     "the evaluator failed the candidate: validation NME 0.091, above the start's"),
            "none": ({"supervisor": sup()}, "no verdict: the evaluator never ran"),
        }
        for name, (script, reason) in cases.items():
            with self.subTest(name):
                proc, notes = self.round("B", script)
                why = proc.stdout[-2000:] + proc.stderr[-2000:]
                self.assertNotEqual(proc.returncode, 0, why)
                got = ledger.aos_outcome(os.path.dirname(self.log_round), proc.returncode, "B")
                self.assertEqual((got["status"], got["reason"]), ("refused", reason), why)
        # The same round, its record gone: aos left nothing readable, so the round is infrastructure.
        shutil.rmtree(os.path.join(os.path.dirname(self.log_round), "state", "artifacts"))
        self.assertEqual(ledger.aos_outcome(os.path.dirname(self.log_round), proc.returncode, "B")["status"], "infrastructure")
        # A recorded pass needs the evaluator to read its evidence (a published model), as preflight's b-clean,
        # b-fault and b-plain-cuda do on the node, where the ledger's evaluator_passed now comes from this record.

    def test_arm_b_supervisor_reads_the_trainers_model(self):
        """p7 b-clean: the supervisor's list_artifacts returned nothing, and the script read the trainer's
        delegate_result checkpoint= record instead (refused). Here, the arm B flow up to CANDIDATE.json, with a
        small file standing in for the checkpoint: AOS lets the supervisor list and read what its trainer (a
        descendant) registered, and the script fills CANDIDATE.json from it."""
        ws = "{ws}"
        script = {
            "supervisor": [preflight.delegate("trainer", "Train and register the model; report its artifact id."),
                           preflight.tool("list_artifacts"), {"read_all": "{model_artifact}"},
                           preflight.tool("write_file", path="WS/CANDIDATE.json", content=json.dumps(
                               {"predictor": "candidate", "checkpoint": "{source_rel}",
                                "checkpoint_sha256": "{source_sha256}", "artifact": "{model_artifact}"})),
                           scripted14.scripted_model.exit_action(0, "candidate written")],
            "trainer": [preflight.run("mkdir -p WS/runs/a && head -c 4096 /dev/urandom > WS/runs/final.pt", 30),
                        preflight.tool("publish_artifact", type="model", ref="WS/runs/final.pt",
                                       lineage=json.dumps({"code": "start", "seed": "0"})),
                        scripted14.scripted_model.exit_action(0, "trained and registered")]}
        # The trainer keeps allow_gpu, gpu_entry and gpu_requires_lease and holds no lease, as p7's did after
        # its release_lease: its mkdir and its copy run without the card (not trainrun, so gpu_entry withholds
        # it first), where p7's cp was refused.
        proc, notes = self.round("B", script, ws_token="WS")
        results = "\n".join(s for e in self.log for s in e.get("since", []))
        why = proc.stdout[-2000:] + proc.stderr[-2000:] + results[-6000:]
        self.assertIn("script trainer 0", notes, why)
        self.assertIn("gpu:ran without the card: the card is reachable only with trainrun as the run's command "
                      "(the interpreter mkdir is not an absolute path)", results, why)
        published = re.search(r"publish_artifact:map\[artifact_id:(art-\d{6})", results)
        self.assertTrue(published, why)
        # The supervisor lists and reads its trainer's model (a descendant's), and the script fills from it.
        self.assertRegex(results, r"list_artifacts:map\[artifacts:" + published.group(1) + r"\s+published\.model[^\n]*count:1", why)
        self.assertRegex(results, r"read_artifact:map\[artifact_id:" + published.group(1) + r" ", why)
        with open(os.path.join(self.log_round, "CANDIDATE.json")) as f:
            cand = json.load(f)
        sha = re.search(r"source_sha256:([0-9a-f]{64})", results).group(1)
        self.assertEqual(cand, {"predictor": "candidate", "checkpoint": "runs/final.pt", "checkpoint_sha256": sha,
                                "artifact": published.group(1)})

    def test_arm_b_notes_and_the_candidate_after_the_pass(self):
        """Book, after ch14-b round 2: the evaluator passed, then the supervisor wrote plan/RESULT.md and rewrote
        CANDIDATE.json with the same checkpoint, and the verdict went stale, since {WS}/plan was a directory scope
        AOS binds. Now its notes are named files, like CANDIDATE.json, which AOS leaves out of the work; the
        ledger binds the candidate to what the evaluator read with read_artifact. Each case runs a real aos:
        - notes written and the same checkpoint rewritten after the pass: aos passes, the ledger accepts;
        - CANDIDATE.json switched to a checkpoint the evaluator never read: aos passes, the ledger refuses;
        - a candidate file changed after the pass (the trainer's candidate/): stale, as before."""
        spec = importlib.util.spec_from_file_location("ledger14", os.path.join(CH14, "campaign", "ledger.py"))
        ledger = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ledger)
        final, other = (hashlib.sha256(b).hexdigest() for b in (b"final", b"other"))
        candidate = lambda rel, sha: preflight.tool("write_file", path="WS/CANDIDATE.json", content=json.dumps(  # noqa: E731
            {"predictor": "candidate", "checkpoint": rel, "checkpoint_sha256": sha}))
        before = [preflight.delegate("trainer", "Train and register the model; report its artifact id."),
                  preflight.tool("list_artifacts"), {"read_all": "{model_artifact}"},
                  candidate("{source_rel}", "{source_sha256}"),
                  preflight.delegate("evaluator", "Verify the candidate, artifact {model_artifact}.")]
        done = scripted14.scripted_model.exit_action(0, "done")
        trainer = [preflight.run("printf final > WS/runs/final.pt && printf other > WS/runs/other.pt", 30),
                   preflight.tool("publish_artifact", type="model", ref="WS/runs/final.pt",
                                  lineage=json.dumps({"code": "start", "seed": "0"})),
                   scripted14.scripted_model.exit_action(0, "registered runs/final.pt")]
        evaluator = [{"read_all": "{model_artifact}"}, scripted14.scripted_model.exit_action(0, "the candidate is sound")]
        cases = {
            "notes": ([preflight.tool("write_file", path="WS/plan/RESULT.md", content="Round over: candidate verified."),
                       preflight.tool("write_file", path="WS/plan/NOTES.md", content="after the pass"),
                       candidate("runs/final.pt", final), done], 0, final, ("passed", "")),
            "switched": ([candidate("runs/other.pt", other), done], 0, other,
                         ("refused", f"the candidate is not what the evaluator verified: its checkpoint {other[:12]} "
                                     "is not one the evaluator read with read_artifact")),
            "changed": ([preflight.delegate("trainer", "EDIT: add a comment to train.py."), done], 1, final,
                        ("refused", "the verdict went stale: the trainer ran after the evaluator")),
        }
        for name, (after, code, sha, (status, reason)) in cases.items():
            with self.subTest(name):
                script = {"supervisor": before + after, "trainer": trainer, "evaluator": evaluator,
                          "trainer@EDIT": [preflight.run("echo '# a comment' >> WS/candidate/train.py", 30),
                                           scripted14.scripted_model.exit_action(0, "edited")]}
                proc, notes = self.round("B", script, ws_token="WS")
                results = "\n".join(s for e in self.log for s in e.get("since", []))
                why = proc.stdout[-2000:] + proc.stderr[-2000:] + results[-4000:]
                self.assertEqual(proc.returncode, code, why)
                with open(os.path.join(self.log_round, "CANDIDATE.json")) as f:
                    self.assertEqual(json.load(f)["checkpoint_sha256"], sha, why)
                got = ledger.aos_outcome(os.path.dirname(self.log_round), proc.returncode, "B", sha)
                self.assertEqual((got["status"], got["reason"]), (status, reason), why)
                if name == "notes":
                    self.assertTrue(os.path.exists(os.path.join(self.log_round, "plan", "RESULT.md")), why)
                    self.assertEqual(got["candidate_verified"], True)
                if name == "switched":  # the same record binds the checkpoint the evaluator did read
                    self.assertEqual(ledger.aos_outcome(os.path.dirname(self.log_round), 0, "B", final)["status"], "passed")


if __name__ == "__main__":
    unittest.main()
