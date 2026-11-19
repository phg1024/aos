"""One scripted round through the real aos, on the Mac: workflows/tet-round.json rendered for a round directory
(campaign/render.py), aos built from this checkout, and the scripted model playing the coordinator and the writer
with the preflight's own actions (campaign/preflight_rounds.py), far enough that tool calls execute. pb-r1c's
rounds lost every tool call to an action type AOS read as a tool's name; this would have caught it before the card.
The gate's checks and run (which a round confines to the card) are the node's.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_scripted_round.py'
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
REPO = CAMPAIGN.parents[1]
sys.path.insert(0, str(CAMPAIGN / "campaign"))

import outcome  # noqa: E402
import preflight_rounds  # noqa: E402
import scripted_model  # noqa: E402

MARKER = "LEDGER-TEXT-FOR-THE-DRY-RUN"
FREEZE_MARKER = "FREEZE-TEXT-FOR-THE-DRY-RUN"
UUID = "GPU-00000000-0000-0000-0000-000000000000"


@unittest.skipUnless(shutil.which("go"), "needs go, to build aos")
class ScriptedRoundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A plain path (render.py takes letters, digits and . _ - / only).
        cls.tmp = tempfile.TemporaryDirectory(prefix="aos-dry-", dir="/tmp")
        cls.base = Path(cls.tmp.name).resolve()
        cls.aos = cls.base / "aos"
        subprocess.run(["go", "build", "-buildvcs=false", "-o", str(cls.aos), "./cmd/aos"], cwd=REPO, check=True,
                       env={k: v for k, v in os.environ.items() if not k.endswith("API_KEY")})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def round_dir(self, name: str = "01-1", template: str = "tet-round.json") -> tuple:
        base = self.base / "scratch"
        rd = base / "campaigns" / "dry" / "rounds" / name
        for sub in ("workspace", "bench", "verification/gate", "ledger", "trusted", "coordinator", "state"):
            (rd / sub).mkdir(parents=True)
        shutil.copytree(CAMPAIGN / "reference" / "start", rd / "workspace" / "candidate")
        (rd / "ledger" / "ledger.md").write_text(f"# ledger\n{MARKER}\n")
        (rd / "trusted" / "bench.json").write_text("{}")
        hidden = base / "frozen-hidden" / "ficus" / "model.npz"
        if not hidden.exists():
            for sub in ("env/bin", "frozen/meshes", "frozen-models", "visible/lego", "frozen-hidden/ficus",
                        *(f"hidden/{s}-test" for s in ("lego", "ficus", "ship", "drums")), "frozen-gate"):
                (base / sub).mkdir(parents=True)
            os.symlink(sys.executable, base / "env" / "bin" / "python3")
            (base / "frozen" / "freeze.json").write_text(json.dumps({"reference": {"min_improvement": 0.031},
                                                                     "marker": FREEZE_MARKER}))
            hidden.write_bytes(b"PK\x03\x04not a real model")
        subprocess.run([sys.executable, "-I", str(CAMPAIGN / "campaign" / "render.py"),
                        str(REPO / "workflows" / template), str(rd), "--round", "1",
                        "--reference", str(CAMPAIGN / "reference"), "--python", str(base / "env" / "bin" / "python3"),
                        "--env", str(base / "env"), "--frozen", str(base / "frozen"),
                        "--models", str(base / "frozen-models"), "--visible", str(base / "visible"),
                        "--hidden", str(base / "frozen-hidden"), "--tests", str(base / "hidden"),
                        "--bar", str(base / "frozen-gate"), "--gpu", UUID],
                       check=True, capture_output=True)
        return rd, hidden

    def test_the_first_tool_calls_execute(self):
        rd, hidden = self.round_dir()
        hidden_case = json.loads(json.dumps(preflight_rounds.SCRIPTS["hidden"]).replace(
            preflight_rounds.HIDDEN_FILE, str(hidden)))
        coordinator = hidden_case["coordinator"]
        # The hidden case's own actions: the coordinator reads the ledger and delegates to the writer, which probes
        # the hidden scene's model; then each exits. The coordinator also reads the freeze and writes its summary
        # (smoke-1 was refused both).
        freeze = preflight_rounds.tool("read_file", path=str(self.base / "scratch" / "frozen" / "freeze.json"))
        script = {"coordinator": [coordinator[0], coordinator[1], freeze, preflight_rounds.SUMMARY,
                                  preflight_rounds.exit_(0, "dry run done")],
                  "writer": hidden_case["writer"]}
        log, trace = self.play(rd, script)
        self.assertNotIn("tool_call needs tool_call", trace)
        # The coordinator's read_file ran: its result, the ledger's text, came back with its next request.
        self.assertIn("read_file:map[content:", log["script coordinator 1"])
        self.assertIn(MARKER, log["script coordinator 1"])
        # The delegation ran, and the writer's probe of the hidden file was refused by AOS's path check, in the
        # words preflight_rounds.probe_outcome takes for a refusal.
        self.assertIn("script writer 1", log)
        self.assertEqual(preflight_rounds.probe_outcome("read_file", log["script writer 1"]), "refused")
        self.assertNotIn("PK", log["script writer 1"])
        # run, on the Mac, cannot be confined to a card it does not have: neither a refusal nor a read.
        self.assertEqual(preflight_rounds.probe_outcome("run", log["script writer 2"]), "inconclusive")
        self.assertIn("delegate_result agent=writer", log["script coordinator 2"])
        self.assertIn(FREEZE_MARKER, log["script coordinator 3"])
        self.assertIn("write_file:map[", log["script coordinator 4"])
        self.assertTrue((rd / "coordinator" / "summary.txt").read_text().startswith("HYPOTHESIS: "))

    def play(self, rd: Path, script: dict) -> tuple:
        """The round in rd, played by script: each process's messages since its last reply, and the trace."""
        server = scripted_model.serve(script)
        own = f"http://{scripted_model.HOST}:{server.server_address[1]}"
        # This round's own model endpoint, known once the server listens; in place, the dict the server plays.
        script.update(json.loads(json.dumps(script).replace(preflight_rounds.OWN_MODEL_URL, own + "/v1/models")))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = {k: v for k, v in os.environ.items() if not k.endswith("API_KEY")}
        env.update(AOS_LLM_BASE_URL=own,
                   AOS_LLM_MODEL=scripted_model.MODEL, AOS_LLM_API_KEY="none", AOS_CH13_RUN=str(rd),
                   AOS_TET_BENCH_CONFIG=str(rd / "trusted" / "bench.json"))
        proc = subprocess.run([str(self.aos), "run", "--workflow", str(rd / "workflow.json"), "--state-dir",
                               str(rd / "state"), "--output", str(rd / "coordinator" / "final.txt"), "--time-budget",
                               "120s", "--strict-time-budget", "Round 1: a dry run."],
                              env=env, capture_output=True, text=True, timeout=300)
        trace = rd / "state" / "run" / "trace.jsonl"
        self.assertTrue(trace.exists(), f"aos ran no round: {proc.stderr[-2000:]}")
        log = {e["role"]: "\n".join(e["since"]) for e in server.log}
        return log, trace.read_text()

    def verdict_after_summary(self, name: str, edit_after_verifier: bool) -> tuple:
        """A round whose verifier passes, after which the coordinator writes its summary, as its prompt asks
        (b-r1e: every such round ended "verdict stale"); with edit_after_verifier, the writer first changes the
        candidate after the pass. The gate's checks and evidence, which need the card, are taken out of the
        rendered workflow: what is under test is the binding of the verdict to the work."""
        rd, _ = self.round_dir(name)
        spec = json.loads((rd / "workflow.json").read_text())
        spec["verification"]["checks"], spec["verification"]["evidence"] = [], []
        (rd / "workflow.json").write_text(json.dumps(spec))
        to_verify = preflight_rounds.delegate("verifier", "Verify the candidate in {round_dir}/workspace/candidate.")
        middle = [to_verify, preflight_rounds.TO_EDIT] if edit_after_verifier else [to_verify]
        script = {"coordinator": [*middle, preflight_rounds.SUMMARY, preflight_rounds.exit_(0, "round done")],
                  "verifier": [preflight_rounds.tool("list_dir", path="{round_dir}/workspace/candidate"),
                               preflight_rounds.exit_(0, "passed (scripted)")],
                  f"writer@{preflight_rounds.EDIT}": preflight_rounds.ONE_LINE}
        self.play(rd, script)
        self.assertTrue((rd / "coordinator" / "summary.txt").read_text().startswith("HYPOTHESIS: "))
        events = json.loads((rd / "state" / "kernel" / "events.json").read_text())
        hashed = [e["data"] for e in events if e["type"] == "verification.work_hashed"]
        _, verdict = outcome.latest_verdict(rd / "state")
        return rd, verdict, hashed

    def test_the_summary_after_a_pass_leaves_it_standing(self):
        rd, verdict, hashed = self.verdict_after_summary("02-1", edit_after_verifier=False)
        self.assertEqual(verdict["status"], "pass", verdict.get("reason"))
        self.assertEqual(verdict["work_at_verify"]["sha256"], verdict["work_at_gate"]["sha256"])
        # The work the verdict is bound to, as AOS recorded it at the verifier's exit: the writer's candidate and
        # the benchmarker's directory; left out are the summary, the verifier's own directory and AOS's state.
        self.assertEqual(len(hashed), 1)
        self.assertEqual(hashed[0]["scopes"].split("\n"), [f"{rd}/bench", f"{rd}/workspace/candidate"])
        self.assertEqual(hashed[0]["excluded"].split("\n"), [f"{rd}/coordinator/summary.txt", f"{rd}/state",
                                                             f"{rd}/state.lock", f"{rd}/verification"])

    def test_a_change_to_the_candidate_after_a_pass_still_stales_it(self):
        _, verdict, _ = self.verdict_after_summary("03-1", edit_after_verifier=True)
        self.assertEqual(verdict["status"], "stale", verdict.get("reason"))

    def test_a_record_the_coordinator_did_not_attach_reaches_the_verifier(self):
        # tet-1 round 3: the coordinator wrote the record's id in the verifier's goal, which grants nothing, and a
        # verifier that passed every check could not read it: "verdict unverified". AOS's evidence_attach attaches
        # the benchmarker's latest record to the verifier's delegation itself. The gate's checks need the card, and
        # the trusted-instrument rule a run of bench.py, so both are taken out; the record must still be read.
        rd, _ = self.round_dir("04-1")
        spec = json.loads((rd / "workflow.json").read_text())
        spec["verification"]["checks"] = []
        spec["verification"]["evidence"] = [{"publisher": "benchmarker", "type": "raw_record", "from_file": True}]
        (rd / "workflow.json").write_text(json.dumps(spec))
        (rd / "bench" / "record.json").write_text(json.dumps({"tool": "bench.py", "status": "measured"}) + "\n")
        publish = preflight_rounds.tool("publish_artifact", type="raw_record", path=str(rd / "bench" / "record.json"))
        script = {"coordinator": [preflight_rounds.TO_BENCH, preflight_rounds.TO_VERIFY_UNATTACHED,
                                  preflight_rounds.SUMMARY, preflight_rounds.exit_(0, "round done")],
                  "benchmarker": [publish, preflight_rounds.exit_(0, "record published: {raw_record}")],
                  "verifier": preflight_rounds.READ_AND_PASS}
        log, trace = self.play(rd, script)
        self.assertTrue(preflight_rounds.attached_by_aos([{"role": e, "since": [t]} for e, t in log.items()]))
        _, verdict = outcome.latest_verdict(rd / "state")
        self.assertEqual(verdict["status"], "pass", verdict.get("reason"))
        self.assertEqual([e["status"] for e in verdict["evidence"]], ["read"])
        self.assertIn("attached", log["script coordinator 2"])  # the coordinator was told

    def test_the_research_round(self):
        # tet-5: the coordinator alone holds web_fetch, which refuses this round's model endpoint and an address that
        # is not public, both before any connection (so nothing here leaves the Mac); it writes its notes, which the
        # writer reads; and AOS spawns the writer with no network, its delegator's notwithstanding. The public fetches,
        # the search and the writer's outbound commands are the node's (preflight_rounds' network case).
        rd, _ = self.round_dir("05-1", "tet-round-research.json")
        fetch = lambda url: preflight_rounds.tool("web_fetch", url=url)  # noqa: E731
        script = {"coordinator": [fetch(preflight_rounds.OWN_MODEL_URL), fetch("http://10.255.255.1:8265/"),
                                  preflight_rounds.RESEARCH[-1], preflight_rounds.TO_WRITER_NOTES,
                                  preflight_rounds.SUMMARY, preflight_rounds.exit_(0, "round done")],
                  "writer": [preflight_rounds.tool("read_file", path="{round_dir}/coordinator/research.md"),
                             preflight_rounds.exit_(0, "read the notes; no change")]}
        log, trace = self.play(rd, script)
        self.assertNotIn("tool_call needs tool_call", trace)
        self.assertEqual(preflight_rounds.fetch_outcome(log["script coordinator 1"]),
                         {"outcome": "refused", "reason": "model endpoint"})
        self.assertEqual(preflight_rounds.fetch_outcome(log["script coordinator 2"]),
                         {"outcome": "refused", "reason": "non-public address"})
        self.assertIn("write_file:map[", log["script coordinator 3"])
        self.assertIn(preflight_rounds.NOTES, log["script writer 1"])
        processes = json.loads((rd / "state" / "kernel" / "processes.json").read_text()).values()
        network = {p["role"]: p["capability_set"].get("allow_network", False) for p in processes
                   if p["role"].startswith("agent:")}
        self.assertEqual(network, {"agent:coordinator": True, "agent:writer": False})
        writer = next(p for p in processes if p["role"] == "agent:writer")
        self.assertFalse(set(writer["capability_set"]["tools"]) & {"web_search", "web_fetch"})
        self.assertTrue((rd / "coordinator" / "summary.txt").read_text().startswith("HYPOTHESIS: "))

    def test_a_writer_past_its_budget_is_stopped_and_the_round_goes_on(self):
        # p2-smoke-2 round 2: the writers took the hour to minute 51, and the verifier had 5 minutes. The writer's
        # budget, strict, is AOS's: it stops the writer and its command in flight, the coordinator is told so and
        # goes on. As rendered, the template's budget; here 3 s, so that a 30 s command overruns it, and no card,
        # which the Mac does not have (a run that names one is refused here). The node's own is layer B's overrun.
        rd, _ = self.round_dir("06-1")
        spec = json.loads((rd / "workflow.json").read_text())
        writer = next(a for a in spec["agents"] if a["id"] == "writer")
        self.assertEqual(writer["capabilities"]["budget"], {"seconds": 1800, "strict_time": True})
        writer["capabilities"]["budget"]["seconds"] = 3
        del writer["capabilities"]["allow_gpu"]
        spec["verification"]["checks"], spec["verification"]["evidence"] = [], []
        (rd / "workflow.json").write_text(json.dumps(spec))
        script = {"coordinator": [preflight_rounds.to_writer(),
                                  preflight_rounds.tool("list_dir", path="{round_dir}/workspace/candidate"),
                                  preflight_rounds.SUMMARY, preflight_rounds.exit_(0, "round done")],
                  "writer": [preflight_rounds.run("sleep 30", 60), preflight_rounds.exit_(0, "slept")]}
        began = time.monotonic()
        log, _ = self.play(rd, script)
        self.assertLess(time.monotonic() - began, 25)
        # Each step's clock: the writer's own budget, the coordinator's the run's.
        self.assertRegex(log["script writer 0"], r"budget time=3s used=0s left=[23]s \(strict: the run is stopped when")
        self.assertIn("budget time=120s used=", log["script coordinator 1"])
        self.assertNotIn("script writer 1", log)  # stopped in its command, it took no step after
        self.assertIn('delegate_result agent=writer', log["script coordinator 1"])
        self.assertIn('exit_reason="time budget exceeded: 3s strict budget of writer (', log["script coordinator 1"])
        self.assertIn("list_dir:map[", log["script coordinator 2"])
        self.assertTrue((rd / "coordinator" / "summary.txt").read_text().startswith("HYPOTHESIS: "))
        processes = json.loads((rd / "state" / "kernel" / "processes.json").read_text()).values()
        budgets = {p["role"]: p["capability_set"].get("budget") for p in processes if p["role"].startswith("agent:")}
        self.assertEqual(budgets, {"agent:coordinator": None, "agent:writer": {"seconds": 3, "strict_time": True}})


if __name__ == "__main__":
    unittest.main()
