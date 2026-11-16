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
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
REPO = CAMPAIGN.parents[1]
sys.path.insert(0, str(CAMPAIGN / "campaign"))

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

    def round_dir(self) -> tuple:
        base = self.base / "scratch"
        rd = base / "campaigns" / "dry" / "rounds" / "01-1"
        for sub in ("workspace", "bench", "verification/gate", "ledger", "trusted", "coordinator", "state"):
            (rd / sub).mkdir(parents=True)
        shutil.copytree(CAMPAIGN / "reference" / "start", rd / "workspace" / "candidate")
        (rd / "ledger" / "ledger.md").write_text(f"# ledger\n{MARKER}\n")
        (rd / "trusted" / "bench.json").write_text("{}")
        for sub in ("env/bin", "frozen/meshes", "frozen-models", "visible/lego", "frozen-hidden/ficus"):
            (base / sub).mkdir(parents=True)
        os.symlink(sys.executable, base / "env" / "bin" / "python3")
        (base / "frozen" / "freeze.json").write_text(json.dumps({"reference": {"min_improvement": 0.031},
                                                                 "marker": FREEZE_MARKER}))
        hidden = base / "frozen-hidden" / "ficus" / "model.npz"
        hidden.write_bytes(b"PK\x03\x04not a real model")
        subprocess.run([sys.executable, "-I", str(CAMPAIGN / "campaign" / "render.py"),
                        str(REPO / "workflows" / "tet-round.json"), str(rd), "--round", "1",
                        "--reference", str(CAMPAIGN / "reference"), "--python", str(base / "env" / "bin" / "python3"),
                        "--env", str(base / "env"), "--frozen", str(base / "frozen"),
                        "--models", str(base / "frozen-models"), "--visible", str(base / "visible"),
                        "--hidden", str(base / "frozen-hidden"), "--gpu", UUID],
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
        server = scripted_model.serve(script)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = {k: v for k, v in os.environ.items() if not k.endswith("API_KEY")}
        env.update(AOS_LLM_BASE_URL=f"http://{scripted_model.HOST}:{server.server_address[1]}",
                   AOS_LLM_MODEL=scripted_model.MODEL, AOS_LLM_API_KEY="none", AOS_CH13_RUN=str(rd),
                   AOS_TET_BENCH_CONFIG=str(rd / "trusted" / "bench.json"))
        subprocess.run([str(self.aos), "run", "--workflow", str(rd / "workflow.json"), "--state-dir", str(rd / "state"),
                        "--output", str(rd / "coordinator" / "final.txt"), "--time-budget", "120s",
                        "--strict-time-budget", "Round 1: a dry run."],
                       env=env, capture_output=True, text=True, timeout=300)
        log = {e["role"]: "\n".join(e["since"]) for e in server.log}
        trace = (rd / "state" / "run" / "trace.jsonl").read_text()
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


if __name__ == "__main__":
    unittest.main()
