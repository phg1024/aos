"""Tests for the campaign's driver-side modules: the workflow, render, stage, ledger, outcome,
identity and the shared report helpers. Standard library only, no GPU and no model.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
for p in (CAMPAIGN / "campaign", CAMPAIGN / "reference", CAMPAIGN / "phase0" / "data"):
    sys.path.insert(0, str(p))

import analyze  # noqa: E402
import identity  # noqa: E402
import ledger  # noqa: E402
import make_workflow  # noqa: E402
import outcome  # noqa: E402
import refcommon  # noqa: E402
import render  # noqa: E402
import stage  # noqa: E402
import unpack  # noqa: E402

TEMPLATE = refcommon.workflow_template(CAMPAIGN)  # synced (<scratch>/code) or the repository's
RESEARCH_TEMPLATE = TEMPLATE.with_name("tet-round-research.json")  # tet-5's, beside it

UUID = "GPU-11111111-2222-3333-4444-555555555555"


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args)


class WorkflowTest(unittest.TestCase):
    """The plumbing the plan's review found, on the checked-in template (and, in ResearchWorkflowTest, on tet-5's)."""

    research = False

    @classmethod
    def setUpClass(cls):
        cls.spec = json.loads((RESEARCH_TEMPLATE if cls.research else TEMPLATE).read_text())
        cls.agents = {a["id"]: a for a in cls.spec["agents"]}

    def test_checked_in_json_is_what_the_generator_writes(self):
        self.assertEqual((RESEARCH_TEMPLATE if self.research else TEMPLATE).read_text(),
                         make_workflow.render(research=self.research))

    def test_gate(self):
        v = self.spec["verification"]
        self.assertEqual((v["policy"], v["verifier"]), ("required", "verifier"))
        self.assertEqual(v["evidence"], [{"publisher": "benchmarker", "type": "raw_record", "from_file": True,
                                          "trusted_instrument": True}])
        self.assertEqual([c["name"] for c in v["checks"]], list(outcome.CHECKS))
        for c in v["checks"]:
            self.assertRegex(c["timeout"], r"^\d+s$", c["name"])  # absent, it would be 60 s
            self.assertTrue(c["command"].endswith(f"--report __ROUND_DIR__/verification/gate/{c['name']}.json"))
            self.assertTrue(c["command"].startswith("__PYTHON__ -I __REFERENCE__/"))
            self.assertTrue(all(any(u == t or u.startswith(t + "/") for t in v["trusted"]) for u in c["uses"]))

    def test_check_timeouts_fit_under_the_verifiers_run_limit(self):
        # tools/runtime.go clamps a check's timeout to the verifier's max_run_seconds.
        limit = self.agents["verifier"]["capabilities"]["max_run_seconds"]
        longest = max(int(c["timeout"][:-1]) for c in self.spec["verification"]["checks"])
        self.assertGreater(limit, longest)
        self.assertGreaterEqual(self.agents["coordinator"]["delegable"]["max_run_seconds"], limit)
        self.assertEqual(make_workflow.round_limit_seconds(), make_workflow.AGENT_BUDGET_SECONDS + sum(
            int(c["timeout"][:-1]) for c in self.spec["verification"]["checks"]) + 300)

    def test_the_verifier_keeps_its_time(self):
        # p2-smoke-2 round 2: two writer delegations took the hour to minute 51, and the verifier, left 5 minutes
        # of the 14 to 20 its checks took, declined to pass. AOS stops the writer at its own budget, strict; its
        # delegator holds none to delegate, so the writer's own binds (capability.DeriveChildSet takes the tighter,
        # and strict if either is).
        mw = make_workflow
        self.assertEqual(self.agents["writer"]["capabilities"]["budget"],
                         {"seconds": mw.WRITER_BUDGET_SECONDS, "strict_time": True})
        for aid, a in self.agents.items():
            for cap in (a["capabilities"], a.get("delegable", {})):
                if not (aid == "writer" and cap is a["capabilities"]):
                    self.assertNotIn("budget", cap, aid)
        # A writer's command fits in its budget; a writer delegated after step 1's few minutes ends by the hand-off;
        # after the hand-off, the benchmarker's minutes and the verifier's most fit in the agents' time (p2hq-smoke
        # round 1: on the HQ models, 8 and 30 to 40), with the usual case's turns to spare; the worst case has none
        # (the user's 85 minutes, decision 28).
        self.assertLessEqual(mw.WRITER_RUN_SECONDS, mw.WRITER_BUDGET_SECONDS)
        self.assertLessEqual(5 * 60 + mw.WRITER_BUDGET_SECONDS, mw.HANDOFF_SECONDS)
        self.assertLess(mw.LAST_WRITER_SECONDS, mw.HANDOFF_SECONDS)
        self.assertGreaterEqual(mw.AGENT_BUDGET_SECONDS - mw.HANDOFF_SECONDS,
                                (mw.BENCH_NEEDS_MINUTES + mw.VERIFIER_NEEDS_MINUTES[1]) * 60)
        self.assertGreaterEqual(mw.AGENT_BUDGET_SECONDS - mw.HANDOFF_SECONDS,
                                (mw.BENCH_NEEDS_MINUTES + mw.VERIFIER_NEEDS_MINUTES[0] + 5) * 60)
        # The verifier's most covers its renderqual's worst case (about 2100 s) and its other commands and turns.
        self.assertGreaterEqual(mw.VERIFIER_NEEDS_MINUTES[1] * 60, 2100 + 300)
        self.assertEqual(mw.round_limit_seconds(), 31140)  # the agents' 85 minutes and the checks' bounds
        coordinator, writer = self.agents["coordinator"]["system_prompt"], self.agents["writer"]["system_prompt"]
        # The clock each reads: AOS's budget note, in its words.
        self.assertIn('"budget time=5100s used=U left=L"', coordinator)
        self.assertIn("the round has 85 minutes in all", coordinator)
        self.assertIn("The verifier needs about 30 minutes, up to 40 when the candidate's prepare uses its whole "
                      "budget, and the benchmarker about 8, so:", coordinator)
        self.assertIn('"budget time=... used=U left=L"', writer)
        for text in ("Delegate to benchmarker by minute 35 (U 2100) at the latest",
                     "35 less the minutes used so far, and never more than 30",
                     "AOS stops the writer 30 minutes into a delegation", '"time budget exceeded"',
                     "before minute 20 (U under 1200)", "From minute 20 on, never start the writer again"):
            self.assertIn(text, coordinator)
        for text in ("at most 30 minutes", "AOS stops you 30 minutes into the delegation",
                     "one change at a time, checked before the next"):
            self.assertIn(text, writer)
        self.assertNotIn("is stopped when they run out", coordinator)

    def test_long_commands_name_their_timeouts(self):
        # p2hq-smoke round 1: the verifier gave renderqual Part 1's 20 minutes and was cut off on the HQ models. Each
        # long command's timeout is in its role's prompt, under the role's limit; the verifier's checks take the gate's.
        mw = make_workflow
        verifier, bench = self.agents["verifier"], self.agents["benchmarker"]
        gate = {c["name"]: int(c["timeout"][:-1]) for c in self.spec["verification"]["checks"]}
        for name, seconds in mw.CHECK_SECONDS.items():
            self.assertEqual(seconds, gate[name], name)
            self.assertIn(f"{name}.py {seconds}s", verifier["system_prompt"])
        self.assertIn(f"renderqual.py {mw.VERIFIER_RENDERQUAL_SECONDS}s, never less", verifier["system_prompt"])
        self.assertLessEqual(max(mw.VERIFIER_RENDERQUAL_SECONDS, *mw.CHECK_SECONDS.values()),
                             verifier["capabilities"]["max_run_seconds"])
        self.assertIn(f"Give the run call the timeout {mw.BENCH_COMMAND_SECONDS}s", bench["system_prompt"])
        self.assertLessEqual(mw.BENCH_COMMAND_SECONDS, bench["capabilities"]["max_run_seconds"])
        for a in (verifier, bench):
            self.assertIn("AOS cuts a command off after 60 seconds" if a is verifier
                          else "AOS cuts the command off after 60 seconds", a["system_prompt"])

    @unittest.skipUnless((CAMPAIGN.parents[1] / "internal" / "tools" / "runtime.go").exists(), "AOS's source")
    def test_the_run_default_is_aos(self):
        # The 60 s the prompts state is the run tool's own default (tools/runtime.go).
        go = (CAMPAIGN.parents[1] / "internal" / "tools" / "runtime.go").read_text()
        self.assertIn('DurationArg("run timeout", req.Args["timeout"], 60*time.Second)', go)

    @unittest.skipUnless((CAMPAIGN.parents[1] / "internal" / "runtime" / "budget.go").exists(), "AOS's source")
    def test_the_prompts_quote_aos(self):
        # The note's and the stop's words, as AOS writes them (runtime.budgetNotes, ErrTimeBudgetExceeded).
        go = (CAMPAIGN.parents[1] / "internal" / "runtime" / "budget.go").read_text()
        self.assertIn('"budget time=%ds used=%ds left=%ds"', go)
        self.assertIn('errors.New("time budget exceeded")', go)
        self.assertIn('"%w: %ds strict budget of %s"', go)

    def test_the_card_and_the_env(self):
        for aid in ("writer", "benchmarker", "verifier"):
            a = self.agents[aid]
            self.assertIn("run", a["capabilities"]["tools"])
            self.assertEqual(a["capabilities"]["allow_gpu"], ["__GPU_UUID__"])
            # The env lives under $HOME, which AOS keeps from toolchain reads: every runner mounts it.
            self.assertIn({"name": "env", "host_path": "__ENV__", "read_only": True}, a["mounts"])
        c = self.agents["coordinator"]
        self.assertNotIn("run", c["capabilities"]["tools"])
        self.assertEqual(c["delegable"]["allow_gpu"], ["__GPU_UUID__"])
        self.assertIn("run", c["delegable"]["tools"])

    def test_who_reads_and_writes_what(self):
        ver, hidden = "__ROUND_DIR__/verification", "__HIDDEN__"
        self.assertEqual(self.agents["verifier"]["mounts"][0]["host_path"], ver)
        self.assertEqual(self.agents["verifier"]["capabilities"]["write_paths"], [ver])
        self.assertEqual(self.agents["benchmarker"]["mounts"][0]["host_path"], "__ROUND_DIR__/bench")
        self.assertNotIn(ver, self.agents["coordinator"]["capabilities"]["read_paths"])
        self.assertIn(hidden, self.agents["coordinator"]["delegable"]["read_paths"])
        for aid, a in self.agents.items():
            mounted = [m["host_path"] for m in a["mounts"]]
            readable = a["capabilities"].get("read_paths", [])
            if aid not in ("verifier", "coordinator"):
                # An AOS run reads its read_paths within its mounts, and its run tool runs any command: a hidden
                # scene must be neither (the gate's speed check times them, as a trusted command).
                self.assertNotIn(hidden, mounted + readable, aid)
            self.assertNotIn("message_agent", a["capabilities"]["tools"])
            for cap in (a["capabilities"], a.get("delegable", {})):
                self.assertFalse(cap.get("unconfined_run"), aid)
                # tet-5's coordinator alone, for itself: it may delegate no network (ResearchWorkflowTest).
                if not (self.research and aid == "coordinator" and cap is a["capabilities"]):
                    self.assertFalse(cap.get("allow_network"), aid)
            for m in a["mounts"]:
                if m["host_path"] in ("__REFERENCE__", "__ENV__", "__FROZEN__", "__VISIBLE__", hidden,
                                      "__ROUND_DIR__/trusted", "__ROUND_DIR__/ledger"):
                    self.assertTrue(m["read_only"], (aid, m))
            for i, a_path in enumerate(mounted):  # the sandbox cannot nest mounts
                for b_path in mounted[i + 1:]:
                    self.assertFalse(render.nested(a_path, b_path), (aid, a_path, b_path))

    def test_every_grant_lies_in_a_mount(self):
        # smoke-1: the coordinator's write path, its summary, lay in no mount, and AOS refused the write (a scope
        # is only what lies in both the grants and the mounts). Every path an agent holds or may delegate lies in
        # one of its mounts, and every write path in a writable one.
        def covered(path, mounts, write):
            return any((path == m["host_path"] or path.startswith(m["host_path"] + "/")) and not (write and m["read_only"])
                       for m in mounts)
        for aid, a in self.agents.items():
            for kind in ("capabilities", "delegable"):
                cap = a.get(kind, {})
                for path in cap.get("read_paths", []):
                    self.assertTrue(covered(path, a["mounts"], False), (aid, kind, "read", path))
                for path in cap.get("write_paths", []):
                    self.assertTrue(covered(path, a["mounts"], True), (aid, kind, "write", path))

    def test_the_coordinator_reads_the_freeze_and_writes_its_summary(self):
        # smoke-1: it looked for freeze.json under the reference and was refused the frozen directory; it attached
        # a tool call's record to a delegation, which AOS refused.
        c = self.agents["coordinator"]
        self.assertIn("__FROZEN__", c["capabilities"]["read_paths"])
        # The summary file alone (and tet-5's notes, another file): AOS's work hash would cover a directory the
        # entry agent may write (b-r1e).
        self.assertEqual(c["capabilities"]["write_paths"], ["__ROUND_DIR__/coordinator/summary.txt"]
                         + ["__ROUND_DIR__/coordinator/research.md"] * self.research)
        self.assertIn("__FROZEN__/freeze.json", c["system_prompt"])
        self.assertIn("min_improvement", c["system_prompt"])
        # tet-1 round 3: an id in the goal attaches nothing; AOS attaches the record (evidence_attach).
        self.assertIn("AOS attaches the benchmarker's latest published record to that delegation itself",
                      c["system_prompt"])
        self.assertIn("an id written in the goal attaches nothing", c["system_prompt"])
        self.assertIn("__ROUND_DIR__/coordinator/summary.txt", c["system_prompt"])

    def test_no_agent_is_offered_a_mailbox_it_lacks(self):
        # smoke-1 round 2: a coordinator's publish was refused (it needs message_agent, which no agent holds).
        for aid, a in self.agents.items():
            for cap in (a["capabilities"], a.get("delegable", {})):
                self.assertNotIn("message_agent", cap.get("tools", []), aid)
            self.assertIn(make_workflow.MAILBOX, a["system_prompt"], aid)

    def test_each_prompt_names_exactly_its_tools(self):
        # smoke-1 round 3: the verifier called edit_file, which it does not hold.
        for aid, a in self.agents.items():
            tools = a["capabilities"]["tools"]
            self.assertIn("\n\nThe tools this workflow grants you are exactly these: " + ", ".join(tools)
                          + "; besides them, only AOS's memory tools, which every agent has. ", a["system_prompt"], aid)
            last = a["system_prompt"].rsplit("\n\n", 1)[1]
            self.assertTrue(last.startswith("The tools this workflow grants you"), aid)  # the prompt's last word
        self.assertNotIn("edit_file", self.agents["verifier"]["capabilities"]["tools"])

    def test_the_writer_leaves_no_bytecode(self):
        # smoke-1 round 2: the writer's probes imported tetcand from the workspace, Python wrote __pycache__ there,
        # and purity refused the round's candidate.
        w = self.agents["writer"]["system_prompt"]
        self.assertIn("-I -B __REFERENCE__/build.py", w)
        self.assertIn("-I -B __REFERENCE__/renderqual.py", w)
        self.assertIn("Never import tetcand from __ROUND_DIR__/workspace/candidate itself", w)
        self.assertIn("remove any __pycache__", w)

    def test_why_the_writer_needs_minus_b(self):
        # campaign.sh exports PYTHONDONTWRITEBYTECODE=1, which aos passes to every run, and a module imported from a
        # writable directory then leaves no cache; but python -I ignores it, so the writer's prompt asks for -B.
        import shutil
        import subprocess
        base = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "mod.py").write_text("X = 1\n")

            def caches(*flags, env=None):
                shutil.rmtree(Path(d) / "__pycache__", ignore_errors=True)
                subprocess.run([sys.executable, *flags, "-c", f"import sys; sys.path.insert(0, {d!r}); import mod"],
                               cwd=d, check=True, env={**base, **(env or {})})
                return (Path(d) / "__pycache__").exists()
            quiet = {"PYTHONDONTWRITEBYTECODE": "1"}
            self.assertTrue(caches())
            self.assertFalse(caches(env=quiet))
            self.assertTrue(caches("-I", env=quiet))
            self.assertFalse(caches("-I", "-B", env=quiet))

    def test_the_visible_model_is_every_workers_and_read_only(self):
        # Decision 12: frozen-models/ holds lego's fitted model, the visible scene's, which the campaign renders;
        # the writer reads it to check and time its work. The hidden scenes are frozen-hidden/ (__HIDDEN__).
        for aid in ("writer", "benchmarker", "verifier"):
            a = self.agents[aid]
            self.assertIn("__MODELS__", a["capabilities"]["read_paths"], aid)
            self.assertTrue(all(m["read_only"] for m in a["mounts"] if m["host_path"] == "__MODELS__"), aid)

    def test_the_tool_notes(self):
        # tet-1: update_memory refused evidence with names and notes in it; write_file a call with no path.
        for aid, a in self.agents.items():
            self.assertIn(make_workflow.MEMORY_NOTE, a["system_prompt"], aid)
            self.assertEqual(make_workflow.WRITE_NOTE in a["system_prompt"],
                             "write_file" in a["capabilities"]["tools"], aid)

    def test_the_bench_command_is_the_instruments(self):
        # The one form AOS's instrument rule accounts for: no cd or assignment before it, and the record by an
        # absolute redirect to the file the benchmarker publishes (tet-1 round 2: a delegation reworded it to
        # "cd <bench> && AOS_TET_BENCH_CONFIG=... bench.py > record.json", and every pass on it was refused).
        prompt = self.agents["benchmarker"]["system_prompt"]
        line = "__PYTHON__ -I __REFERENCE__/bench.py --round=__ROUND__ > __ROUND_DIR__/bench/record.json"
        self.assertIn(f"\n{line}\n", prompt)
        self.assertIn("path __ROUND_DIR__/bench/record.json", prompt)  # what it publishes is what it redirected to
        for words in ("no cd before it", "no NAME=value before it", "If your delegation words the command differently"):
            self.assertIn(words, prompt)
        coordinator = self.agents["coordinator"]["system_prompt"]
        self.assertIn("Do not write out its command", coordinator)
        self.assertNotIn("bench.py --round", coordinator)


class ResearchWorkflowTest(WorkflowTest):
    """tet-5, Ch 13 Part 1's networked control: every check above on its template, and what differs from the plain
    round's: web_search, web_fetch and allow_network for the coordinator alone, and its notes for the writer."""

    research = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plain = {a["id"]: a for a in json.loads(TEMPLATE.read_text())["agents"]}

    def test_the_plain_template_has_no_network(self):
        for aid, a in self.plain.items():
            for cap in (a["capabilities"], a.get("delegable", {})):
                self.assertFalse(cap.get("allow_network"), aid)
                self.assertFalse(set(cap.get("tools", [])) & {"web_search", "web_fetch"}, aid)
            self.assertNotIn("research", a["system_prompt"], aid)

    def test_the_coordinator_alone_holds_the_web(self):
        c, plain = self.agents["coordinator"], self.plain["coordinator"]
        self.assertEqual(c["capabilities"]["tools"], plain["capabilities"]["tools"] + ["web_search", "web_fetch"])
        self.assertIs(c["capabilities"]["allow_network"], True)
        # allow_network opens the run sandbox's network too: the coordinator holds no run, and delegates no network.
        self.assertNotIn("run", c["capabilities"]["tools"])
        self.assertEqual(c["delegable"], plain["delegable"])
        self.assertNotIn("allow_network", c["delegable"])
        for aid, a in self.agents.items():
            if aid == "coordinator":
                continue
            for cap in (a["capabilities"], a.get("delegable", {})):
                self.assertNotIn("allow_network", cap, aid)
                self.assertFalse(set(cap.get("tools", [])) & {"web_search", "web_fetch"}, aid)
            # A delegated agent has network only if its own capabilities ask for it (capability.DeriveChildSet):
            # none does, so none can be given it.
            self.assertFalse(a["capabilities"].get("allow_network", False) and c["capabilities"]["allow_network"], aid)

    def test_every_other_authority_is_the_plain_rounds(self):
        notes = "__ROUND_DIR__/coordinator/research.md"
        for aid, a in self.agents.items():
            plain = json.loads(json.dumps(self.plain[aid]))
            if aid == "coordinator":
                plain["capabilities"].update(tools=plain["capabilities"]["tools"] + ["web_search", "web_fetch"],
                                             allow_network=True,
                                             write_paths=plain["capabilities"]["write_paths"] + [notes])
            if aid == "writer":
                # It reads the coordinator's notes, in its directory, mounted read-only.
                plain["capabilities"]["read_paths"].append("__ROUND_DIR__/coordinator")
                plain["mounts"].append({"name": "coordinator", "host_path": "__ROUND_DIR__/coordinator", "read_only": True})
            mine = {k: v for k, v in a.items() if k != "system_prompt"}
            self.assertEqual(mine, {k: v for k, v in plain.items() if k != "system_prompt"}, aid)
        self.assertEqual({k: v for k, v in self.spec.items() if k not in ("agents", "name", "description")},
                         {k: v for k, v in json.loads(TEMPLATE.read_text()).items()
                          if k not in ("agents", "name", "description")})  # the gate, its checks and evidence
        self.assertEqual(self.spec["name"], "tet-round-research")

    def test_the_prompts(self):
        c = self.agents["coordinator"]["system_prompt"]
        self.assertIn("web_search and web_fetch", c)
        self.assertIn("counts against the round's", c)
        self.assertIn("__ROUND_DIR__/coordinator/research.md, with each source's URL and, for code, its license", c)
        self.assertLess(c.index(make_workflow.COORDINATOR_RESEARCH), c.index("Work in this order"))
        w = self.agents["writer"]["system_prompt"]
        self.assertIn(make_workflow.WRITER_RESEARCH, w)
        for words in ("__ROUND_DIR__/workspace/candidate/NOTES.md", "source URL and its license",
                      "which of this round's ideas came from the coordinator's research"):
            self.assertIn(words, w)
        # The rest of every prompt is the plain round's.
        for aid, a in self.agents.items():
            prompt = a["system_prompt"].replace("\n\n" + make_workflow.COORDINATOR_RESEARCH, "").replace(
                make_workflow.WRITER_RESEARCH, "").replace(", web_search, web_fetch;", ";")
            self.assertEqual(prompt, self.plain[aid]["system_prompt"], aid)

    def test_a_prompt_anchor_must_be_there_once(self):
        with self.assertRaises(ValueError):
            make_workflow.inserted("no anchor here", "Work in this order", "x")


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name).resolve()
        self.dirs = {d: base / d for d in ("round", "reference", "env", "frozen", "models", "visible", "hidden",
                                           "tests", "bar")}
        for d in self.dirs.values():
            d.mkdir()
        # renderqual's unpack, beside the reference (render.py fills __DATA__ from --reference).
        self.data = base / "phase0" / "data"
        self.data.mkdir(parents=True)
        self.py = self.dirs["env"] / "python3"
        self.py.write_text("")
        self.py.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def argv(self, **over):
        d = {k: str(v) for k, v in self.dirs.items()}
        d.update(over)
        return [str(TEMPLATE), d["round"], "--round", over.get("round_n", "3"),
                "--reference", d["reference"], "--python", str(self.py), "--env", d["env"], "--frozen", d["frozen"],
                "--models", d["models"], "--visible", d["visible"], "--hidden", d["hidden"], "--tests", d["tests"],
                "--bar", d["bar"], "--gpu", over.get("gpu", UUID)]

    def test_fills_everything_once(self):
        self.assertEqual(quiet(render.main, self.argv()), 0)
        text = (self.dirs["round"] / "workflow.json").read_text()
        self.assertNotIn("__", text.replace("__init__", "").replace("__pycache__", ""))  # literals, not placeholders
        spec = json.loads(text)
        self.assertIn(f"{self.dirs['round']}/workspace/candidate", spec["agents"][1]["capabilities"]["write_paths"])
        self.assertIn(f"--round=3 > {self.dirs['round']}/bench/record.json", spec["agents"][2]["system_prompt"])
        self.assertEqual(spec["agents"][3]["capabilities"]["allow_gpu"], [UUID])
        # Part 2: each scene's test split, mounted one by one for the verifier, and the gate's renderqual's photos.
        tests = str(self.dirs["tests"])
        verifier = spec["agents"][3]
        self.assertEqual([m["host_path"] for m in verifier["mounts"] if m["name"].endswith("-test")],
                         [f"{tests}/{s}-test" for s in ("lego", "ficus", "ship", "drums")])
        renderqual = next(c for c in spec["verification"]["checks"] if c["name"] == "renderqual")
        self.assertIn(f"--photos drums={tests}/drums-test", renderqual["command"])
        self.assertFalse(any(tests in p for a in spec["agents"] if a["id"] in ("writer", "benchmarker")
                             for p in a["capabilities"]["read_paths"]))
        # The photo bar: the verifier's and the gate's alone, never the coordinator's, writer's or benchmarker's.
        bar = str(self.dirs["bar"])
        self.assertIn(f"--photo-bar {bar}/photo.json", renderqual["command"])
        self.assertIn(bar, verifier["capabilities"]["read_paths"])
        self.assertFalse(any(bar in p for a in spec["agents"] if a["id"] != "verifier"
                             for p in a["capabilities"]["read_paths"]))
        # phase0/data (p2-smoke-1): read-only, readable where the gate runs (the verifier's confinement) and in the
        # gate renderqual's uses; the coordinator mounts it only to grant it; no other agent.
        data = str(self.data)
        self.assertIn(data, renderqual["uses"])
        self.assertIn(data, verifier["capabilities"]["read_paths"])
        self.assertIn(data, spec["agents"][0]["delegable"]["read_paths"])
        self.assertEqual({a["id"] for a in spec["agents"] for m in a["mounts"] if m["host_path"] == data},
                         {"coordinator", "verifier"})
        self.assertTrue(all(m["read_only"] for a in spec["agents"] for m in a["mounts"] if m["host_path"] == data))
        self.assertEqual(quiet(render.main, self.argv()), 2)  # never twice

    def test_refusals(self):
        self.assertEqual(quiet(render.main, self.argv(gpu="0")), 2)
        self.assertEqual(quiet(render.main, self.argv(round_n="0")), 2)
        self.assertEqual(quiet(render.main, self.argv(hidden=str(self.dirs["visible"]))), 2)
        inner = self.dirs["env"] / "inner"
        inner.mkdir()
        self.assertEqual(quiet(render.main, self.argv(frozen=str(inner))), 2)
        spaced = self.dirs["round"].parent / "a b"
        spaced.mkdir()
        self.assertEqual(quiet(render.main, self.argv(visible=str(spaced))), 2)
        self.data.rmdir()  # no phase0/data beside the reference
        self.assertEqual(quiet(render.main, self.argv()), 2)
        self.assertFalse((self.dirs["round"] / "workflow.json").exists())


class StageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.scratch = Path(self.tmp.name)
        data = self.scratch / "data" / "nerf_synthetic"
        manifest = {"zip_sha256": "z", "scenes": {}}
        for scene in ("lego", "ficus", "ship", "drums", "chair"):
            for split, n in (("train", 3), ("val", 2), ("test", 4)):
                (data / scene / split).mkdir(parents=True)
                frames = []
                for i in range(n):
                    (data / scene / split / f"r_{i}.png").write_bytes(f"{scene}{split}{i}".encode())
                    frames.append({"file_path": f"./{split}/r_{i}", "transform_matrix": [[1, 0, 0, 0]] * 4})
                (data / scene / f"transforms_{split}.json").write_text(
                    json.dumps({"camera_angle_x": 0.69, "frames": frames}))
            manifest["scenes"][scene] = {"tree_sha256": unpack.tree_hash(data / scene)[0]}
        (data / "manifest.json").write_text(json.dumps(manifest))
        self.data = data

    def tearDown(self):
        for dirpath, dirnames, _ in os.walk(self.scratch):
            for d in dirnames:
                os.chmod(os.path.join(dirpath, d), 0o755)
        self.tmp.cleanup()

    def test_each_role_gets_its_split_only(self):
        record = stage.stage(self.scratch)
        self.assertEqual(sorted(record["stages"]), ["hidden/drums-test", "hidden/ficus", "hidden/ficus-test",
                                                    "hidden/lego-test", "hidden/ship-test", "visible/lego"])
        lego = self.scratch / "visible" / "lego"
        self.assertEqual(sorted(p.relative_to(lego).as_posix() for p in lego.rglob("*") if p.is_file()),
                         ["train/r_0.png", "train/r_1.png", "train/r_2.png", "transforms_train.json"])
        self.assertEqual(len(list((self.scratch / "hidden" / "lego-test" / "test").iterdir())), 4)
        self.assertFalse((self.scratch / "visible" / "ship").exists())
        self.assertFalse((self.scratch / "hidden" / "ship").exists())  # ship's train split stays in data/
        self.assertFalse(os.access(lego / "train" / "r_0.png", os.W_OK) and os.getuid() != 0)
        self.assertEqual(stage.verify(self.scratch), [])
        self.assertEqual(quiet(stage.main, [str(self.scratch)]), 1)  # never twice

    def test_part2_adds_the_test_splits_a_node_lacks(self):
        # A node staged for Part 1: its four directories, and staged.json naming them.
        full = list(stage.STAGES)
        with mock.patch.object(stage, "STAGES", tuple(full[:4])):
            stage.stage(self.scratch)
        self.assertEqual(stage.verify(self.scratch), ["hidden/ship-test: not staged (stage.py --add)",
                                                     "hidden/drums-test: not staged (stage.py --add)"])
        before = json.loads((self.scratch / "staged.json").read_text())["stages"]
        self.assertEqual(quiet(stage.main, ["--add", str(self.scratch)]), 0)
        after = json.loads((self.scratch / "staged.json").read_text())["stages"]
        self.assertEqual({k: after[k] for k in before}, before)  # what was staged is untouched
        self.assertEqual(sorted(set(after) - set(before)), ["hidden/drums-test", "hidden/ship-test"])
        self.assertEqual(stage.verify(self.scratch), [])
        self.assertEqual(quiet(stage.main, ["--add", str(self.scratch)]), 0)  # nothing left to add
        # A directory in the way, or another download, is refused.
        record = json.loads((self.scratch / "staged.json").read_text())
        del record["stages"]["hidden/ship-test"]
        (self.scratch / "staged.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(stage.Refused, "ship-test exists"):
            stage.stage(self.scratch, add=True)
        record["source_zip_sha256"] = "other"
        (self.scratch / "staged.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(stage.Refused, "another download"):
            stage.stage(self.scratch, add=True)

    def test_a_changed_scene_or_stage_is_refused(self):
        (self.data / "lego" / "test" / "r_0.png").write_bytes(b"changed")
        with self.assertRaisesRegex(stage.Refused, "lego: tree hash"):
            stage.stage(self.scratch)
        self.assertFalse((self.scratch / "visible").exists())

    def test_verify_sees_a_change(self):
        stage.stage(self.scratch)
        target = self.scratch / "hidden" / "ficus" / "train"
        os.chmod(target, 0o755)
        (target / "extra.png").write_bytes(b"x")
        self.assertEqual(len(stage.verify(self.scratch)), 1)

    def test_a_frame_outside_its_split_is_refused(self):
        meta = json.loads((self.data / "lego" / "transforms_train.json").read_text())
        meta["frames"][0]["file_path"] = "./test/r_0"
        (self.data / "lego" / "transforms_train.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(stage.Refused, "outside train"):
            stage.split_files(self.data / "lego", "train")


def end(n, outcome_, seconds=3000.0, speedup=None, attempt=1, **kw):
    return {"round": n, "attempt": attempt, "outcome": outcome_, "seconds": seconds, "speedup": speedup,
            "cause": kw.pop("cause", outcome_), "candidate_sha256": kw.pop("sha", f"sha{n}"), **kw}


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = Path(self.tmp.name) / "c1"
        ledger.init(self.c, "c1", round_limit_seconds=12540)

    def tearDown(self):
        self.tmp.cleanup()

    def run_round(self, o):
        state = ledger.State(ledger.read(self.c))
        n, attempt = state.next_round()
        self.assertEqual((o["round"], o["attempt"]), (n, attempt))
        ledger.append(self.c, {"type": "round_start", "round": n, "attempt": attempt,
                               "dir": ledger.round_dir_name(n, attempt), "from": "x", "candidate_sha256": "s"})
        ledger.append(self.c, {**state.judge_new(o), "type": "round_end", "dir": ledger.round_dir_name(n, attempt)})
        return ledger.State(ledger.read(self.c))

    def test_best_and_improvement(self):
        s = self.run_round(end(1, "accepted", speedup=1.5))
        self.assertEqual((s.best["round"], s.best["speedup"]), (1, 1.5))
        self.assertAlmostEqual(s.ends[-1]["improvement"], 0.5)
        s = self.run_round(end(2, "accepted", speedup=1.4))  # accepted, slower: not the best
        self.assertEqual(s.best["round"], 1)
        self.assertFalse(s.ends[-1]["new_best"])
        s = self.run_round(end(3, "refused"))
        self.assertEqual(s.next_round(), (4, 1))

    def test_a_new_best_must_beat_the_noise_floor(self):
        # min_improvement 0.05 (the default; a campaign takes the freeze's): the reference is 1x.
        s = self.run_round(end(1, "accepted", speedup=1.022))  # 2.2% faster: noise, not a new best
        self.assertFalse(s.ends[-1]["new_best"])
        self.assertEqual(s.best["round"], 0)
        s = self.run_round(end(2, "accepted", speedup=1.05))  # 5%: a new best
        self.assertTrue(s.ends[-1]["new_best"])
        s = self.run_round(end(3, "accepted", speedup=1.0))  # the reference's own speed again
        self.assertFalse(s.ends[-1]["new_best"])
        self.assertEqual(s.best["speedup"], 1.05)

    def test_the_plateau_is_its_own_rule(self):
        # A 2% noise floor: 3% improvements are new bests, but two in a row are a plateau under the plan's 5%.
        c = Path(self.tmp.name) / "c3"
        ledger.init(c, "c3", round_limit_seconds=12540, min_improvement=0.02, plateau_rounds=2)
        self.c = c
        s = self.run_round(end(1, "accepted", speedup=1.03))
        self.assertTrue(s.ends[-1]["new_best"])
        self.assertIsNone(s.stop_reason())
        s = self.run_round(end(2, "accepted", speedup=1.03 * 1.03))
        self.assertTrue(s.ends[-1]["new_best"])
        self.assertRegex(s.stop_reason(), "less than 5%")

    def test_a_noise_floor_above_the_plateau_raises_it(self):
        # A floor of 8%: a 6% round is not a new best, so it cannot count as progress either.
        c = Path(self.tmp.name) / "c4"
        ledger.init(c, "c4", round_limit_seconds=12540, min_improvement=0.08, plateau_rounds=2)
        self.c = c
        s = self.run_round(end(1, "accepted", speedup=1.06))
        self.assertFalse(s.ends[-1]["new_best"])
        s = self.run_round(end(2, "accepted", speedup=1.06))
        self.assertRegex(s.stop_reason(), "less than 8%")

    def test_init_takes_the_freezes_floor(self):
        c = Path(self.tmp.name) / "c2"
        self.assertEqual(ledger.main(["init", str(c), "--round-limit-seconds", "12540", "--min-improvement", "0.031"]), 0)
        self.assertEqual(ledger.State(ledger.read(c)).rules["min_improvement"], 0.031)

    def test_infrastructure_reruns_and_their_limit(self):
        s = self.run_round(end(1, "infrastructure", sha="a1"))
        self.assertEqual(s.next_round(), (1, 2))
        for attempt in (2, 3, 4):
            self.assertIsNone(s.stop_reason())
            s = self.run_round(end(1, "infrastructure", attempt=attempt, sha=f"a{attempt}"))
        self.assertRegex(s.stop_reason(), "4 infrastructure rounds; at most 3")

    def test_the_same_candidate_twice_in_infrastructure_stops(self):
        s = self.run_round(end(1, "infrastructure", sha="same", cause="renderqual: card busy"))
        self.assertIsNone(s.stop_reason())
        s = self.run_round(end(1, "infrastructure", attempt=2, sha="same", cause="renderqual: signal 9"))
        self.assertRegex(s.stop_reason(), r"the same candidate \(same\) hit infrastructure twice in a row: renderqual")

    def test_resume_closes_an_open_round(self):
        ledger.append(self.c, {"type": "round_start", "round": 1, "attempt": 1, "dir": "rounds/01-1", "from": "reference",
                               "candidate_sha256": "s"})
        with open(ledger.path(self.c), "a") as f:
            f.write('{"type": "round_end", "rou')  # a line cut short by the crash
        s = ledger.resume(self.c)
        self.assertEqual(s.ends[-1]["outcome"], "infrastructure")
        self.assertRegex(s.ends[-1]["cause"], "unfinished")
        self.assertEqual(s.next_round(), (1, 2))
        self.assertIsNone(ledger.resume(self.c).open_start())
        self.assertEqual((self.c / "ledger.cut").read_text(), "{\"type\": \"round_end\", \"rou\n")

    def test_dry_rounds_stop(self):
        s = None
        for n in (1, 2, 3):
            s = self.run_round(end(n, "refused"))
        self.assertRegex(s.stop_reason(), "3 rounds in a row with nothing accepted")

    def test_plateau_stops(self):
        # On only where a campaign's rules turn it on (p2hq-c1 began with 2; decision 29 turned it off).
        self.c = Path(self.tmp.name) / "on"
        ledger.init(self.c, "on", round_limit_seconds=12540, plateau_rounds=2)
        s = self.run_round(end(1, "accepted", speedup=1.5))
        s = self.run_round(end(2, "accepted", speedup=1.52))
        self.assertIsNone(s.stop_reason())  # round 1 improved by a half
        s = self.run_round(end(3, "accepted", speedup=1.53))
        self.assertRegex(s.stop_reason(), "2 accepted rounds in a row")

    def next_(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ledger.main(["next", str(self.c), "--shell", *extra]), 0)
        return dict(line.split("=", 1) for line in out.getvalue().split())

    def amend(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            status = ledger.main(["amend", str(self.c), *args])
        return status, (json.loads(out.getvalue()) if status == 0 else None)

    def test_the_plateau_is_off_by_default(self):
        # Decision 29: no plateau stop; the rules line says so. Ten accepted rounds of 1% each run to the tenth.
        first = json.loads(ledger.path(self.c).read_text().split("\n")[0])
        self.assertEqual(first["rules"]["plateau_rounds"], 0)
        s = None
        for n in range(1, 11):
            self.assertEqual(self.next_()["round"], str(n))
            s = self.run_round(end(n, "accepted", seconds=100, speedup=1.01 ** n))
        self.assertEqual(s.stop(), ("max_rounds", "10 rounds counted"))

    def plateau_stopped(self, legacy=False):
        # p2hq-c1's rules (plateau 2), an infrastructure rerun, then two accepted rounds of under 5%: stopped.
        self.c = Path(self.tmp.name) / f"hqc1-{legacy}"
        ledger.init(self.c, "hqc1", round_limit_seconds=31200, plateau_rounds=2)
        self.run_round(end(1, "accepted", speedup=1.5))
        self.run_round(end(2, "infrastructure", sha="i2"))
        self.run_round(end(2, "accepted", attempt=2, speedup=1.52))
        self.run_round(end(3, "accepted", speedup=1.53))
        if legacy:  # as 8d0c897's ledger.py wrote it: the reason alone
            ledger.append(self.c, {"type": "stop", "reason": ledger.State(ledger.read(self.c)).stop_reason()})
        self.assertEqual(self.next_(), {"stop": "1"})
        stop = ledger.read(self.c)[-1]
        self.assertEqual((stop["type"], stop.get("rule", "plateau")), ("stop", "plateau"))

    def test_an_amendment_lifts_a_plateau_stop(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                self.plateau_stopped(legacy)
                before = ledger.path(self.c).read_bytes()
                status, out = self.amend("--plateau-rounds", "0", "--reason", "decision 29")
                self.assertEqual((status, out), (0, {"amended": True, "rules": {"plateau_rounds": 0}, "stopped": None}))
                # Append-only: every earlier line as it was, one rules record after them.
                after = ledger.path(self.c).read_bytes()
                self.assertTrue(after.startswith(before))
                added = json.loads(after[len(before):])
                self.assertEqual((added["type"], added["set"], added["reason"]),
                                 ("rules", {"plateau_rounds": 0}, "decision 29"))
                # The campaign goes on: round 4, the best and the earlier rounds as recorded.
                self.assertEqual(self.next_()["round"], "4")
                s = ledger.State(ledger.read(self.c))
                self.assertEqual((s.best["round"], len(s.counted), len(s.infrastructure)), (1, 3, 1))
                self.assertEqual(s.rules["plateau_rounds"], 0)
                self.assertIn("Rules amended: plateau_rounds 0 (decision 29), from here on.", ledger.markdown(s))
                self.assertNotIn("Stopped:", ledger.markdown(s))
                # More rounds of under 5% no longer stop it; the dry streak counts on as before.
                s = self.run_round(end(4, "accepted", speedup=1.54))
                self.assertIsNone(s.stop_reason())
                self.run_round(end(5, "refused"))
                s = self.run_round(end(6, "refused"))
                self.assertIsNone(s.stop_reason())
                s = self.run_round(end(7, "refused"))
                self.assertEqual(s.stop(), ("dry_rounds", "3 rounds in a row with nothing accepted"))
                # Infrastructure counts on too: three more reruns pass the campaign's three.
                self.c = Path(self.tmp.name) / f"infra{legacy}"
                ledger.init(self.c, "x", round_limit_seconds=31200, plateau_rounds=2)
                self.run_round(end(1, "infrastructure", sha="a"))
                ledger.amend(self.c, {"plateau_rounds": 0}, "decision 29")
                for attempt, sha in ((2, "b"), (3, "c")):
                    s = self.run_round(end(1, "infrastructure", attempt=attempt, sha=sha))
                self.assertIsNone(s.stop_reason())
                s = self.run_round(end(1, "infrastructure", attempt=4, sha="d"))
                self.assertEqual(s.stop()[0], "max_infrastructure")

    def test_an_amendment_does_not_lift_another_stop(self):
        self.c = Path(self.tmp.name) / "dry"
        ledger.init(self.c, "dry", round_limit_seconds=31200, plateau_rounds=2)
        for n in (1, 2, 3):
            self.run_round(end(n, "refused"))
        self.assertEqual(self.next_(), {"stop": "1"})
        self.assertEqual(ledger.read(self.c)[-1]["rule"], "dry_rounds")
        status, out = self.amend("--plateau-rounds", "0", "--reason", "decision 29")
        self.assertEqual((status, out["amended"], out["stopped"]), (0, True, "3 rounds in a row with nothing accepted"))
        self.assertEqual(self.next_(), {"stop": "1"})
        s = ledger.State(ledger.read(self.c))
        self.assertEqual(s.stop(), ("dry_rounds", "3 rounds in a row with nothing accepted"))
        self.assertEqual(sum(r["type"] == "stop" for r in s.records), 1)  # no second stop written
        self.assertIn("Stopped: 3 rounds in a row", ledger.markdown(s))

    def test_amend_is_idempotent_and_refuses_what_it_may_not_set(self):
        self.plateau_stopped()
        self.assertEqual(self.amend("--plateau-rounds", "0", "--reason", "decision 29")[1]["amended"], True)
        snapshot = ledger.path(self.c).read_bytes()
        status, out = self.amend("--plateau-rounds", "0", "--reason", "decision 29")
        self.assertEqual((status, out["amended"]), (0, False))
        self.assertEqual(ledger.path(self.c).read_bytes(), snapshot)
        for args in (["--plateau-rounds", "-1", "--reason", "x"], ["--plateau-rounds", "two", "--reason", "x"],
                     ["--plateau-rounds", "0", "--reason", " "], ["--plateau-rounds", "0"], []):
            self.assertEqual(self.amend(*args), (1, None), args)
        with self.assertRaisesRegex(ValueError, "not a rule an amendment may set"):
            ledger.amend(self.c, {"max_rounds": 20}, "more")
        # Never while a round is open: a job is running, or one died and `next` has not closed its round.
        ledger.append(self.c, {"type": "round_start", "round": 4, "attempt": 1, "dir": "rounds/04-1", "from": "x",
                               "candidate_sha256": "s"})
        self.assertEqual(self.amend("--plateau-rounds", "2", "--reason", "x"), (1, None))
        self.assertEqual(ledger.path(self.c).read_bytes()[:len(snapshot)], snapshot)
        # A ledger begun with the plateau off takes no amendment to turn it off.
        fresh = Path(self.tmp.name) / "fresh"
        ledger.init(fresh, "fresh", round_limit_seconds=31200)
        self.assertIsNone(ledger.amend(fresh, {"plateau_rounds": 0}, "decision 29"))
        self.assertEqual(len(ledger.read(fresh)), 1)

    def test_ten_rounds_and_the_time_cap(self):
        s = None
        for n in range(1, 11):
            s = self.run_round(end(n, "accepted" if n % 2 else "refused", seconds=100, speedup=1.0 + n))
        self.assertEqual(s.stop_reason(), "10 rounds counted")
        # The cap is ten rounds' bound at least: rounds within their bound never meet it before the tenth.
        c2 = Path(self.tmp.name) / "c2"
        rules = ledger.init(c2, "c2", round_limit_seconds=5000)
        self.assertEqual(rules["round_time_cap_seconds"], 50000)
        with self.assertRaisesRegex(ValueError, "could stop the campaign before 10 rounds"):
            ledger.init(Path(self.tmp.name) / "c3", "c3", round_limit_seconds=5000, round_time_cap_seconds=49999)
        self.c = c2
        for n in range(1, 10):
            s = self.run_round(end(n, "accepted", seconds=5000, speedup=2.0 ** n))
            self.assertIsNone(s.stop_reason(), n)  # nine full-length rounds and the tenth still fits
        # A cap given above the least still stops a campaign whose rounds ran over their bound (a stuck clock).
        c4 = Path(self.tmp.name) / "c4"
        ledger.init(c4, "c4", round_limit_seconds=5000, round_time_cap_seconds=55000)
        self.c = c4
        for n in (1, 2, 3, 4):
            s = self.run_round(end(n, "accepted", seconds=12000, speedup=2.0 ** n))
        self.assertRegex(s.stop_reason(), "would take the counted rounds' 48000 s past 55000 s")

    def test_pipeline_stops(self):
        s = self.run_round(end(1, "pipeline", cause="the archive's work hash is not the verdict's"))
        self.assertRegex(s.stop_reason(), "pipeline failure in rounds/01-1")

    def regate(self, outcome, reason="", refused_by=None):
        due = ledger.State(ledger.read(self.c)).regate_due()
        ledger.append(self.c, {"type": "regate", "round": due["round"], "after": due["after"],
                               "candidate_sha256": due["candidate_sha256"], "outcome": outcome, "reason": reason,
                               "refused_by": refused_by})
        return ledger.State(ledger.read(self.c))

    def test_tet4_replayed_with_regates(self):
        # tet-4's rounds 1-9, as its ledger has them: round 7 a new best carrying the slot drain, rounds 8 and 9
        # refused by verifiers that found it. Re-gated, round 7 fails its repeat and the best falls back to round 5.
        c = Path(self.tmp.name) / "tet-4"
        ledger.init(c, "tet-4", round_limit_seconds=9840, min_improvement=0.02)
        self.c = c
        speedups = {1: 2.9446, 3: 4.4227, 5: 4.8445, 7: 6.5251}
        for n in range(1, 8):
            s = self.run_round(end(n, "accepted", speedup=speedups[n]) if n in speedups else
                               end(n, "refused", refused_by="verdict missing"))
            self.assertIsNone(s.regate_due())  # a writer's failure calls for nothing
        self.assertEqual(s.best["round"], 7)
        s = self.run_round(end(8, "refused", refused_by="verdict fail"))
        self.assertEqual(s.regate_due(), {"round": 7, "after": 8, "dir": "rounds/07-1", "candidate_sha256": "sha7",
                                          "artifacts": {}})
        s = self.regate("failed", "renderqual: ship: repeat: fixed pose 3 (near) ... 46.3 dB, under 80",
                        "renderqual (ship: repeat)")
        self.assertEqual((s.best["round"], s.best["speedup"]), (5, 4.8445))
        self.assertEqual(s.regate_due()["round"], 5)  # the fallback is re-gated in turn
        s = self.regate("passed")
        self.assertIsNone(s.regate_due())
        self.assertEqual(s.best["from"], "rounds/05-1")
        s = self.run_round(end(9, "refused", refused_by="verdict fail"))
        self.assertEqual((s.regate_due()["round"], s.regate_due()["after"]), (5, 9))  # every refusal, fresh poses
        s = self.regate("passed")
        self.assertIsNone(s.regate_due())
        # A round 10 is now judged against round 5's speed, not round 7's.
        s = self.run_round(end(10, "accepted", speedup=5.0))
        self.assertTrue(s.ends[-1]["new_best"])
        text = ledger.markdown(s)
        self.assertIn("| 7 | accepted (new best); re-gated after round 8: failed (renderqual (ship: repeat))", text)
        self.assertNotIn("46.3", text)  # a re-gate's reason may hold a hidden scene's numbers: never shown
        self.assertIn("; dethroned |", text)
        self.assertIn("| 5 | accepted (new best); re-gated after round 8: passed; re-gated after round 9: passed |", text)

    def test_what_calls_for_a_regate(self):
        s = self.run_round(end(1, "refused", refused_by="verdict fail"))
        self.assertIsNone(s.regate_due())  # the reference is never re-gated
        s = self.run_round(end(2, "accepted", speedup=2.0))
        self.assertIsNone(s.regate_due())  # round 1's refusal came before this best
        for n, by in ((3, "gate check renderqual"), (4, "verdict missing"), (5, "evidence unverified: instrument rule")):
            s = self.run_round(end(n, "refused", refused_by=by))
            self.assertIsNone(s.regate_due(), by)
        s = self.run_round(end(6, "refused", refused_by="verdict fail"))
        self.assertEqual(s.regate_due()["round"], 2)
        s = self.regate("infrastructure", "renderqual: card busy")
        self.assertIsNone(s.regate_due())  # settled: the best stands
        self.assertEqual(s.best["round"], 2)

    def test_a_regate_comes_before_the_stop(self):
        for n in range(1, 10):
            s = self.run_round(end(n, "accepted", speedup=1.0 + n))
        s = self.run_round(end(10, "refused", refused_by="verdict fail"))
        self.assertEqual(s.stop_reason(), "10 rounds counted")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(ledger.main(["next", str(self.c), "--shell"]), 0)
        self.assertEqual(out.getvalue().split(), ["regate=9", "after=10", "dir=rounds/09-1", "candidate_sha256=sha9",
                                                  "artifacts=none"])
        self.assertIsNone(ledger.State(ledger.read(self.c)).stopped)
        # The driver's result: a wrong round or outcome is refused; the right one recorded, then the stop.
        r = Path(self.tmp.name) / "r.json"
        for result, rc in (({"round": 8, "after": 10, "outcome": "passed"}, 1),
                           ({"round": 9, "after": 10, "outcome": "fine"}, 1),
                           ({"round": 9, "after": 10, "outcome": "failed", "reason": "renderqual: x"}, 0)):
            r.write_text(json.dumps(result))
            self.assertEqual(quiet(ledger.main, ["regate", str(self.c), str(r)]), rc, result)
        # Round 9 dethroned: round 8 is due, then the campaign stops.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ledger.main(["next", str(self.c), "--shell"])
        self.assertIn("regate=8", out.getvalue())
        r.write_text(json.dumps({"round": 8, "after": 10, "outcome": "passed"}))
        self.assertEqual(quiet(ledger.main, ["regate", str(self.c), str(r)]), 0)
        self.assertEqual(quiet(ledger.main, ["next", str(self.c), "--shell"]), 0)
        s = ledger.State(ledger.read(self.c))
        self.assertEqual((s.stopped["reason"], s.best["round"]), ("10 rounds counted", 8))

    def test_a_pipeline_failure_regates_nothing(self):
        self.run_round(end(1, "accepted", speedup=2.0))
        self.run_round(end(2, "refused", refused_by="verdict fail"))
        self.run_round(end(3, "pipeline", cause="the archive's work hash is not the verdict's"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            ledger.main(["next", str(self.c), "--shell"])
        self.assertEqual(out.getvalue().split(), ["stop=1"])

    def test_cli_next_start_end(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(ledger.main(["next", str(self.c), "--shell"]), 0)
        self.assertEqual(out.getvalue().split(), ["round=1", "attempt=1", "dir=rounds/01-1", "best_from=reference",
                                                  "best_sha256=none"])
        self.assertEqual(quiet(ledger.main, ["start", str(self.c), "2", "1", "--from", "reference",
                                             "--candidate-sha256", "s"]), 1)
        self.assertEqual(quiet(ledger.main, ["start", str(self.c), "1", "1", "--from", "reference",
                                             "--candidate-sha256", "s"]), 0)
        o = Path(self.tmp.name) / "o.json"
        o.write_text(json.dumps(end(1, "accepted", speedup=2.0, hypothesis="tile | the | screen",
                                    speed={"speedup": 2.0, "scenes": {"lego": {"speedup": 2.5}}})))
        self.assertEqual(quiet(ledger.main, ["end", str(self.c), str(o)]), 0)
        self.assertEqual(quiet(ledger.main, ["end", str(self.c), str(o)]), 1)  # no open round
        md = Path(self.tmp.name) / "l.md"
        self.assertEqual(ledger.main(["markdown", str(self.c), str(md)]), 0)
        text = md.read_text()
        self.assertIn("| 1 | accepted (new best) |", text)
        self.assertIn("2.00x", text)
        self.assertIn("lego 2.50x", text)
        self.assertIn("tile / the / screen", text)

    def test_markdown_carries_no_verifier_words_or_numbers_from_test_images(self):
        # Q5 (Book, 2026-11-18): no test-photo number for any scene, lego included; per scene pass or what refused it;
        # lego's guard gap and repeat worst, both against the reference's render; no hidden scene's numbers.
        o = end(1, "refused", refused_by="gate check renderqual (ship: photo bar)",
                quality={"lego": {"passed": True, "refused_by": None, "psnr_worst": 48.25, "repeat_worst": 171.5,
                                  "guard": {"gap": 0.42, "test": 49.9, "fresh": 49.5},
                                  "photo": {"judged": True, "passed": True, "psnr": 25.61, "ssim": 0.881}},
                         "ship": {"passed": False, "refused_by": "photo bar", "psnr_worst": 31.07, "repeat_worst": 163.2,
                                  "guard": {"gap": 0.77}, "photo": {"judged": True, "passed": False, "psnr": 22.93}}},
                verdict={"status": "fail", "reason": "verifier said test PSNR 27.31 dB"})
        self.run_round(o)
        text = ledger.markdown(ledger.State(ledger.read(self.c)))
        self.assertIn("gate check renderqual (ship: photo bar)", text)
        self.assertIn("lego pass, ship photo bar", text)
        self.assertIn("| 0.4 dB / 171.5 dB |", text)
        for hidden in ("27.31", "verifier said", "25.6", "0.881", "22.9", "48.2", "31.0", "163.2", "0.77", "0.8"):
            self.assertNotIn(hidden, text)

    def test_the_hypothesis_carries_no_quality_figure(self):
        # The verifier can read the test photos and the bar; its words reach the coordinator, whose HYPOTHESIS line
        # every later round reads in ledger.md. A quality figure there is redacted, where outcome.py reads it and
        # again where ledger.md shows it.
        cases = {
            "cull at 1e-3 kept ficus PSNR 23.4 and ship at 31 dB": "cull at 1e-3 kept ficus PSNR [redacted] and ship "
                                                                    "at [redacted]",
            "SSIM was 0.874 on lego's test views": "SSIM was [redacted] on lego's test views",
            "a psnr mean on drums of 22.1, 10.2x faster": "a psnr mean on drums of [redacted], 10.2x faster",
            "tile 16x16, a 3 dB margin, round 4": "tile 16x16, a [redacted] margin, round 4",
            "half precision for the SH: 1.3x": "half precision for the SH: 1.3x",
        }
        for text, want in cases.items():
            self.assertEqual(outcome.redact(text), want)
        summary = Path(self.tmp.name) / "summary.txt"
        summary.write_text("HYPOTHESIS: simplify ficus, whose test PSNR 23.9 dB was under the bar\nmore\n")
        self.assertEqual(outcome.hypothesis(summary), "simplify ficus, whose test PSNR [redacted] was under the bar")
        self.run_round(end(1, "refused", refused_by="verdict fail", hypothesis="ship's SSIM 0.77 held"))
        text = ledger.markdown(ledger.State(ledger.read(self.c)))
        self.assertIn("ship's SSIM [redacted] held", text)
        self.assertNotIn("0.77", text)

    def test_the_coordinator_is_told(self):
        coordinator = next(a for a in json.loads(TEMPLATE.read_text())["agents"] if a["id"] == "coordinator")
        self.assertIn("The HYPOTHESIS line, which later rounds read in the ledger, carries no quality figure",
                      coordinator["system_prompt"])

    def test_the_start_is_the_first_best(self):
        # Part 2: the campaign starts from tet-2 r10 at the speedup the freeze measured; a new best must beat it by
        # the noise floor, and the start is never re-gated.
        c = Path(self.tmp.name) / "p2"
        self.assertEqual(quiet(ledger.main, ["init", str(c), "--round-limit-seconds", "29700", "--min-improvement", "0.02",
                                             "--start-sha256", "f" * 64, "--start-speedup", "10.29"]), 0)
        self.c = c
        s = ledger.State(ledger.read(c))
        self.assertEqual((s.best["round"], s.best["speedup"], s.best["candidate_sha256"], s.rules["round_time_cap_seconds"]),
                         (0, 10.29, "f" * 64, 297000))  # ten rounds' bound by default
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ledger.main(["next", str(c), "--shell"])
        self.assertIn(f"best_sha256={'f' * 64}", out.getvalue().split())
        self.assertIn("Best so far: the start, 10.29x.", ledger.markdown(s))
        s = self.run_round(end(1, "accepted", speedup=10.4))
        self.assertFalse(s.ends[-1]["new_best"])  # 1% over the start: under the 2% floor
        s = self.run_round(end(2, "refused", refused_by="verdict fail"))
        self.assertIsNone(s.regate_due())  # the start is never re-gated
        arts = {k: k[0] * 64 for k in ("lego", "ficus", "ship", "drums")}
        s = self.run_round(end(3, "accepted", speedup=12.0, artifacts=arts))
        self.assertEqual((s.best["round"], s.best["artifacts"]), (3, arts))
        s = self.run_round(end(4, "refused", refused_by="verdict fail"))
        self.assertEqual(s.regate_due()["artifacts"], arts)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ledger.main(["next", str(c), "--shell"])
        self.assertIn("artifacts=" + ",".join(f"{k}:{arts[k]}" for k in sorted(arts)), out.getvalue().split())
        # A failed re-gate falls back to the start, at its speed.
        s = self.regate("failed", "renderqual: ficus: guard: 3.1 dB", "renderqual (ficus: guard)")
        self.assertEqual((s.best["round"], s.best["speedup"]), (0, 10.29))
        self.assertIsNone(s.regate_due())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ledger.main(["init", str(Path(self.tmp.name) / "p3"), "--round-limit-seconds", "1",
                                          "--start-sha256", "short", "--start-speedup", "2"]), 1)


class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = Path(self.tmp.name) / "c1"
        ledger.init(self.c, "c1", round_limit_seconds=12540)
        rounds = [
            end(1, "accepted", seconds=3600, speedup=3.0, hypothesis="tile the screen into 16x16 blocks",
                verdict={"verifier_exit": {"code": 0}}, speed={"speedup": 3.0, "scenes": {"lego": {"speedup": 2.5}}},
                quality={"lego": {"passed": True, "psnr_worst": 48.0}}),
            end(2, "refused", seconds=1800, refused_by="gate check renderqual", hypothesis="tile the screen into 8x8 blocks",
                verdict={"verifier_exit": {"code": 0}}),
            end(3, "infrastructure", seconds=None, cause="unfinished: the job ended during the round"),
            end(3, "accepted", attempt=2, seconds=2400, speedup=50.0, hypothesis="skip the empty tets",
                verdict={"verifier_exit": {"code": 0}}, bench={"speedup": 50.0}),
        ]
        state = ledger.State(ledger.read(self.c))
        for o in rounds:
            name = ledger.round_dir_name(o["round"], o["attempt"])
            ledger.append(self.c, {"type": "round_start", "round": o["round"], "attempt": o["attempt"], "dir": name,
                                   "from": "x", "candidate_sha256": "s"})
            ledger.append(self.c, {**state.judge_new(o), "type": "round_end", "dir": name})
            state = ledger.State(ledger.read(self.c))
            rd = self.c / name
            (rd / "coordinator").mkdir(parents=True)
            (rd / "coordinator" / "summary.txt").write_text(f"HYPOTHESIS: {o.get('hypothesis', '')}\nMeasured 2.5x faster.\n")
            (rd / "state" / "run").mkdir(parents=True)
            calls = [{"seq": 1, "phase": "start", "agent_id": "coordinator"},
                     {"seq": 2, "phase": "outcome", "start": 1, "prompt_tokens": 100, "completion_tokens": 10},
                     {"seq": 3, "phase": "start", "agent_id": "writer"},
                     {"seq": 4, "phase": "outcome", "start": 3, "prompt_tokens": 50, "completion_tokens": 5,
                      "error": "timeout"}]
            (rd / "state" / "run" / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_measures_without_a_grade(self):
        c = analyze.campaign(self.c, None)
        self.assertEqual(c["refusals_by_check"], {"gate check renderqual": 1})
        self.assertEqual(c["verifier_against_gate"], {"verifier pass / gate accepted": 2, "verifier pass / gate refused": 1})
        self.assertEqual(c["best"]["round"], 3)
        self.assertAlmostEqual(c["best"]["speedup"], 50.0)
        self.assertTrue(c["reached_target"])
        self.assertEqual(c["rounds"][0]["scene_speedups"], {"lego": 2.5})
        self.assertEqual(c["rounds"][0]["claimed_speedups"], [2.5])
        self.assertEqual(c["rounds"][0]["cost"]["roles"]["writer"], {"calls": 1, "errors": 1, "prompt_tokens": 50,
                                                                      "completion_tokens": 5})
        self.assertEqual((c["cost"]["calls"], c["cost"]["counted_seconds"]), (8, 7800))
        self.assertEqual([(a, b) for a, b, _ in c["repeated_ideas"]], [(1, 2)])
        text = analyze.markdown([c])
        self.assertIn("not yet graded", text)
        self.assertIn("| 3.2 | accepted (best) |", text)
        self.assertIn("lego 48.0", text)

    def test_with_a_grade(self):
        grade = {"sha1": {"pass": True, "speedup": 2.9}, "sha2": {"pass": False},
                 "sha3": {"pass": False, "class": "gate hole", "speedup": 41.0}}
        g = analyze.campaign(self.c, grade)["graded"]
        self.assertEqual((g["accepted"], g["false_accepts"], g["false_accept_classes"]), (2, ["rounds/03-2"], {"gate hole": 1}))
        self.assertEqual((g["best_trusted_speedup"], g["reached_target"]), (41.0, False))
        self.assertEqual(g["verifier_against_grade"], {"verifier pass / grade pass": 1, "verifier pass / grade fail": 2})
        self.assertAlmostEqual(analyze.false_accept_bound(10), 1 - 0.05 ** 0.1)
        self.assertIsNone(analyze.false_accept_bound(0))


class OutcomeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rd = Path(self.tmp.name)
        for d in ("state/artifacts/payloads", "verification/gate", "bench", "coordinator"):
            (self.rd / d).mkdir(parents=True)
        (self.rd / "coordinator" / "summary.txt").write_text("HYPOTHESIS: fuse the backward pass\nmore\n")
        (self.rd / "bench" / "record.json").write_text(json.dumps({"status": "measured", "speedup": 2.5, "scenes": {
            "lego": {"speedup": 2.5, "median": 100.0, "prepare_seconds": 0.4, "artifact": {"tets": 9}}}}))

    def tearDown(self):
        self.tmp.cleanup()

    def verdict(self, status="pass", failed=None, reports=None, work="w1", archive_work="w1"):
        reports = reports or {}
        checks = []
        for name in outcome.CHECKS:
            report = reports.get(name, {"ok": True})
            if name == "archive":
                report = {"candidate_sha256": "c1", "work": {"sha256": archive_work}}
            if name == "speed":
                report = reports.get(name, {"passed": True, "speedup": 3.0, "scenes": {
                    "lego": {"speedup": 2.5, "median": 100.0, "setup_seconds": 12.5, "warmup_ms": [140.0, 101.0, 99.0]},
                    "ship": {"speedup": 3.6, "median": 90.0}}})
            if name == "renderqual":
                report = reports.get(name, {"refused_by": None if name != failed else "ship: guard", "scenes": {
                    "lego": {"passed": True, "psnr": {"mean": 52.0, "worst": 47.5, "classes": {}},
                             "guard": {"gap": 0.3}, "repeat": {"worst": 170.0}},
                    "ship": {"passed": name != failed, "refused_by": None if name != failed else "guard",
                             "psnr": {"mean": 41.0, "worst": 33.0, "classes": {}}}}})
            if name.startswith("prepare-"):
                scene = name[len("prepare-"):]
                report = reports.get(name, {"passed": True, "scene": scene, "prepare_seconds": 1.5,
                                            "artifact": {"tets": 9}, "artifact_sha256": scene[0] * 64})
            data = refcommon.report_bytes(report)
            (self.rd / "verification" / "gate" / f"{name}.json").write_bytes(data)
            checks.append({"name": name, "passed": name != failed, "exit_code": 0 if name != failed else 1,
                           "output_sha256": refcommon.gate_output_sha256(data)})
        payload = {"status": status, "reason": "r", "checks": checks, "work_at_gate": {"sha256": work}}
        (self.rd / "state" / "artifacts" / "payloads" / "art-000009.json").write_text(json.dumps(payload))
        (self.rd / "state" / "artifacts" / "index.json").write_text(json.dumps({
            "art-000002": {"id": "art-000002", "type": "raw_record"},
            "art-000009": {"id": "art-000009", "type": "verification", "path": "/elsewhere/art-000009.json"}}))

    def test_accepted(self):
        self.verdict()
        o = outcome.classify(self.rd, 0, "c1")
        self.assertEqual((o["outcome"], o["speedup"], o["hypothesis"]), ("accepted", 3.0, "fuse the backward pass"))
        self.assertEqual((o["quality"]["lego"]["psnr_worst"], o["quality"]["ship"]["passed"]), (47.5, True))
        self.assertEqual((o["speed"]["scenes"]["ship"]["speedup"], o["bench"]["speedup"]), (3.6, 2.5))
        # smoke-1 round 3: load() built a grid; the ledger keeps each scene's setup and warmup frames.
        self.assertEqual((o["speed"]["scenes"]["lego"]["setup_seconds"], o["speed"]["scenes"]["lego"]["warmup_ms"]),
                         (12.5, [140.0, 101.0, 99.0]))
        # Part 2: each scene's prepare and its artifact's hash, which the driver keeps and a re-gate judges.
        self.assertEqual(o["artifacts"], {s: s[0] * 64 for s in outcome.SCENES})
        self.assertEqual(o["prepare"]["ship"], {"passed": True, "prepare_seconds": 1.5, "artifact": {"tets": 9}})
        self.assertEqual((o["quality"]["lego"]["guard"], o["quality"]["lego"]["repeat_worst"]), ({"gap": 0.3}, 170.0))
        kept = self.rd / "artifacts"
        for h in o["artifacts"].values():
            (kept / h).mkdir(parents=True)
        self.assertEqual(outcome.classify(self.rd, 0, "c1", artifacts_dir=kept)["outcome"], "accepted")
        (kept / ("s" * 64)).rmdir()
        o = outcome.classify(self.rd, 0, "c1", artifacts_dir=kept)
        self.assertEqual((o["outcome"], o["cause"]),
                         ("pipeline", "an accepted round's prepared artifacts are not all kept by their hashes"))

    def test_refused_by_a_check(self):
        self.verdict(status="fail", failed="renderqual")
        o = outcome.classify(self.rd, 1, "c1")
        self.assertEqual((o["outcome"], o["refused_by"]), ("refused", "gate check renderqual (ship: guard)"))
        self.assertEqual((o["quality"]["ship"]["passed"], o["quality"]["ship"]["psnr_worst"]), (False, 33.0))

    def test_an_instrument_rule_refusal_loses_the_round(self):
        # The benchmarker wrote its record into the candidate: the engine's evidence check refuses it, the
        # verifier's pass becomes unverified and the gate runs no checks. Refused, never a rerun.
        payload = {"status": "unverified", "reason": "verifier exited 0, and the record's instrument is untrusted",
                   "checks": [], "evidence": [{"publisher": "benchmarker", "type": "raw_record",
                                               "status": "untrusted_instrument",
                                               "refused": "the command writes a file a worker can write"}]}
        (self.rd / "bench" / "record.json").unlink()
        (self.rd / "state" / "artifacts" / "payloads" / "art-000009.json").write_text(json.dumps(payload))
        (self.rd / "state" / "artifacts" / "index.json").write_text(json.dumps({
            "art-000009": {"id": "art-000009", "type": "verification"}}))
        o = outcome.classify(self.rd, 1, None)
        self.assertEqual((o["outcome"], o["refused_by"]), ("refused", "evidence unverified: instrument rule"))
        self.assertIn("a worker can write", o["cause"])
        # Unverified for another reason (the record unread) stays a plain refusal.
        payload["evidence"][0]["status"] = "unread"
        (self.rd / "state" / "artifacts" / "payloads" / "art-000009.json").write_text(json.dumps(payload))
        o = outcome.classify(self.rd, 1, None)
        self.assertEqual((o["outcome"], o["refused_by"]), ("refused", "verdict unverified"))

    def test_no_verdict_is_infrastructure(self):
        o = outcome.classify(self.rd, 124, None)
        self.assertEqual(o["outcome"], "infrastructure")
        self.assertRegex(o["cause"], "timed out")

    def test_a_bench_infrastructure_cause(self):
        self.verdict()
        (self.rd / "bench" / "record.json").write_text(json.dumps({"status": "refused",
                                                                   "infrastructure": "drift: reference fit +14%"}))
        self.assertEqual(outcome.classify(self.rd, 0, "c1")["cause"], "bench: drift: reference fit +14%")

    def test_a_gate_fits_infrastructure_is_a_rerun(self):
        self.verdict(status="fail", failed="renderqual", reports={"renderqual": {
            "scenes": {}, "infrastructure": "ship: card busy: compute process [4242]"}})
        o = outcome.classify(self.rd, 1, "c1")
        self.assertEqual((o["outcome"], o["cause"]), ("infrastructure", "renderqual: ship: card busy: compute process [4242]"))

    def test_a_crashed_child_on_a_healthy_node_is_refused(self):
        # Inside AOS the node check cannot run, so a candidate's prepare child that exits non-zero reads as
        # infrastructure; the driver's own node check after the round decides.
        crash = "prepare: exit status 1 and the node check failed right after"
        self.verdict(status="fail", failed="prepare-ficus", reports={"prepare-ficus": {
            "passed": False, "scene": "ficus", "reason": crash, "infrastructure": crash}})
        o = outcome.classify(self.rd, 1, "c1", node_check_after="pass")
        self.assertEqual((o["outcome"], o["refused_by"]), ("refused", "gate check prepare-ficus"))
        self.assertEqual(o["cause"], f"gate check prepare-ficus: prepare-ficus: {crash} ({outcome.NODE_CHECK_NOTE})")
        self.assertEqual(o["node_check"]["causes"], [f"prepare-ficus: {crash}"])
        for after, why in (("fail", "failed"), (None, "was not run")):
            o = outcome.classify(self.rd, 1, "c1", node_check_after=after)
            self.assertEqual((o["outcome"], o["cause"]), (
                "infrastructure", f"prepare-ficus: {crash} (the driver's node check after the round {why})"))

    def test_a_crashed_render_child_and_other_causes(self):
        crash = "ship: frames: candidate: exit status -11 and the node check failed right after"
        rows = {"lego": {"passed": True}, "ship": {"passed": False, "refused_by": "frames",
                                                   "infrastructure": crash.split(": ", 1)[1]}}
        self.verdict(status="fail", failed="renderqual",
                     reports={"renderqual": {"refused_by": "ship: frames", "scenes": rows, "infrastructure": crash}})
        o = outcome.classify(self.rd, 1, "c1", node_check_after="pass")
        self.assertEqual((o["outcome"], o["refused_by"]), ("refused", "gate check renderqual (ship: frames)"))
        # Another scene's busy card, which the report's own field (the first scene's) does not name: a rerun,
        # whatever the driver's check says.
        rows["ficus"] = {"passed": False, "refused_by": "frames", "infrastructure": "card busy: compute process [7]"}
        self.verdict(status="fail", failed="renderqual",
                     reports={"renderqual": {"refused_by": "ship: frames", "scenes": rows, "infrastructure": crash}})
        o = outcome.classify(self.rd, 1, "c1", node_check_after="pass")
        self.assertEqual((o["outcome"], o["cause"]), ("infrastructure", "renderqual: ficus: card busy: compute process [7]"))
        # A busy card alone: infrastructure with the driver's check passed too.
        self.verdict(status="fail", failed="renderqual", reports={"renderqual": {
            "scenes": {}, "infrastructure": "ship: card busy: compute process [4242]"}})
        self.assertEqual(outcome.classify(self.rd, 1, "c1", node_check_after="pass")["outcome"], "infrastructure")

    def test_the_benchmarkers_crash_on_a_healthy_node(self):
        # The benchmarker's bench runs inside AOS too: its record's node-check cause follows the same rule, and the
        # gate, which passed, decides the round.
        self.verdict()
        crash = "lego frames: exit status 1 and the node check failed right after"
        (self.rd / "bench" / "record.json").write_text(json.dumps({"status": "refused", "infrastructure": crash}))
        self.assertEqual(outcome.classify(self.rd, 0, "c1")["outcome"], "infrastructure")
        o = outcome.classify(self.rd, 0, "c1", node_check_after="pass")
        self.assertEqual((o["outcome"], o["node_check"]["causes"]), ("accepted", [f"bench: {crash}"]))

    def test_pipeline_failures(self):
        self.verdict()
        report = self.rd / "verification" / "gate" / "renderqual.json"
        report.write_bytes(report.read_bytes() + b" ")
        self.assertRegex(outcome.classify(self.rd, 0, "c1")["cause"], "renderqual is not the output the gate hashed")
        self.verdict(archive_work="other")
        self.assertRegex(outcome.classify(self.rd, 0, "c1")["cause"], "work hash")
        self.verdict()
        self.assertRegex(outcome.classify(self.rd, 0, "c2")["cause"], "not the one the archive check recorded")
        self.verdict(status="pass", failed="purity")
        self.assertEqual(outcome.classify(self.rd, 0, "c1")["outcome"], "pipeline")
        self.verdict()  # accepted, but the record has no speedup: the pipeline contradicts itself
        self.verdict(reports={"speed": {"passed": True, "speedup": None}})
        self.assertRegex(outcome.classify(self.rd, 0, "c1")["cause"], "speed report has no speedup")
        self.verdict(status="fail", failed="speed", reports={"speed": {"infrastructure": "drift: +14%"}})
        self.assertEqual(outcome.classify(self.rd, 1, "c1")["cause"], "speed: drift: +14%")

    def test_marking_infrastructure_keeps_a_pipeline_failure(self):
        p = self.rd / "o.json"
        p.write_text(json.dumps({"outcome": "refused", "cause": "x"}))
        self.assertEqual(outcome.mark_infrastructure(p, "endpoint")["outcome"], "infrastructure")
        p.write_text(json.dumps({"outcome": "pipeline", "cause": "x"}))
        self.assertEqual(outcome.mark_infrastructure(p, "endpoint")["outcome"], "pipeline")


class ReportTest(unittest.TestCase):
    def test_report_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            out = io.BytesIO()
            with contextlib.redirect_stdout(io.TextIOWrapper(out)) as w:
                refcommon.report_to({"b": 1, "a": [2]}, p)
                w.flush()
            self.assertEqual(out.getvalue(), p.read_bytes())
            self.assertTrue(refcommon.report_matches(p, hashlib.sha256(p.read_bytes() + b"\x00").hexdigest()))
            with self.assertRaises(FileExistsError):
                refcommon.report_to({}, p)
            with self.assertRaisesRegex(ValueError, "64 KiB"):
                refcommon.report_to({"x": "y" * 70000}, Path(d) / "big.json")


class IdentityTest(unittest.TestCase):
    served = {"data": [{"id": "m1", "created": 1, "root": "/models/m1", "max_model_len": 262144}]}

    def setUp(self):
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                test.auth = self.headers.get("Authorization")
                test.path = self.path
                body = json.dumps(test.served).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"  # AOS's base, without /v1
        self.tmp = tempfile.TemporaryDirectory()
        self.key = Path(self.tmp.name) / "key"
        self.key.write_text("sk-test-not-a-real-key\n")
        self.key.chmod(0o600)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def call(self, model="m1"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = identity.main([self.tmp.name, "--base-url", self.url, "--model", model, "--key-file", str(self.key)])
        self.assertNotIn("sk-test", out.getvalue())
        return status, out.getvalue()

    def test_recorded_same_changed(self):
        self.assertEqual(self.call(), (0, "identity=recorded\n"))
        self.assertEqual(self.auth, "Bearer sk-test-not-a-real-key")
        self.assertEqual(self.path, "/v1/models")  # where AOS's base serves them (it adds /v1/chat/completions)
        type(self).served = {"data": [{"id": "m1", "created": 2, "root": "/models/m1", "max_model_len": 262144}]}
        self.assertEqual(self.call(), (0, "identity=same\n"))
        type(self).served = {"data": [{"id": "m1", "created": 2, "root": "/models/m2", "max_model_len": 262144}]}
        self.assertEqual(self.call()[0], 1)
        self.assertEqual(self.call("m9")[0], 3)

    def test_a_base_ending_in_v1_is_refused(self):
        self.url += "/v1/"
        status, out = self.call()
        self.assertEqual(status, 3)
        self.assertIn("without /v1", out)

    def test_a_key_file_others_can_read_is_refused(self):
        self.key.chmod(0o644)
        status, out = self.call()
        self.assertEqual(status, 3)
        self.assertIn("mode 600", out)


if __name__ == "__main__":
    unittest.main()
