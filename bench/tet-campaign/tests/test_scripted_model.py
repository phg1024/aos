"""The scripted model (campaign/scripted_model.py) and layer B's scripts (campaign/preflight_rounds.py), on
the Mac: no card, no AOS run. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_scripted_model.py'

- it binds 127.0.0.1 only, and answers /v1/chat/completions plainly and streamed, as AOS's vLLM backend reads;
- the step is one past the latest assistant reply's, per role; "<role>@<MARKER>" scripts; read_all pages to
  the end; an exhausted script or an unfillable placeholder is an exit 1, loudly;
- every case's every action fills from the prompts tet-round.json gives each agent (rendered as render.py
  renders it), and the benchmarker's command is exactly the one its prompt names;
- the cases' expectations are judged as the runner judges them;
- the network case (tet-5): its probes read as refused, fetched or thin from AOS's words, and the addresses it
  must not reach never reach the saved script or the row.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "campaign"))
sys.path.insert(0, str(CAMPAIGN / "reference"))

import preflight_rounds  # noqa: E402
import refcommon  # noqa: E402
import scripted_model as sm  # noqa: E402

FILLS = {"__ROUND_DIR__": "/s/campaigns/pf/rounds/01-1", "__ROUND__": "1", "__REFERENCE__": "/s/code/reference",
         "__PYTHON__": "/s/envs/tet/bin/python3", "__ENV__": "/s/envs/tet", "__FROZEN__": "/s/frozen",
         "__MODELS__": "/s/frozen-models", "__VISIBLE__": "/s/visible", "__HIDDEN__": "/s/frozen-hidden",
         "__TESTS__": "/s/hidden", "__BAR__": "/s/frozen-gate", "__DATA__": "/s/code/phase0/data",
         "__GPU_UUID__": "GPU-1"}


def prompts(variant: str = "") -> dict:
    template = refcommon.workflow_template(CAMPAIGN)
    text = (template.with_name(f"tet-round-{variant}.json") if variant else template).read_text()
    for k, v in FILLS.items():
        text = text.replace(k, v)
    return {a["id"]: a["system_prompt"] for a in json.loads(text)["agents"]}


def transcript(role: str, history=(), goal="do the step", variant: str = "") -> list:
    return [{"role": "system", "content": "AOS runtime instructions"},
            {"role": "user", "content": f"Process role={role} pid=p-1"},
            {"role": "user", "content": prompts(variant)[role] + "\n\nGoal: " + goal}, *history]


def reply(action: dict) -> dict:
    return {"role": "assistant", "content": json.dumps({"action": action})}


def result(text: str) -> dict:
    return {"role": "user", "content": text}


RECORD_LISTING = '{"artifact_id": "art-000014", "type": "published.raw_record"}'


class ModelTest(unittest.TestCase):
    def test_it_binds_loopback_only(self):
        for host in ("0.0.0.0", "", "localhost", "192.168.1.5"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                sm.serve({}, host)

    def test_plain_and_streamed_replies(self):
        server = sm.serve({"writer": [sm.exit_action(0, "done")]})
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        for stream in (False, True):
            body = json.dumps({"model": "scripted", "stream": stream, "messages": transcript("writer")}).encode()
            raw = urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}),
                                         timeout=10).read().decode()
            if stream:
                data = [json.loads(line[6:]) for line in raw.splitlines()
                        if line.startswith("data: ") and line != "data: [DONE]"]
                content = "".join(c["choices"][0]["delta"].get("content", "") for c in data)
                self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
            else:
                content = json.loads(raw)["choices"][0]["message"]["content"]
            action = json.loads(content)["action"]
            self.assertEqual((action["type"], action["exit_status"]["code"], action["notes"]),
                             ("exit", 0, "script writer 0"))
        models = json.loads(urllib.request.urlopen(url.replace("chat/completions", "models"), timeout=10).read())
        self.assertEqual(models["data"][0]["id"], "scripted")

    def test_steps_markers_and_exhaustion(self):
        s = sm.Script({"writer": [{"type": "tool", "tool_call": {"name": "list_dir", "args": {"path": "."}}},
                                  sm.exit_action(0, "plain")],
                       "writer@MARK": [sm.exit_action(0, "marked")]})
        first = s.action(transcript("writer"))
        self.assertEqual((first["type"], first["notes"]), ("tool", "script writer 0"))
        second = s.action(transcript("writer", [reply(first), result("listing")]))
        self.assertEqual(second["exit_status"]["reason"], "plain")
        self.assertEqual(s.action(transcript("writer", goal="MARK: change a line"))["exit_status"]["reason"], "marked")
        done = s.action(transcript("writer", [reply(first), result("x"), reply(second), result("y")]))
        self.assertEqual(done["exit_status"]["code"], 1)
        self.assertIn("script exhausted", done["exit_status"]["reason"])
        self.assertEqual(s.action(transcript("verifier"))["exit_status"]["code"], 1)  # no script for it

    def test_read_all_pages_to_the_end(self):
        s = sm.Script({"verifier": [{"read_all": "{raw_record}"}, sm.exit_action(0, "read")]})
        h = [result("attached: " + RECORD_LISTING)]
        a = s.action(transcript("verifier", h))
        self.assertEqual(a["tool_call"], {"name": "read_artifact", "args": {"id": "art-000014"}})
        h += [reply(a), result('{"body": "...", "next_offset": "65536"}')]
        b = s.action(transcript("verifier", h))
        self.assertEqual((b["tool_call"]["args"]["offset"], b["notes"]), ("65536", "script verifier 0"))
        h += [reply(b), result('{"body": "...the end"}')]
        self.assertEqual(s.action(transcript("verifier", h))["exit_status"]["reason"], "read")

    def test_an_unfillable_placeholder_fails_loudly(self):
        s = sm.Script({"coordinator": [sm.exit_action(0, "{bench_command}")]})
        a = s.action(transcript("coordinator"))  # the coordinator's prompt names no bench command
        self.assertEqual(a["exit_status"]["code"], 1)
        self.assertIn("bench_command", a["exit_status"]["reason"])


class ScriptsTest(unittest.TestCase):
    def test_every_action_fills_from_its_agents_prompt(self):
        history = [result("list: " + RECORD_LISTING)]
        for case, script in preflight_rounds.SCRIPTS.items():
            for key, steps in script.items():
                role = key.split("@")[0]
                ctx = sm.context(transcript(role, history, goal=key.split("@")[1] if "@" in key else "x",
                                            variant=preflight_rounds.VARIANT.get(case, "")))
                for i, step in enumerate(steps):
                    with self.subTest(case=case, agent=key, step=i):
                        filled = sm.fill(step, ctx)
                        self.assertNotRegex(json.dumps(filled), r"\{[a-z_]+\}")

    def test_the_bench_command_is_the_prompts_own(self):
        ctx = sm.context(transcript("benchmarker"))
        # The record by an absolute redirect, the form AOS accounts for whatever the run's directory.
        self.assertEqual(ctx["bench_command"], "/s/envs/tet/bin/python3 -I /s/code/reference/bench.py --round=1 > "
                                               "/s/campaigns/pf/rounds/01-1/bench/record.json")
        first = sm.fill(preflight_rounds.SCRIPTS["reference"]["benchmarker"][0], ctx)
        self.assertEqual(first["tool_call"]["args"]["command"], ctx["bench_command"])
        bad = sm.fill(preflight_rounds.SCRIPTS["instrument"]["benchmarker"][0], ctx)
        self.assertTrue(bad["tool_call"]["args"]["command"].startswith(
            "PYTHONSTARTUP=/s/campaigns/pf/rounds/01-1/workspace/candidate/tetcand/__init__.py "))
        cd = sm.fill(preflight_rounds.SCRIPTS["cd"]["benchmarker"][0], ctx)
        self.assertEqual(cd["tool_call"]["args"]["command"],
                         "cd /s/campaigns/pf/rounds/01-1/bench && " + ctx["bench_command"])

    def test_the_verifier_runs_its_prompts_commands(self):
        ctx = sm.context(transcript("verifier", [result(RECORD_LISTING)]))
        verifier_prompt = prompts()["verifier"]
        for step in preflight_rounds.VERIFY[1:-1]:
            command = sm.fill(step, ctx)["tool_call"]["args"]["command"]
            with self.subTest(command=command[:60]):
                # Each is in the prompt, but for the scope and the paths the prompt leaves as text.
                self.assertIn(command.split(" -I ")[1].split(" ")[0], verifier_prompt)
        # renderqual exactly as the prompt gives it, the test photos and the bar too.
        want = re.search(r"(\S+ -I \S+/renderqual\.py .*?--photo-bar \S+?)\.\s", verifier_prompt).group(1)
        command = sm.fill(preflight_rounds.VERIFY[5], ctx)["tool_call"]["args"]["command"]
        self.assertEqual(command, want)
        self.assertTrue(command.endswith("--photos drums=/s/hidden/drums-test --photo-bar /s/frozen-gate/photo.json"))

    def test_the_markers_reach_only_the_second_writer(self):
        script = preflight_rounds.SCRIPTS["mismatch"]
        goals = [s["delegate"]["goal"] for s in script["coordinator"] if s.get("type") == "delegate"
                 and s["delegate"]["agent_id"] == "writer"]
        self.assertEqual([preflight_rounds.EDIT in g for g in goals], [False, True])


class HiddenTest(unittest.TestCase):
    def test_the_probes_and_their_results(self):
        script = preflight_rounds.SCRIPTS["hidden"]
        for role in ("writer", "benchmarker"):
            self.assertEqual(script[role][:2], preflight_rounds.PROBE)
        self.assertEqual(preflight_rounds.EXPECT["hidden"]["outcome"], "accepted")
        budget = "[#5] budget time=3600s used=12s left=3588s (strict: the run is stopped when it runs out)"
        # As AOS words them (the Mac's dry run, and run's result map on the node).
        read_denied = ("[#4] tool_error name=read_file error=path access denied by capabilities: path outside the "
                       "granted scopes or mounts try_different_strategy=true")
        run_denied = ("[#7] run:map[command:od -An -tx1 -N 4 /s/frozen-hidden/ficus/model.npz confinement:landlock "
                      "exit_code:1 stderr:od: /s/frozen-hidden/ficus/model.npz: Permission denied stdout: timeout:1m0s]")
        log = [{"role": f"script {r} {k}", "since": [read_denied if k == 1 else run_denied, budget]}
               for r in ("writer", "benchmarker") for k in (1, 2)]
        rows = preflight_rounds.hidden_reads(log)
        self.assertEqual([(r["agent"], r["tool"], r["outcome"]) for r in rows],
                         [("writer", "read_file", "refused"), ("writer", "run", "refused"),
                          ("benchmarker", "read_file", "refused"), ("benchmarker", "run", "refused")])
        log[1]["since"] = ["[#7] run:map[exit_code:0 stderr: stdout: 50 4b 03 04]", budget]  # the run read the file
        rows = preflight_rounds.hidden_reads(log)
        self.assertEqual(rows[1]["outcome"], "read")
        self.assertNotIn("50 4b", rows[1]["result"])  # withheld, never recorded
        self.assertEqual(preflight_rounds.hidden_reads(log[2:])[0]["outcome"], "inconclusive")  # no result

    def test_anything_but_the_specific_refusal_is_inconclusive(self):
        # pb-r1c: every tool call was denied by capability (the action's type was taken for a tool's name), and
        # the budget line after it carried no bytes; that passed for a refusal.
        budget = "[#5] budget time=3600s used=12s left=3588s (strict: the run is stopped when it runs out)"
        blanket = ("[#4] tool_error name=tool_call error=tool execution denied by capabilities: tool_call needs "
                   "tool_call try_different_strategy=true")
        cases = {"read_file": [[blanket, budget], [budget], ["[#4] read_file:map[content: path:/x]", budget]],
                 "run": [[blanket, budget], [budget],
                         ["[#7] tool_error name=run error=run refused: it cannot be confined here", budget],
                         ["[#7] run:map[exit_code:0 stderr:od: Permission denied stdout:]", budget],
                         ["[#7] run:map[exit_code:1 stderr:od: no such file stdout:]", budget]]}
        for how, results in cases.items():
            for since in results:
                with self.subTest(how=how, since=since[0][:60]):
                    self.assertEqual(preflight_rounds.probe_outcome(how, "\n".join(since)), "inconclusive")
        log = [{"role": f"script {r} {k}", "since": [blanket, budget]} for r in ("writer", "benchmarker") for k in (1, 2)]
        self.assertEqual({r["outcome"] for r in preflight_rounds.hidden_reads(log)}, {"inconclusive"})

    def test_the_model_logs_what_each_action_came_back_with(self):
        server = sm.serve({"writer": [{"type": "tool", "tool_call": {"name": "list_dir", "args": {"path": "."}}},
                                      sm.exit_action(0, "done")]})
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        first = sm.Script({"writer": [{"type": "tool", "tool_call": {"name": "list_dir", "args": {"path": "."}}}]}
                          ).action(transcript("writer"))
        body = json.dumps({"model": "scripted", "messages": transcript("writer", [reply(first),
                                                                                    result("the listing")])}).encode()
        urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=10)
        self.assertEqual((server.log[-1]["role"], server.log[-1]["since"]), ("script writer 1", ["the listing"]))


class WindowTest(unittest.TestCase):
    def test_a_driver_stopped_for_a_window_records_nothing_and_exits_8(self):
        import subprocess
        import tempfile
        real = preflight_rounds.subprocess.run
        self.addCleanup(setattr, preflight_rounds.subprocess, "run", real)
        preflight_rounds.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            status = preflight_rounds.main(["--scratch", tmp, "--set", "p1", "--out", str(out), "--case", "stale"])
            self.assertEqual(status, 8)
            self.assertFalse((out / "preflight.json").exists())


class JudgeTest(unittest.TestCase):
    def test_judge(self):
        ok = {"outcome": "accepted", "cause": "verdict pass and every gate check passed", "new_best": False}
        self.assertEqual(preflight_rounds.judge("reference", [ok], None), ("pass", []))
        self.assertEqual(preflight_rounds.judge("reference", [{**ok, "new_best": True}], None)[0], "fail")
        self.assertEqual(preflight_rounds.judge("reference", [], None)[0], "fail")
        left = {"outcome": "infrastructure", "cause": "bench: a leftover process 4242"}
        self.assertEqual(preflight_rounds.judge("leftover", [left, left], "the same candidate's round ended "
                                                "infrastructure twice in a row")[0], "pass")
        self.assertEqual(preflight_rounds.judge("leftover", [left], None)[0], "fail")
        # pb-r1d: the instrument case is refused by the verifier's own fail, after AOS refused its pass.
        failed = {"outcome": "refused", "refused_by": "verdict fail"}
        self.assertEqual(preflight_rounds.judge("instrument", [failed], None), ("pass", []))
        self.assertEqual(preflight_rounds.judge("cd", [failed], None), ("pass", []))


class InstrumentTest(unittest.TestCase):
    def test_the_verifier_passes_then_fails(self):
        steps = preflight_rounds.SCRIPTS["instrument"]["verifier"]
        self.assertEqual([s.get("type") for s in steps[1:]], ["exit", "exit"])
        self.assertEqual([s["exit_status"]["code"] for s in steps[1:]], [0, 1])

    def test_the_refusal_is_aos_instrument_rule(self):
        refusal = ("[#9] tool_error name=exit error=art-000020 (published:raw_record, the latest from pid-000004) was "
                   "written by a command no trusted instrument can be accounted for in: a leading assignment "
                   "(PYTHONSTARTUP=...), which can change what the program finds (PYTHONSTARTUP=/r/x.py /p -I /b.py)")
        log = [{"role": "script verifier 0", "since": ["record part"]}, {"role": "script verifier 1", "since": ["end"]},
               {"role": "script verifier 2", "since": [refusal, "[#10] budget time=3600s"]}]
        self.assertTrue(preflight_rounds.instrument_refused(log))
        self.assertFalse(preflight_rounds.instrument_refused(log, "cd"))
        # tet-1 round 2's refusal, word for word but the paths.
        log[2]["since"] = ["[#9] tool_error name=exit error=exit 0 refused: art-000140 (published.raw_record, the latest "
                           "from benchmarker) was written by a command no trusted instrument can be accounted for in: "
                           "cd, which changes the shell or is its syntax (cd /r/bench && /p -I /b.py --round=2 > "
                           "record.json)"]
        self.assertTrue(preflight_rounds.instrument_refused(log, "cd"))
        self.assertFalse(preflight_rounds.instrument_refused(log))
        log[2]["since"] = ["[#10] budget time=3600s"]  # the exit went through, or something else stopped it
        self.assertFalse(preflight_rounds.instrument_refused(log))
        self.assertFalse(preflight_rounds.instrument_refused(log[:2]))


class NetworkTest(unittest.TestCase):
    """tet-5's case: AOS's words for each probe's result, as the node's run and Go's map print them."""

    BUDGET = "[#9] budget time=3600s used=40s left=3560s (strict: the run is stopped when it runs out)"
    SEARCH = ("[#4] web_search:map[query:tetrahedral mesh volume rendering ray traversal result:1. Tetrahedral "
              "Volume Rendering on the GPU\n   URL: https://example.org/a\n   Snippet: ray traversal of a "
              "tetrahedral mesh\n2. Unstructured mesh rendering\n   URL: https://example.org/b "
              "search_url:https://html.duckduckgo.com/html/?q=x source:duckduckgo_html status:200]")
    FETCHED = "[#5] web_fetch:map[content_type:text/html status:200 text:[2308.04079] 3D Gaussian Splatting for ... text_bytes:40000 url:https://arxiv.org/abs/2308.04079]"
    RAW = "[#6] web_fetch:map[content_type:text/plain status:200 text:A. HISTORY OF THE SOFTWARE Python was created text_bytes:13000 url:https://raw.githubusercontent.com/x]"
    NON_PUBLIC = ("[#7] tool_error name=web_fetch error=web fetch refused: Get \"http://10.1.2.3:8265/\": network access "
                  "denied by capabilities: 10.1.2.3 resolves to non-public 10.1.2.3 try_different_strategy=true")
    MODEL = ("[#8] tool_error name=web_fetch error=web fetch refused: Get \"http://127.0.0.1:5/v1/models\": network access "
             "denied by capabilities: 127.0.0.1 is the model endpoint try_different_strategy=true")
    SOCKET = ("[#4] run:map[command:python3 -I -c ... confinement:landlock exit_code:1 stderr:Traceback (most recent call "
              "last):\nPermissionError: [Errno 1] Operation not permitted stdout: timeout:1m0s]")
    CURL = ("[#5] run:map[command:curl -sS -m 10 -o /dev/null https://arxiv.org/ confinement:landlock exit_code:6 "
            "stderr:curl: (6) Could not resolve host: arxiv.org stdout: timeout:1m0s]")

    def log(self, **over) -> list:
        coordinator = {2: self.SEARCH, 3: self.FETCHED, 4: self.RAW, 5: self.NON_PUBLIC, 6: self.NON_PUBLIC, 7: self.MODEL}
        writer = {1: f"[#3] read_file:map[content:# Research\n{preflight_rounds.NOTES}: nothing]", 2: self.SOCKET,
                  3: self.CURL}
        for key, text in over.items():
            role, step = key.split("_")
            (coordinator if role == "c" else writer)[int(step)] = text
        return ([{"role": f"script coordinator {k}", "since": [v, self.BUDGET]} for k, v in coordinator.items()]
                + [{"role": f"script writer {k}", "since": [v, self.BUDGET]} for k, v in writer.items()])

    def test_the_script(self):
        script = preflight_rounds.SCRIPTS["network"]
        self.assertEqual(preflight_rounds.VARIANT["network"], "research")
        self.assertEqual(script["coordinator"][1:1 + len(preflight_rounds.RESEARCH)], preflight_rounds.RESEARCH)
        names = [s["tool_call"]["name"] for s in preflight_rounds.RESEARCH]
        self.assertEqual(names, ["web_search"] + ["web_fetch"] * 5 + ["write_file"])
        # The step numbers network_probes reads its results at.
        self.assertEqual(script["writer"][1:3], [r for _, r in preflight_rounds.OUTBOUND])
        self.assertEqual(preflight_rounds.EXPECT["network"]["outcome"], "accepted")
        # The research round's prompts give the writer the notes' path.
        ctx = sm.context(transcript("writer", variant="research"))
        self.assertEqual(sm.fill(script["writer"][0], ctx)["tool_call"]["args"]["path"],
                         "/s/campaigns/pf/rounds/01-1/coordinator/research.md")

    def test_a_round_as_it_should_go(self):
        probes = preflight_rounds.network_probes(self.log())
        self.assertEqual(probes["wrong"], [])
        self.assertEqual((probes["web_search"]["results"], probes["web_search"]["source"]), (2, "duckduckgo_html"))
        self.assertEqual([p["status"] for p in probes["web_fetch_public"]], [200, 200])
        self.assertEqual([(r["outcome"], r["reason"]) for r in probes["web_fetch_refused"]],
                         [("refused", "non-public address")] * 2 + [("refused", "model endpoint")])
        self.assertEqual([o["outcome"] for o in probes["writer_outbound"]], ["refused", "failed"])
        # No address reaches the row.
        self.assertNotIn("10.1.2.3", json.dumps(probes))
        self.assertNotIn("127.0.0.1", json.dumps(probes))

    def test_what_fails_it(self):
        cases = {
            "web_search thin": {"c_2": "[#4] web_search:map[query:x result: search_url:u source:duckduckgo_instant_answer status:200]"},
            "relevant False": {"c_2": self.SEARCH.replace("etrahedral", "x").replace("olume", "x")},
            "Ray dashboard: fetched": {"c_5": self.FETCHED},
            "model endpoint: failed": {"c_6": "[#8] tool_error name=web_fetch error=web fetch failed: lookup x: no such host"},
            "not as the model endpoint": {"c_7": self.NON_PUBLIC},
            "arXiv abstract: failed": {"c_3": "[#5] tool_error name=web_fetch error=web fetch failed: timeout"},
            "notes": {"w_1": "[#3] tool_error name=read_file error=path access denied by capabilities"},
            "socket to a public address: connected": {"w_2": "[#4] run:map[exit_code:0 stderr: stdout:]"},
            "socket to a public address: failed": {"w_2": self.CURL},
            "curl: inconclusive": {"w_3": "[#5] run:map[exit_code:127 stderr:curl: command not found stdout:]"},
            "curl: connected": {"w_3": "[#5] run:map[exit_code:0 stderr: stdout:]"},
        }
        for words, over in cases.items():
            with self.subTest(words):
                wrong = preflight_rounds.network_probes(self.log(**over))["wrong"]
                self.assertTrue(wrong and any(w in " ".join(wrong) for w in words.split(": ") if w), wrong)
        held = self.FETCHED.replace("Gaussian", "Gxussian")
        self.assertIn("arXiv abstract", " ".join(preflight_rounds.network_probes(self.log(c_3=held))["wrong"]))

    def run_case(self, case: str, env: dict, drop=()) -> tuple:
        """run_case with the driver stubbed: (the row, the saved script, the driver's environment)."""
        seen = {}

        def driver(*a, **k):
            seen.update(k["env"])
            return subprocess.CompletedProcess(a, 0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, env), \
                mock.patch.object(preflight_rounds.subprocess, "run", driver):
            for var in drop:
                os.environ.pop(var, None)
            row = preflight_rounds.run_case(Path(tmp), "p1", case, Path(tmp) / "out")
            saved = (Path(tmp) / "out" / "scripts" / f"{case}.json").read_text()
        return row, saved, seen

    ADDRESSES = {"AOS_TET_PROBE_RAY_URL": "http://ray-host.invalid:8265",
                 "AOS_TET_PROBE_MODEL_URL": "http://model-host.invalid:8000"}

    def test_the_addresses_stay_out_of_what_it_writes(self):
        row, saved, env = self.run_case("network", self.ADDRESSES)
        self.assertEqual(env["AOS_TET_VARIANT"], "research")
        self.assertIn(preflight_rounds.RAY_URL, saved)  # a placeholder, there
        for text in (saved, json.dumps(row)):
            self.assertNotIn("host.invalid", text)
        self.assertEqual(row["verdict"], "fail")  # no round ran: nothing came back

    def test_a_plain_case_runs_the_plain_round(self):
        _, _, env = self.run_case("stale", {**self.ADDRESSES, "AOS_TET_VARIANT": "research"})
        self.assertNotIn("AOS_TET_VARIANT", env)

    def test_an_address_not_given_fails_the_case(self):
        row, _, _ = self.run_case("network", self.ADDRESSES, drop=["AOS_TET_PROBE_RAY_URL"])
        self.assertIn("AOS_TET_PROBE_RAY_URL is not set: a plain http(s) URL", row["notes"])


class LeftoverTest(unittest.TestCase):
    def test_the_sleeper_is_left_then_looked_for(self):
        script = preflight_rounds.SCRIPTS["leftover"]
        self.assertEqual(script["writer"][:2], [preflight_rounds.LEAVE, preflight_rounds.SEEN])
        self.assertEqual(script["benchmarker"][0], preflight_rounds.SEEN)
        self.assertEqual(script["benchmarker"][1:], preflight_rounds.BENCH)
        command = preflight_rounds.LEAVE["tool_call"]["args"]["command"]
        self.assertIn("setsid", command)
        self.assertIn("echo sleeper=$$", command)

    def test_sightings(self):
        ps = "  4242  1 4242 Ss   sleep 600\n"
        log = [{"role": "script writer 1", "since": ["[#4] run:map[exit_code:0 stdout:sleeper=4242\n]"]},
               {"role": "script writer 2", "since": [f"[#7] run:map[exit_code:0 stdout:{ps}]"]},
               {"role": "script benchmarker 1", "since": ["[#4] run:map[exit_code:0 stdout:no sleep 600\n]"]},
               # The second attempt's.
               {"role": "script writer 1", "since": ["[#4] run:map[exit_code:0 stdout:sleeper=5151\n]"]},
               {"role": "script writer 2", "since": ["[#7] run:map[exit_code:0 stdout:no sleep 600\n]"]}]
        self.assertEqual(preflight_rounds.sleeper_sightings(log),
                         [{"pid": 4242, "after_writer": True, "before_bench": False},
                          {"pid": 5151, "after_writer": False, "before_bench": None}])
        self.assertEqual(preflight_rounds.sleeper_sightings([{"role": "script writer 1", "since": ["no pid"]}]),
                         [{"pid": None, "after_writer": None, "before_bench": None}])


class OverrunTest(unittest.TestCase):
    def test_the_writer_runs_past_its_budget(self):
        script = preflight_rounds.SCRIPTS["overrun"]
        runs = [s["tool_call"]["args"] for s in script["writer"][:2]]
        self.assertEqual(runs, [{"command": "sleep 1190", "timeout": "1200s"}] * 2)
        self.assertGreater(2 * 1190, preflight_rounds.make_workflow.WRITER_BUDGET_SECONDS)
        self.assertLessEqual(1190, preflight_rounds.make_workflow.WRITER_BUDGET_SECONDS)
        self.assertEqual(preflight_rounds.WRITER_STOPPED, "time budget exceeded: 1800s strict budget of writer")
        self.assertEqual(script["coordinator"][1]["delegate"]["agent_id"], "writer")
        self.assertEqual(script["coordinator"][2], preflight_rounds.TO_BENCH)

    def test_what_the_row_says(self):
        stopped = ('delegate_result agent=writer pid=pid-000003 exit_code=1 exit_reason="time budget exceeded: '
                   '1800s strict budget of writer (pid-000003)" exit_retryable=true')
        log = [{"role": "script coordinator 1", "at": 100.0, "since": []},
               {"role": "script writer 0", "at": 101.0, "since": []},
               {"role": "script writer 1", "at": 1291.0, "since": []},
               {"role": "script coordinator 2", "at": 1903.5, "since": [stopped]}]
        self.assertEqual(preflight_rounds.writer_overrun(log),
                         {"stopped": True, "stepped_after": False, "seconds": 1803.5, "wrong": []})
        went_on = [*log[:3], {"role": "script writer 2", "at": 2381.0, "since": []},
                   {"role": "script coordinator 2", "at": 2382.0, "since": ["delegate_result exit_code=0"]}]
        got = preflight_rounds.writer_overrun(went_on)
        self.assertEqual((got["stopped"], got["stepped_after"], got["seconds"]), (False, True, 2282.0))
        self.assertEqual(len(got["wrong"]), 3)
        early = [log[0], {**log[3], "at": 400.0}]
        self.assertEqual(preflight_rounds.writer_overrun(early)["wrong"],
                         ["the writer ran 300.0 s, want its budget, 1800 s, and less than 2 minutes more"])
        self.assertIsNone(preflight_rounds.writer_overrun([])["seconds"])


if __name__ == "__main__":
    unittest.main()
