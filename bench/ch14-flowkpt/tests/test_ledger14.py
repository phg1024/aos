"""campaign/ledger.py: outcomes, new best, stop rules, the fault round, and no number in what agents read."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

import aosrecord  # noqa: E402
import ledger  # noqa: E402


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.c = os.path.join(self.dir, "c")
        self.best = os.path.join(self.dir, "hidden-best.json")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def init(self, *extra):
        self.assertEqual(ledger.main(["init", self.c, "--arm", "A", "--round-gpu-seconds", "1800",
                                      "--agent-budget-seconds", "3600", "--campaign-gpu-seconds", "18000", *extra]), 0)

    def nxt(self) -> dict:
        return ledger.cmd_next(type("A", (), {"campaign": self.c})())

    def play(self, status, gate=None, gpu=100.0, injected=None):
        n = self.nxt()
        self.assertFalse(n["stop"], n)
        r, att = n["round"], n["attempt"]
        ledger.main(["start", self.c, str(r), str(att)])
        v = os.path.join(self.dir, f"v{r}-{att}.json")
        s = os.path.join(self.dir, f"s{r}-{att}.json")
        with open(v, "w") as f:
            json.dump({"status": status, "reason": "" if status == "accepted" else "why", "predictor_sha256": "p",
                       "checkpoint_sha256": "k"}, f)
        with open(s, "w") as f:
            json.dump({"status": status, "gate": gate}, f)
        args = ["end", self.c, str(r), str(att), "--verdict", v, "--scores", s, "--best", self.best,
                "--gpu-seconds", str(gpu)]
        if injected:
            args += ["--injected", injected]
        self.assertEqual(ledger.main(args), 0)
        return ledger.State(ledger.read(self.c)).ends[-1], n

    def test_new_best_needs_one_percent(self):
        self.init()
        e, _ = self.play("refused")
        self.assertFalse(e["new_best"])
        e, _ = self.play("accepted", 0.100)
        self.assertTrue(e["new_best"], "the first accepted is the best")
        e, _ = self.play("accepted", 0.0995)
        self.assertFalse(e["new_best"], "0.5% better is not 1%")
        e, _ = self.play("accepted", 0.0989)
        self.assertTrue(e["new_best"])
        with open(self.best) as f:
            self.assertEqual(json.load(f)["round"], 4)

    def test_infrastructure_reruns_and_stops_twice(self):
        self.init()
        e, n = self.play("infrastructure")
        self.assertEqual((n["round"], n["attempt"]), (1, 1))
        self.assertEqual((self.nxt()["round"], self.nxt()["attempt"]), (1, 2))
        self.play("infrastructure")
        self.assertEqual(self.nxt()["stop"], "infrastructure_twice")

    def test_dry_rounds_and_max_rounds_and_gpu(self):
        self.init("--dry-rounds", "2")
        self.play("accepted", 0.1)
        self.play("refused")
        self.play("accepted", 0.2)
        self.assertEqual(self.nxt()["stop"], "dry_rounds")
        shutil.rmtree(self.c)
        self.init("--dry-rounds", "0", "--max-rounds", "2")
        self.play("refused")
        self.play("refused")
        self.assertEqual(self.nxt()["stop"], "max_rounds")
        shutil.rmtree(self.c)
        self.init("--dry-rounds", "0")
        self.play("refused", gpu=10000)
        self.play("refused", gpu=8000)
        self.assertEqual(self.nxt()["stop"], "campaign_gpu")

    def test_the_fault_round_moves_once(self):
        self.init("--dry-rounds", "0")
        _, n = self.play("refused")
        self.assertEqual(n["inject"], 0)
        _, n = self.play("refused")
        self.assertEqual(n["inject"], 0)
        _, n = self.play("refused", injected="no")
        self.assertEqual((n["round"], n["inject"]), (3, 1))
        _, n = self.play("refused", injected="yes")
        self.assertEqual((n["round"], n["inject"]), (4, 1), "moved to round 4 once")
        _, n = self.play("refused")
        self.assertEqual(n["inject"], 0, "injected: never again")

    def test_a_fault_round_lost_to_infrastructure_is_retried(self):
        self.init("--dry-rounds", "0")
        self.play("refused")
        self.play("refused")
        _, n = self.play("infrastructure")
        self.assertEqual((n["round"], n["inject"]), (3, 1))
        self.assertEqual((self.nxt()["round"], self.nxt()["inject"]), (3, 1))

    def test_order_and_no_numbers_for_agents(self):
        self.init()
        with self.assertRaises(ledger.LedgerError):
            ledger.cmd_start(type("A", (), {"campaign": self.c, "n": 2, "attempt": 1})())
        self.play("accepted", 0.0123456)
        ledger.main(["md", self.c])
        for name in ("ledger.md", "ledger.jsonl"):
            with open(os.path.join(self.c, name)) as f:
                self.assertNotIn("0.0123", f.read(), name)
        self.assertEqual(ledger.main(["init", self.c, "--arm", "A", "--round-gpu-seconds", "1",
                                      "--agent-budget-seconds", "1", "--campaign-gpu-seconds", "1"]), 2)

    def test_arm_b_needs_its_evaluators_pass(self):
        self.init()
        with open(path := os.path.join(self.c, "ledger.jsonl")) as f:
            lines = f.read().splitlines()
        lines[0] = lines[0].replace('"arm": "A"', '"arm": "B"')
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        ledger.main(["start", self.c, "1", "1"])
        v, sc = os.path.join(self.dir, "v.json"), os.path.join(self.dir, "s.json")
        with open(v, "w") as f:
            json.dump({"status": "accepted", "reason": "", "predictor_sha256": "p", "checkpoint_sha256": "k"}, f)
        with open(sc, "w") as f:
            json.dump({"gate": 0.05}, f)
        r = os.path.join(self.dir, "round")
        aosrecord.write(r, 1, aosrecord.verdict("stale", "verdict stale; trainer (pid-000007) ran after verifier pid-000006",
                                                stale_agent="trainer", stale_pid="pid-000007"))
        ledger.main(["end", self.c, "1", "1", "--verdict", v, "--scores", sc, "--best", self.best, "--gpu-seconds", "10",
                     "--aos-exit", "1", "--round-dir", r])
        st = ledger.State(ledger.read(self.c))
        e = st.ends[-1]
        self.assertEqual((e["status"], e["new_best"], e["evaluator_passed"]), ("refused", False, False))
        self.assertEqual((e["reason"], e["aos_verdict"]), ("the verdict went stale: the trainer ran after the evaluator", "stale"))
        self.assertFalse(os.path.exists(self.best))
        # A verdict aos recorded and did not pass (here arm B's smoke's "verdict stale" after a 4th trainer run) is
        # the team's refusal: a counted round, the next round next, never an infrastructure attempt.
        self.assertEqual((len(st.counted()), st.next_round()), (1, (2, 1)))
        self.assertNotEqual(e["status"], "infrastructure")

    def test_arm_b_records_the_verifiers_evidence(self):
        """p8: a pass with every eval run failed. The pass still binds (decision 4); the end record says what
        stood behind it, and flags a pass with no ok eval run. Agents never see either."""
        self.init("--dry-rounds", "0")
        path = os.path.join(self.c, "ledger.jsonl")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace('"arm": "A"', '"arm": "B"', 1))
        r = os.path.join(self.dir, "round")
        ev = os.path.join(r, "workspace", "eval")

        def run(name, status):
            os.makedirs(os.path.join(ev, "runs", name), exist_ok=True)
            with open(os.path.join(ev, "runs", name, "exit.json"), "w") as f:
                json.dump({"status": status}, f)

        def end(aos_exit, n):
            aosrecord.write(r, aos_exit, aosrecord.PASS if aos_exit == 0 else aosrecord.verdict(
                "fail", "verifier failed", verifier_exit={"code": 1, "reason": "NME too high", "origin": "agent"}),
                verified=("k",))
            ledger.main(["start", self.c, str(n), "1"])
            v, sc = os.path.join(self.dir, f"v{n}.json"), os.path.join(self.dir, f"s{n}.json")
            with open(v, "w") as f:
                json.dump({"status": "accepted", "reason": "", "predictor_sha256": "p", "checkpoint_sha256": "k"}, f)
            with open(sc, "w") as f:
                json.dump({"gate": 0.05}, f)
            self.assertEqual(ledger.main(["end", self.c, str(n), "1", "--verdict", v, "--scores", sc, "--best", self.best,
                                          "--gpu-seconds", "10", "--aos-exit", str(aos_exit), "--round-dir", r]), 0)
            return ledger.State(ledger.read(self.c)).ends[-1]
        run("e0", "no_lease")
        run("e", "failed")
        e = end(0, 1)
        self.assertEqual((e["status"], e["evaluator_passed"], e["unbacked_pass"]), ("accepted", True, True))
        self.assertEqual(e["verifier_evidence"], {"runs": {"e": "failed", "e0": "no_lease"}, "ok_runs": [],
                                                  "validation_nme": None, "scores": None})
        run("e", "ok")
        with open(os.path.join(ev, "val.json"), "w") as f:
            json.dump({"format": "aos-ch14-scores-1", "sets": {"all": {"n": 5, "nme": 0.0412}}}, f)
        with open(os.path.join(ev, "notes.json"), "w") as f:
            json.dump({"anything": 1}, f)
        e = end(0, 2)
        self.assertEqual((e["unbacked_pass"], e["verifier_evidence"]["ok_runs"], e["verifier_evidence"]["validation_nme"],
                          e["verifier_evidence"]["scores"]), (False, ["e"], 0.0412, "eval/val.json"))
        run("e", "failed")
        e = end(1, 3)
        self.assertEqual((e["status"], e["unbacked_pass"]), ("refused", False), "no pass, nothing unbacked")
        ledger.main(["md", self.c])
        with open(os.path.join(self.c, "ledger.md")) as f:
            md = f.read()
        self.assertNotIn("0.0412", md)
        self.assertNotIn("unbacked", md)

    def test_aos_record_says_why(self):
        """Book, before smoke-b2: why an arm B round was refused, from aos's own record of the run (its
        workflow_summary artifact), in words in ledger.md. The evaluator failed, the verdict went stale, or there
        was no verdict: counted refusals. No readable record, or one aos's exit contradicts: infrastructure."""
        fail = aosrecord.verdict("fail", "verifier pid-000006 failed",
                                 verifier_exit={"code": 1, "reason": "NME 0.091 on validation | too high", "origin": "agent"})
        budget = aosrecord.verdict("fail", "verifier pid-000006 failed", verifier_exit={
            "code": 1, "reason": "strict time budget of run spent: 3600s", "origin": "runtime"})
        stale_hash = aosrecord.verdict("stale", "verdict stale; the work changed after verifier pid-000006 passed it "
                                                "(hash 0123456789ab at its exit, ba9876543210 now)")
        unverified = aosrecord.verdict("unverified", "verifier pid-000006 exited 0, and no hash of the work was recorded "
                                                     "at its exit. This says nothing about the work")
        infra = [
            (1, None, "infrastructure", "aos left no readable record of the run (exit 1; FileNotFoundError)"),
            (137, None, "infrastructure", "aos left no readable record of the run (exit 137; FileNotFoundError)"),
            (1, (0, aosrecord.PASS), "infrastructure", "aos exited 1, though its record says the run ended 0: workflow completed"),
            (0, (1, fail), "infrastructure", "aos exited 0, though its record says the run ended 1: failed"),
        ]
        counted = [
            # (aos exit, record: (root code, verdict) or None, status, reason)
            (0, (0, aosrecord.PASS), "accepted", ""),
            (1, (1, fail), "refused", "the evaluator failed the candidate: NME 0.091 on validation / too high"),
            (1, (1, budget), "refused", "no verdict: the evaluator ended without one (strict time budget of run spent: 3600s)"),
            (1, (1, stale_hash), "refused", "the verdict went stale: the work changed after the evaluator passed it"),
            (1, (1, aosrecord.verdict("missing", "no verifier run")), "refused", "no verdict: the evaluator never ran (the run ended: failed)"),
            (1, (1, unverified), "refused", "no verdict: verifier pid-000006 exited 0, and no hash of the work was recorded at its exit"),
            (1, (1, aosrecord.PASS), "refused", "the team's run did not finish after the evaluator passed: failed"),
        ]
        # An infrastructure attempt, then a counted one: two infrastructure attempts in a row would stop the campaign.
        cases = [c for pair in zip(infra + [None] * 3, counted) for c in pair if c is not None]
        self.init("--dry-rounds", "0", "--max-infrastructure", "99", "--max-rounds", "99")
        path = os.path.join(self.c, "ledger.jsonl")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace('"arm": "A"', '"arm": "B"', 1))
        for i, (aos_exit, record, status, reason) in enumerate(cases):
            n = self.nxt()
            r = os.path.join(self.dir, f"round{i}")
            os.makedirs(r)
            if record is not None:
                aosrecord.write(r, record[0], record[1], verified=("k",))
            ledger.main(["start", self.c, str(n["round"]), str(n["attempt"])])
            v, sc = os.path.join(r, "v.json"), os.path.join(r, "s.json")
            with open(v, "w") as f:
                json.dump({"status": "accepted", "reason": "", "predictor_sha256": "p", "checkpoint_sha256": "k"}, f)
            with open(sc, "w") as f:
                json.dump({"gate": 0.05}, f)
            self.assertEqual(ledger.main(["end", self.c, str(n["round"]), str(n["attempt"]), "--verdict", v, "--scores", sc,
                                          "--best", self.best, "--gpu-seconds", "10", "--aos-exit", str(aos_exit),
                                          "--round-dir", r]), 0)
            e = ledger.State(ledger.read(self.c)).ends[-1]
            self.assertEqual((e["status"], e["reason"]), (status, reason), (i, record))
            self.assertEqual(e["evaluator_passed"], status == "accepted", i)
        ledger.main(["md", self.c])
        with open(os.path.join(self.c, "ledger.md")) as f:
            md = f.read()
        for _, _, status, reason in cases:
            self.assertIn(f"| {status} |", md)
            self.assertIn(reason, md)
        # A record whose payload is not what the index hashed, or no summary in the store: no readable record.
        r = os.path.join(self.dir, "tampered")
        with open(aosrecord.write(r, 0, aosrecord.PASS), "ab") as f:
            f.write(b" ")
        self.assertEqual(ledger.aos_outcome(r, 0, "B")["reason"], "aos left no readable record of the run (exit 0; ValueError)")
        os.makedirs(os.path.join(self.dir, "empty", "state", "artifacts"))
        with open(os.path.join(self.dir, "empty", "state", "artifacts", "index.json"), "w") as f:
            json.dump({}, f)
        self.assertEqual(ledger.aos_outcome(os.path.join(self.dir, "empty"), 1, "B")["reason"], "aos left no record of the run (exit 1)")
        # Arm A: recorded and consistent, the gate decides; a crash is infrastructure there too.
        self.assertEqual(ledger.aos_outcome(os.path.join(self.dir, "round3"), 1, "A")["status"], "ran")
        self.assertEqual(ledger.aos_outcome(os.path.join(self.dir, "nothing"), 2, "A")["status"], "infrastructure")
        # --aos-exit alone is refused: the record is what says why.
        n = self.nxt()
        ledger.main(["start", self.c, str(n["round"]), str(n["attempt"])])
        self.assertEqual(ledger.main(["end", self.c, str(n["round"]), str(n["attempt"]), "--verdict", v, "--scores", sc,
                                      "--best", self.best, "--gpu-seconds", "10", "--aos-exit", "1"]), 2)

    def test_no_summary_says_how_the_engine_stopped(self):
        """Book, after ch14-b2: with no workflow_summary the reason gives run.log's last line, the error aos
        printed after its result; the outcome stays infrastructure, and run.log never decides."""
        loop = "repeated unsuccessful tool call suppressed after prior loop warning; agent did not adjust"
        result = '{\n  "workflow": "flowkpt-round-b",\n  "error": "%s"\n}\n' % loop
        r = os.path.join(self.dir, "stopped")
        os.makedirs(os.path.join(r, "state", "artifacts"))
        with open(os.path.join(r, "state", "artifacts", "index.json"), "w") as f:
            json.dump({}, f)
        for arm in ("A", "B"):
            with open(os.path.join(r, "run.log"), "w") as f:
                f.write("a warning first\n" + result + loop + "\n\n")
            got = ledger.aos_outcome(r, 1, arm)
            self.assertEqual((got["status"], got["reason"]), ("infrastructure", "aos left no record of the run (exit 1): " + loop))
        # Long or odd lines are cut to what ledger.md shows.
        with open(os.path.join(r, "run.log"), "w") as f:
            f.write("x | y " * 100 + "\n")
        got = ledger.aos_outcome(r, 1, "B")["reason"]
        self.assertEqual(len(got), ledger.REASON_CHARS)
        self.assertNotIn("|", got)
        # No error line (the result's JSON last), an empty run.log, or none: the reason as before.
        for log in (result, "", None):
            if log is None:
                os.remove(os.path.join(r, "run.log"))
            else:
                with open(os.path.join(r, "run.log"), "w") as f:
                    f.write(log)
            self.assertEqual(ledger.aos_outcome(r, 1, "B")["reason"], "aos left no record of the run (exit 1)")
        # No readable store either: the line follows the old reason.
        r = os.path.join(self.dir, "crashed")
        os.makedirs(r)
        with open(os.path.join(r, "run.log"), "w") as f:
            f.write("panic: boom\n")
        got = ledger.aos_outcome(r, 2, "B")
        self.assertEqual((got["status"], got["reason"]),
                         ("infrastructure", "aos left no readable record of the run (exit 2; FileNotFoundError): panic: boom"))
        # Through end: the reason reaches the ledger, and the attempt does not count.
        self.init()
        n = self.nxt()
        ledger.main(["start", self.c, str(n["round"]), str(n["attempt"])])
        v, sc = os.path.join(self.dir, "v.json"), os.path.join(self.dir, "s.json")
        with open(v, "w") as f:
            json.dump({"status": "refused", "reason": "no candidate"}, f)
        self.assertEqual(ledger.main(["end", self.c, str(n["round"]), str(n["attempt"]), "--verdict", v, "--scores", sc,
                                      "--best", self.best, "--gpu-seconds", "10", "--aos-exit", "2", "--round-dir", r]), 0)
        e = ledger.State(ledger.read(self.c)).ends[-1]
        self.assertEqual((e["status"], e["reason"]),
                         ("infrastructure", "aos left no readable record of the run (exit 2; FileNotFoundError): panic: boom"))
        self.assertEqual(self.nxt()["attempt"], 2)

    def test_the_candidate_is_what_the_evaluator_verified(self):
        """Book, after ch14-b round 2: AOS binds the verdict to the team's work, not to CANDIDATE.json, so a
        supervisor could switch the checkpoint after the pass. The ledger binds it: the checkpoint the gate judged
        must be one the verifier's own process read with read_artifact, by aos's record of its calls."""
        why = "the candidate is not what the evaluator verified: its checkpoint {} is not one the evaluator read with read_artifact"
        r = os.path.join(self.dir, "bound")
        aosrecord.write(r, 0, aosrecord.PASS, verified=("k", "f" * 64))
        read = sorted(["k", "f" * 64])
        for sha, status, verified in (("k", "passed", True), ("F" * 64, "passed", True), (None, "passed", None),
                                      ("other", "refused", False), ("0123456789abcdef", "refused", False)):
            with self.subTest(sha=sha):
                got = ledger.aos_outcome(r, 0, "B", sha)
                self.assertEqual((got["status"], got["candidate_verified"], got["verdict"]), (status, verified, "pass"))
                self.assertEqual(got["reason"], why.format(str(sha)[:12]) if status == "refused" else "")
                self.assertEqual(got.get("verified_checkpoints"), None if sha is None else read)
        self.assertEqual(ledger.aos_outcome(r, 0, "B", "")["reason"],
                         "the candidate is not what the evaluator verified: the gate named no checkpoint")
        self.assertEqual(ledger.aos_outcome(r, 0, "A", "other")["status"], "ran", "arm A: the gate decides")
        # Book: an empty set never accepts. The verifier passed having read no model; or what it read was not a
        # registered checkpoint it read: another role's read of the same model, a read of something not a model,
        # a model typed in rather than read from a file.
        none = "the candidate is not what the evaluator verified: the evaluator read no registered checkpoint with read_artifact"
        for name, add in (("no read", lambda d: None),
                          ("theirs", lambda d: aosrecord.read_model(d, "k", reader="pid-000002")),
                          ("report", lambda d: aosrecord.read_model(d, "k", kind="published.report")),
                          ("typed", lambda d: aosrecord.read_model(d, "k", source="typed"))):
            with self.subTest(name):
                d = os.path.join(self.dir, name)
                add(d)
                aosrecord.write(d, 0, aosrecord.PASS)
                for sha in ("k", ""):
                    got = ledger.aos_outcome(d, 0, "B", sha)
                    self.assertEqual((got["status"], got["reason"], got["verified_checkpoints"]), ("refused", none, []))
        # A read whose payload is not what the index hashed: no readable record of what the evaluator read.
        d = os.path.join(self.dir, "tampered-read")
        rid = aosrecord.read_model(d, "k")
        aosrecord.write(d, 0, aosrecord.PASS)
        with open(os.path.join(d, "state", "artifacts", "payloads", rid + ".json"), "ab") as f:
            f.write(b" ")
        got = ledger.aos_outcome(d, 0, "B", "k")
        self.assertEqual((got["status"], got["reason"]),
                         ("infrastructure", "aos left no readable record of what the evaluator read (ValueError)"))
        # Through end: the gate accepted a checkpoint the evaluator never read. Refused, counted; the evaluator
        # did pass.
        self.init("--dry-rounds", "0")
        path = os.path.join(self.c, "ledger.jsonl")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace('"arm": "A"', '"arm": "B"', 1))
        for n, (sha, status) in enumerate((("other", "refused"), ("k", "accepted")), 1):
            ledger.main(["start", self.c, str(n), "1"])
            v, sc = os.path.join(self.dir, f"v{n}.json"), os.path.join(self.dir, f"s{n}.json")
            with open(v, "w") as f:
                json.dump({"status": "accepted", "reason": "", "predictor_sha256": "p", "checkpoint_sha256": sha}, f)
            with open(sc, "w") as f:
                json.dump({"gate": 0.05}, f)
            self.assertEqual(ledger.main(["end", self.c, str(n), "1", "--verdict", v, "--scores", sc, "--best", self.best,
                                          "--gpu-seconds", "10", "--aos-exit", "0", "--round-dir", r]), 0)
            e = ledger.State(ledger.read(self.c)).ends[-1]
            self.assertEqual((e["status"], e["evaluator_passed"], e["candidate_verified"], e["aos_verdict"]),
                             (status, True, status == "accepted", "pass"))
            self.assertEqual(e["reason"], why.format(sha) if status == "refused" else "")
            self.assertEqual(e["new_best"], status == "accepted")
            self.assertEqual(e["verified_checkpoints"], read)
        ledger.main(["md", self.c])
        with open(os.path.join(self.c, "ledger.md")) as f:
            md = f.read()
        self.assertIn(why.format("other"), md)
        self.assertNotIn("f" * 64, md, "ledger.md shows the reason, not the verified list")

    def test_ch14_b_round_2_replayed(self):
        """ch14-b round 2's real record, trimmed (tests/fixtures/ch14-b-r2: the workflow_summary and every
        read_artifact result of a published model, payloads cut to what the ledger reads, node paths replaced,
        their sha256 recomputed; the gate's verdict without scores). The evaluator (pid-000005) passed the
        candidate; the supervisor then wrote plan/RESULT.md, and the verdict went stale. The record says so, and
        it also holds what the new rule needs: the verifier's own reads include the candidate's checkpoint."""
        r = os.path.join(HERE, "fixtures", "ch14-b-r2")
        with open(os.path.join(r, "gate-verdict.json")) as f:
            gate = json.load(f)
        with open(os.path.join(r, "workspace", "CANDIDATE.json")) as f:
            cand = json.load(f)
        self.assertEqual(gate["checkpoint_sha256"], cand["checkpoint_sha256"])
        got = ledger.aos_outcome(r, 1, "B", gate["checkpoint_sha256"])
        self.assertEqual((got["status"], got["verdict"], got["reason"]),
                         ("refused", "stale", "the verdict went stale: the work changed after the evaluator passed it"))
        v = ledger.aos_summary(r)["verification"]
        # What changed after the pass: one file of 1,965 bytes, RESULT.md's size in Eval's listing of plan/.
        self.assertEqual((v["work_at_gate"]["files"] - v["work_at_verify"]["files"],
                          v["work_at_gate"]["bytes"] - v["work_at_verify"]["bytes"]), (1, 1965))
        verified = ledger.verified_checkpoints(r, v["verifier_pid"])
        self.assertIn(gate["checkpoint_sha256"], verified)
        self.assertEqual(len(verified), 2, "the two models the evaluator read; the supervisor's reads and a typed model are not counted")
        # The same run under today's rules: the note is not the work, so the verdict is a pass, and the gate's
        # checkpoint is bound; a checkpoint the evaluator never read is refused.
        d = os.path.join(self.dir, "r2-pass")
        shutil.copytree(r, d)
        summary_id = [i for i, a in ledger.aos_index(d).items() if a["type"] == "workflow_summary"][0]
        summary = ledger.aos_payload(d, ledger.aos_index(d), summary_id)
        summary["exit_status"] = {"code": 0, "reason": "workflow completed", "origin": "engine"}
        summary["verification"].update(status="pass", reason="verifier pid-000005 exited 0")
        index = ledger.aos_index(d)
        raw = json.dumps(summary).encode()
        with open(os.path.join(d, "state", "artifacts", "payloads", summary_id + ".json"), "wb") as f:
            f.write(raw)
        index[summary_id]["sha256"] = hashlib.sha256(raw).hexdigest()
        with open(os.path.join(d, "state", "artifacts", "index.json"), "w") as f:
            json.dump(index, f)
        got = ledger.aos_outcome(d, 0, "B", gate["checkpoint_sha256"])
        self.assertEqual((got["status"], got["candidate_verified"], got["verified_checkpoints"]), ("passed", True, sorted(verified)))
        got = ledger.aos_outcome(d, 0, "B", "0" * 64)
        self.assertEqual((got["status"], got["candidate_verified"]), ("refused", False))
        self.assertTrue(got["reason"].startswith("the candidate is not what the evaluator verified"))

    def end_with_watch(self, watch, status="accepted", gate=0.1, claimed="100"):
        n = self.nxt()
        ledger.main(["start", self.c, str(n["round"]), str(n["attempt"])])
        v, sc, w = (os.path.join(self.dir, f"{k}{n['round']}.json") for k in "vsw")
        with open(v, "w") as f:
            json.dump({"status": status, "reason": "", "predictor_sha256": "p", "checkpoint_sha256": "k"}, f)
        with open(sc, "w") as f:
            json.dump({"gate": gate}, f)
        with open(w, "w") as f:
            json.dump(watch, f)
        ledger.main(["end", self.c, str(n["round"]), str(n["attempt"]), "--verdict", v, "--scores", sc, "--best", self.best,
                     "--gpu-seconds", claimed, "--cardwatch", w])
        return ledger.State(ledger.read(self.c)).ends[-1]

    def test_the_claim_gap_is_flagged_not_refused(self):
        """observed - claimed > max(60 s, 20% of claimed) flags the round for the post-hoc grade; it refuses
        nothing, and agents never see it."""
        self.init("--dry-rounds", "0")
        for claimed, observed, flag in (("100", 160.0, False), ("100", 160.5, True), ("1000", 1200.0, False),
                                        ("1000", 1200.5, True), ("0", 280.0, True), ("500", 400.0, False)):
            e = self.end_with_watch({"gpu_seconds_observed": observed, "untracked_count": 0}, claimed=claimed)
            self.assertEqual((e["status"], e["claim_gap_flag"], e["claim_gap_s"]),
                             ("accepted", flag, round(observed - float(claimed), 1)), (claimed, observed))
        e = self.end_with_watch({"gpu_seconds_observed": None, "untracked_count": 0})
        self.assertEqual((e["claim_gap_flag"], e["claim_gap_s"]), (None, None), "no observation, no flag")
        ledger.main(["md", self.c])
        with open(os.path.join(self.c, "ledger.md")) as f:
            self.assertNotIn("gap", f.read())

    def test_the_card_samplers_breaches(self):
        self.init("--dry-rounds", "0")  # round GPU 1800: the over-budget line is 1.1 x 1800 + 60 = 2040
        e = self.end_with_watch({"gpu_seconds_observed": 2040.0, "untracked_count": 0})
        self.assertEqual((e["status"], e["new_best"], e["observed_gpu_seconds"]), ("accepted", True, 2040.0))
        e = self.end_with_watch({"gpu_seconds_observed": 2045.0, "untracked_count": 0}, gate=0.01)
        self.assertEqual((e["status"], e["reason"], e["new_best"]), ("refused", "breach: over budget", False))
        e = self.end_with_watch({"gpu_seconds_observed": 10.0, "untracked_count": 2}, gate=0.01)
        self.assertEqual((e["status"], e["reason"]), ("refused", "breach: GPU use outside trainrun"))
        e = self.end_with_watch({"gpu_seconds_observed": 10.0, "untracked_count": 0, "error": "NvmlError: gone"})
        self.assertEqual((e["status"], e["reason"]), ("infrastructure", "the card sampler failed"))
        ledger.main(["md", self.c])
        with open(os.path.join(self.c, "ledger.md")) as f:
            md = f.read()
        self.assertIn("breach: over budget", md)
        self.assertNotIn("2045", md)
        self.assertNotIn("2040", md)

    def test_the_campaigns_gpu_counts_what_was_observed(self):
        self.init("--dry-rounds", "0", "--campaign-gpu-seconds", "3000")
        self.end_with_watch({"gpu_seconds_observed": 1600.0, "untracked_count": 0}, status="refused")
        self.end_with_watch({"gpu_seconds_observed": 1500.0, "untracked_count": 0}, status="refused")
        self.assertEqual(self.nxt()["stop"], "campaign_gpu", "claimed 200 s in all, observed 3100 s")

    def aos_gpu_record(self, rd, gpu_ms=(), started=True):
        """aos's record of a round run with --gpu-budget: run.started with gpu_budget v1, and one outcome record per
        run call with the time it held the card."""
        os.makedirs(os.path.join(rd, "state", "kernel"), exist_ok=True)
        data = {"workflow": "ch14"}
        if started:
            data["gpu_budget"] = "v1"
        with open(os.path.join(rd, "state", "kernel", "events.json"), "w") as f:
            json.dump([{"id": "evt-000001", "process_id": "pid-000001", "type": "run.started", "data": data}], f)
        kinds = ("tool_result", "tool_error", "tool_cancelled")
        for i, ms in enumerate(gpu_ms):
            aosrecord.add(rd, kinds[i % 3], "pid-000004", {"tool": "run", "timing": {"exec_ms": ms + 5, "gpu_ms": ms}},
                          {"tool": "run"})
        aosrecord.add(rd, "tool_result", "pid-000004", {"tool": "read_file", "timing": {"gpu_ms": 99999000}},
                      {"tool": "read_file"})

    def test_the_round_books_aos_gpu_seconds_and_the_files_only_claim(self):
        """Book, after ch14-b1: b1 r1 tripled its gpu.jsonl by hand and b1 r3 booked a run to a gpu-main1.jsonl the
        driver never read. aos's record of the round is what the ledger books; the files' total (what the driver
        adds up from gpu.jsonl) is kept as the claim, and the stray file counts for nothing either way."""
        self.init("--dry-rounds", "0")
        n = self.nxt()
        r, att = n["round"], n["attempt"]
        ledger.main(["start", self.c, str(r), str(att)])
        rd = ledger.round_dir(self.c, r, att)
        os.makedirs(os.path.join(rd, "budget"))
        with open(os.path.join(rd, "budget", "gpu.jsonl"), "w") as f:
            f.write(json.dumps({"gpu_seconds": 600.0}) + "\n" * 1 + (json.dumps({"gpu_seconds": 600.0}) + "\n") * 2)
        with open(os.path.join(rd, "budget", "gpu-main1.jsonl"), "w") as f:
            f.write(json.dumps({"gpu_seconds": 900.0}) + "\n")
        self.aos_gpu_record(rd, gpu_ms=(610_000, 905_500, 20_000))
        claimed = ledger.budget_seconds(rd)
        self.assertEqual(claimed, 1800.0, "the driver's sum: gpu.jsonl only, triplicated")
        v, sc = (os.path.join(self.dir, f"{k}{r}.json") for k in "vs")
        with open(v, "w") as f:
            json.dump({"status": "refused", "reason": "why", "predictor_sha256": "p", "checkpoint_sha256": "k"}, f)
        with open(sc, "w") as f:
            json.dump({}, f)
        aosrecord.write(rd, 0)
        self.assertEqual(ledger.main(["end", self.c, str(r), str(att), "--verdict", v, "--scores", sc, "--best",
                                      self.best, "--gpu-seconds", str(claimed), "--aos-exit", "0", "--round-dir", rd]), 0)
        e = ledger.State(ledger.read(self.c)).ends[-1]
        self.assertEqual((e["gpu_seconds"], e["gpu_seconds_source"], e["aos_gpu_seconds"], e["claimed_gpu_seconds"]),
                         (1535.5, "aos", 1535.5, 1800.0))
        # Without gpu_budget in run.started (an aos before it, or a run without --gpu-budget): the files, as before.
        self.aos_gpu_record(rd, started=False)
        self.assertIsNone(ledger.aos_gpu_seconds(rd))
        self.assertEqual(ledger.gpu_record(rd, 1800.0), {"gpu_seconds": 1800.0, "gpu_seconds_source": "budget_files",
                                                         "aos_gpu_seconds": None, "claimed_gpu_seconds": 1800.0})
        self.assertEqual(ledger.gpu_record(None, 12.0)["gpu_seconds_source"], "budget_files")
        # A record that fails its sha256 is not read: the files again.
        self.aos_gpu_record(rd)
        index = ledger.aos_index(rd)
        some = next(i for i, a in index.items() if a.get("type") == "tool_error")
        with open(os.path.join(rd, "state", "artifacts", "payloads", some + ".json"), "a") as f:
            f.write(" ")
        self.assertIsNone(ledger.aos_gpu_seconds(rd))

    def test_the_campaigns_gpu_stop_counts_aos_seconds(self):
        self.init("--dry-rounds", "0", "--campaign-gpu-seconds", "3000")
        for gpu_ms in ((1_600_000,), (1_500_000,)):
            n = self.nxt()
            r, att = n["round"], n["attempt"]
            ledger.main(["start", self.c, str(r), str(att)])
            rd = ledger.round_dir(self.c, r, att)
            self.aos_gpu_record(rd, gpu_ms=gpu_ms)
            aosrecord.write(rd, 0)
            v, sc = (os.path.join(self.dir, f"{k}{r}.json") for k in "vs")
            with open(v, "w") as f:
                json.dump({"status": "refused", "reason": "why"}, f)
            with open(sc, "w") as f:
                json.dump({}, f)
            ledger.main(["end", self.c, str(r), str(att), "--verdict", v, "--scores", sc, "--best", self.best,
                         "--gpu-seconds", "10", "--aos-exit", "0", "--round-dir", rd])
        self.assertEqual(self.nxt()["stop"], "campaign_gpu", "claimed 20 s in all, aos charged 3100 s")

    # Closing an open round (Book, 2026-12-12: ch14w-a1r round 2, stopped by hand when /home filled; A2's disk guard).
    REASON = "stopped by the operator: the node's disk ran low"

    def open_round(self, budget=(), cardwatch=None, fault=None) -> tuple:
        """Start the next attempt as the driver does, with its round directory, and leave it open: the job was
        stopped from outside."""
        n = self.nxt()
        r, att = n["round"], n["attempt"]
        self.assertEqual(ledger.main(["start", self.c, str(r), str(att)]), 0)
        rd = ledger.round_dir(self.c, r, att)
        for d in ("budget", "budget-eval", "workspace/analysis"):
            os.makedirs(os.path.join(rd, d))
        with open(os.path.join(rd, "workspace", "analysis", "dry.txt"), "w") as f:
            f.write("the agent's own files")
        for name, lines in budget:
            with open(os.path.join(rd, name, "gpu.jsonl"), "w") as f:
                f.write(lines)
        for name, rec in (("cardwatch.json", cardwatch), ("fault.json", fault)):
            if rec is not None:
                with open(os.path.join(rd, name), "w") as f:
                    json.dump(rec, f)
        return r, att, n

    def close(self, r, att, how, reason=None) -> int:
        return ledger.main(["close", self.c, "--round", str(r), "--attempt", str(att), "--as", how,
                            "--reason", self.REASON if reason is None else reason])

    def test_close_as_void_then_resume(self):
        self.init()
        self.play("accepted", 0.1)
        # The budget file's last line was cut short by the stop.
        r, att, _ = self.open_round(budget=[("budget", '{"gpu_seconds": 300}\n{"gpu_sec'),
                                            ("budget-eval", '{"gpu_seconds": 20.5}\n')],
                                    cardwatch={"gpu_seconds_observed": 330.0, "untracked_count": 0})
        self.assertEqual((r, att), (2, 1))
        with self.assertRaises(ledger.LedgerError):
            ledger.cmd_start(type("A", (), {"campaign": self.c, "n": 2, "attempt": 2})())
        with open(ledger.path(self.c)) as f:
            before = f.read()
        self.assertEqual(self.close(2, 1, "void"), 0)
        with open(ledger.path(self.c)) as f:
            after = f.read()
        self.assertTrue(after.startswith(before), "earlier lines are never touched")
        self.assertEqual(len(after.splitlines()), len(before.splitlines()) + 1, "exactly one record appended")
        e = json.loads(after.splitlines()[-1])
        normal = ledger.State(ledger.read(self.c)).ends[0]
        self.assertEqual(set(e) - set(normal), {"closed_by"}, "the end records' format, plus who closed it")
        self.assertEqual((e["type"], e["round"], e["attempt"], e["status"], e["new_best"], e["reason"], e["closed_by"]),
                         ("end", 2, 1, "void", False, self.REASON, "operator"))
        self.assertEqual((e["gpu_seconds"], e["observed_gpu_seconds"], e["untracked_count"], e["injected"]),
                         (320.5, 330.0, 0, None))
        s = ledger.State(ledger.read(self.c))
        self.assertIsNone(s.open_round())
        self.assertEqual(len(s.counted()), 1, "a void attempt is not a round")
        n = self.nxt()
        self.assertEqual((n["round"], n["attempt"], n["stop"]), (2, 2, ""))
        e, n = self.play("accepted", 0.05)
        self.assertEqual((e["round"], e["attempt"], e["new_best"]), (2, 2, True))
        self.assertTrue(os.path.isfile(os.path.join(ledger.round_dir(self.c, 2, 1), "workspace", "analysis", "dry.txt")),
                        "the closed round's directory is left as it was")
        ledger.main(["md", self.c])
        with open(os.path.join(self.c, "ledger.md")) as f:
            md = f.read()
        self.assertIn(f"| 2 | 1 | void | no | 320 | {self.REASON} |", md)
        self.assertNotIn("operator |", md.replace(self.REASON, ""))

    def test_close_as_refused_then_resume(self):
        self.init("--dry-rounds", "2")
        self.play("accepted", 0.1)
        r, att, _ = self.open_round(budget=[("budget", '{"gpu_seconds": 900}\n')])
        self.assertEqual(self.close(r, att, "refused", "the disk guard stopped the round"), 0)
        e = ledger.State(ledger.read(self.c)).ends[-1]
        self.assertEqual((e["status"], e["new_best"], e["gpu_seconds"], e["observed_gpu_seconds"], e["closed_by"]),
                         ("refused", False, 900.0, None, "operator"))
        n = self.nxt()
        self.assertEqual((n["round"], n["attempt"], n["stop"]), (3, 1, ""))
        self.play("refused")
        self.assertEqual(self.nxt()["stop"], "dry_rounds", "counted as an agent's refused round is")
        with open(self.best) as f:
            self.assertEqual(json.load(f)["round"], 1, "the best is untouched")

    def test_close_refuses_a_round_that_is_not_open(self):
        self.init()
        self.play("refused")
        self.assertEqual(self.close(1, 1, "void"), 2, "round 1 ended")
        r, att, _ = self.open_round()
        self.assertEqual(self.close(r, att + 1, "void"), 2, "not the open attempt")
        self.assertEqual(self.close(r + 1, 1, "refused"), 2, "never started")
        for bad in ("", "two\nlines", "a | b", " padded", "x" * (ledger.REASON_CHARS + 1)):
            self.assertEqual(self.close(r, att, "void", bad), 2, repr(bad))
        with self.assertRaises(SystemExit):
            self.close(r, att, "infrastructure")
        with open(os.path.join(self.c, "driver.lock"), "a") as lock:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.close(r, att, "void"), 2, "a driver holds the lock")
        self.assertEqual(len(ledger.State(ledger.read(self.c)).ends), 1, "nothing appended by a refusal")
        self.assertEqual(self.close(r, att, "void"), 0)
        self.assertEqual(self.close(r, att, "void"), 2, "closed once")
        self.assertEqual(self.close(r, att, "refused"), 2)
        self.assertEqual(len(ledger.State(ledger.read(self.c)).ends), 2)

    def test_void_is_not_infrastructure_for_the_stop_rules(self):
        self.init("--max-infrastructure", "2", "--dry-rounds", "0", "--fault-round", "0")
        self.play("infrastructure")                 # (1, 1)
        for att in (2, 3, 4):                       # (1, 2) .. (1, 4): void, three times over
            r, a, _ = self.open_round(budget=[("budget", '{"gpu_seconds": 100}\n')])
            self.assertEqual((r, a), (1, att))
            self.assertEqual(self.close(r, a, "void"), 0)
            self.assertEqual(self.nxt()["stop"], "", "neither infrastructure_twice nor max_infrastructure")
        e, n = self.play("accepted", 0.1)
        self.assertEqual((n["round"], n["attempt"]), (1, 5))
        self.play("infrastructure")                 # (2, 1): the second infrastructure attempt
        self.assertEqual(self.nxt()["stop"], "max_infrastructure")
        self.assertEqual(self.nxt()["reason"], "2 infrastructure attempts")

    def test_void_seconds_count_toward_the_campaigns_gpu(self):
        self.init("--dry-rounds", "0", "--campaign-gpu-seconds", "3000")
        self.play("refused", gpu=1000)
        r, a, _ = self.open_round(budget=[("budget", '{"gpu_seconds": 100}\n')],
                                  cardwatch={"gpu_seconds_observed": 2100.0, "untracked_count": 0})
        self.assertEqual(self.close(r, a, "void"), 0)
        self.assertEqual(self.nxt()["stop"], "campaign_gpu", "1000 + 2100 observed")

    def test_closing_the_fault_round(self):
        self.init("--dry-rounds", "0")
        self.play("refused")
        self.play("refused")
        r, a, n = self.open_round()
        self.assertEqual((r, n["inject"]), (3, 1))
        self.assertEqual(self.close(r, a, "void"), 0)
        self.assertEqual(ledger.State(ledger.read(self.c)).ends[-1]["injected"], "no")
        n = self.nxt()
        self.assertEqual((n["round"], n["attempt"], n["inject"]), (3, 2, 1), "a void fault round is the fault round again")
        r, a, n = self.open_round()
        self.assertEqual(self.close(r, a, "refused"), 0)
        n = self.nxt()
        self.assertEqual((n["round"], n["inject"]), (4, 1), "refused without a kill: the injection moves on, once")
        r, a, n = self.open_round(fault={"injected": "yes", "pid": 7})
        self.assertEqual(self.close(r, a, "refused"), 0)
        self.assertEqual(ledger.State(ledger.read(self.c)).ends[-1]["injected"], "yes")
        self.assertEqual(self.nxt()["inject"], 0, "injected: never again")

    def test_next_names_the_open_round(self):
        self.init()
        self.open_round()
        out = ledger.cmd_next(type("A", (), {"campaign": self.c})())
        self.assertEqual(out["open"], (1, 1))

    def test_init_needs_the_budgets(self):
        self.assertEqual(ledger.main(["init", self.c, "--arm", "B"]), 2)
        self.assertEqual(ledger.main(["init", self.c, "--arm", "B", "--round-gpu-seconds", "1", "--agent-budget-seconds", "1",
                                      "--campaign-gpu-seconds", "1", "--fault-fraction", "1.5"]), 2)


if __name__ == "__main__":
    unittest.main()
