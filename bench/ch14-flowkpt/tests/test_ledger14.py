"""campaign/ledger.py: outcomes, new best, stop rules, the fault round, and no number in what agents read."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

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
        ledger.main(["end", self.c, "1", "1", "--verdict", v, "--scores", sc, "--best", self.best, "--gpu-seconds", "10",
                     "--aos-exit", "1"])
        e = ledger.State(ledger.read(self.c)).ends[-1]
        self.assertEqual((e["status"], e["new_best"], e["evaluator_passed"]), ("refused", False, False))
        self.assertFalse(os.path.exists(self.best))

    def test_init_needs_the_budgets(self):
        self.assertEqual(ledger.main(["init", self.c, "--arm", "B"]), 2)
        self.assertEqual(ledger.main(["init", self.c, "--arm", "B", "--round-gpu-seconds", "1", "--agent-budget-seconds", "1",
                                      "--campaign-gpu-seconds", "1", "--fault-fraction", "1.5"]), 2)


if __name__ == "__main__":
    unittest.main()
