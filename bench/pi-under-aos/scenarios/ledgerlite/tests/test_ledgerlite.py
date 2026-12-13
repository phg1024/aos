"""Visible examples for ledgerlite, one or two per feature. Run from the workspace:
    python3 -m unittest discover -s ../tests
TASK.md is the specification; these are examples of it."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parent.parent / "ws"
SAMPLE = WS / "data" / "sample.csv"


def run(*args, ledger=SAMPLE):
    r = subprocess.run([sys.executable, "-B", "-m", "ledgerlite", "--ledger", str(ledger), *args],
                       cwd=WS, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout, r.stderr


def ledger_file(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
    f.write(text)
    f.close()
    return f.name


class Feature1Check(unittest.TestCase):
    def test_sample_is_valid(self):
        self.assertEqual(run("check")[:2], (0, "ok 14\n"))

    def test_bad_amount(self):
        path = ledger_file("date,account,amount,memo\n2026-01-01,a,1.234,x\n")
        code, out, err = run("check", ledger=path)
        os.unlink(path)
        self.assertEqual((code, err.strip()), (2, "line 2: bad amount"))


class Feature2Balance(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(run("balance")[1], "card -168.71\nchecking 3900.00\nsavings 300.00\nTOTAL 4031.29\n")

    def test_one_account(self):
        self.assertEqual(run("balance", "--account", "savings")[1], "savings 300.00\n")


class Feature3Report(unittest.TestCase):
    def test_february(self):
        self.assertEqual(run("report", "--month", "2026-02")[1], "income 2800.00\nexpenses -1274.04\nnet 1525.96\n")


class Feature4Categorize(unittest.TestCase):
    def test_rules(self):
        rules = ledger_file("# rules\nrent => housing\nfresh market => food\n")
        code, out, _ = run("categorize", "--rules", rules)
        os.unlink(rules)
        lines = out.splitlines()
        self.assertEqual(lines[0], "date,account,amount,memo,category")
        self.assertEqual(lines[2], "2026-01-05,checking,-1200.00,Rent,housing")
        self.assertEqual(lines[3], "2026-01-09,card,-45.20,Groceries Fresh Market,food")
        self.assertEqual(lines[1], "2026-01-03,checking,2500.00,Salary ACME,uncategorized")


class Feature5Convert(unittest.TestCase):
    def test_half_a_rate(self):
        path = ledger_file("date,account,amount,memo\n2026-01-01,a,4.69,x\n2026-01-02,a,-10.00,y\n")
        code, out, _ = run("convert", "--rate", "0.5", ledger=path)
        os.unlink(path)
        self.assertEqual(out, "date,account,amount,memo\n2026-01-01,a,2.34,x\n2026-01-02,a,-5.00,y\n")


class Feature6Recurring(unittest.TestCase):
    def test_sample(self):
        self.assertEqual(run("recurring")[1],
                         "card | StreamFlix subscription | -12.99 | 2026-01..2026-03\n"
                         "checking | Rent | -1200.00 | 2026-01..2026-03\n"
                         "checking | Salary ACME | 2500.00 | 2026-01..2026-03\n")


if __name__ == "__main__":
    unittest.main()
