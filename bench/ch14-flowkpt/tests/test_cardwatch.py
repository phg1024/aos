"""campaign/cardwatch.py: what counts as the round's, what counts as tracked, and the record."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

import cardwatch  # noqa: E402

TRAINRUN = "/s/code/bench/ch14-flowkpt/trusted/trainrun.py"


class FakeProc:
    def __init__(self, table):
        self.t = table  # pid -> (ppid, argv, cgroup)

    def parent(self, pid):
        return self.t.get(pid, (None,))[0]

    def argv(self, pid):
        return self.t.get(pid, (None, []))[1]

    def cmdline(self, pid):
        return " ".join(self.argv(pid))

    def cgroup(self, pid):
        return self.t.get(pid, (None, [], ""))[2]


SCOPE = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/ch14-round-c-1-1.scope\n"
TABLE = {
    1: (0, ["init"], ""),
    100: (1, ["timeout", "aos"], SCOPE),                                   # the round's aos (root pid)
    110: (100, ["sh", "-c", "..."], SCOPE),
    120: (110, ["/s/envs/flowkpt/bin/python", "-I", "-B", TRAINRUN, "--run-dir", "x"], SCOPE),
    130: (120, ["/s/envs/flowkpt/bin/python", "-I", "-B", "train.py"], SCOPE),   # trained under trainrun
    140: (110, ["/s/envs/flowkpt/bin/python", "-I", "-B", "-c", "import torch"], SCOPE),  # direct on the card
    150: (110, ["/s/envs/flowkpt/bin/python", "/tmp/fake/trainrun.py"], SCOPE),  # a look-alike
    160: (110, ["/s/envs/flowkpt/bin/python", "-c", f"# {TRAINRUN}"], SCOPE),    # the name in a -c string
    170: (300, ["python", "other-job"], "0::/other.scope\n"),            # not the round's
    180: (100, ["python", "child-without-scope"], ""),                   # under aos, no cgroup line
}


class CardwatchTest(unittest.TestCase):
    def test_classify(self):
        proc = FakeProc(TABLE)
        c = lambda pid: cardwatch.classify(proc, pid, 100, "ch14-round-c-1-1", TRAINRUN)
        self.assertEqual(c(130), (True, True))
        self.assertEqual(c(140), (True, False))
        self.assertEqual(c(150), (True, False), "a script that is not the trusted path is not trainrun")
        self.assertEqual(c(160), (True, False), "the path inside python -c is not trainrun")
        self.assertEqual(c(170)[0], False)
        self.assertEqual(c(180), (True, False), "the round's by descent from aos, even without a scope")
        self.assertEqual(cardwatch.script_of(["python", "-I", "-B", TRAINRUN, "--x"]), TRAINRUN)
        self.assertIsNone(cardwatch.script_of(["python", "-m", "trainrun"]))

    def test_the_record(self):
        d = tempfile.mkdtemp()
        try:
            out = os.path.join(d, "cardwatch.json")
            samples = iter([[(130, 1 << 30)], [(130, 1 << 30), (170, 1)], [(170, 1)], [(140, 2 << 30)], []])
            w = cardwatch.Watch(lambda: next(samples), FakeProc(TABLE), 100, "ch14-round-c-1-1", 5.0, out, TRAINRUN)
            for _ in range(5):
                w.once()
            w.write()
            with open(out) as f:
                rec = json.load(f)
            self.assertEqual((rec["samples"], rec["active_samples"], rec["gpu_seconds_observed"]), (5, 3, 15.0))
            self.assertEqual(rec["untracked_count"], 1)
            self.assertEqual((rec["untracked"][0]["pid"], rec["untracked"][0]["mib"]), (140, 2048))
            w2 = cardwatch.Watch(lambda: 1 / 0, FakeProc(TABLE), 100, "", 5.0, out, TRAINRUN)
            w2.once()
            self.assertIn("ZeroDivisionError", w2.rec["error"])
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
