"""campaign/prune.py: after the gate, only the round's newest checkpoints, the registered ones and the candidate's stay."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "campaign"))

import prune  # noqa: E402


class PruneTest(unittest.TestCase):
    def setUp(self):
        self.r = tempfile.mkdtemp()
        self.ws = os.path.join(self.r, "workspace")
        for run in ("a", "b"):
            os.makedirs(os.path.join(self.ws, "runs", run, "checkpoints"))
        t = time.time() - 100
        self.files = []
        for i in range(8):
            p = os.path.join(self.ws, "runs", "a" if i < 5 else "b", "checkpoints", f"step_{i:08d}.pt")
            with open(p, "wb") as f:
                f.write(b"x" * (i + 1))
            os.utime(p, (t + i, t + i))
            self.files.append(p)
        payloads = os.path.join(self.r, "state", "artifacts", "payloads")
        os.makedirs(payloads)
        with open(os.path.join(payloads, "art-000003.json"), "w") as f:
            json.dump({"body": json.dumps({"ref": self.files[1], "size": 2, "sha256": "a" * 64})}, f)
        with open(os.path.join(payloads, "art-000004.json"), "w") as f:
            json.dump({"body": "a note, not a reference"}, f)
        with open(os.path.join(self.ws, "CANDIDATE.json"), "w") as f:
            json.dump({"predictor": "candidate", "checkpoint": "runs/a/checkpoints/step_00000000.pt",
                       "checkpoint_sha256": "x"}, f)

    def tearDown(self):
        shutil.rmtree(self.r)

    def test_keeps_newest_registered_and_candidate(self):
        rec = prune.prune(self.r, keep_last=3)
        left = sorted(os.path.basename(p) for p in self.files if os.path.exists(p))
        self.assertEqual(left, ["step_00000000.pt", "step_00000001.pt", "step_00000005.pt", "step_00000006.pt",
                                "step_00000007.pt"])
        why = {os.path.basename(k["path"]): k["why"] for k in rec["kept"]}
        self.assertEqual((why["step_00000000.pt"], why["step_00000001.pt"], why["step_00000007.pt"]),
                         ("candidate", "registered", "newest"))
        self.assertEqual(rec["freed_bytes"], 3 + 4 + 5)
        with open(os.path.join(self.r, "pruned.json")) as f:
            self.assertEqual(len(json.load(f)["deleted"]), 3)


if __name__ == "__main__":
    unittest.main()
