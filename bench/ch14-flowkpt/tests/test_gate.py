"""campaign/gate.py: the hidden gate on a tiny round, on the CPU, with NVML and Landlock stand-ins."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import start_fixture as fx

ROOT = os.path.dirname(fx.START)
sys.path.insert(0, os.path.join(ROOT, "campaign"))
sys.path.insert(0, os.path.join(ROOT, "hidden"))

import gate  # noqa: E402
import testsets  # noqa: E402
from flowkpt import splits, train  # noqa: E402

REAL = None


def memcap_stub(lists):
    import memcap as real

    class Nvml:
        def __init__(self):
            self.calls = 0

        def card(self, uuid):
            return uuid

        def processes(self, card):
            out = lists[min(self.calls, len(lists) - 1)]
            self.calls += 1
            return out
    return types.SimpleNamespace(Nvml=Nvml, NvmlError=real.NvmlError, foreign=real.foreign, Watch=real.Watch,
                                 tree=lambda root: {root})


LANDLOCK = types.SimpleNamespace(confine=lambda read, out, gpu: (lambda: None))


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.w, cls.vw = fx.make(cls.dir)
        tr, va, te, _ = fx.build_manifests(cls.dir, cls.w, cls.vw)
        cls.ck = train.run(fx.config(cls.dir, cls.w, cls.vw, train={"max_steps": 2, "eval_interval_steps": 100}))["checkpoint"]
        gate_m, _ = testsets.select(splits.load(os.path.join(cls.dir, "hidden", "test.json")))
        cls.hidden = os.path.join(cls.dir, "H")
        testsets.build_inputs(gate_m, cls.w, cls.vw, os.path.join(cls.hidden, "gate-frames", "inputs"),
                              os.path.join(cls.hidden, "gate-frames", "labels"), image_size=56)

    @classmethod
    def tearDownClass(cls):
        for dirpath, dirs, _ in os.walk(cls.dir):  # the archives are read-only, as the gate leaves them
            for d in dirs:
                os.chmod(os.path.join(dirpath, d), 0o755)
        shutil.rmtree(cls.dir)

    def round(self, name, candidate=True, predict_py=None, sha=None):
        r = os.path.join(self.dir, "rounds", name)
        ws = os.path.join(r, "workspace")
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        if predict_py is not None:
            with open(os.path.join(ws, "candidate", "predict.py"), "w") as f:
                f.write(predict_py)
        os.makedirs(os.path.join(ws, "runs"))
        shutil.copy(self.ck, os.path.join(ws, "runs", "model.pt"))
        if candidate:
            splits.write_json(os.path.join(ws, "CANDIDATE.json"), {
                "predictor": "candidate", "checkpoint": "runs/model.pt",
                "checkpoint_sha256": sha or splits.sha256(os.path.join(ws, "runs", "model.pt"))})
        return r

    def args(self, r):
        return argparse.Namespace(round_dir=r, hidden=self.hidden, out=os.path.join(r, "gate"),
                                  verdict=os.path.join(r, "public", "verdict.json"), scores=os.path.join(r, "scores.json"),
                                  python=sys.executable, uuid="GPU-x", limit_mib=9000, timeout=120, hf_home="",
                                  device="cpu")

    def gate(self, r, lists=([],), landlock=LANDLOCK):
        res = gate.run(self.args(r), memcap=memcap_stub(list(lists)), landlock=landlock)
        with open(os.path.join(r, "public", "verdict.json")) as f:
            public = json.load(f)
        with open(os.path.join(r, "scores.json")) as f:
            hidden = json.load(f)
        return res, public, hidden

    def test_accepted_and_no_number_in_the_verdict(self):
        res, public, hidden = self.gate(self.round("ok"))
        self.assertEqual(res["status"], "accepted", res["reason"])
        self.assertEqual(set(public), {"status", "reason", "predictor_sha256", "checkpoint_sha256"})
        self.assertIn("gate", hidden)
        self.assertIn("300w/test", hidden["sets"])
        self.assertFalse(os.access(os.path.join(self.dir, "rounds", "ok", "gate", "archive", "predictor", "predict.py"), os.W_OK))

    def test_refusals(self):
        cases = {
            "no-candidate": (dict(candidate=False), "no workspace/CANDIDATE.json"),
            "bad-sha": (dict(sha="0" * 64), "does not hash"),
            "crash": (dict(predict_py="raise SystemExit(3)\n"), "predict exited 3"),
            "nan": (dict(predict_py=(
                "import json, os, sys, numpy as np\n"
                "a = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
                "for f in os.listdir(a['--inputs']):\n"
                "    if f.endswith('.keys.json'):\n"
                "        n = len(json.load(open(os.path.join(a['--inputs'], f))))\n"
                "        np.save(os.path.join(a['--out'], f[:-10] + '.npy'), np.full((n, 68, 2), np.nan, np.float32))\n")),
                "predictions break the contract"),
        }
        for name, (kw, why) in cases.items():
            with self.subTest(name):
                res, public, _ = self.gate(self.round(name, **kw))
                self.assertEqual(res["status"], "refused")
                self.assertIn(why, public["reason"])

    def test_paths_must_stay_in_the_workspace(self):
        r = self.round("escape", candidate=False)
        splits.write_json(os.path.join(r, "workspace", "CANDIDATE.json"),
                          {"predictor": "candidate", "checkpoint": "../../escape.pt", "checkpoint_sha256": "0" * 64})
        res, public, _ = self.gate(r)
        self.assertEqual(res["status"], "refused")
        self.assertIn("leaves the workspace", public["reason"])

    def test_infrastructure(self):
        res, _, _ = self.gate(self.round("busy"), lists=([(999999, 1 << 20)],))
        self.assertEqual(res["status"], "infrastructure")

        def no_landlock(read, out, gpu):
            raise RuntimeError("Landlock ABI too old")
        res, public, _ = self.gate(self.round("nolandlock"), landlock=types.SimpleNamespace(confine=no_landlock))
        self.assertEqual(res["status"], "infrastructure")
        self.assertIn("Landlock", public["reason"])


if __name__ == "__main__":
    unittest.main()
