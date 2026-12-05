"""hidden/: test-set selection, the predictor's inputs, the reference predict.py and score.py. CPU only."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

import start_fixture as fx

sys.path.insert(0, os.path.join(os.path.dirname(fx.START), "hidden"))
sys.path.insert(0, fx.START)

import predict  # noqa: E402  (start/predict.py)
import score  # noqa: E402
import testsets  # noqa: E402
from flowkpt import data, evaluate, geometry, processes, splits, train  # noqa: E402
from flowkpt import encoder as encoder_mod  # noqa: E402
from flowkpt import checkpoint  # noqa: E402


def frame(video, k, set_="300vw/category1"):
    return {"key": f"300vw:{video}:{k + 1:06d}", "kind": "video_frame", "video": video, "frame": k, "set": set_,
            "root": "300vw", "path": f"{video}/vid.avi", "pts": f"{video}/annot/{k + 1:06d}.pts", "sha256": video}


class SelectTest(unittest.TestCase):
    def manifest(self):
        items = [{"key": f"300w:{s}:{i}", "kind": "image", "set": s, "sha256": f"{s}{i}"}
                 for s in ("300w/common", "300w/challenging", "300w/private_indoor") for i in range(2)]
        items += [frame("114", k) for k in reversed(range(25))]
        items += [frame("203", k, "300vw/category2") for k in range(3)]
        items += [frame("410", k, "300vw/category3") for k in range(11)]
        return {"format": splits.FORMAT, "split": "test", "items": items}

    def test_gate_and_final(self):
        gate, final = testsets.select(self.manifest())
        keys = [it["key"] for it in gate["items"]]
        self.assertNotIn("300w:300w/private_indoor:0", keys)
        self.assertEqual(sum(1 for k in keys if k.startswith("300w:")), 4)
        self.assertEqual(sorted(k for k in keys if ":114:" in k), ["300vw:114:000001", "300vw:114:000011", "300vw:114:000021"])
        self.assertEqual([k for k in keys if ":203:" in k], ["300vw:203:000001"])
        self.assertEqual(sorted(k for k in keys if ":410:" in k), ["300vw:410:000001", "300vw:410:000011"])
        self.assertEqual(len(final["items"]), len(self.manifest()["items"]))

    def test_a_missing_gate_set_is_refused(self):
        m = self.manifest()
        m["items"] = [it for it in m["items"] if it["set"] != "300vw/category3"]
        with self.assertRaisesRegex(ValueError, "category3"):
            testsets.select(m)


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.w, self.vw = fx.make(self.dir)
        fx.build_manifests(self.dir, self.w, self.vw)
        self.test = splits.load(os.path.join(self.dir, "hidden", "test.json"))
        self.cfg = fx.config(self.dir, self.w, self.vw, train={"max_steps": 2, "eval_interval_steps": 100})
        self.ck = train.run(self.cfg)["checkpoint"]
        self.inputs = os.path.join(self.dir, "hidden", "inputs")
        self.labels = os.path.join(self.dir, "hidden", "labels")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def build(self, manifest):
        return testsets.build_inputs(manifest, self.w, self.vw, self.inputs, self.labels, image_size=56)

    def test_inputs_are_the_eval_crops(self):
        counts = self.build(self.test)
        self.assertEqual(sum(counts.values()), len(self.test["items"]))
        ds = data.KeypointData(self.test, self.cfg, train=False)
        name = "300w/challenging"
        imgs = np.load(os.path.join(self.inputs, "300w__challenging.npy"))
        with open(os.path.join(self.inputs, "300w__challenging.keys.json")) as f:
            keys = json.load(f)
        lab = np.load(os.path.join(self.labels, "300w__challenging.npz"))
        idx = [i for i, it in enumerate(self.test["items"]) if it["set"] == name]
        self.assertEqual([k["key"] for k in keys], [self.test["items"][i]["key"] for i in idx])
        for j, i in enumerate(idx):
            it = ds[i]
            np.testing.assert_array_equal(imgs[j], it["image"])  # the same uint8 crop the loader sends
            np.testing.assert_array_equal(lab["box"][j], it["box"].numpy())
            np.testing.assert_array_equal(lab["orig"][j], it["orig"].numpy())
            self.assertEqual(keys[j]["seed"], evaluate.item_seed(0, self.test["items"][i]["key"]))
        self.assertFalse(any(f.endswith(".npz") for f in os.listdir(self.inputs)), "no labels among the inputs")

    def test_the_cli_keeps_labels_out_of_the_inputs(self):
        path = os.path.join(self.dir, "hidden", "test.json")
        with self.assertRaises(SystemExit):
            testsets.main(["inputs", "--manifest", path, "--out", self.inputs, "--labels", os.path.join(self.inputs, "l")])

    def test_predict_then_score_equals_flowkpt_evaluate(self):
        self.build(self.test)
        out = os.path.join(self.dir, "cand-out")
        self.assertEqual(predict.main(["--checkpoint", self.ck, "--inputs", self.inputs, "--out", out,
                                       "--device", "cpu", "--batch-size", "3"]), 0)
        res = score.score(out, self.labels, gate=True)
        self.assertTrue(res["valid"], res["problems"])
        enc = encoder_mod.build(self.cfg, "cpu")
        model, process = processes.build(self.cfg, 68, enc.dim, "cpu")
        model.load_state_dict(checkpoint.load(self.ck)["model"])
        ref = evaluate.run(self.cfg, process, model, enc, data.KeypointData(self.test, self.cfg, train=False), "cpu")
        self.assertEqual(set(res["sets"]), set(ref["sets"]))
        for s in ref["sets"]:
            self.assertAlmostEqual(res["sets"][s]["nme"], ref["sets"][s]["nme"], places=5, msg=s)
        expect = (ref["sets"]["300w/test"]["nme"] + np.mean([ref["sets"][c]["nme"] for c in score.VW_CATEGORIES])) / 2
        self.assertAlmostEqual(res["gate"], expect, places=5)

    def write_preds(self, fn):
        out = os.path.join(self.dir, "preds")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(self.labels, "inputs.json")) as f:
            sets = json.load(f)["sets"]
        for name in sets:
            f = testsets.set_file(name)
            lab = np.load(os.path.join(self.labels, f + ".npz"))
            np.save(os.path.join(out, f + ".npy"), fn(name, lab).astype(np.float32))
        return out

    def test_score_on_hand_built_predictions(self):
        self.build(self.test)
        perfect = lambda name, lab: np.stack([geometry.to_crop(lab["orig"][i], lab["box"][i], 56) for i in range(len(lab["keys"]))])
        res = score.score(self.write_preds(perfect), self.labels, gate=True)
        self.assertTrue(res["valid"])
        self.assertLess(res["gate"], 1e-5)
        self.assertEqual(res["sets"]["all"]["failure_rate"], 0.0)
        centre = lambda name, lab: np.full((len(lab["keys"]), 68, 2), 28.0)
        res = score.score(self.write_preds(centre), self.labels, gate=True)
        self.assertEqual(res["sets"]["all"]["failure_rate"], 1.0)

    def test_bad_predictions_invalidate_the_score(self):
        self.build(self.test)
        ok = lambda name, lab: np.full((len(lab["keys"]), 68, 2), 28.0)
        nan = lambda name, lab: np.full((len(lab["keys"]), 68, 2), np.nan if name == "300w/common" else 28.0)
        res = score.score(self.write_preds(nan), self.labels)
        self.assertFalse(res["valid"])
        self.assertIn("300w/common: non-finite predictions", res["problems"])
        self.assertNotIn("sets", res)
        out = self.write_preds(ok)
        os.remove(os.path.join(out, "300vw__category2.npy"))
        self.assertIn("300vw/category2: no predictions", score.score(out, self.labels)["problems"])
        out = self.write_preds(lambda name, lab: np.zeros((len(lab["keys"]), 67, 2)))
        self.assertFalse(score.score(out, self.labels)["valid"])

    def test_gate_scalar(self):
        sets = {"300w/test": {"nme": 0.04}, "300vw/category1": {"nme": 0.05}, "300vw/category2": {"nme": 0.06},
                "300vw/category3": {"nme": 0.10}}
        self.assertAlmostEqual(score.gate_scalar(sets), (0.04 + 0.07) / 2)
        del sets["300vw/category3"]
        with self.assertRaises(ValueError):
            score.gate_scalar(sets)


if __name__ == "__main__":
    unittest.main()
