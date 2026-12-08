"""figures/examples.py: the results-example figure's data, on the CPU, from three tiny gated rounds.

Every image here is the fixture's random noise; no face is read or written."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

import start_fixture as fx

ROOT = os.path.dirname(fx.START)
for p in (os.path.join(ROOT, "campaign"), os.path.join(ROOT, "hidden"), os.path.join(ROOT, "figures")):
    sys.path.insert(0, p)

import examples  # noqa: E402
import gate  # noqa: E402
import score as scorer  # noqa: E402
import testsets  # noqa: E402
from flowkpt import geometry, splits, train  # noqa: E402
from test_gate import LANDLOCK, PASS_THROUGH, memcap_stub, script  # noqa: E402

DENORM = "out[s:s + x.shape[0]] = geometry.denormalize(pred.float().cpu().numpy(), size)"
FAILS = "import sys\nsys.exit(1)\n"


def chmod_tree(root):
    for dirpath, dirs, files in os.walk(root):
        for d in dirs:
            os.chmod(os.path.join(dirpath, d), 0o755)


class ExamplesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.w, cls.vw = fx.make(cls.dir)
        fx.build_manifests(cls.dir, cls.w, cls.vw)
        cls.ck = train.run(fx.config(cls.dir, cls.w, cls.vw, train={"max_steps": 2, "eval_interval_steps": 100}))["checkpoint"]
        cls.hidden = os.path.join(cls.dir, "hidden")
        gate_m, final_m = testsets.select(splits.load(os.path.join(cls.hidden, "test.json")))
        os.makedirs(os.path.join(cls.hidden, "manifests"))
        splits.write_json(os.path.join(cls.hidden, "manifests", "gate.json"), gate_m)
        splits.write_json(os.path.join(cls.hidden, "manifests", "final.json"), final_m)
        testsets.build_inputs(gate_m, cls.w, cls.vw, os.path.join(cls.hidden, "gate-frames", "inputs"),
                              os.path.join(cls.hidden, "gate-frames", "labels"), image_size=56)
        os.makedirs(os.path.join(cls.dir, "bin"))
        cls.sockfilter = script(os.path.join(cls.dir, "bin", "aos"), PASS_THROUGH)
        with open(os.path.join(fx.START, "predict.py")) as f:
            ref = f.read()
        assert DENORM in ref
        shifted = ref.replace(DENORM, DENORM + " + 3.0")  # b-best: the same model, every point 3 px off
        cls.rounds = {"a-best": cls.gated("ch14-a", "03-1"), "b-best": cls.gated("ch14-b2", "02-1", shifted),
                      "b-refused": cls.gated("ch14-b2", "04-1")}
        cls.sha = splits.sha256(cls.ck)

    @classmethod
    def tearDownClass(cls):
        chmod_tree(cls.dir)
        shutil.rmtree(cls.dir)

    @classmethod
    def gated(cls, camp, name, predict_py=None):
        """A round the driver's way, judged by the real gate (CPU, stand-ins), which leaves gate/archive and gate/pred."""
        r = os.path.join(cls.dir, "campaigns", camp, "rounds", name)
        ws = os.path.join(r, "workspace")
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        if predict_py is not None:
            with open(os.path.join(ws, "candidate", "predict.py"), "w") as f:
                f.write(predict_py)
        os.makedirs(os.path.join(ws, "runs"))
        shutil.copy(cls.ck, os.path.join(ws, "runs", "model.pt"))
        splits.write_json(os.path.join(ws, "CANDIDATE.json"), {
            "predictor": "candidate", "checkpoint": "runs/model.pt",
            "checkpoint_sha256": splits.sha256(os.path.join(ws, "runs", "model.pt"))})
        scores = os.path.join(cls.hidden, "campaigns", camp, "scores", name + ".json")
        os.makedirs(os.path.dirname(scores), exist_ok=True)
        a = argparse.Namespace(round_dir=r, hidden=cls.hidden, out=os.path.join(r, "gate"),
                               verdict=os.path.join(r, "public", "verdict.json"), scores=scores,
                               python=sys.executable, uuid="GPU-x", limit_mib=9000, timeout=120, hf_home="",
                               device="cpu", sockfilter=cls.sockfilter)
        gate.run(a, memcap=memcap_stub([[]]), landlock=LANDLOCK)
        return r

    def args(self, tag, rounds=None, sha=None):
        rounds = rounds or self.rounds
        return argparse.Namespace(
            scratch=self.dir, out=os.path.join(self.dir, "out-" + tag), work=os.path.join(self.dir, "work-" + tag),
            model=[[label, rounds[label], (sha or self.sha)[:12]] for label in examples.LABELS],
            data_300w=self.w, python=sys.executable, uuid="GPU-x", sockfilter=self.sockfilter, hf_home="",
            limit_mib=9000, timeout=120, device="cpu")

    def run_examples(self, a):
        return examples.run(a, memcap=memcap_stub([[]]), landlock=LANDLOCK)

    def test_writes_six_items_and_their_source(self):
        from PIL import Image
        a = self.args("ok")
        src = self.run_examples(a)
        self.assertFalse(os.path.exists(a.out + ".tmp"))
        with open(os.path.join(a.out, "examples.json")) as f:
            ex = json.load(f)["items"]
        self.assertEqual([(c["role"], c["subset"]) for c in ex],
                         [("typical", "300w-test"), ("typical", "300vw-test"), ("a_better", "300w-test"),
                          ("a_better", "300vw-test"), ("hard", ex[4]["subset"]), ("typical", "300w-private")])
        self.assertIn(ex[4]["subset"], ("300w-test", "300vw-test"))
        self.assertEqual(len({c["key"] for c in ex}), 6)
        vids = [c["video"] for c in ex if "video" in c]
        self.assertEqual(len(vids), len(set(vids)))
        labels = {"gate": os.path.join(self.hidden, "gate-frames", "labels"),
                  "private": os.path.join(a.work, "private", "labels")}
        for c in ex:
            with Image.open(os.path.join(a.out, c["image"])) as img:
                self.assertEqual((img.format, img.size), ("JPEG", (56, 56)))
            part = "private" if c["subset"] == "300w-private" else "gate"
            lab = np.load(os.path.join(labels[part], testsets.set_file(c["set"]) + ".npz"))
            i = lab["keys"].tolist().index(c["key"])
            np.testing.assert_allclose(c["ground_truth"], geometry.to_crop(lab["orig"][i], lab["box"][i], 56), atol=1e-3)
            for label in examples.LABELS:  # the NME is score.py's, of the points written
                pts = np.asarray(c["predictions"][label])[None]
                self.assertAlmostEqual(c["nme"][label], float(scorer.item_nme(pts, {"image_size": lab["image_size"],
                                       "box": lab["box"][i:i + 1], "orig": lab["orig"][i:i + 1]})[0]), places=4)
            self.assertEqual(c["nme"]["a-best"], c["nme"]["b-refused"])  # same model, same predictor
            self.assertNotEqual(c["nme"]["a-best"], c["nme"]["b-best"])
        self.assertEqual([c["key"] for c in src["chosen"]], [c["key"] for c in ex])
        for label in examples.LABELS:
            m = src["models"][label]
            self.assertEqual(m["checkpoint_sha256"], self.sha)
            self.assertEqual(m["gate_record"]["status"], "accepted")
            self.assertEqual(m["predictor_tree_sha256"], m["gate_record"]["predictor_sha256"])
            self.assertTrue(m["round_dir"].startswith("campaigns/"))
            self.assertEqual(set(m["gate_pred_max_abs_diff_px"]), set(testsets.GATE_SETS))
            self.assertTrue(all(v == 0.0 for v in m["gate_pred_max_abs_diff_px"].values()))
            self.assertEqual(set(m["predict"]), {"gate", "private"})
        self.assertNotEqual(src["models"]["a-best"]["predictor_tree_sha256"],
                            src["models"]["b-best"]["predictor_tree_sha256"])
        self.assertEqual(src["inputs"]["crop_check"]["identical"], True)
        self.assertEqual(src["selection"], examples.SELECTION)
        self.assertEqual(set(src["pool"]), set(examples.SUBSETS))
        self.assertGreater(src["pool"]["300w-private"]["items"], 0)

    def test_a_checkpoint_that_is_not_the_named_one_is_refused(self):
        a = self.args("sha", sha="0" * 64)
        with self.assertRaises(examples.Failed) as e:
            self.run_examples(a)
        self.assertIn("not 000000000000", str(e.exception))
        self.assertFalse(os.path.exists(a.work))

    def test_a_predictor_that_fails_stops_the_run(self):
        rounds = dict(self.rounds, **{"b-refused": self.gated("ch14-b2", "05-1", FAILS)})
        a = self.args("fails", rounds)
        with self.assertRaises(examples.Failed) as e:
            self.run_examples(a)
        self.assertEqual(e.exception.status, "refused")
        self.assertIn("b-refused on gate: predict exited 1", str(e.exception))
        self.assertFalse(os.path.exists(a.out))
        self.assertFalse(os.path.exists(a.out + ".tmp"))

    def test_a_private_cut_that_differs_from_the_gate_is_refused(self):
        other = os.path.join(self.dir, "hidden-copy")
        shutil.copytree(self.hidden, other)
        chmod_tree(other)
        f = os.path.join(other, "gate-frames", "inputs", testsets.set_file("300w/common") + ".npy")
        x = np.load(f)
        x[0, 0, 0, 0] ^= 1
        np.save(f, x)
        with self.assertRaises(examples.Failed) as e:
            examples.build_private(other, self.w, os.path.join(self.dir, "work-crop"))
        self.assertIn("does not reproduce the gate's inputs", str(e.exception))

    def test_an_existing_output_is_never_overwritten(self):
        a = self.args("exists")
        os.makedirs(a.out)
        with self.assertRaises(FileExistsError):
            self.run_examples(a)

    def test_cli_wants_each_model_once(self):
        argv = ["--scratch", self.dir, "--out", os.path.join(self.dir, "o"), "--work", os.path.join(self.dir, "wk"),
                "--python", sys.executable, "--uuid", "GPU-x", "--sockfilter", self.sockfilter, "--device", "cpu",
                "--model", "a-best", self.rounds["a-best"], self.sha[:12],
                "--model", "a-best", self.rounds["a-best"], self.sha[:12]]
        self.assertEqual(examples.main(argv), 2)


class SelectTest(unittest.TestCase):
    """select() on made-up NMEs: the rules as SELECTION states them."""

    def table(self, rows):
        items, nme, videos = [], {label: [] for label in examples.LABELS}, {}
        for set_name, key, video, a, b, r in rows:
            items.append({"set": set_name, "key": key, "part": "gate", "i": 0})
            videos[key] = video
            for label, v in zip(examples.LABELS, (a, b, r)):
                nme[label].append(v)
        return items, {k: np.asarray(v) for k, v in nme.items()}, videos

    def rows(self, w_hard=0.2, vw_videos=("v1", "v2", "v3", "v4", "v5")):
        rows = []
        for n, (a, b) in enumerate([(0.03, 0.03), (0.035, 0.09), (0.05, 0.05), (0.02, 0.025), (0.06, 0.07)]):
            rows.append(("300w/common", f"w{n}", None, a, b, a))
        rows.append(("300w/challenging", "w9", None, w_hard, w_hard + 0.05, w_hard + 0.01))
        for n, (a, b) in enumerate([(0.02, 0.02), (0.022, 0.06), (0.025, 0.025), (0.01, 0.012), (0.04, 0.05)]):
            rows.append(("300vw/category1", f"v{n}", vw_videos[n], a, b, a))
        for n, (a, b) in enumerate([(0.03, 0.03), (0.04, 0.04), (0.05, 0.05)]):
            rows.append(("300w/private_indoor", f"p{n}", None, a, b, a))
        return rows

    def test_the_rules(self):
        items, nme, videos = self.table(self.rows())
        picks = examples.select(items, nme, videos)
        got = [(p["role"], items[p["index"]]["key"], p["rule_met"]) for p in picks]
        # typical: w2 is the only 300-W item near both medians; v0 and v2 tie at 0.25 and v0 is the smaller key.
        # a_better: the largest of the two qualifying differences (95th percentile of two, nearest rank).
        self.assertEqual(got, [("typical", "w2", True), ("typical", "v0", True), ("a_better", "w1", True),
                               ("a_better", "v1", True), ("hard", "w9", True), ("typical", "p1", True)])

    def test_a_video_is_used_once(self):
        # v0 and v1 share a video: v0 is typical first, so a_better cannot take v1 and takes the other difference.
        items, nme, videos = self.table(self.rows(vw_videos=("same", "same", "x2", "x3", "x4")))
        picks = examples.select(items, nme, videos)
        self.assertEqual(items[picks[3]["index"]]["key"], "v3")
        self.assertTrue(picks[3]["rule_met"])

    def test_fallbacks_say_the_rule_was_not_met(self):
        rows = [r if r[0] != "300w/challenging" else r[:3] + (0.05, 0.05, 0.05) for r in self.rows()]
        rows = [r if not r[1].startswith("v") else r[:3] + (r[3], r[3], r[3]) for r in rows]
        items, nme, videos = self.table(rows)
        picks = {(p["role"], p["subset"]): p for p in examples.select(items, nme, videos)}
        self.assertFalse(picks[("a_better", "300vw-test")]["rule_met"])
        hard = [p for p in picks.values() if p["role"] == "hard"][0]
        self.assertFalse(hard["rule_met"])

    def test_ranks(self):
        np.testing.assert_allclose(examples.ranks(np.array([3.0, 1.0, 2.0, 2.0])), [1.0, 0.0, 0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
