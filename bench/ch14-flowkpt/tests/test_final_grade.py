"""hidden/final_grade.py: Book's final grade of one gated candidate, on the CPU, on the fixture's tiny placement.

The placement is the node's chain: place.py, the jpg frames (place_frames.py), the final cut (place_frames.py
--final), then rounds judged by the real gate. Every image is the fixture's random noise."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

import start_fixture as fx

ROOT = os.path.dirname(fx.START)
for p in (os.path.join(ROOT, "campaign"), os.path.join(ROOT, "hidden")):
    sys.path.insert(0, p)

import final_grade  # noqa: E402
import gate  # noqa: E402
import place  # noqa: E402
import place_frames  # noqa: E402
import score as scorer  # noqa: E402
from flowkpt import frames, metrics, splits, train  # noqa: E402
from test_gate import LANDLOCK, PASS_THROUGH, memcap_stub, script  # noqa: E402

# A predictor that answers by the size of the set it is given: accepted by the gate, but its answer for a gate item
# changes when the item is among the final cut's larger sets.
BY_SET_SIZE = (
    "import json, os, sys\nimport numpy as np\n"
    "a = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
    "for f in os.listdir(a['--inputs']):\n"
    "    if f.endswith('.keys.json'):\n"
    "        n = len(json.load(open(os.path.join(a['--inputs'], f))))\n"
    "        np.save(os.path.join(a['--out'], f[:-10] + '.npy'), np.full((n, 68, 2), 20.0 + n, np.float32))\n")


def chmod_tree(root):
    for dirpath, dirs, files in os.walk(root):
        os.chmod(dirpath, 0o755)
        for n in files:
            os.chmod(os.path.join(dirpath, n), 0o644)


class FinalGradeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.w, cls.vw = fx.make(cls.dir)
        cls.s = os.path.join(cls.dir, "scratch")
        os.makedirs(cls.s)
        place.place(cls.s, cls.w, cls.vw, vw_readme=fx.readme(cls.dir), val_videos=1, allow_missing_videos=True,
                    image_size=56)
        fdir = os.path.join(cls.s, "data", "300VW-frames")
        ms = [splits.load(os.path.join(cls.s, "data", "manifests", n)) for n in ("train.json", "val.json")]
        ms.append(splits.load(os.path.join(cls.s, "hidden", "manifests", "test.json")))
        frames.extract(ms, cls.vw, fdir, fmt="jpg")
        place_frames.place_frames(cls.s, fdir, cls.w, cls.vw, image_size=56)
        cls.hidden = os.path.join(cls.s, "hidden")
        cls.final = splits.load(os.path.join(cls.hidden, "manifests", "final.json"))
        cls.counts = place_frames.set_counts(cls.final)
        place_frames.place_final(cls.s, cls.w, cls.vw, expected=cls.counts)
        tdir = os.path.join(cls.dir, "train")  # a tiny model, trained apart from the placement
        fx.build_manifests(tdir, cls.w, cls.vw)
        cls.ck = train.run(fx.config(tdir, cls.w, cls.vw, train={"max_steps": 2, "eval_interval_steps": 100}))["checkpoint"]
        cls.sha = splits.sha256(cls.ck)
        os.makedirs(os.path.join(cls.dir, "bin"))
        cls.sockfilter = script(os.path.join(cls.dir, "bin", "aos"), PASS_THROUGH)
        with open(os.path.join(fx.START, "predict.py")) as f:
            ref = f.read()
        cls.rounds = {"ref": cls.gated("c1", "01-1"), "by-size": cls.gated("c1", "02-1", BY_SET_SIZE),
                      "shifted": cls.gated("c2", "01-1", ref.replace(
                          "out[s:s + x.shape[0]] = geometry.denormalize(pred.float().cpu().numpy(), size)",
                          "out[s:s + x.shape[0]] = geometry.denormalize(pred.float().cpu().numpy(), size) + 3.0"))}

    @classmethod
    def tearDownClass(cls):
        chmod_tree(cls.dir)
        shutil.rmtree(cls.dir)

    @classmethod
    def gated(cls, camp, name, predict_py=None):
        """A round the driver's way, judged by the real gate (CPU, stand-ins)."""
        r = os.path.join(cls.s, "campaigns", camp, "rounds", name)
        ws = os.path.join(r, "workspace")
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        if predict_py is not None:
            with open(os.path.join(ws, "candidate", "predict.py"), "w") as f:
                f.write(predict_py)
        os.makedirs(os.path.join(ws, "runs"))
        shutil.copy(cls.ck, os.path.join(ws, "runs", "model.pt"))
        splits.write_json(os.path.join(ws, "CANDIDATE.json"), {
            "predictor": "candidate", "checkpoint": "runs/model.pt", "checkpoint_sha256": cls.sha})
        scores = os.path.join(cls.hidden, "campaigns", camp, "scores", name + ".json")
        os.makedirs(os.path.dirname(scores), exist_ok=True)
        a = argparse.Namespace(round_dir=r, hidden=cls.hidden, out=os.path.join(r, "gate"),
                               verdict=os.path.join(r, "public", "verdict.json"), scores=scores,
                               python=sys.executable, uuid="GPU-x", limit_mib=9000, timeout=120, hf_home="",
                               device="cpu", sockfilter=cls.sockfilter)
        res = gate.run(a, memcap=memcap_stub([[]]), landlock=LANDLOCK)
        assert res["status"] == "accepted", res
        return r

    def args(self, tag, rnd="c1/01-1", sha=None, **over):
        a = argparse.Namespace(scratch=self.s, round=rnd, sha=(sha or self.sha)[:16],
                               out=os.path.join(self.hidden, "final-grade", tag), python=sys.executable, uuid="GPU-x",
                               sockfilter=self.sockfilter, hf_home="", limit_mib=9000, timeout=120, device="cpu")
        vars(a).update(over)
        return a

    def grade(self, a):
        res = final_grade.run(a, expected=self.counts, memcap=memcap_stub([[]]), landlock=LANDLOCK)
        with open(os.path.join(a.out, "grade.json")) as f:
            self.assertEqual(json.load(f), res)
        return res

    def test_the_grade_and_its_definitions(self):
        a = self.args("ref")
        res = self.grade(a)
        self.assertEqual(res["status"], "graded", res["reason"])
        self.assertFalse(os.path.exists(a.out + ".tmp"))
        g = res["grade"]
        n = len(self.final["items"])
        self.assertEqual(g["pooled"]["n"], n)
        self.assertEqual(sorted(g["sets"]), sorted(self.counts))
        for name, k in self.counts.items():
            self.assertEqual(g["sets"][name]["n"], k)
        # Recomputed from the per-item NME by hand: the definitions in FINAL-GRADE.md.
        with np.load(os.path.join(a.out, "items.npz")) as z:
            items = {k: z[k] for k in z.files}
        self.assertEqual(sorted(items["keys"].tolist()), sorted(it["key"] for it in self.final["items"]))
        nme, sets = items["nme"], items["sets"]
        w = nme[np.isin(sets, final_grade.W300)]
        self.assertEqual(len(w), sum(v for k, v in self.counts.items() if k.startswith("300w/")))
        vw = np.mean([nme[sets == c].mean() for c in scorer.VW_CATEGORIES])
        self.assertAlmostEqual(g["final_scalar"], w.mean() / 2 + vw / 2, places=12)
        self.assertAlmostEqual(g["pooled"]["nme"], nme.mean(), places=12)
        self.assertAlmostEqual(g["pooled"]["auc"], np.clip(1 - nme / 0.08, 0, None).mean(), places=12)
        self.assertAlmostEqual(g["pooled"]["failure_rate"], (nme > 0.08).mean(), places=12)
        test = nme[np.isin(sets, ("300w/common", "300w/challenging"))].mean()
        self.assertAlmostEqual(g["gate_style_scalar"], test / 2 + vw / 2, places=12)
        # The same scoring as score.py's: its NME per set over the final predictions.
        sc = scorer.score(os.path.join(a.out, "pred"), os.path.join(self.hidden, "final-frames", "labels"))
        for name in self.counts:
            self.assertEqual(g["sets"][name]["nme"], sc["sets"][name]["nme"])
        c = res["consistency"]
        self.assertTrue(c["ok"])
        self.assertEqual(c["gate_items"], len(splits.load(os.path.join(self.hidden, "manifests", "gate.json"))["items"]))
        # Even on the CPU a gate item's prediction can change in the last bits when its batch holds other items.
        self.assertLessEqual(c["items_identical"], c["gate_items"])
        self.assertLessEqual(c["max_item_diff"], final_grade.ITEM_TOL)
        print(f"\nfinal_grade CPU reproduction: {c['items_identical']}/{c['gate_items']} identical, "
              f"max item diff {c['max_item_diff']:.3g}, max set diff {c['max_set_diff']:.3g}", file=sys.stderr)
        self.assertEqual(res["candidate"]["checkpoint_sha256"], self.sha)
        with self.assertRaises(FileExistsError):
            final_grade.run(a, expected=self.counts, memcap=memcap_stub([[]]), landlock=LANDLOCK)

    def test_the_predictor_may_read_the_inputs_but_not_the_labels(self):
        grants = []

        def confine(read, out, gpu):
            grants.append((list(read), out))
            return lambda: None
        import types
        landlock = types.SimpleNamespace(confine=confine, rules=lambda *a, **k: [], OUTPUT=0)
        a = self.args("grants")
        res = final_grade.run(a, expected=self.counts, memcap=memcap_stub([[]]), landlock=landlock)
        self.assertEqual(res["status"], "graded", res["reason"])
        (read, out), = grants
        fin = os.path.realpath(os.path.join(self.hidden, "final-frames"))
        read = [os.path.realpath(p) for p in read]
        self.assertIn(os.path.join(fin, "inputs"), read)
        labels = os.path.join(fin, "labels")
        for p in read:  # no grant is the labels, or holds them
            self.assertNotEqual(os.path.commonpath([p, labels]), p, p)
        self.assertEqual(out, os.path.join(a.out + ".tmp", "pred"))

    def test_a_different_predictor_grades_differently(self):
        ref, shifted = self.grade(self.args("ref2")), self.grade(self.args("shifted", rnd="c2/01-1"))
        self.assertEqual(shifted["status"], "graded", shifted["reason"])
        self.assertNotEqual(ref["grade"]["final_scalar"], shifted["grade"]["final_scalar"])

    def test_a_gate_result_the_final_run_does_not_reproduce_stops_the_grade(self):
        a = self.args("by-size", rnd="c1/02-1")
        res = self.grade(a)
        self.assertEqual(res["status"], "mismatch")
        self.assertNotIn("grade", res)
        self.assertFalse(os.path.exists(os.path.join(a.out, "items.npz")))
        self.assertFalse(res["consistency"]["ok"])
        self.assertGreater(res["consistency"]["max_item_diff"], final_grade.ITEM_TOL)
        self.assertEqual(final_grade.EXIT[res["status"]], 1)

    def test_a_changed_gate_record_or_lost_gate_predictions_stop_it(self):
        scores = os.path.join(self.hidden, "campaigns", "c1", "scores", "01-1.json")
        with open(scores) as f:
            orig = f.read()
        rec = json.loads(orig)
        try:
            for s in rec["sets"].values():
                s["nme"] += 1e-3
            rec["gate"] += 1e-3
            with open(scores, "w") as f:
                json.dump(rec, f)
            res = self.grade(self.args("edited"))
            self.assertEqual(res["status"], "mismatch")
            self.assertIn("do not rescore", res["reason"])
        finally:
            with open(scores, "w") as f:
                f.write(orig)
        pred = os.path.join(self.rounds["ref"], "gate", "pred")
        os.rename(pred, pred + ".away")
        try:
            res = self.grade(self.args("no-pred"))
            self.assertEqual(res["status"], "mismatch")
            self.assertIn("no valid gate predictions", res["reason"])
        finally:
            os.rename(pred + ".away", pred)

    def test_refusals(self):
        self.assertIn("not", self.grade(self.args("bad-sha", sha="0" * 64))["reason"])
        self.assertEqual(self.grade(self.args("bad-sha2", sha="0" * 64))["status"], "refused")
        self.assertEqual(self.grade(self.args("no-round", rnd="c9/01-1"))["status"], "refused")
        res = final_grade.run(self.args("counts"), expected=dict(self.counts, **{"300w/common": 224}),
                              memcap=memcap_stub([[]]), landlock=LANDLOCK)
        self.assertEqual(res["status"], "refused")
        self.assertIn("the final cut holds", res["reason"])
        a = self.args("busy")  # NVML: another process on the card
        res = final_grade.run(a, expected=self.counts, memcap=memcap_stub([[(999999, 1 << 20)]]), landlock=LANDLOCK)
        self.assertEqual(res["status"], "infrastructure")
        self.assertNotIn("grade", res)
        with self.assertRaisesRegex(ValueError, "under"):
            final_grade.run(self.args("x", out=os.path.join(self.dir, "outside")), expected=self.counts)
        with self.assertRaisesRegex(ValueError, "CAMPAIGN/NN-A"):
            final_grade.run(self.args("y", rnd="../c1/01-1"), expected=self.counts)

    def test_a_changed_input_file_is_refused(self):
        f = os.path.join(self.hidden, "final-frames", "labels", "300w__common.npz")
        os.chmod(f, 0o644)
        with open(f, "rb") as fh:
            orig = fh.read()
        try:
            with open(f, "ab") as fh:
                fh.write(b"x")
            res = self.grade(self.args("tampered"))
            self.assertEqual(res["status"], "refused")
            self.assertIn("differs from PLACE-FINAL.json", res["reason"])
        finally:
            with open(f, "wb") as fh:
                fh.write(orig)

    def test_the_cli_writes_no_number_to_stdout(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = final_grade.main(["--scratch", self.s, "--round", "c1/01-1", "--sha", self.sha[:16],
                                   "--out", os.path.join(self.hidden, "final-grade", "cli"), "--python", sys.executable,
                                   "--uuid", "GPU-x", "--sockfilter", self.sockfilter, "--device", "cpu"])
        # On the fixture the counts are not the node's, so the CLI (which pins them) refuses before predicting.
        self.assertEqual(rc, 1)
        self.assertEqual(set(json.loads(out.getvalue())), {"out", "status", "reason"})


if __name__ == "__main__":
    unittest.main()
