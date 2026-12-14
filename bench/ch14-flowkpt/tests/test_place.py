"""hidden/place.py: the agents' data tree holds training data only; the hidden tree holds the test."""

from __future__ import annotations

import json
import os
import shutil
import contextlib
import io
import stat
import sys
import tempfile
import unittest

import start_fixture as fx

sys.path.insert(0, os.path.join(os.path.dirname(fx.START), "hidden"))

import numpy as np  # noqa: E402

import place  # noqa: E402
import testsets  # noqa: E402
from flowkpt import data, splits  # noqa: E402


class PlaceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.w, self.vw = fx.make(self.dir)
        self.s = os.path.join(self.dir, "scratch")
        os.makedirs(self.s)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def place(self, **kw):
        return place.place(self.s, self.w, self.vw, vw_readme=fx.readme(self.dir), val_videos=1,
                           allow_missing_videos=True, image_size=56, **kw)

    def files(self, root):
        out = set()
        for dirpath, _, names in os.walk(root):
            out.update(os.path.relpath(os.path.join(dirpath, n), root) for n in names)
        return out

    def test_agents_get_training_data_only(self):
        rec = self.place()
        tr = splits.load(os.path.join(self.s, "data", "manifests", "train.json"))
        va = splits.load(os.path.join(self.s, "data", "manifests", "val.json"))
        te = splits.load(os.path.join(self.s, "hidden", "manifests", "test.json"))
        want = {"300W/" + p for it in tr["items"] + va["items"] if it["root"] == "300w" for p in (it["path"], it["pts"])}
        want |= {"300VW/" + p for it in tr["items"] + va["items"] if it["root"] == "300vw" for p in (it["path"], it["pts"])}
        train_root = os.path.join(self.s, "data", "train")
        self.assertEqual(self.files(train_root), want)
        # No test bytes and no test video anywhere in it.
        test_hashes = {it["sha256"] for it in te["items"]}
        for f in self.files(train_root):
            if not f.endswith(".pts"):
                self.assertNotIn(splits.sha256(os.path.join(train_root, f)), test_hashes, f)
        self.assertEqual(sorted(os.listdir(os.path.join(train_root, "300VW"))), rec["train_videos"])
        self.assertFalse({"114", "203", "410"} & set(os.listdir(os.path.join(train_root, "300VW"))))
        # Hard links: the same inode as the source.
        it = tr["items"][0]
        src = os.path.join(self.w if it["root"] == "300w" else self.vw, it["path"])
        dst = os.path.join(train_root, "300W" if it["root"] == "300w" else "300VW", it["path"])
        self.assertEqual(os.stat(src).st_ino, os.stat(dst).st_ino)
        self.assertFalse(os.stat(dst).st_mode & stat.S_IWUSR)
        # The manifests read the linked tree as they are.
        cfg = fx.config(self.dir, os.path.join(train_root, "300W"), os.path.join(train_root, "300VW"))
        ds = data.KeypointData(tr, cfg, train=True)
        for i in range(len(ds)):
            ds[i]
        with open(os.path.join(self.s, "data", "MANIFEST.json")) as f:
            self.assertEqual(len(json.load(f)["files"]), len(want))

    def test_the_hidden_tree(self):
        rec = self.place()
        h = os.path.join(self.s, "hidden")
        self.assertEqual(sorted(os.listdir(os.path.join(h, "manifests"))), ["final.json", "gate.json", "test.json"])
        self.assertTrue(os.path.exists(os.path.join(h, "gate", "inputs", "300w__challenging.npy")))
        self.assertTrue(os.path.exists(os.path.join(h, "gate", "labels", "300w__challenging.npz")))
        self.assertFalse(os.path.exists(os.path.join(h, "final")), "final inputs come from the frames, later")
        self.assertTrue(os.path.isdir(os.path.join(h, "scores")))
        self.assertEqual(rec["items"]["final"], rec["items"]["test"])
        gate = splits.load(os.path.join(h, "manifests", "gate.json"))
        self.assertNotIn("300w/private_indoor", {it["set"] for it in gate["items"]})
        self.assertEqual(rec["sha256"]["gate"], gate["sha256"])

    def test_refuses_to_place_twice_and_cuts_no_final_inputs(self):
        rec = self.place()
        self.assertEqual(sorted(rec["inputs"]), ["gate"])
        with self.assertRaises(FileExistsError):
            self.place()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):  # place_frames.py --final cuts it
            place.main(["--scratch", self.s, "--data-300w", self.w, "--data-300vw", self.vw, "--vw-readme", "x",
                        "--final"])


class PlaceFramesTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.w, self.vw = fx.make(self.dir)
        self.s = os.path.join(self.dir, "scratch")
        os.makedirs(self.s)
        place.place(self.s, self.w, self.vw, vw_readme=fx.readme(self.dir), val_videos=1,
                    allow_missing_videos=True, image_size=56)
        self.frames = os.path.join(self.s, "data", "300VW-frames")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def extract(self):
        import place_frames
        ms = [splits.load(os.path.join(self.s, "data", "manifests", n)) for n in ("train.json", "val.json")]
        ms.append(splits.load(os.path.join(self.s, "hidden", "manifests", "test.json")))
        from flowkpt import frames
        frames.extract(ms, self.vw, self.frames, fmt="jpg")
        return place_frames

    def test_frames_go_where_their_videos_go(self):
        place_frames = self.extract()
        rec = place_frames.place_frames(self.s, self.frames, self.w, self.vw, image_size=56)
        train_frames = os.path.join(self.s, "data", "train", "300VW-frames")
        hidden_frames = os.path.join(self.s, "hidden", "300VW-frames")
        self.assertEqual(sorted(os.listdir(train_frames)), ["001", "002", "003"])
        self.assertEqual(sorted(os.listdir(hidden_frames)), ["114", "203", "410"])
        self.assertEqual(rec["linked_frames"], {"train": 12, "hidden": 9})
        src = os.path.join(self.frames, "114", "000001.jpg")
        self.assertEqual(os.stat(src).st_ino, os.stat(os.path.join(hidden_frames, "114", "000001.jpg")).st_ino)
        self.assertTrue(os.path.exists(os.path.join(self.s, "hidden", "gate-frames", "inputs", "300vw__category1.npy")))
        # Validation crops through the agents' frames are the same pixels the gate-frames inputs hold.
        cfg = fx.config(self.dir, os.path.join(self.s, "data", "train", "300W"), os.path.join(self.s, "data", "train", "300VW"),
                        paths={"frames": train_frames}, data={"frames": True})
        va = splits.load(os.path.join(self.s, "data", "manifests", "val.json"))
        ds = data.KeypointData(va, cfg, train=False)
        for i, it in enumerate(va["items"]):
            if it["kind"] == "video_frame":
                ds[i]
        with self.assertRaises(FileExistsError):
            place_frames.place_frames(self.s, self.frames, self.w, self.vw, image_size=56)

    def test_changed_frames_are_refused(self):
        place_frames = self.extract()
        p = os.path.join(self.frames, "002", "000002.jpg")
        with open(p, "ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(splits.SplitError, "differ from FRAMES.json"):
            place_frames.place_frames(self.s, self.frames, self.w, self.vw, image_size=56)
        self.assertFalse(os.path.exists(os.path.join(self.s, "data", "train", "300VW-frames")))


def chmod_tree(root, mode=0o755):
    for dirpath, dirs, files in os.walk(root):
        os.chmod(dirpath, mode)
        for n in files:
            os.chmod(os.path.join(dirpath, n), 0o644)


class PlaceFinalTest(unittest.TestCase):
    """place_frames.py --final: final.json cut from the same jpg frames, the same way, as the gate's inputs."""

    @classmethod
    def setUpClass(cls):
        import place_frames
        from flowkpt import frames
        cls.pf = place_frames
        cls.dir = tempfile.mkdtemp()
        cls.w, cls.vw = fx.make(cls.dir)
        cls.s = os.path.join(cls.dir, "scratch")
        os.makedirs(cls.s)
        place.place(cls.s, cls.w, cls.vw, vw_readme=fx.readme(cls.dir), val_videos=1, allow_missing_videos=True,
                    image_size=56)
        cls.frames = os.path.join(cls.s, "data", "300VW-frames")
        ms = [splits.load(os.path.join(cls.s, "data", "manifests", n)) for n in ("train.json", "val.json")]
        ms.append(splits.load(os.path.join(cls.s, "hidden", "manifests", "test.json")))
        frames.extract(ms, cls.vw, cls.frames, fmt="jpg")
        place_frames.place_frames(cls.s, cls.frames, cls.w, cls.vw, image_size=56)
        cls.h = os.path.join(cls.s, "hidden")
        cls.final = splits.load(os.path.join(cls.h, "manifests", "final.json"))
        cls.gate = splits.load(os.path.join(cls.h, "manifests", "gate.json"))
        cls.counts = place_frames.set_counts(cls.final)
        cls.rec = place_frames.place_final(cls.s, cls.w, cls.vw, expected=cls.counts)

    @classmethod
    def tearDownClass(cls):
        chmod_tree(cls.dir)
        shutil.rmtree(cls.dir)

    def rows(self, d, name):
        f = testsets.set_file(name)
        with open(os.path.join(d, "inputs", f + ".keys.json")) as fh:
            keys = json.load(fh)
        crops = np.load(os.path.join(d, "inputs", f + ".npy"))
        lab = np.load(os.path.join(d, "labels", f + ".npz"))
        return {k["key"]: (k["seed"], crops[i].tobytes(), lab["orig"][i].tobytes(), lab["box"][i].tobytes(),
                           lab["image_size"].tobytes()) for i, k in enumerate(keys)}

    def test_every_gate_item_is_cut_byte_for_byte_as_the_gate_cut_it(self):
        fin, gate_dir = os.path.join(self.h, "final-frames"), os.path.join(self.h, "gate-frames")
        final_keys = {it["key"] for it in self.final["items"]}
        self.assertTrue({it["key"] for it in self.gate["items"]} <= final_keys)
        self.assertLess(len(self.gate["items"]), len(self.final["items"]), "the fixture's final is larger than its gate")
        checked = 0
        for name in sorted({it["set"] for it in self.gate["items"]}):
            g, f = self.rows(gate_dir, name), self.rows(fin, name)
            for key, row in g.items():
                self.assertEqual(f[key], row, f"{name} {key}")
                checked += 1
        self.assertEqual(checked, len(self.gate["items"]))
        self.assertEqual(sum(self.rec["gate_items_identical"].values()), len(self.gate["items"]))
        self.assertEqual(self.rec["sets"], self.counts)
        self.assertEqual(self.rec["items"], len(self.final["items"]))
        self.assertIn("300w/private_indoor", self.rec["sets"])

    def test_the_300vw_crops_come_from_the_jpg_frames_not_the_video(self):
        fin = os.path.join(self.h, "final-frames")
        m = {"format": self.final["format"], "items": [it for it in self.final["items"] if it["kind"] == "video_frame"]}
        jpg, video = os.path.join(self.dir, "jpg"), os.path.join(self.dir, "video")
        testsets.build_inputs(m, self.w, self.vw, os.path.join(jpg, "inputs"), os.path.join(jpg, "labels"),
                              frames=os.path.join(self.h, "300VW-frames"), image_size=56)
        testsets.build_inputs(m, self.w, self.vw, os.path.join(video, "inputs"), os.path.join(video, "labels"),
                              image_size=56)
        differs = False
        for name in sorted({it["set"] for it in m["items"]}):
            placed, from_jpg, from_video = (self.rows(d, name) for d in (fin, jpg, video))
            self.assertEqual(placed, from_jpg)
            differs |= placed != from_video
        self.assertTrue(differs, "jpg compression changes the pixels, so a cut from the video would differ")

    def test_the_counts_are_the_nodes_and_anything_else_is_refused_before_cutting(self):
        c = self.pf.FINAL_COUNTS
        self.assertEqual(sum(c.values()), 122237)
        self.assertEqual(sum(v for k, v in c.items() if k.startswith("300w/")), 959)
        self.assertEqual((c["300vw/category1"], c["300vw/category2"], c["300vw/category3"]), (62135, 32805, 26338))
        self.assertEqual((c["300w/common"], c["300w/challenging"], c["300w/private_indoor"], c["300w/private_outdoor"]),
                         (224, 135, 300, 300))
        with self.assertRaisesRegex(splits.SplitError, "items per set"):
            self.pf.check_final_manifest(self.final, self.gate, c)
        changed = dict(self.gate, items=[dict(self.gate["items"][0], frame=99)] + self.gate["items"][1:])
        with self.assertRaisesRegex(splits.SplitError, "not in final.json as they are"):
            self.pf.check_final_manifest(self.final, changed, self.counts)

    def test_a_changed_byte_seed_or_label_is_refused(self):
        fin = os.path.join(self.dir, "copy")
        shutil.copytree(os.path.join(self.h, "final-frames"), fin)
        chmod_tree(fin)
        gate_dir = os.path.join(self.h, "gate-frames")
        self.assertEqual(self.pf.compare_with_gate(fin, gate_dir), self.rec["gate_items_identical"])
        name = "300vw/category1" if "300vw/category1" in self.rec["gate_items_identical"] else sorted(self.rec["sets"])[0]
        f = testsets.set_file(name)
        with open(os.path.join(gate_dir, "inputs", f + ".keys.json")) as fh:
            gkey = json.load(fh)[0]["key"]
        with open(os.path.join(fin, "inputs", f + ".keys.json")) as fh:
            keys = json.load(fh)
        i = next(j for j, k in enumerate(keys) if k["key"] == gkey)
        crops = np.load(os.path.join(fin, "inputs", f + ".npy"))
        crops[i, 0, 0, 0] ^= 1
        np.save(os.path.join(fin, "inputs", f + ".npy"), crops)
        with self.assertRaisesRegex(splits.SplitError, "crop differs"):
            self.pf.compare_with_gate(fin, gate_dir)
        crops[i, 0, 0, 0] ^= 1
        np.save(os.path.join(fin, "inputs", f + ".npy"), crops)
        keys[i] = dict(keys[i], seed=keys[i]["seed"] + 1)
        splits.write_json(os.path.join(fin, "inputs", f + ".keys.json"), keys)
        with self.assertRaisesRegex(splits.SplitError, "seed differs"):
            self.pf.compare_with_gate(fin, gate_dir)
        keys[i] = dict(keys[i], seed=keys[i]["seed"] - 1)
        splits.write_json(os.path.join(fin, "inputs", f + ".keys.json"), keys)
        lab = dict(np.load(os.path.join(fin, "labels", f + ".npz")))
        lab["orig"][i, 0, 0] += 1e-9
        np.savez(os.path.join(fin, "labels", f + ".npz"), **lab)
        with self.assertRaisesRegex(splits.SplitError, "orig differ"):
            self.pf.compare_with_gate(fin, gate_dir)

    def test_never_over_a_cut_and_the_cli(self):
        with self.assertRaises(FileExistsError):
            self.pf.place_final(self.s, self.w, self.vw, expected=self.counts)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.pf.main(["--scratch", self.s, "--final", "--frames", self.frames, "--data-300w", self.w,
                              "--data-300vw", self.vw])
            with self.assertRaises(SystemExit):
                self.pf.main(["--scratch", self.s, "--data-300w", self.w, "--data-300vw", self.vw])
            self.assertEqual(self.pf.main(["--scratch", self.s, "--final", "--data-300w", self.w,
                                           "--data-300vw", self.vw]), 1)

    def test_refused_counts_leave_nothing_behind(self):
        s = os.path.join(self.dir, "s2")
        os.makedirs(os.path.join(s, "hidden"))
        for d in ("manifests", "gate-frames", "300VW-frames"):
            shutil.copytree(os.path.join(self.h, d), os.path.join(s, "hidden", d))
        with self.assertRaisesRegex(splits.SplitError, "items per set"):
            self.pf.place_final(s, self.w, self.vw)
        self.assertFalse(os.path.exists(os.path.join(s, "hidden", "final-frames")))
        self.assertFalse(os.path.exists(os.path.join(s, "hidden", "final-frames.tmp")))
        self.assertFalse(os.path.exists(os.path.join(s, "hidden", "PLACE-FINAL.json")))


if __name__ == "__main__":
    unittest.main()
