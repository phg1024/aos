"""hidden/place.py: the agents' data tree holds training data only; the hidden tree holds the test."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import unittest

import start_fixture as fx

sys.path.insert(0, os.path.join(os.path.dirname(fx.START), "hidden"))

import place  # noqa: E402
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
        self.assertFalse(os.path.exists(os.path.join(h, "final")), "final inputs only with --final")
        self.assertTrue(os.path.isdir(os.path.join(h, "scores")))
        self.assertEqual(rec["items"]["final"], rec["items"]["test"])
        gate = splits.load(os.path.join(h, "manifests", "gate.json"))
        self.assertNotIn("300w/private_indoor", {it["set"] for it in gate["items"]})
        self.assertEqual(rec["sha256"]["gate"], gate["sha256"])

    def test_final_inputs_and_refusals(self):
        rec = self.place(final=True)
        self.assertEqual(sum(rec["inputs"]["final"].values()), rec["items"]["final"])
        with self.assertRaises(FileExistsError):
            self.place()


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


if __name__ == "__main__":
    unittest.main()
