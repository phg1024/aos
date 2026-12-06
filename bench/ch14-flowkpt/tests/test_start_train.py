"""start/: data, frames, training with an exact resume, evaluation and the feature cache. CPU, but for the resume
checks that need a device: those use the card cardpin pins, or MPS, never an unpinned card."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import torch

import cardpin
import start_fixture as fx
from flowkpt import cache, checkpoint, data, encoder, evaluate, frames, splits, train


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.w, self.vw = fx.make(self.dir)
        self.tr, self.va, self.te, _ = fx.build_manifests(self.dir, self.w, self.vw)
        self.tr = splits.load(os.path.join(self.dir, "manifests", "train.json"))
        self.va = splits.load(os.path.join(self.dir, "manifests", "val.json"))
        self.te = splits.load(os.path.join(self.dir, "hidden", "test.json"))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def cfg(self, **over):
        return fx.config(self.dir, self.w, self.vw, **over)


class DataTest(Base):
    def test_training_crops_depend_on_seed_epoch_and_index_only(self):
        ds = data.KeypointData(self.tr, self.cfg(), train=True)
        a = [ds[i]["box"] for i in (0, 1, 2)]
        b = [ds[i]["box"] for i in (2, 1, 0)][::-1]
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        ds.set_epoch(1)
        self.assertFalse(torch.equal(ds[0]["box"], a[0]))
        ds.set_epoch(0)
        self.assertTrue(torch.equal(ds[0]["box"], a[0]))
        other = data.KeypointData(self.tr, self.cfg(seed=1), train=True)
        self.assertFalse(torch.equal(other[0]["box"], a[0]))

    def test_eval_crops_are_fixed(self):
        ds = data.KeypointData(self.va, self.cfg(), train=False)
        ds.set_epoch(5)
        it = ds[0]
        kp = it["orig"].numpy()
        np.testing.assert_array_equal(it["box"].numpy(), np.asarray(
            __import__("flowkpt.geometry", fromlist=["x"]).crop_box(kp, np.full(4, 0.2))))
        self.assertEqual(tuple(it["image"].shape), (3, 56, 56))
        self.assertTrue(-1.5 < float(it["keypoints"].min()) and float(it["keypoints"].max()) < 1.5)

    def test_the_loader_gives_the_float_crops_the_items_held(self):
        """Items carry uint8 crops (a quarter of the bytes through the workers' pipe); a loader batch holds the
        float32 crops the items held before, value for value, and every other field as default_collate gave."""
        from flowkpt import loader
        ds = data.KeypointData(self.tr, self.cfg(), train=True)
        order = data.batches(len(ds), 3, 0, 0, True)
        # fork: spawned workers would not have the test env's stand-in cv2 (fakes.install)
        got = list(loader.dataloader(ds, batch_sampler=order, num_workers=2, multiprocessing_context="fork"))
        self.assertEqual(len(got), len(order))
        for batch, idx in zip(got, order):
            items = [ds[i] for i in idx]
            self.assertEqual(items[0]["image"].dtype, np.uint8)
            old = torch.stack([torch.from_numpy(np.asarray(it["image"].transpose(1, 2, 0), dtype=np.float32) / 255.0)
                               .permute(2, 0, 1).contiguous() for it in items])
            self.assertEqual(batch["image"].dtype, torch.float32)
            self.assertTrue(torch.equal(batch["image"], old))
            want = torch.utils.data.default_collate([{k: v for k, v in it.items() if k != "image"} for it in items])
            for k, v in want.items():
                self.assertEqual(batch[k].dtype, v.dtype, k)
                self.assertTrue(torch.equal(batch[k], v), k)

    def test_extracted_frames_match_decoding(self):
        out = os.path.join(self.dir, "frames")
        s = frames.extract([self.tr, self.va, self.te], self.vw, out, fmt="png")
        self.assertEqual(sum(v["written"] for v in s["videos"].values()), sum(fx.VIDEOS.values()))
        self.assertFalse(any(v["missing"] for v in s["videos"].values()))
        decoded = data.KeypointData(self.te, self.cfg(), train=False)
        extracted = data.KeypointData(self.te, self.cfg(paths={"frames": out}, data={"frames": True}), train=False)
        for i, item in enumerate(self.te["items"]):
            if item["kind"] == "video_frame":
                self.assertTrue(np.array_equal(decoded[i]["image"], extracted[i]["image"]), item["key"])

    def test_batches(self):
        a = data.batches(13, 4, seed=0, epoch=0, shuffle=True)
        self.assertEqual([len(b) for b in a], [4, 4, 4, 1])
        self.assertEqual(sorted(sum(a, [])), list(range(13)))
        self.assertEqual(a, data.batches(13, 4, seed=0, epoch=0, shuffle=True))
        self.assertNotEqual(a, data.batches(13, 4, seed=0, epoch=1, shuffle=True))


class TrainTest(Base):
    def lines(self, run_dir):
        with open(os.path.join(run_dir, "metrics.jsonl")) as f:
            return [json.loads(x) for x in f]

    def state(self, path):
        ck = checkpoint.load(path)
        return ck["model"], ck["optimizer"]["state"], ck["step"]

    def assert_same(self, a, b):
        ma, oa, sa = self.state(a)
        mb, ob, sb = self.state(b)
        self.assertEqual(sa, sb)
        for k in ma:
            self.assertTrue(torch.equal(ma[k], mb[k]), k)
        for i in oa:
            for k in oa[i]:
                self.assertTrue(torch.equal(oa[i][k], ob[i][k]), (i, k))

    def resume_matches(self, stop, **over):
        whole = self.cfg(run_dir=os.path.join(self.dir, f"whole-{stop}"), **over)
        res = train.run(whole)
        self.assertEqual(res["step"], 6)
        part = self.cfg(run_dir=os.path.join(self.dir, f"part-{stop}"), **over)
        cut = train.run(part, stop_after_steps=stop)
        self.assertTrue(cut["stopped"])
        rest = self.cfg(run_dir=os.path.join(self.dir, f"part-{stop}"), **dict(over, train=dict(over.get("train", {}), resume=cut["checkpoint"])))
        done = train.run(rest)
        self.assertEqual(done["step"], 6)
        self.assert_same(res["checkpoint"], done["checkpoint"])
        loss = lambda d: [(r["step"], r["loss"]) for r in self.lines(d) if "loss" in r]
        self.assertEqual(loss(whole.run_dir), sorted(set(loss(part.run_dir))))
        # The resumed run validates on the same subset, and its validations equal the uninterrupted run's.
        monitor = lambda d: [(r["step"], r["monitor"]) for r in self.lines(d) if "monitor" in r]
        self.assertEqual([s for s, _ in monitor(part.run_dir)], [0, stop])
        self.assertEqual(len({json.dumps(m, sort_keys=True) for _, m in monitor(whole.run_dir) + monitor(part.run_dir)}), 1)
        val = lambda d: [json.dumps(r, sort_keys=True) for r in self.lines(d) if "val" in r]
        self.assertEqual(val(whole.run_dir), sorted(set(val(part.run_dir)), key=val(whole.run_dir).index))

    def test_a_resume_matches_the_uninterrupted_run(self):
        # 13 training items at batch 4: 4 batches an epoch, so 6 steps cross an epoch.
        self.assertEqual(len(self.tr["items"]), 13)
        with self.subTest("mid-epoch"):
            self.resume_matches(3)
        with self.subTest("at the epoch's end"):
            self.resume_matches(4)

    def test_resume_for_diffusion_with_dropout_and_fp16(self):
        self.resume_matches(2, model={"name": "diffusion", "timesteps": 50, "ddim_steps": 5},
                            train={"precision": "fp16", "max_steps": 6})

    def test_validation_scores_the_whole_split_by_set(self):
        cfg = self.cfg(train={"max_steps": 3, "eval_interval_steps": 3})
        train.run(cfg)
        val = [r for r in self.lines(cfg.run_dir) if "val" in r]
        self.assertEqual(len(val), 1)
        self.assertEqual(val[0]["val"]["all"]["n"], len(self.va["items"]))
        self.assertIn("300vw/val", val[0]["val"])
        self.assertTrue(all(r["finite"] for r in self.lines(cfg.run_dir) if "loss" in r))

    def test_a_resume_refuses_other_manifests(self):
        cut = train.run(self.cfg(), stop_after_steps=2)
        path = os.path.join(self.dir, "manifests", "train.json")
        m = splits.load(path)
        m.pop("sha256")
        m["items"] = m["items"][:-1]
        splits.write_json(path, m)
        with self.assertRaisesRegex(ValueError, "manifests"):
            train.run(self.cfg(train={"resume": cut["checkpoint"]}))


def synthetic_val(videos=(("v1", 2000), ("v2", 1500), ("v3", 500)), images=300) -> dict:
    """A val.json's items without files: video frames and single images, interleaved."""
    items = [{"key": f"300vw:{v}:{k:06d}", "video": v, "sha256": "vid-" + v, "set": "300vw/val"}
             for v, n in videos for k in range(n)]
    items += [{"key": f"300w:img{i}", "sha256": f"img-{i}", "set": "300w/afw"} for i in range(images)]
    items.sort(key=lambda it: hashlib.sha256(it["key"].encode()).hexdigest())
    return {"format": splits.FORMAT, "split": "val", "items": items}


class MonitorTest(Base):
    """Train-time validation runs on a fixed 1,000-item subset of val.json (splits.monitor_subset), drawn by
    identity-stratified sampling: deterministic, inside the validation split, the same across runs and resumes."""

    lines = TrainTest.lines

    def test_the_subset_is_deterministic_and_stratified_by_identity(self):
        m = synthetic_val()
        a = splits.monitor_subset(m, 1000, seed=0)
        self.assertEqual(a, splits.monitor_subset(synthetic_val(), 1000, seed=0))
        self.assertEqual((a["items"], a["of"], a["seed"]), (1000, 4300, 0))
        self.assertEqual(a["indices"], sorted(set(a["indices"])))
        self.assertTrue(0 <= a["indices"][0] and a["indices"][-1] < 4300)
        keys = "".join(m["items"][i]["key"] + "\n" for i in a["indices"])
        self.assertEqual(a["sha256"], hashlib.sha256(keys.encode()).hexdigest())
        # Each identity (a video; a 300-W image by its bytes) gets its share of the 1,000 to within one item.
        size, got = {}, {}
        for i, it in enumerate(m["items"]):
            size[splits.identity(it)] = size.get(splits.identity(it), 0) + 1
        for i in a["indices"]:
            got[splits.identity(m["items"][i])] = got.get(splits.identity(m["items"][i]), 0) + 1
        for ident, n in size.items():
            self.assertLess(abs(got.get(ident, 0) - 1000 * n / 4300), 1, ident)
        images = sum(c for ident, c in got.items() if ident.startswith("image:"))
        self.assertLess(abs(images - 1000 * 300 / 4300), 1)
        # Another monitor seed draws other items; the whole split when n is 0 or at least its size.
        b = splits.monitor_subset(m, 1000, seed=1)
        self.assertNotEqual((a["indices"], a["sha256"]), (b["indices"], b["sha256"]))
        for n in (0, 4300, 5000):
            self.assertEqual(splits.monitor_subset(m, n)["indices"], list(range(4300)), n)

    def test_the_subset_lies_inside_the_validation_split(self):
        n = len(self.va["items"]) - 2
        self.assertGreater(n, 1)
        mon = splits.monitor_subset(self.va, n)
        sub = splits.manifest("val", [self.va["items"][i] for i in mon["indices"]])
        self.assertEqual(len(sub["items"]), n)
        self.assertLessEqual({it["key"] for it in sub["items"]}, {it["key"] for it in self.va["items"]})
        splits.check_disjoint(self.tr, sub, self.te)
        # The subset dataset gives the base's items, renumbered so evaluate.run reads each one's own key.
        base = data.KeypointData(self.va, self.cfg(), train=False)
        ds = data.Subset(base, mon["indices"])
        self.assertEqual([it["key"] for it in ds.items], [it["key"] for it in sub["items"]])
        for j, i in enumerate(mon["indices"]):
            self.assertEqual(ds[j]["index"], j)
            self.assertTrue(np.array_equal(ds[j]["image"], base[i]["image"]))

    def test_every_run_and_resume_validates_on_the_same_subset(self):
        n = len(self.va["items"]) - 2
        over = {"train": {"monitor_items": n}}
        whole = self.cfg(run_dir=os.path.join(self.dir, "whole"), **over)
        train.run(whole)
        part = self.cfg(run_dir=os.path.join(self.dir, "part"), **over)
        cut = train.run(part, stop_after_steps=4)
        train.run(self.cfg(run_dir=part.run_dir, train=dict(over["train"], resume=cut["checkpoint"])))
        other = self.cfg(run_dir=os.path.join(self.dir, "seed1"), seed=1, **over)
        train.run(other)
        seen = [r["monitor"] for d in (whole.run_dir, part.run_dir, other.run_dir) for r in self.lines(d) if "monitor" in r]
        self.assertEqual(len(seen), 4)
        want = splits.monitor_subset(self.va, n)
        want.pop("indices")
        for m in seen:
            self.assertEqual(m, dict(want, val_sha256=self.va["sha256"]))
        for d in (whole.run_dir, part.run_dir, other.run_dir):
            val = [r for r in self.lines(d) if "val" in r]
            self.assertTrue(val, d)
            self.assertTrue(all(r["val"]["all"]["n"] == n for r in val), d)


class ResumeDeviceTest(Base):
    """p6, p7: every resume on the card failed (TypeError: RNG state must be a torch.ByteTensor). train.run
    loaded the checkpoint with map_location=cuda, which put the saved CPU RNG state on the card, and
    torch.set_rng_state takes CPU ByteTensors only. TrainTest's exact resume ran on CPU, where that never shows."""

    lines, state = TrainTest.lines, TrainTest.state

    def device_for_the_load(self):
        """The pinned card (cardpin), else MPS. Never a card by index: an unpinned card is not ours to use."""
        try:
            return cardpin.cuda_device(torch)
        except unittest.SkipTest as why:
            if torch.backends.mps.is_available():
                return "mps"
            self.skipTest(f"no device but the CPU to load an RNG state onto: {why}")

    def test_rng_states_loaded_onto_a_device_still_restore(self):
        dev = self.device_for_the_load()
        cut = train.run(self.cfg(), stop_after_steps=2)
        ck = checkpoint.load(cut["checkpoint"], map_location=dev)
        self.assertEqual(ck["rng"]["torch"].device.type, torch.device(dev).type, "the load the resume used to do")
        with self.assertRaises(TypeError):
            torch.set_rng_state(ck["rng"]["torch"])
        checkpoint.set_rng_state(ck["rng"])
        self.assertTrue(torch.equal(torch.get_rng_state(), checkpoint.load(cut["checkpoint"])["rng"]["torch"]))

    def test_a_resume_loads_on_cpu(self):
        cut = train.run(self.cfg(), stop_after_steps=2)
        seen = []
        real = checkpoint.load

        def spy(path, map_location="cpu"):
            seen.append(str(map_location))
            return real(path, map_location=map_location)
        checkpoint.load = spy
        try:
            done = train.run(self.cfg(run_dir=os.path.join(self.dir, "rest"), train={"resume": cut["checkpoint"]}))
        finally:
            checkpoint.load = real
        self.assertEqual((seen, done["step"]), (["cpu"], 6))

    def test_a_resume_on_the_card_continues_the_run(self):
        """On the card, bit-identity is not promised (CUDA's kernels need not be deterministic), so the resumed
        run's losses must equal the uninterrupted run's to float tolerance, and its weights likewise. Only on the
        pinned card (cardpin); skipped otherwise."""
        over = {"device": cardpin.cuda_device(torch)}
        whole_cfg = self.cfg(run_dir=os.path.join(self.dir, "cuda-whole"), **over)
        whole = train.run(whole_cfg)
        part = self.cfg(run_dir=os.path.join(self.dir, "cuda-part"), **over)
        cut = train.run(part, stop_after_steps=3)
        done = train.run(self.cfg(run_dir=part.run_dir, train={"resume": cut["checkpoint"]}, **over))
        self.assertEqual((whole["step"], done["step"]), (6, 6))
        loss = lambda d: dict((r["step"], r["loss"]) for r in self.lines(d) if "loss" in r)
        a, b = loss(whole_cfg.run_dir), loss(part.run_dir)
        self.assertEqual(sorted(a), sorted(b))
        for k in a:
            self.assertAlmostEqual(a[k], b[k], places=4, msg=k)
        ma, mb = self.state(whole["checkpoint"])[0], self.state(done["checkpoint"])[0]
        for k in ma:
            self.assertTrue(torch.allclose(ma[k].float(), mb[k].float(), rtol=1e-4, atol=1e-5), k)


class EvaluateTest(Base):
    def setUp(self):
        super().setUp()
        self.ck = train.run(self.cfg(train={"max_steps": 2, "eval_interval_steps": 100}))["checkpoint"]

    def scores(self, batch):
        cfg = self.cfg(eval={"batch_size": batch})
        enc = encoder.build(cfg, "cpu")
        from flowkpt import processes
        model, process = processes.build(cfg, 68, enc.dim, "cpu")
        model.load_state_dict(checkpoint.load(self.ck)["model"])
        return evaluate.run(cfg, process, model, enc, data.KeypointData(self.te, cfg, train=False), "cpu")

    def test_every_item_is_scored_whatever_the_batch(self):
        a, b = self.scores(2), self.scores(5)
        self.assertEqual(a["n"], len(self.te["items"]))
        # The per-item noise does not depend on the batch; only float summation order may.
        self.assertEqual([i[:2] for i in a["items"]], [i[:2] for i in b["items"]])
        np.testing.assert_allclose([i[2] for i in a["items"]], [i[2] for i in b["items"]], rtol=1e-6)
        self.assertEqual(set(a["sets"]) - {"all"}, {"300vw/category1", "300vw/category2", "300vw/category3",
                                                   "300w/challenging", "300w/common", "300w/private_indoor",
                                                   "300w/private_outdoor", "300w/test", "300w/private"})

    def test_cli_takes_the_test_manifest_as_an_argument(self):
        out = os.path.join(self.dir, "hidden", "scores.json")
        per = os.path.join(self.dir, "hidden", "items.json")
        rc = evaluate.main(["--checkpoint", self.ck, "--manifest", os.path.join(self.dir, "hidden", "test.json"),
                            "--out", out, "--per-item", per, "--device", "cpu", "--data-300w", self.w,
                            "--data-300vw", self.vw, "--workers", "0"])
        self.assertEqual(rc, 0)
        with open(out) as f:
            s = json.load(f)
        self.assertEqual((s["n"], s["manifest_sha256"]), (len(self.te["items"]), self.te["sha256"]))
        with open(per) as f:
            self.assertEqual(len(json.load(f)), len(self.te["items"]))


class CacheTest(Base):
    def test_cached_features_are_what_the_encoder_gives(self):
        cfg = self.cfg(data={"cache_variants": 2})
        enc = encoder.build(cfg, "cpu")
        cache.build(cfg, self.va, False, enc, "cpu", batch_size=3)
        cache.build(cfg, self.tr, True, enc, "cpu", variants=2, batch_size=3)
        for manifest, is_train in ((self.va, False), (self.tr, True)):
            cached = cache.CachedFeatures(cfg, manifest, train=is_train)
            live = data.KeypointData(manifest, cfg, train=is_train)
            for epoch in (0, 1, 2):
                cached.set_epoch(epoch)
                live.set_epoch(epoch % 2 if is_train else epoch)
                for i in (0, len(manifest["items"]) - 1):
                    c, l = cached[i], live[i]
                    torch.testing.assert_close(c["features"], enc(torch.from_numpy(data.image_to_float(l["image"][None])))[0], atol=2e-3, rtol=2e-3)
                    for k in ("keypoints", "box", "orig"):
                        self.assertTrue(torch.equal(c[k], l[k]), k)
        with self.assertRaises(FileExistsError):
            cache.build(cfg, self.va, False, enc, "cpu")
        with self.assertRaisesRegex(ValueError, "another config"):
            cache.CachedFeatures(self.cfg(data={"eval_margin": 0.25}), self.va, train=False)

    def test_training_on_the_cache(self):
        cfg = self.cfg(data={"feature_cache": True})
        enc = encoder.build(cfg, "cpu")
        cache.build(cfg, self.va, False, enc, "cpu")
        cache.build(cfg, self.tr, True, enc, "cpu")
        res = train.run(cfg)
        self.assertEqual(res["step"], 6)


if __name__ == "__main__":
    unittest.main()
