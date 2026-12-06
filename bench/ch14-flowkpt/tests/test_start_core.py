"""start/: geometry, metrics, splits, config, models, processes, precision. CPU only."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

import start_fixture as fx
from flowkpt import config, geometry, metrics, models, precision, processes, splits

UPSTREAM = os.path.join(os.path.dirname(fx.START), "upstream", "src")


def upstream(name):
    spec = importlib.util.spec_from_file_location("upstream_" + name, os.path.join(UPSTREAM, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class GeometryTest(unittest.TestCase):
    def test_crop_and_back_is_the_identity(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            kp = rng.uniform(-50, 400, (68, 2))
            box = geometry.crop_box(kp, geometry.random_margins(rng, 0.1, 0.3))
            back = geometry.from_crop(geometry.to_crop(kp, box, 224), box, 224)
            np.testing.assert_allclose(back, kp, atol=1e-9)
            norm = geometry.normalize(geometry.to_crop(kp, box, 224), 224)
            np.testing.assert_allclose(geometry.to_crop(kp, box, 224), geometry.denormalize(norm, 224), atol=1e-9)

    def test_the_box_is_a_whole_pixel_square_holding_every_point(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            kp = rng.uniform(0, 300, (68, 2))
            box = geometry.crop_box(kp, geometry.random_margins(rng, 0.1, 0.3))
            self.assertTrue(all(float(v).is_integer() for v in box))
            c = geometry.to_crop(kp, box, 224)
            self.assertTrue((c >= 0).all() and (c <= 224).all())

    def test_a_fixed_margin_gives_the_same_box_every_time(self):
        kp = np.array([[10.0, 20.0], [110.0, 70.0]] * 34)
        b1 = geometry.crop_box(kp, geometry.fixed_margins(0.2))
        b2 = geometry.crop_box(kp.copy(), geometry.fixed_margins(0.2))
        np.testing.assert_array_equal(b1, b2)
        # width 100 + 2 * 20 = 140 > height 50 + 20 = 70, so the side is 140, centred on (60, 45).
        np.testing.assert_array_equal(b1, [-10, -25, 140])

    def test_the_image_moves_with_the_keypoints_even_off_the_edge(self):
        from PIL import Image
        img = np.zeros((100, 120, 3), np.uint8)
        img[40:44, 6:10] = 255  # a bright 4 x 4 block centred at (8, 42)
        kp = np.array([[8.0, 42.0], [60.0, 90.0]] * 34)
        box = geometry.crop_box(kp, geometry.fixed_margins(0.3))  # reaches past the left and bottom edges
        self.assertLess(box[0], 0)
        size = 224
        crop = np.asarray(geometry.crop_image(Image.fromarray(img), box, size), dtype=np.float64).sum(axis=2)
        ys, xs = np.nonzero(crop > crop.max() / 2)
        cx, cy = geometry.to_crop(kp[:1], box, size)[0]
        self.assertLess(abs(xs.mean() - cx), 1.5)
        self.assertLess(abs(ys.mean() - cy), 1.5)

    def test_read_pts(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "a.pts")
            with open(p, "w") as f:
                f.write("version: 1\nn_points: 2\n{\n1 2\n3.5 4\n}\n")
            np.testing.assert_array_equal(geometry.read_pts(p), [[1, 2], [3.5, 4]])
            with open(p, "w") as f:
                f.write("version: 1\nn_points: 3\n{\n1 2\n3.5 4\n}\n")
            with self.assertRaises(ValueError):
                geometry.read_pts(p)
        finally:
            shutil.rmtree(d)


class MetricsTest(unittest.TestCase):
    def gt(self):
        g = np.zeros((1, 68, 2))
        g[0, :, 0] = np.arange(68)
        g[0, 36] = (0, 0)
        g[0, 45] = (10, 0)  # inter-ocular 10
        return g

    def test_hand_built_nme(self):
        g = self.gt()
        self.assertAlmostEqual(metrics.nme(g + [1, 0], g)[0], 0.1)
        self.assertAlmostEqual(metrics.nme(g + [3, 4], g)[0], 0.5)
        self.assertEqual(metrics.nme(g, g)[0], 0.0)
        p = g.copy()
        p[0, 0] += (68 * 0.2, 0)  # one point 13.6 px off: mean error 0.2 px, NME 0.02
        self.assertAlmostEqual(metrics.nme(p, g)[0], 0.02)
        # NME does not change with scale.
        self.assertAlmostEqual(metrics.nme((g + [1, 0]) * 7, g * 7)[0], 0.1)

    def test_failure_rate_and_auc(self):
        s = metrics.summarize([0.0, 0.04, 0.08, 0.1])
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["nme"], 0.055)
        self.assertAlmostEqual(s["failure_rate"], 0.25)  # only 0.1 is above 0.08
        self.assertAlmostEqual(s["auc"], (1 + 0.5 + 0 + 0) / 4)

    def test_sets_and_unions(self):
        out = metrics.by_set([0.01, 0.03, 0.05, 0.2],
                             ["300w/common", "300w/common", "300w/challenging", "300vw/category1"])
        self.assertAlmostEqual(out["300w/common"]["nme"], 0.02)
        self.assertEqual(out["300w/test"]["n"], 3)
        self.assertAlmostEqual(out["300w/test"]["nme"], 0.03)
        self.assertNotIn("300w/private", out)
        self.assertEqual(out["all"]["n"], 4)

    def test_refusals(self):
        g = self.gt()
        bad = g.copy()
        bad[0, 45] = bad[0, 36]
        with self.assertRaises(ValueError):
            metrics.nme(bad, bad)
        with self.assertRaises(ValueError):
            metrics.nme(g[:, :67], g[:, :67])
        with self.assertRaises(ValueError):
            metrics.nme(g, g[:, :, :1])


class SplitsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.w, self.vw = fx.make(self.dir)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_identity_splits(self):
        tr, va, te, summary = splits.build(self.w, self.vw, val_fraction=0.2, val_videos=1, seed=0,
                                           allow_missing_videos=True)
        splits.check_disjoint(tr, va, te)
        sets = lambda m: sorted({it["set"] for it in m["items"]})
        self.assertEqual(sets(te), ["300vw/category1", "300vw/category2", "300vw/category3", "300w/challenging",
                                    "300w/common", "300w/private_indoor", "300w/private_outdoor"])
        # Whole videos: each video sits in one split.
        where = {}
        for m in (tr, va, te):
            for it in m["items"]:
                if "video" in it:
                    where.setdefault(it["video"], set()).add(m["split"])
        self.assertTrue(all(len(s) == 1 for s in where.values()), where)
        self.assertEqual({v for v, s in where.items() if s == {"test"}}, {"114", "203", "410"})
        self.assertEqual(len([v for v, s in where.items() if s == {"val"}]), 1)
        # Every frame of every video is there.
        self.assertEqual(sum(1 for m in (tr, va, te) for it in m["items"] if "video" in it), sum(fx.VIDEOS.values()))
        # The afw image copied into ibug is test data, and its afw original is dropped from training.
        self.assertEqual([d["reason"] for d in summary["dropped"]], ["same bytes as a test image"])
        self.assertTrue(summary["dropped"][0]["key"].endswith("afw/afw_0.png"))
        # 300-W validation is by image, from the training sets only.
        w_val = [it for it in va["items"] if it["root"] == "300w"]
        self.assertEqual(len(w_val), round(6 * 0.2))
        self.assertTrue(all(it["set"] in ("300w/afw", "300w/helen_train", "300w/lfpw_train") for it in w_val))
        # Hashes are disjoint across the three.
        hashes = [{it["sha256"] for it in m["items"]} for m in (tr, va, te)]
        self.assertFalse(hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])
        # The same seed gives the same manifests.
        again = splits.build(self.w, self.vw, val_fraction=0.2, val_videos=1, seed=0, allow_missing_videos=True)
        self.assertEqual((tr, va, te), again[:3])

    def test_check_disjoint_catches_shared_files_and_videos(self):
        tr, va, te, _ = splits.build(self.w, self.vw, val_videos=1, allow_missing_videos=True)
        leak = dict(tr, items=tr["items"] + [dict(te["items"][-1], split="train")])
        with self.assertRaises(splits.SplitError):
            splits.check_disjoint(leak, te)
        frame = next(it for it in te["items"] if it.get("video") == "114")
        other = dict(frame, key="300vw:114:999999", sha256="0" * 64)
        with self.assertRaises(splits.SplitError):
            splits.check_disjoint(dict(tr, items=tr["items"] + [other]), te)

    def test_refusals(self):
        os.makedirs(os.path.join(self.vw, "999", "annot"))
        open(os.path.join(self.vw, "999", "vid.avi"), "w").close()
        with self.assertRaisesRegex(splits.SplitError, "neither official list"):
            splits.build("", self.vw, allow_missing_videos=True)
        shutil.rmtree(os.path.join(self.vw, "999"))
        with self.assertRaisesRegex(splits.SplitError, "missing from the archive"):
            splits.build("", self.vw)
        odd = os.path.join(self.w, "extra")
        os.makedirs(odd)
        shutil.copy(os.path.join(self.w, fx.W_PARENT, "afw", "afw_1.png"), os.path.join(odd, "x.png"))
        shutil.copy(os.path.join(self.w, fx.W_PARENT, "afw", "afw_1.pts"), os.path.join(odd, "x.pts"))
        with self.assertRaisesRegex(splits.SplitError, "no known set"):
            splits.build(self.w, "")

    def test_the_readme_check(self):
        good = fx.readme(self.dir)
        tr, va, te, summary = splits.build(self.w, self.vw, val_videos=1, allow_missing_videos=True, vw_readme=good)
        self.assertTrue(summary["300vw_readme_checked"])
        with open(good) as f:
            text = f.read()
        self.assertEqual(splits.readme_categories(text), {k: sorted(v) for k, v in splits.VW_TEST.items()})
        swapped = os.path.join(self.dir, "swapped.txt")
        with open(swapped, "w") as f:
            f.write(text.replace("114", "TMP").replace("203", "114").replace("TMP", "203"))
        with self.assertRaisesRegex(splits.SplitError, "categories differ"):
            splits.build(self.w, self.vw, val_videos=1, allow_missing_videos=True, vw_readme=swapped)

    def test_excluded_test_frames_leave_the_test(self):
        tr, va, te, summary = splits.build(self.w, self.vw, val_videos=1, allow_missing_videos=True,
                                           vw_exclude={"114": [1, 3], "410": [2]})
        keys = {it["key"] for it in te["items"]}
        self.assertNotIn("300vw:114:000001", keys)
        self.assertNotIn("300vw:114:000003", keys)
        self.assertIn("300vw:114:000002", keys)
        self.assertNotIn("300vw:410:000002", keys)
        self.assertEqual(summary["300vw_excluded_frames"], {"114": 2, "410": 1})
        with self.assertRaisesRegex(splits.SplitError, "not test videos"):
            splits.build(self.w, self.vw, val_videos=1, allow_missing_videos=True, vw_exclude={"001": [1]})

    def test_helen_testset_is_refused(self):
        d = os.path.join(self.w, fx.W_PARENT, "helen", "testset")
        os.makedirs(d)
        src = os.path.join(self.w, fx.W_PARENT, "afw", "afw_1")
        shutil.copy(src + ".png", os.path.join(d, "h.png"))
        shutil.copy(src + ".pts", os.path.join(d, "h.pts"))
        with self.assertRaisesRegex(splits.SplitError, "no known set"):
            splits.build(self.w, "")

    def test_cli_keeps_the_test_manifest_apart(self):
        out = os.path.join(self.dir, "m")
        with self.assertRaises(SystemExit):
            splits.main(["--data-300vw", self.vw, "--out", out, "--test-out", os.path.join(out, "test.json"),
                         "--allow-missing-videos"])
        with self.assertRaises(SystemExit):  # 300-VW without the ReadMe to check the categories against
            splits.main(["--data-300vw", self.vw, "--out", out, "--test-out", os.path.join(self.dir, "t.json"),
                         "--allow-missing-videos"])
        rc = splits.main(["--data-300w", self.w, "--data-300vw", self.vw, "--out", out, "--test-out",
                          os.path.join(self.dir, "hidden", "test.json"), "--allow-missing-videos", "--val-videos", "1",
                          "--vw-readme", fx.readme(self.dir)])
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(os.listdir(out)), ["summary.json", "train.json", "val.json"])
        m = splits.load(os.path.join(self.dir, "hidden", "test.json"))
        with open(os.path.join(out, "summary.json")) as f:
            self.assertEqual(json.load(f)["sha256"]["test"], m["sha256"])
        # Paths are relative to the dataset roots: no machine path in a manifest.
        with open(os.path.join(out, "train.json")) as f:
            self.assertNotIn(self.dir, f.read())


class ConfigTest(unittest.TestCase):
    def test_unknown_keys_and_bad_values_are_refused(self):
        for d in ({"trian": {}}, {"train": {"precison": "fp16"}}, {"train": {"precision": "fp8"}},
                  {"model": {"name": "gan"}}, {"model": {"ddim_eta": -1}}, {"data": {"cache_variants": 0}},
                  {"train": {"monitor_items": -1}}):
            with self.assertRaises((ValueError, TypeError)):
                config.Config.from_dict(d, env={})

    def test_paths_come_from_the_environment_unless_set(self):
        c = config.Config.from_dict({"paths": {"data_300w": "/a"}}, env={"DATA_300W": "/b", "DATA_300VW": "/c"})
        self.assertEqual((c.paths.data_300w, c.paths.data_300vw, c.paths.dino), ("/a", "/c", "facebook/dinov2-base"))

    def test_the_hydra_yaml_matches_the_dataclasses(self):
        import yaml
        conf = os.path.join(fx.START, "conf")
        with open(os.path.join(conf, "config.yaml")) as f:
            d = yaml.safe_load(f)
        d.pop("defaults")
        d.pop("hydra")
        for group, name in (("model", "flow_matching"), ("train", "default")):
            with open(os.path.join(conf, group, name + ".yaml")) as f:
                d[group] = yaml.safe_load(f)
        c = config.Config.from_dict(d, env={})
        ref = config.Config.from_dict({}, env={})
        self.assertEqual(c.to_dict(), dict(ref.to_dict(), run_dir=""))
        with open(os.path.join(conf, "model", "diffusion.yaml")) as f:
            c = config.Config.from_dict({"model": yaml.safe_load(f)}, env={})
        self.assertEqual(c.model.name, "diffusion")

    def test_train_time_validation_is_a_1000_item_monitor_every_500_steps(self):
        """The cost default from the arm-A live smoke (CHANGES.md section 2)."""
        t = config.Config.from_dict({}, env={}).train
        self.assertEqual((t.eval_interval_steps, t.monitor_items, t.monitor_seed), (500, 1000, 0))

    def test_no_machine_paths_in_start(self):
        bad = ("/home/", "/Users/", "/mnt/", "/media/", "/data/", "/scratch")
        for dirpath, _, names in os.walk(fx.START):
            for n in names:
                if n.endswith((".py", ".yaml", ".md")):
                    with open(os.path.join(dirpath, n)) as f:
                        text = f.read().replace("<S>/", "<S>")  # the scratch placeholder in the docs is no machine path
                    for b in bad:
                        self.assertNotIn(b, text, os.path.join(dirpath, n))


class ModelsTest(unittest.TestCase):
    """The models are upstream's: same parameters, same outputs."""

    def test_models_match_upstream(self):
        up = upstream("diffusion")
        for ours, theirs, kw in ((models.DiT, up.DiT, {}), (models.DiffusionTransformer, up.DiffusionTransformer, {})):
            torch.manual_seed(3)
            a = ours(num_keypoints=68, feature_dim=32, **kw).eval()
            torch.manual_seed(3)
            b = theirs(num_keypoints=68, feature_dim=32, **kw).eval()
            sa, sb = a.state_dict(), b.state_dict()
            self.assertEqual(list(sa), list(sb))
            for k in sa:
                self.assertTrue(torch.equal(sa[k], sb[k]), k)
            x, t, f = torch.randn(2, 68, 2), torch.tensor([3, 700]), torch.randn(2, 32, 4, 4)
            self.assertTrue(torch.equal(a(x, t, f), b(x, t, f)))


class ProcessesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.dit = models.DiT(num_keypoints=68, feature_dim=32, hidden_dim=32, num_layers=1, num_heads=2).eval()
        with torch.no_grad():  # the zero init makes every output 0; give it something to say
            for p in self.dit.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        torch.manual_seed(5)
        self.dec = models.DiffusionTransformer(num_keypoints=68, feature_dim=32, hidden_dim=32, num_layers=1,
                                               num_heads=2).eval()
        self.f = torch.randn(2, 32, 4, 4)

    def test_flow_sampling_is_upstreams(self):
        up = upstream("flow_matching")
        torch.manual_seed(6)
        a = up.FlowMatchingProcess(self.dit, device="cpu").sample(self.f, (2, 68, 2), steps=5)
        torch.manual_seed(6)
        b = processes.FlowMatchingProcess(self.dit).sample(self.f, (2, 68, 2), steps=5)
        self.assertTrue(torch.equal(a, b))
        noise = torch.randn(2, 68, 2)
        c = processes.FlowMatchingProcess(self.dit).sample(self.f, (2, 68, 2), steps=5, noise=noise)
        d = processes.FlowMatchingProcess(self.dit).sample(self.f, (2, 68, 2), steps=5, noise=noise)
        self.assertTrue(torch.equal(c, d))

    def test_ddim_eta_zero_is_upstreams(self):
        up = upstream("diffusion")
        torch.manual_seed(7)
        a = up.DiffusionProcess(self.dec, timesteps=100, device="cpu").ddim_sample(self.f, (2, 68, 2), ddim_steps=10)
        torch.manual_seed(7)
        b = processes.DiffusionProcess(self.dec, timesteps=100).ddim_sample(self.f, (2, 68, 2), ddim_steps=10)
        self.assertTrue(torch.equal(a, b))

    def test_ddim_eta(self):
        p = processes.DiffusionProcess(self.dec, timesteps=100)
        # eta = 1 between adjacent steps is DDPM's posterior variance.
        for t in (1, 50, 99):
            s = p.sigma(p.alphas_cumprod[t], p.alphas_cumprod[t - 1], 1.0)
            self.assertAlmostEqual(float(s ** 2), float(p.posterior_variance[t]), places=6)
        self.assertEqual(float(p.sigma(p.alphas_cumprod[50], p.alphas_cumprod[40], 0.0)), 0.0)
        noise = torch.randn(2, 68, 2)
        run = lambda eta, seed: p.ddim_sample(self.f, (2, 68, 2), ddim_steps=10, eta=eta, noise=noise,
                                              generator=torch.Generator().manual_seed(seed))
        self.assertTrue(torch.equal(run(0.5, 1), run(0.5, 1)))
        self.assertFalse(torch.equal(run(0.5, 1), run(0.5, 2)))
        self.assertFalse(torch.equal(run(0.5, 1), run(0.0, 1)))
        self.assertTrue(torch.equal(run(0.0, 1), run(0.0, 2)), "eta = 0 draws no noise")
        with self.assertRaises(ValueError):
            run(-0.1, 1)


class PrecisionTest(unittest.TestCase):
    def test_options(self):
        self.assertIsNone(precision.scaler("cpu", "fp32"))
        self.assertIsNone(precision.scaler("cpu", "bf16"))
        self.assertIsInstance(precision.scaler("cpu", "fp16"), torch.amp.GradScaler)
        lin = torch.nn.Linear(4, 4)
        x = torch.randn(2, 4)
        with precision.autocast("cpu", "bf16"):
            self.assertEqual(lin(x).dtype, torch.bfloat16)
        with precision.autocast("cpu", "fp32"):
            self.assertEqual(lin(x).dtype, torch.float32)
        with self.assertRaises(ValueError):
            precision.autocast("cpu", "fp8")

    def test_no_hard_coded_autocast_left(self):
        for dirpath, _, names in os.walk(os.path.join(fx.START, "flowkpt")):
            for n in names:
                if n.endswith(".py") and n != "precision.py":
                    with open(os.path.join(dirpath, n)) as f:
                        self.assertNotIn("torch.autocast", f.read(), n)


if __name__ == "__main__":
    unittest.main()
