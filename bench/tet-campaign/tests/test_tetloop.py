"""Tests for reference/tetloop.py. The model format, the recipe and the CLI's refusals run anywhere; the
fit, the resume, the SSIM and the scoring need torch (the tet env, CPU only).

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_tetloop.py'

The torch cases make a tiny scene: a known model on a small mesh, rendered with tetref into 16 x 16
PNGs with transforms files in the Blender layout, so that tetloop reads it through blender.py as it
reads the real scenes.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import blender  # noqa: E402
import quality  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
SIZE = 16
ANGLE = 0.6911112070083618  # NeRF synthetic's camera_angle_x


class ModelFormatTest(unittest.TestCase):
    def test_round_trip_and_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.npz"
            rng = np.random.default_rng(0)
            tetloop.save_model(path, {"density": rng.normal(size=7), "sh": rng.normal(size=(7, 4, 3))}, {"iterations": 3})
            params, meta = tetloop.load_model(path)
            density, sh = params["density"], params["sh"]
            self.assertEqual((density.dtype, sh.dtype, density.shape, sh.shape),
                             (np.float32, np.float32, (7,), (7, 4, 3)))
            self.assertEqual((meta["format"], meta["iterations"], meta["color"]), (tetloop.MODEL_FORMAT, 3, "tet"))
            for key, shape in (("corner_sh", (7, 4, 4, 3)), ("vertex_sh", (11, 4, 3))):
                tetloop.save_model(Path(d) / f"{key}.npz", {"density": np.zeros(7), key: np.zeros(shape)}, {})
                back, m = tetloop.load_model(Path(d) / f"{key}.npz")
                self.assertEqual((sorted(back), back[key].shape), (sorted(["density", key]), shape))
            with self.assertRaises(ValueError):
                tetloop.save_model(Path(d) / "bad.npz", {"density": np.zeros(7), "sh": np.zeros((6, 4, 3))}, {})
            with self.assertRaises(ValueError):
                tetloop.save_model(Path(d) / "bad.npz", {"density": np.zeros(7), "corner_sh": np.zeros((7, 4, 3))}, {})
            with self.assertRaises(ValueError):
                tetloop.save_model(Path(d) / "bad.npz", {"density": np.zeros(7), "sh": np.zeros((7, 4, 3)),
                                                         "vertex_sh": np.zeros((9, 4, 3))}, {})
            np.savez(Path(d) / "other.npz", density=density, sh=sh, meta=np.array(json.dumps({"format": "x"})))
            with self.assertRaises(ValueError):
                tetloop.load_model(Path(d) / "other.npz")

    def test_the_vertex_density_layout(self):
        """Decision 25's reference files: vertex_log_density [V] and vertex_sh [V, 4, 3], meta density "vertex";
        load checks the arrays against the meta, and a Part 1 file (no density key in its meta) loads as tet."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rng = np.random.default_rng(1)
            tetloop.save_model(d / "v.npz", {"vertex_log_density": rng.normal(size=11),
                                             "vertex_sh": rng.normal(size=(11, 4, 3))}, {"iterations": 5})
            params, meta = tetloop.load_model(d / "v.npz")
            self.assertEqual(sorted(params), ["vertex_log_density", "vertex_sh"])
            self.assertEqual((meta["density"], meta["color"], params["vertex_log_density"].dtype),
                             ("vertex", "vertex", np.float32))
            tetloop.save_model(d / "t.npz", {"density": np.zeros(7), "sh": np.zeros((7, 4, 3))}, {})
            self.assertEqual(tetloop.load_model(d / "t.npz")[1]["density"], "tet")
            np.savez(d / "part1.npz", density=np.zeros(7, np.float32), sh=np.zeros((7, 4, 3), np.float32),
                     meta=np.array(json.dumps({"format": tetloop.MODEL_FORMAT, "color": "tet"})))
            self.assertEqual(sorted(tetloop.load_model(d / "part1.npz")[0]), ["density", "sh"])
            bad_saves = ({"vertex_log_density": np.zeros(11), "sh": np.zeros((7, 4, 3))},  # one layout only
                         {"vertex_log_density": np.zeros(11), "vertex_sh": np.zeros((10, 4, 3))},
                         {"vertex_log_density": np.zeros((11, 1)), "vertex_sh": np.zeros((11, 4, 3))},
                         {"vertex_log_density": np.zeros(11), "density": np.zeros(7), "vertex_sh": np.zeros((11, 4, 3))})
            for bad in bad_saves:
                with self.assertRaises(ValueError):
                    tetloop.save_model(d / "bad.npz", bad, {})
            fmt = tetloop.MODEL_FORMAT
            for arrays, m in (({"vertex_log_density": np.zeros(11, np.float32),
                                "vertex_sh": np.zeros((11, 4, 3), np.float32)}, {"format": fmt, "color": "vertex"}),
                              ({"density": np.zeros(7, np.float32), "sh": np.zeros((7, 4, 3), np.float32)},
                               {"format": fmt, "color": "tet", "density": "vertex"}),
                              ({"density": np.zeros(7, np.float32), "sh": np.zeros((7, 4, 3), np.float32),
                                "extra": np.zeros(3, np.float32)}, {"format": fmt, "color": "tet"})):
                np.savez(d / "mismatch.npz", **arrays, meta=np.array(json.dumps(m)))
                with self.assertRaises(ValueError):
                    tetloop.load_model(d / "mismatch.npz")

    def test_initial_params(self):
        p = tetloop.initial_params(5, tetloop.RECIPE)
        np.testing.assert_allclose(spec.softplus(p["density"]), tetloop.RECIPE["init_density"], rtol=1e-6)
        np.testing.assert_allclose(spec.sh_color(np.concatenate([p["sh0"], p["sh1"]], -2), np.array([0.0, 0.0, 1.0])), 0.5)
        for color, shape in (("tet", (5, 4, 3)), ("corner", (5, 4, 4, 3)), ("vertex", (9, 4, 3))):
            q = tetloop.initial_params(5, dict(tetloop.RECIPE, color=color), vertices=9)
            self.assertEqual(np.concatenate([q["sh0"], q["sh1"]], -2).shape, shape)
            self.assertEqual(q["density"].shape, (5,))

    def test_recipe(self):
        self.assertEqual(set(tetloop.SETTABLE), {"iterations", "lr_density", "lr_sh0", "lr_sh1", "color"})
        self.assertEqual((tetloop.RECIPE["color"], tetloop.RECIPE["iterations"]), ("tet", 2500))
        self.assertTrue(set(tetloop.SETTABLE) <= set(tetloop.RECIPE))
        self.assertEqual(tetloop.RECIPE["size"], 400)

    def test_cli_refusals(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            base = ["--scene-dir", d, "--mesh", str(Path(d) / "m.npz"), "--out", d]
            self.assertEqual(tetloop.main(base + ["--iterations", "0"]), 2)
            self.assertEqual(tetloop.main(base + ["--lr-density", "1.5"]), 2)
            # A candidate runs only the frozen layout; corner and vertex stay for the reference's sizing.
            self.assertEqual(tetloop.main(base + ["--renderer", d, "--color", "corner"]), 2)
            self.assertEqual(tetloop.main(base + ["--renderer", d, "--color", "vertex"]), 2)
            (Path(d) / "model.npz").write_bytes(b"")
            self.assertEqual(tetloop.main(base), 2)


class LoaderTest(unittest.TestCase):
    def test_a_candidate_loads_from_its_build(self):
        import build
        with tempfile.TemporaryDirectory() as d:
            cand = Path(d) / "c"
            (cand / "tetcand").mkdir(parents=True)
            (cand / "tetcand" / "__init__.py").write_text("WHERE = __file__\n")
            self.assertTrue(build.build(cand, Path(d) / "b")["passed"])
            code = (f"import sys; sys.path.insert(0, {str(CAMPAIGN / 'reference')!r}); import tetloop; "
                    f"print(tetloop.load_renderer({str(Path(d) / 'b')!r}).WHERE)")
            r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.stdout.strip(), str((Path(d) / "b" / "src" / "tetcand" / "__init__.py").resolve()),
                             r.stderr)
            with self.assertRaisesRegex(ValueError, "not a build"):
                tetloop.load_renderer(str(cand))
            for root, dirs, files in os.walk(d):
                os.chmod(root, 0o755)


def ring_camera_gl(angle: float, elevation: float = 0.45, radius: float = 4.0) -> np.ndarray:
    """An OpenGL camera-to-world at the given azimuth, looking at the origin, z up."""
    pos = radius * np.array([math.cos(elevation) * math.cos(angle), math.cos(elevation) * math.sin(angle),
                             math.sin(elevation)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return m


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class FitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import tetref
        from PIL import Image
        cls.torch, cls.tetref = torch, tetref
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.scene, cls.mesh_path = root / "toy", root / "mesh.npz"
        mesh = tetmesh.build(40, seed=0, extent=1.5)
        tetmesh.save(mesh, cls.mesh_path)
        rng = np.random.default_rng(0)
        T = len(mesh.tets)
        cls.true = {"density": torch.as_tensor(rng.normal(0.5, 1.0, T)),
                    "sh": torch.as_tensor(rng.normal(0.0, 0.5, (T, 4, 3)))}
        prepared = tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
        K = blender.intrinsics(ANGLE, SIZE, SIZE)
        for split, n, offset in (("train", 12, 0.0), ("test", 4, 0.3)):
            (cls.scene / split).mkdir(parents=True)
            frames = []
            for k in range(n):
                c2w_gl = ring_camera_gl(2 * math.pi * k / n + offset)
                w2c = np.linalg.inv(blender.opengl_to_opencv(c2w_gl))
                img = tetref.render(prepared, cls.true, {"w2c": w2c, "K": K, "width": SIZE, "height": SIZE})
                rgb = np.clip(np.rint(img.numpy() * 255), 0, 255).astype(np.uint8)
                rgba = np.concatenate([rgb, np.full((SIZE, SIZE, 1), 255, np.uint8)], axis=2)
                Image.fromarray(rgba, "RGBA").save(cls.scene / split / f"r_{k}.png")
                frames.append({"file_path": f"./{split}/r_{k}", "transform_matrix": c2w_gl.tolist()})
            (cls.scene / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))
        cls.recipe = dict(tetloop.RECIPE, size=SIZE, iterations=60, checkpoint_every=30, lr_density=0.1,
                          lr_sh0=0.05, lr_sh1=0.05)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fit(self, out, **kw):
        return tetloop.fit(self.tetref, self.scene, self.mesh_path, out, kw.pop("recipe", self.recipe), "cpu", **kw)

    def test_ssim_matches_quality(self):
        torch = self.torch
        rng = np.random.default_rng(0)
        a, b = rng.uniform(size=(20, 24, 3)), rng.uniform(size=(20, 24, 3))
        got = tetloop.ssim_torch(torch.as_tensor(a), torch.as_tensor(b)).item()
        self.assertAlmostEqual(got, quality.ssim(a, b), places=10)

    def test_fit_learns_and_writes_the_model(self):
        out = Path(self.tmp.name) / "fit"
        summary = self.fit(out)
        self.assertEqual(summary["written"], ["checkpoint-000030.pt", "model.npz"])
        params, meta = tetloop.load_model(out / "model.npz")
        density = params["density"]
        self.assertEqual(meta["iterations"], 60)
        self.assertEqual(meta["mesh_sha256"], tetmesh.load(self.mesh_path).meta["sha256"])
        before = Path(self.tmp.name) / "init"
        init = tetloop.initial_params(len(density), self.recipe)
        before.mkdir()
        tetloop.save_model(before / "model.npz", {"density": init["density"],
                                                  "sh": np.concatenate([init["sh0"], init["sh1"]], -2)}, dict(meta))
        start = tetloop.evaluate(self.tetref, self.scene, self.mesh_path, before / "model.npz", "train", "cpu")
        end = tetloop.evaluate(self.tetref, self.scene, self.mesh_path, out / "model.npz", "train", "cpu")
        self.assertGreater(end["psnr"], start["psnr"] + 3.0, (start["psnr"], end["psnr"]))
        test = tetloop.evaluate(self.tetref, self.scene, self.mesh_path, out / "model.npz", "test", "cpu")
        self.assertEqual(test["views"], 4)

    def test_resume_gives_the_same_model(self):
        straight, first = Path(self.tmp.name) / "straight", Path(self.tmp.name) / "first"
        self.fit(straight)
        self.fit(first)
        summary = self.fit(first, resume=first / "checkpoint-000030.pt")
        self.assertEqual(summary["resumed_from"], 30)
        a, b = tetloop.load_model(straight / "model.npz")[0], tetloop.load_model(first / "model.npz")[0]
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-6)

    def test_linear_color_layouts_learn(self):
        for color in ("corner", "vertex"):
            with self.subTest(color=color):
                out = Path(self.tmp.name) / f"fit-{color}"
                recipe = dict(self.recipe, color=color)
                self.fit(out, recipe=recipe)
                params, meta = tetloop.load_model(out / "model.npz")
                self.assertEqual(meta["color"], color)
                start = Path(self.tmp.name) / f"init-{color}"
                start.mkdir()
                init = tetloop.initial_params(len(params["density"]), recipe, len(tetmesh.load(self.mesh_path).vertices))
                tetloop.save_model(start / "model.npz", {"density": init["density"],
                                                         spec.COLOR_KEYS[color]: np.concatenate([init["sh0"], init["sh1"]], -2)},
                                   dict(meta))
                before = tetloop.evaluate(self.tetref, self.scene, self.mesh_path, start / "model.npz", "train", "cpu")
                after = tetloop.evaluate(self.tetref, self.scene, self.mesh_path, out / "model.npz", "train", "cpu")
                self.assertGreater(after["psnr"], before["psnr"] + 3.0, (color, before["psnr"], after["psnr"]))

    def test_render_may_not_change_the_params(self):
        import types
        torch, tetref = self.torch, self.tetref

        def tampering(mesh, params, camera):
            with torch.no_grad():
                params["density"].add_(0.0)  # the live parameter, in place
            return tetref.render(mesh, params, camera)

        cheat = types.SimpleNamespace(prepare=tetref.prepare, render=tampering, __name__="cheat")
        with self.assertRaisesRegex(tetloop.Tampered, "params modified in place by render"):
            tetloop.fit(cheat, self.scene, self.mesh_path, Path(self.tmp.name) / "cheat", self.recipe, "cpu")

    def test_checkpoints_are_whole_and_named_by_their_iteration(self):
        out = Path(self.tmp.name) / "ckpt"
        self.fit(out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["checkpoint-000030.pt", "model.npz"])  # no .tmp
        moved = out / "checkpoint-000060.pt"
        (out / "checkpoint-000030.pt").rename(moved)
        sha = tetmesh.load(self.mesh_path).meta["sha256"]
        with self.assertRaisesRegex(ValueError, "not its name's"):
            tetloop.read_checkpoint(moved, self.recipe, sha)
        moved.rename(out / "checkpoint-000030.pt")
        self.assertEqual(tetloop.read_checkpoint(out / "checkpoint-000030.pt", self.recipe, sha)["iteration"], 30)

    def test_resume_refuses_another_recipe(self):
        out = Path(self.tmp.name) / "other"
        self.fit(out)
        with self.assertRaises(ValueError):
            self.fit(out, recipe=dict(self.recipe, lr_sh1=0.01), resume=out / "checkpoint-000030.pt")


if __name__ == "__main__":
    unittest.main()
