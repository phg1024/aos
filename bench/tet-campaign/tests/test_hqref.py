"""Tests for hqref/ (the high-quality sizing study): refine.py's pieces anywhere (numpy and scipy); fit.py's run,
the transfer through a re-mesh and the corner switch with torch (the tet env, CPU only); study.py's plans and
report arithmetic anywhere.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_hqref.py'
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "hqref"))

import blender  # noqa: E402
import refine  # noqa: E402
import tetmesh  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
SIZE = 16
ANGLE = 0.6911112070083618


class SelectTest(unittest.TestCase):
    def test_distinct_positive_and_in_proportion(self):
        rng = np.random.default_rng(0)
        score = np.array([0.0, 1.0, 0.0, 9.0, 0.0, 5.0])
        self.assertEqual(refine.select(score, 10, rng).tolist(), [1, 3, 5])  # only the positive ones
        self.assertEqual(len(refine.select(score, 0, rng)), 0)
        counts = np.zeros(6)
        for _ in range(3000):
            counts[refine.select(score, 1, rng)] += 1
        np.testing.assert_allclose(counts / counts.sum(), [0, 1 / 15, 0, 9 / 15, 0, 5 / 15], atol=0.03)
        with self.assertRaises(ValueError):
            refine.select(np.array([1.0, -1.0]), 1, rng)
        with self.assertRaises(ValueError):
            refine.select(np.array([1.0, np.nan]), 1, rng)


class MeshPiecesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = tetmesh.build(300, seed=1)

    def test_tet_scale_is_the_regular_edge(self):
        a = 0.7
        reg = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float64) * a / (2 * math.sqrt(2))
        np.testing.assert_allclose(refine.tet_scale(reg, np.array([[0, 1, 2, 3]])), [a], rtol=1e-12)

    def test_samples_lie_inside_their_tets(self):
        rng = np.random.default_rng(2)
        picked = rng.choice(len(self.mesh.tets), 200, replace=False)
        pts = refine.sample_in_tets(self.mesh.vertices, self.mesh.tets, picked, rng)
        lam = refine.barycentric(self.mesh.vertices, self.mesh.tets, picked, pts)
        self.assertTrue((lam > 0).all())
        np.testing.assert_allclose(lam.sum(1), 1.0)

    def test_locate_finds_the_containing_tet_from_anywhere(self):
        rng = np.random.default_rng(3)
        m = self.mesh
        picked = rng.integers(0, len(m.tets), 500)
        pts = refine.sample_in_tets(m.vertices, m.tets, picked, rng)
        found, settled = refine.locate(m.vertices, m.tets, m.neighbors, pts)
        self.assertTrue(settled.all())
        self.assertEqual(found.tolist(), picked.tolist())
        # From a far start the walk still arrives.
        far, ok = refine.locate(m.vertices, m.tets, m.neighbors, pts, start=np.zeros(len(pts), np.int64))
        self.assertTrue(ok.all())
        self.assertEqual(far.tolist(), picked.tolist())

    def test_locate_falls_back_to_the_start_off_the_mesh(self):
        m = self.mesh
        tet, ok = refine.locate(m.vertices, m.tets, m.neighbors, np.array([[9.0, 0, 0]]), start=np.array([5]))
        self.assertEqual((tet.tolist(), ok.tolist()), ([5], [False]))

    def test_prunable_keeps_corners_and_any_vertex_of_an_opaque_tet(self):
        m = self.mesh
        op = np.zeros(len(m.tets))
        op[0] = 0.5
        drop = refine.prunable(m.vertices, m.tets, op, 0.01)
        self.assertFalse(drop[:refine.CORNERS].any())
        self.assertFalse(drop[m.tets[0]].any())
        self.assertTrue(drop[refine.CORNERS:].sum() >= len(m.vertices) - refine.CORNERS - 4)
        self.assertFalse(refine.prunable(m.vertices, m.tets, np.ones(len(m.tets)), 0.01).any())

    def test_remesh_maps_unchanged_tets_to_themselves(self):
        m = self.mesh
        new, index, settled = refine.remesh(m, np.zeros((0, 3)), np.zeros(len(m.vertices), bool))
        self.assertEqual(settled, 1.0)
        key = lambda mesh: [tuple(sorted(map(tuple, mesh.vertices[t].tolist()))) for t in mesh.tets]  # noqa: E731
        old = {k: i for i, k in enumerate(key(m))}
        self.assertEqual(index.tolist(), [old[k] for k in key(new)])

    def test_pruning_a_transparent_star_changes_no_value(self):
        """A vertex whose star is all one value: after its removal every new tet's centroid lies in that star,
        so each takes that value, and every other tet keeps its own."""
        m = self.mesh
        v = refine.CORNERS + 17
        star = np.nonzero((m.tets == v).any(1))[0]
        value = np.arange(len(m.tets), dtype=np.float64)
        value[star] = -1.0
        drop = np.zeros(len(m.vertices), bool)
        drop[v] = True
        new, index, settled = refine.remesh(m, np.zeros((0, 3)), drop)
        self.assertEqual(settled, 1.0)
        self.assertEqual(len(new.vertices), len(m.vertices) - 1)
        moved = value[index]
        # Tets of the new mesh not in the old one are exactly the re-meshed star.
        old_keys = {tuple(sorted(map(tuple, m.vertices[t].tolist()))) for t in m.tets}
        fresh = np.array([tuple(sorted(map(tuple, new.vertices[t].tolist()))) not in old_keys for t in new.tets])
        self.assertTrue(fresh.any())
        self.assertTrue((moved[fresh] == -1.0).all())
        np.testing.assert_allclose(np.abs(tetmesh.signed_volumes(new.vertices, new.tets[fresh])).sum(),
                                   np.abs(tetmesh.signed_volumes(m.vertices, m.tets[star])).sum(), rtol=1e-6)
        with self.assertRaises(ValueError):
            refine.remesh(m, np.zeros((0, 3)), np.eye(1, len(m.vertices), 0, bool)[0])

    def test_added_points_split_their_tets(self):
        m = self.mesh
        rng = np.random.default_rng(4)
        picked = refine.select(np.ones(len(m.tets)), 40, rng)
        add = refine.sample_in_tets(m.vertices, m.tets, picked, rng)
        new, index, settled = refine.remesh(m, add, np.zeros(len(m.vertices), bool))
        self.assertEqual(len(new.vertices), len(m.vertices) + 40)
        self.assertGreater(settled, 0.999)
        # Volume is conserved: the cube.
        self.assertAlmostEqual(new.meta["total_volume"], m.meta["total_volume"], places=6)
        # Each new tet's centroid lies in the old tet the index names.
        lam = refine.barycentric(m.vertices, m.tets, index, refine.centroids(new.vertices, new.tets))
        self.assertTrue((lam.min(1) >= -1e-9).all())

    def test_growth_plan_says_what_bound_it(self):
        self.assertEqual(refine.growth_plan(1000, 6500, None, 1.4, 6800, 10 ** 9), {"add": 400, "g": 1.4, "reason": "growth"})
        p = refine.growth_plan(1000, 6500, 6800 / 1.2, 1.4, 6800, 10 ** 9)
        self.assertEqual((p["add"], p["reason"]), (200, "budget"))
        p = refine.growth_plan(1000, 6500, 4792, 1.4, 4000, 10 ** 9)  # refine-corner-lego's first stage
        self.assertEqual((p["add"], p["reason"]), (0, "budget"))
        self.assertLess(p["g"], 1.0)
        p = refine.growth_plan(1000, 6552, None, 1.4, 6800, 8000)
        self.assertEqual(p["reason"], "max_tets")

    def test_match_tets(self):
        m = self.mesh
        perm = np.random.default_rng(0).permutation(len(m.tets))
        shuffled = m.tets[perm][:, [2, 0, 3, 1]]  # other order of tets and of each tet's vertices
        self.assertEqual(refine.match_tets(m.tets, shuffled).tolist(), perm.tolist())
        other = np.array([[0, 1, 2, 99999]])
        self.assertEqual(refine.match_tets(m.tets, other).tolist(), [-1])
        self.assertEqual(refine.match_tets(m.tets[:0], m.tets[:3]).tolist(), [-1, -1, -1])

    def test_heights_and_budgets(self):
        a = 0.7
        reg = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float64) * a / (2 * math.sqrt(2))
        np.testing.assert_allclose(refine.tet_heights(reg, np.array([[0, 1, 2, 3]])), [[a * math.sqrt(2 / 3)] * 4])
        m = self.mesh
        b = refine.vertex_budgets(m.vertices, m.tets, 0.3)
        h = refine.tet_heights(m.vertices, m.tets).min(1)
        v = refine.CORNERS + 3
        np.testing.assert_allclose(b[v], 0.3 * h[(m.tets == v).any(1)].min())
        self.assertTrue((b > 0).all())

    def test_growth_points(self):
        self.assertEqual(refine.growth_points(1000, 6500, None, 1.4, 6800, 10 ** 9), 400)
        self.assertEqual(refine.growth_points(1000, 6500, 6800 / 1.2, 1.4, 6800, 10 ** 9), 200)
        self.assertEqual(refine.growth_points(1000, 6500, 9000, 1.4, 6800, 10 ** 9), 0)  # over budget: none
        # max_tets: 6.5 tets a point allows about 1231 points under 8000 tets, so 223 more.
        self.assertEqual(refine.growth_points(1000, 6552, None, 1.4, 6800, 8000), 8000 * 1008 // 6552 - 1008)


def ring_camera_gl(angle: float, elevation: float = 0.45, radius: float = 4.0) -> np.ndarray:
    pos = radius * np.array([math.cos(elevation) * math.cos(angle), math.cos(elevation) * math.sin(angle),
                             math.sin(elevation)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return m


def write_ball_scene(root: Path, train: int = 16, test: int = 4) -> Path:
    """A coloured ball of radius 0.6 on white, rendered by tetref from a fine uniform mesh, with alpha (its
    opacity, from a render with black colours) so that hull.py carves it."""
    import torch
    import tetref
    from PIL import Image
    from tetref import spec
    mesh = tetmesh.build(3000, seed=7)
    c = refine.centroids(mesh.vertices, mesh.tets)
    T = len(mesh.tets)
    inside = np.linalg.norm(c, axis=1) < 0.6
    sh = np.zeros((T, 4, 3))
    sh[:, 0, :] = (np.clip(0.5 + 0.4 * np.sign(c), 0, 1) - 0.5) / spec.SH_C0
    model = {"density": torch.as_tensor(np.where(inside, 6.0, -12.0)), "sh": torch.as_tensor(sh)}
    black = {"density": model["density"], "sh": torch.as_tensor(np.tile([[-0.5 / spec.SH_C0], [0], [0], [0]], (T, 1, 3)))}
    prepared = tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
    K = blender.intrinsics(ANGLE, SIZE, SIZE)
    scene = root / "ball"
    for split, n, offset in (("train", train, 0.0), ("test", test, 0.3)):
        (scene / split).mkdir(parents=True)
        frames = []
        for k in range(n):
            c2w_gl = ring_camera_gl(2 * math.pi * k / n + offset, elevation=0.3 + 0.3 * (k % 3))
            cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(c2w_gl)), "K": K, "width": SIZE, "height": SIZE}
            rgb = tetref.render(prepared, model, cam).numpy()
            alpha = 1.0 - tetref.render(prepared, black, cam).numpy()[..., :1]
            # Straight (not premultiplied) colour, as Blender writes it: composited on white it is the render.
            straight = np.where(alpha > 1e-3, (rgb - (1 - alpha)) / np.maximum(alpha, 1e-3), 1.0)
            rgba = np.concatenate([straight, alpha], axis=2)
            Image.fromarray(np.clip(np.rint(rgba * 255), 0, 255).astype(np.uint8), "RGBA").save(scene / split / f"r_{k}.png")
            frames.append({"file_path": f"./{split}/r_{k}", "transform_matrix": c2w_gl.tolist()})
        (scene / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))
    return scene


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class FitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fit
        cls.fitmod = fit
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.scene = write_ball_scene(cls.root)
        cls.recipe = fit.merged({"size": SIZE, "iterations": 60, "points": 400, "snapshots": [20, 40],
                                 "lr_density": 0.1, "lr_sh0": 0.05, "lr_sh1": 0.02,
                                 "refine": {"every": 20, "until": 40, "growth": 1.5, "score_views": 6},
                                 "corner_at": 50})
        cls.out = cls.root / "run"
        cls.summary = fit.run(cls.scene, cls.out, cls.recipe, "cpu")
        cls.log = json.loads((cls.out / "fit.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_run_writes_its_snapshots_and_stages(self):
        log = self.log
        self.assertTrue(log["complete"])
        self.assertFalse(log["truncated"])
        self.assertEqual([s["iteration"] for s in log["snapshots"]], [20, 40, 60])
        self.assertEqual([s["color"] for s in log["snapshots"]], ["tet", "tet", "corner"])
        self.assertEqual([(s["from"], s["to"]) for s in log["stages"]], [(0, 20), (20, 40), (40, 50), (50, 60)])
        self.assertEqual(log["corner"]["iteration"], 50)
        for s in log["snapshots"]:
            self.assertTrue((self.out / s["model"]).is_file() and (self.out / s["mesh"]).is_file())

    def test_each_remesh_grows_the_mesh_and_keeps_the_image(self):
        r = self.log["remesh"]
        self.assertEqual([x["stage"] for x in r], [1, 2])
        for x in r:
            self.assertGreater(x["added"], 0)
            self.assertEqual(x["points_after"], x["points_before"] + x["added"] - x["pruned"])
            self.assertGreater(x["located"], 0.999)
            self.assertGreater(x["check_psnr"], 25.0)  # the transfer kept train view 0
            self.assertTrue((self.out / f"added-{x['stage']}.npy").is_file())
        self.assertGreater(r[1]["tets_after"], r[0]["tets_before"])

    def test_snapshots_score_with_tetloop_and_improve(self):
        import tetloop
        import tetref
        scores = []
        for s in self.log["snapshots"]:
            scores.append(tetloop.evaluate(tetref, self.scene, self.out / s["mesh"], self.out / s["model"], "test", "cpu")["psnr"])
        params, meta = tetloop.load_model(self.out / self.log["snapshots"][-1]["model"])
        self.assertIn("corner_sh", params)
        self.assertEqual(meta["study"], self.fitmod.FORMAT)
        self.assertGreater(scores[-1], scores[0])
        self.assertGreater(scores[-1], 15.0)  # 60 iterations at 16 px: learning, not converged

    def test_remap_identity_keeps_params_and_moments(self):
        import torch
        mesh = tetmesh.load(self.out / self.log["snapshots"][0]["mesh"])
        f = self.fitmod.Fit(self.recipe, mesh, "cpu")
        for p in f.params.values():
            p.grad = torch.randn_like(p)
        f.optimizer.step()
        before = {k: v.detach().clone() for k, v in f.params.items()}
        moments = {k: f.optimizer.state[p]["exp_avg_sq"].clone() for k, p in f.params.items()}
        f.remap(np.arange(len(mesh.tets)))
        for k, p in f.params.items():
            self.assertTrue(p.is_leaf and p.requires_grad)
            torch.testing.assert_close(p.detach(), before[k])
            torch.testing.assert_close(f.optimizer.state[p]["exp_avg_sq"], moments[k])
        T = len(mesh.tets)
        foot = np.ones(T)
        foot[:3] = 0.5
        for moments, w2, w4 in (("zero", 0.0, 0.0), ("scaled", 0.25, 0.0625), ("copy", 1.0, 1.0)):
            g = self.fitmod.Fit(self.recipe, mesh, "cpu")
            for p in g.params.values():
                p.grad = torch.randn_like(p)
            g.optimizer.step()
            m1 = {k: g.optimizer.state[p]["exp_avg"].clone() for k, p in g.params.items()}
            m2 = {k: g.optimizer.state[p]["exp_avg_sq"].clone() for k, p in g.params.items()}
            g.remap(np.arange(T), footprint=foot, moments=moments)
            for k, p in g.params.items():
                st = g.optimizer.state[p]
                torch.testing.assert_close(st["exp_avg"][:3], m1[k][:3] * w2)
                torch.testing.assert_close(st["exp_avg_sq"][:3], m2[k][:3] * w4)
                torch.testing.assert_close(st["exp_avg"][3:], m1[k][3:])  # footprint 1: kept
        f.remap(None, expand_corners=True)
        self.assertEqual(tuple(f.params["sh0"].shape), (len(mesh.tets), 4, 1, 3))
        torch.testing.assert_close(f.params["sh0"].detach()[:, 2], before["sh0"])
        self.assertEqual(tuple(f.params["density"].shape), (len(mesh.tets),))

    def test_corner_switch_keeps_the_image_close(self):
        """Corner colour at each vertex's direction against tet colour at the centroid's: close, not equal."""
        import torch
        mesh = tetmesh.load(self.out / self.log["snapshots"][1]["mesh"])
        f = self.fitmod.Fit(self.recipe, mesh, "cpu")
        with torch.no_grad():
            f.params["sh1"].normal_(0, 0.2)
        train = blender.load_split(self.scene, "train", SIZE)
        import tetloop
        cam = tetloop.camera(train, 0)
        with torch.no_grad():
            a = f.render(cam).numpy()
            f.color = "corner"
            f.remap(None, expand_corners=True)
            b = f.render(cam).numpy()
        self.assertLess(np.abs(a - b).max(), 0.1)

    def test_a_perfect_model_scores_zero(self):
        import torch
        mesh = tetmesh.load(self.out / self.log["snapshots"][0]["mesh"])
        f = self.fitmod.Fit(self.recipe, mesh, "cpu")
        train = blender.load_split(self.scene, "train", SIZE)
        import tetloop
        with torch.no_grad():
            own = torch.stack([f.render(tetloop.camera(train, i)) for i in range(3)])
        s, probe = self.fitmod.score(f, train, own, [0, 1, 2], np.zeros(len(mesh.tets)), 1.0)
        self.assertEqual(float(np.abs(probe).max()), 0.0)
        images = torch.as_tensor(train.images).float() / 255.0
        s, probe = self.fitmod.score(f, train, images, [0, 1, 2], np.zeros(len(mesh.tets)), 1.0)
        self.assertTrue((probe >= 0).all() and probe.max() > 0)
        np.testing.assert_allclose(s.mean(), 1.0)

    def test_a_time_limit_truncates_and_still_writes(self):
        out = self.root / "short"
        summary = self.fitmod.run(self.scene, out, dict(self.recipe, refine=None, corner_at=None, snapshots=[]),
                                  "cpu", seconds=0.0)
        self.assertTrue(summary["truncated"])
        log = json.loads((out / "fit.json").read_text())
        self.assertEqual((log["iterations_run"], log["snapshots"][-1]["truncated"]), (0, True))

    def test_density_demand_counts_only_a_call_for_more_density(self):
        import torch
        g = torch.tensor([0.5, -0.25, 0.0, -2.0])
        self.assertEqual(self.fitmod.density_demand(g, "more").tolist(), [0.0, 0.25, 0.0, 2.0])
        self.assertEqual(self.fitmod.density_demand(g, "abs").tolist(), [0.5, 0.25, 0.0, 2.0])
        with self.assertRaises(ValueError):
            self.fitmod.density_demand(g, "less")
        self.assertEqual(self.fitmod.merged({"refine": {}})["refine"]["grad_sign"], "more")

    def test_remesh_records_points_outside_the_hull(self):
        for x in self.log["remesh"]:
            self.assertIn("added_outside_hull", x)
            self.assertIn(x["growth_reason"], ("growth", "budget", "max_tets"))
            self.assertFalse(x["growth_blocked"])
            for name in ("transparent", "opaque"):
                q = x.get(f"outside_voxels_{name}")
                if q:
                    self.assertTrue(0 < q["p50"] <= q["p90"] <= q["p99"])
            self.assertLessEqual(x["transparent_outside_hull"], min(x["added_outside_hull"], x["added_in_transparent_tets"]))

    def test_the_torch_trainer_fits_and_crosschecks_with_tetref(self):
        out = self.root / "trainer"
        recipe = dict(self.recipe, renderer="torch", crosscheck_every=20)
        self.fitmod.run(self.scene, out, recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        self.assertEqual([c["iteration"] for c in log["crosscheck"]], [20, 40, 60])
        self.assertEqual([c["color"] for c in log["crosscheck"]], ["tet", "tet", "corner"])
        for c in log["crosscheck"]:
            self.assertGreater(c["psnr"], self.fitmod.CROSSCHECK_DB)
        lowest = min(log["crosscheck"], key=lambda c: c["psnr"])
        self.assertEqual(log["crosscheck_min"], {"iteration": lowest["iteration"], "psnr": lowest["psnr"]})
        self.assertFalse(any("cross-check" in w for w in log.get("warnings", [])))
        # The same seed, views and loss as the tetref fit, so the same remeshes to rounding.
        self.assertEqual([x["added"] for x in log["remesh"]], [x["added"] for x in self.log["remesh"]])

    def test_a_crosscheck_under_the_warning_level_warns_once(self):
        """A trainer 0.05% off tetref (about 68 dB): above CROSSCHECK_DB, under CROSSCHECK_WARN_DB; one warning, and
        the lowest cross-check in fit.json and the summary."""
        import trainer
        real = trainer.render

        def off(mesh, params, camera, background=1.0, backend="cuda"):
            return real(mesh, params, camera, background, backend) * 0.9995
        trainer.render = off
        try:
            summary = self.fitmod.run(self.scene, self.root / "warn", dict(self.recipe, renderer="torch",
                                                                           crosscheck_every=10, refine=None,
                                                                           corner_at=None), "cpu")
        finally:
            trainer.render = real
        log = json.loads((self.root / "warn" / "fit.json").read_text())
        dbs = [c["psnr"] for c in log["crosscheck"]]
        self.assertTrue(all(self.fitmod.CROSSCHECK_DB < d < self.fitmod.CROSSCHECK_WARN_DB for d in dbs), dbs)
        self.assertEqual(sum("cross-check" in w for w in log["warnings"]), 1)
        self.assertEqual(summary["crosscheck_min"]["psnr"], min(dbs))
        self.assertEqual(summary["warnings"], log["warnings"])

    def test_a_crosscheck_below_its_floor_stops_the_fit(self):
        import trainer
        real = trainer.render

        def off(mesh, params, camera, background=1.0, backend="cuda"):
            return real(mesh, params, camera, background, backend) * 0.5
        trainer.render = off
        try:
            with self.assertRaisesRegex(RuntimeError, "from tetref"):
                self.fitmod.run(self.scene, self.root / "off", dict(self.recipe, renderer="torch", crosscheck_every=5,
                                                                    refine=None, corner_at=None), "cpu")
        finally:
            trainer.render = real

    def test_holdout_tv_and_vertex_colour(self):
        import score
        out = self.root / "variants"
        recipe = dict(self.recipe, holdout=[1, 5], tv={"density": 1e-2, "color": 1e-2}, color="vertex",
                      corner_at=None, renderer="torch")
        self.fitmod.run(self.scene, out, recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        for x in log["remesh"]:
            self.assertGreater(x["check_psnr"], 25.0)  # vertex colours interpolated onto the added points
            # The density demand accumulates in the vertex layout too (Book's review of the arms patch): without it
            # refine-vertex would score by the probe alone and differ from its baseline in its rule as well.
            self.assertGreater(x["density_demand_sum"], 0.0)
        snap = log["snapshots"][-1]
        import tetloop
        params, meta = tetloop.load_model(out / snap["model"])
        mesh = tetmesh.load(out / snap["mesh"])
        self.assertEqual(params["vertex_sh"].shape, (len(mesh.vertices), 4, 3))
        sc = score.score(self.scene, out / snap["mesh"], out / snap["model"], self.root / "v.npz", train_views=None,
                         device="cpu", holdout=[1, 5])
        self.assertEqual(sc["heldout"]["names"], ["r_1", "r_5"])
        self.assertNotIn("r_1", sc["train"]["names"])
        self.assertEqual(sc["train"]["views"], 14)

    def test_premultiplied_over_white_is_blenders_image(self):
        train = blender.load_split(self.scene, "train", SIZE)
        colour, alpha = self.fitmod.premultiplied(self.scene, "train", SIZE)
        self.assertEqual(colour.shape, train.images.shape)
        self.assertEqual(alpha.shape, train.images.shape[:3] + (1,))
        self.assertTrue(((alpha >= 0) & (alpha <= 1)).all() and (alpha.min() < 0.01) and (alpha.max() > 0.99))
        white = colour + (1.0 - alpha)
        np.testing.assert_allclose(white, train.images / 255.0, rtol=0, atol=0.5 / 255 + 1e-6)

    def test_jitter_and_random_background_fit(self):
        """Each on the torch trainer: the fit completes, its view order is the plain fit's (their own generators),
        and the cross-check (centres, white) still holds. A run is the plain torch run when neither is on."""
        recipe = dict(self.recipe, renderer="torch", crosscheck_every=20, refine=None, corner_at=None,
                      snapshots=[20])
        logs = {}
        for name, over in (("plain", {}), ("jitter", {"jitter": True}), ("bg", {"background": "random"})):
            out = self.root / f"lever-{name}"
            self.fitmod.run(self.scene, out, self.fitmod.merged(dict(recipe, **over)), "cpu")
            logs[name] = json.loads((out / "fit.json").read_text())
            self.assertTrue(logs[name]["complete"], name)
            # the trainer's hits a render, per stage (Book, 2026-11-21: where ship's memory goes), and the profile
            self.assertIn("profile", logs[name]["stages"][0])
            for st in logs[name]["stages"]:
                self.assertGreater(st["hits_mean"], 0, name)
                self.assertGreaterEqual(st["hits_max"], st["hits_mean"], name)
                self.assertAlmostEqual(st["hits_max_mib"], st["hits_max"] * 12 / 2 ** 20)
            for c in logs[name]["crosscheck"]:
                self.assertGreater(c["psnr"], self.fitmod.CROSSCHECK_DB, name)
        import tetloop
        models = {n: tetloop.load_model(self.root / f"lever-{n}" / logs[n]["snapshots"][-1]["model"])[0]
                  for n in logs}
        for n in ("jitter", "bg"):
            self.assertFalse(np.allclose(models[n]["density"], models["plain"]["density"]), n)
        with self.assertRaisesRegex(ValueError, "pixel centres"):
            fit = self.fitmod.Fit(dict(self.recipe, renderer="tetref"), tetmesh.build(60, seed=1), "cpu")
            fit.render(dict(tetloop.camera(blender.load_split(self.scene, "train", SIZE), 0), jitter=None))

    def test_a_nonfinite_loss_stops_the_fit_with_its_state_dumped(self):
        import nonfinite_repro
        import torch
        out = self.root / "nan"
        real = self.fitmod.Fit.render
        calls = {"n": 0}

        def render(fit, camera, params=None, fixed=False, background=1.0):
            img = real(fit, camera, params, fixed, background)
            if not fixed:
                calls["n"] += 1
                if calls["n"] == 5:
                    img = img * float("nan")
            return img
        self.fitmod.Fit.render = render
        try:
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                self.fitmod.run(self.scene, out, dict(self.recipe, renderer="torch", refine=None, corner_at=None,
                                                      snapshots=[], jitter=True), "cpu")
        finally:
            self.fitmod.Fit.render = real
        log = json.loads((out / "fit.json").read_text())
        rep = log["nonfinite"]
        self.assertEqual(rep["iteration"], 4)
        self.assertGreater(rep["loss"]["nonfinite"], 0)
        self.assertEqual(rep["params"]["density"]["nonfinite"], 0)  # caught before Adam spread it
        self.assertEqual(rep["planes_float64"]["normals"]["nonfinite"], 0)
        z = np.load(out / "nonfinite.npz")
        self.assertIn("jitter", z.files)
        self.assertEqual(int(z["iteration"]), 4)
        r = nonfinite_repro.analyse(out / "nonfinite.npz", render=True)
        self.assertEqual(r["planes_float32"]["tets"], 0)
        self.assertEqual(r["render_trainer32"]["nonfinite_pixels"], 0)  # the dumped state itself renders finite
        self.assertEqual(r["param_density"]["rows"], 0)

    def test_the_saturation_count_on_the_ball(self):
        """Each tet's weight is what it adds to the image at colour 1: the weights sum to the views' opacity, and one
        tet's colour set to 0 takes its weight off the image; saturated and clamped tets are counted by place."""
        import torch
        import saturation
        import tetloop
        import trainer
        from tetref import vectorized as tv
        snap = self.log["snapshots"][-1]
        arrays, meta = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        where = saturation.classes(self.scene, refine.centroids(mesh.vertices, mesh.tets))
        s = refine.tet_scale(mesh.vertices, mesh.tets)
        raw = np.asarray(arrays["density"], np.float32).copy()
        outside, inside = np.nonzero(where == 2)[0][:3], np.nonzero(where == 0)[0][:5]
        self.assertEqual((len(outside), len(inside)), (3, 5))
        raw[outside] = np.float32(saturation.CLAMP_SIGMA)  # floaters at the clamp
        raw[inside] = (60.0 / s[inside]).astype(np.float32)  # tau 60 in the hull
        model = self.root / "saturated.npz"
        tetloop.save_model(model, dict(arrays, density=raw), meta)
        r = saturation.analyse(self.scene, self.out / snap["mesh"], model, "test", views=2, size=SIZE)
        self.assertEqual(r["views"], 2)
        self.assertEqual(r["clamped"]["outside"]["tets"], 3)
        self.assertEqual(r["clamped"]["any"]["tets"], 3)
        self.assertGreaterEqual(r["tau_over_50"]["hull"]["tets"], 5)
        self.assertEqual(r["tau_over_50"]["any"]["tets"], sum(r["tau_over_50"][c]["tets"] for c in r["classes"]))
        self.assertAlmostEqual(r["all"]["any"]["weight_share"], 1.0, places=6)
        split = blender.load_split(self.scene, "test", SIZE, with_images=False)
        pixels = split.width * split.height * 2
        self.assertAlmostEqual(r["total_weight_px"], r["mean_opacity"] * pixels, delta=1e-3 * r["total_weight_px"])
        # one view, one tet: its weight is the image it takes away at colour 0
        tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        sigma = torch.nn.functional.softplus(torch.as_tensor(raw))
        cam = tetloop.camera(split, 0)
        w, alpha = saturation.view_weights(tm, sigma, cam, "torch")
        self.assertTrue(bool((w >= 0).all()))
        k = int(torch.argmax(w))
        origin, dirs, w2c, K = tv.camera_rays(cam, sigma.dtype, sigma.device)
        boxes = tv.screen_boxes(tm, w2c, K, SIZE, SIZE)
        rgb = torch.ones(len(sigma), 3)
        rgb[k] = 0
        img = trainer.Composite.apply(sigma, rgb, tm["normals"], tm["offsets"], tm["heights"], origin, dirs, boxes,
                                      SIZE, SIZE, 0.0, "torch")
        self.assertAlmostEqual(float(alpha.sum() - img[..., 0].sum()), float(w[k]), delta=1e-3 * float(w[k]))

    def test_the_haze_check_on_the_ball(self):
        """Planted haze outside the hull: white haze is near-white, darkens nothing and its "white" ablation changes
        nothing; dark haze is dark, darkens the background and removing it gains. The class weights and the
        transmittance add up to 1 at every pixel."""
        import torch
        import haze
        import tetloop
        import trainer
        from tetref import spec
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]  # haze takes the tet layout
        arrays, meta = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        where = haze.saturation.classes(self.scene, refine.centroids(mesh.vertices, mesh.tets))
        out_t = where == 2
        self.assertGreater(out_t.sum(), 10)
        s = refine.tet_scale(mesh.vertices, mesh.tets)
        reports = {}
        for name, colour in (("white", 1.0), ("dark", 0.0)):
            raw = np.asarray(arrays["density"], np.float32).copy()
            y = 0.5 / s[out_t]  # tau 0.5 each
            raw[out_t] = (y + np.log(-np.expm1(-y))).astype(np.float32)
            sh = np.asarray(arrays["sh"], np.float32).copy()
            sh[out_t] = 0
            sh[out_t, 0, :] = (colour - 0.5) / spec.SH_C0
            model = self.root / f"haze-{name}.npz"
            tetloop.save_model(model, dict(arrays, density=raw, sh=sh), meta)
            reports[name] = haze.analyse(self.scene, self.out / snap["mesh"], model, train_views=2,
                                         holdout=[1, 3])
        w, d = reports["white"]["heldout"], reports["dark"]["heldout"]
        self.assertEqual((w["views"], reports["white"]["train"]["views"]), (2, 2))
        self.assertGreater(w["weight_share"]["outside"], 0.01)
        self.assertAlmostEqual(w["outside_by_white_distance"]["near_white"], 1.0, places=6)
        self.assertAlmostEqual(d["outside_by_white_distance"]["dark"], 1.0, places=6)
        self.assertLess(w["outside_darkening_px"], 1e-3)
        self.assertGreater(d["outside_darkening_px"], 1.0)
        self.assertAlmostEqual(w["outside_darkening_px"] + d["weight_px"]["outside"], d["outside_darkening_px"],
                               delta=1e-3 * d["outside_darkening_px"])  # dark haze: D = H
        self.assertAlmostEqual(w["white_change"]["psnr"], 0.0, places=9)  # white haze made white: the same image
        self.assertGreater(d["zero_change"]["psnr"], 0.0)  # dark haze over a white background: removing it gains
        self.assertGreater(d["white_change"]["classes"]["outside"]["psnr"], 0.0)
        self.assertGreater(d["haze_by_pixel_class"]["outside"]["mean_D"],
                           w["haze_by_pixel_class"]["outside"]["mean_D"])
        # per pixel: outside + hull + margin weight + transmittance = 1
        split = blender.load_split(self.scene, "train", SIZE, with_images=False)
        tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        raw_t, sh_t = torch.as_tensor(raw), torch.as_tensor(sh)
        im = haze.view_images(tm, raw_t, sh_t, torch.as_tensor(where), tetloop.camera(split, 1), "torch")
        T = haze.composite(tm, torch.nn.functional.softplus(raw_t), torch.zeros(len(raw), 3), tetloop.camera(split, 1),
                           1.0, "torch")[..., 0].double().numpy()
        np.testing.assert_allclose(im["H"] + im["hull"] + im["margin"] + T, 1.0, atol=1e-4)

    def test_the_undercone_weights_on_the_ball(self):
        """undercone (Book, 2026-11-27, ship's cone): a tet's weight is its share of the image at colour 1, so the
        weights over all pixels sum to the view's opacity and over a mask to the masked opacity; the shares are
        whole; a snapshot after two re-meshes has start tets and grown ones, and the start mesh is all start."""
        import torch
        import trainer
        import undercone
        import vdensity
        import tetloop
        import placement
        from tetref import vectorized as tv
        snap = [s for s in self.log["snapshots"] if s["iteration"] == 40][0]
        arrays, meta = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        v = np.full(len(mesh.vertices), np.log(5.0), np.float32)
        v[::7] = np.log(40.0)
        model = self.root / "undercone.npz"
        vdensity.save_model(model, {vdensity.KEY: v, "sh": arrays["sh"]}, meta)
        tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        test = blender.load_split(self.scene, "test", SIZE, with_images=False)
        cam = tetloop.camera(test, 0)
        vlog = torch.as_tensor(v)
        origin, dirs, w2c, K = tv.camera_rays(cam, vlog.dtype, vlog.device)
        boxes = tv.screen_boxes(tm, w2c, K, SIZE, SIZE)
        with torch.no_grad():
            img = trainer.VertexComposite.apply(vlog, torch.ones(len(mesh.tets), 3), tm["normals"], tm["offsets"],
                                                tm["heights"], tm["tets"], origin, dirs, boxes, SIZE, SIZE, 0.0,
                                                "torch")[..., 0].double().numpy()
        mask = np.zeros((SIZE, SIZE), bool)
        mask[: SIZE // 2] = True
        both = undercone.tet_weights(tm, vlog, cam, [None, mask], "torch")
        w = both[:, 0]
        self.assertTrue((w >= 0).all())
        self.assertAlmostEqual(w.sum(), img.sum(), delta=1e-4 * img.sum())
        wm = undercone.tet_weights(tm, vlog, cam, [mask], "torch")[:, 0]
        self.assertAlmostEqual(wm.sum(), img[mask].sum(), delta=1e-4 * img.sum())
        self.assertTrue((wm <= w + 1e-6).all())
        np.testing.assert_allclose(both[:, 1], wm, rtol=1e-6, atol=1e-9)  # one mask per channel, one backward
        with self.assertRaisesRegex(ValueError, "one to three"):
            undercone.tet_weights(tm, vlog, cam, [], "torch")

        views = [Path(n).stem for n in test.names[:2]]
        r = undercone.analyse(self.scene, self.out / snap["mesh"], model, views, fitted_step=2)
        n_train = len(blender.load_split(self.scene, "train", SIZE, with_images=False).names)
        self.assertEqual(r["fitted_views"], len(range(0, n_train, 2)))
        self.assertGreater(r["outside_weight_px"], 0.0)
        for key in ("by_fitted_background_weight", "by_fitted_weight", "by_region", "by_views_from_below"):
            self.assertAlmostEqual(sum(r[key].values()), 1.0, places=9, msg=key)
        self.assertAlmostEqual(sum(r["fitted_scale"]["by_region"].values()), 1.0, places=9)
        self.assertEqual(r["start_mesh_tets"], self.log["stages"][0]["tets"])
        self.assertTrue(0 < r["start_tets"] < r["tets"])
        self.assertTrue(0.0 <= r["start_share"] <= 1.0)
        self.assertEqual(len(r["centroid_z_quantiles"]), len(undercone.QUANTILES))
        self.assertEqual(sorted(r["centroid_z_quantiles"]), r["centroid_z_quantiles"])
        self.assertAlmostEqual(r["init_log_density"], math.log(self.recipe["init_density"]))
        start = placement.build(self.scene, self.scene.name, self.recipe["points"], self.recipe["placement"])
        self.assertTrue(undercone.start_tets(start.vertices, start.tets, start.vertices).all())
        with self.assertRaisesRegex(ValueError, "no test view"):
            undercone.analyse(self.scene, self.out / snap["mesh"], model, ["r_999"])
        rule = r["visibility_rule"]
        self.assertEqual(sorted(rule), sorted(str(e) for e in undercone.RULE_EPS))
        for eps, by in rule.items():
            self.assertLessEqual(by["vertex_all"]["tets"], by["tet"]["tets"])  # all four emptied: every tet around
            self.assertLessEqual(by["vertex_all"]["tets"], by["vertex_any"]["tets"])
            for name in ("tet", "vertex_all", "vertex_any"):
                for k in ("test_object", "heldout_object", "outside"):
                    self.assertTrue(0.0 <= by[name][k] <= 1.0)
        n_test = len(test.names)
        every = undercone.analyse(self.scene, self.out / snap["mesh"], model, ["all"], fitted_step=4, view_step=3)
        self.assertEqual(every["views"], [Path(n).stem for n in test.names][::3])
        self.assertLessEqual(len(every["views"]), n_test)

    def test_the_undercone_visibility_rule(self):
        import undercone
        tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        r = undercone.visibility_rule(np.array([0.0, 5.0]), tets, 5, {"a": np.array([1.0, 3.0])}, (0.01, 5.0))
        self.assertEqual({k: (v["tets"], v["a"]) for k, v in r["0.01"].items()},
                         {"tet": (1, 0.25), "vertex_all": (0, 0.0), "vertex_any": (1, 0.25)})
        self.assertEqual({k: (v["tets"], v["a"]) for k, v in r["5.0"].items()},
                         {"tet": (2, 1.0), "vertex_all": (2, 1.0), "vertex_any": (2, 1.0)})

    def test_the_undercone_bins_and_quantiles(self):
        import undercone
        self.assertEqual(undercone.bin_of(np.array([0.0, 0.005, 0.01, 0.5, 1.0, 7.0])).tolist(), [0, 1, 2, 2, 3, 3])
        self.assertEqual(undercone.wquantiles(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 2.0]), (0.2, 0.5, 0.9)),
                         [1.0, 2.0, 3.0])
        self.assertEqual(undercone.wquantiles(np.array([1.0]), np.array([0.0])), [])

    def test_the_band_check_on_the_ball(self):
        """The band's tets darkened by 0.1 move the band's bias by 0.02 to 0.1 in every view that sees it (band pixels
        at weight 0.2 or more: the short ball fit is soft), and leave the rest of the object as it was; the fitted
        views are the nearest by angle."""
        import torch
        import band_check
        import tetloop
        import trainer
        from tetref import spec
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        arrays, meta = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        box = (4, 4, 12, 12)
        poses = blender.load_split(self.scene, "test", SIZE, with_images=False)
        tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        sigma = torch.nn.functional.softplus(torch.as_tensor(arrays["density"]))
        band = band_check.band_tets(band_check.box_weights(tm, sigma, tetloop.camera(poses, 0), box, "torch"))
        self.assertGreater(band.sum(), 0)
        sh = np.asarray(arrays["sh"], np.float32).copy()
        sh[band, 0, :] -= 0.1 / spec.SH_C0
        dark = self.root / "band-dark.npz"
        tetloop.save_model(dark, dict(arrays, sh=sh), meta)
        anchor = "test/" + Path(poses.names[0]).stem
        kw = dict(anchor=anchor, box=box, near=3, max_angle=180.0, holdout=[1, 3], band_pixel=0.2)
        a = band_check.analyse(self.scene, self.out / snap["mesh"], self.out / snap["model"], **kw)
        b = band_check.analyse(self.scene, self.out / snap["mesh"], dark, **kw)
        self.assertEqual(a["band_tets"], int(band.sum()))
        self.assertEqual((a["heldout"]["all"]["views"], a["fitted"]["all"]["views"]), (2, 3))
        fitted = [v for v in a["views"].values() if v["group"] == "fitted"]
        self.assertEqual([v["angle"] for v in fitted], sorted(v["angle"] for v in fitted))
        seen = [k for k, v in a["views"].items() if v["band_pixels"]]
        self.assertTrue(seen)
        for k in seen:
            shift = np.subtract(b["views"][k]["band_bias"], a["views"][k]["band_bias"])
            self.assertTrue(np.all(shift <= -0.02 + 1e-6) and np.all(shift >= -0.1 - 1e-6), (k, shift))
            rest = np.subtract(b["views"][k]["rest_bias"], a["views"][k]["rest_bias"])
            self.assertTrue(np.all(np.abs(rest) <= 0.1 * 0.05 + 1e-6), (k, rest))  # rest: band weight under 0.05

    def test_the_aliasing_check_on_the_ball(self):
        """k = 1 is tetref's centre render (the score's sampling); k = 2 is the mean of its four stratified offset
        renders; the report scores each factor in errsplit's classes against k = 1."""
        import torch
        import aliasing
        import tetloop
        import tetref
        import trainer
        self.assertEqual(aliasing.offsets(1), [(0.0, 0.0)])
        self.assertEqual(sorted(aliasing.offsets(2)), [(-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)])
        self.assertTrue(all(abs(c) < 0.5 for o in aliasing.offsets(4) for c in o))
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        arrays, meta = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        sigma = torch.nn.functional.softplus(torch.as_tensor(arrays["density"]))
        sh = torch.as_tensor(arrays["sh"])
        split = blender.load_split(self.scene, "test", SIZE, with_images=False)
        cam = tetloop.camera(split, 0)
        centre = aliasing.render_at(tm, sigma, sh, cam, (0.0, 0.0), "torch")
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        with torch.no_grad():
            ref = tetref.render(prepared, {k: torch.as_tensor(v) for k, v in arrays.items()}, cam).clamp(0, 1)
        torch.testing.assert_close(centre, ref, atol=2e-3, rtol=0)
        four = torch.stack([aliasing.render_at(tm, sigma, sh, cam, o, "torch").double()
                            for o in aliasing.offsets(2)]).mean(0).numpy()
        np.testing.assert_allclose(aliasing.supersampled(tm, sigma, sh, cam, 2, "torch"), four, atol=1e-12)
        self.assertGreater(np.abs(four - centre.double().numpy()).max(), 1e-4)  # the offsets do move the rays
        r = aliasing.analyse(self.scene, self.out / snap["mesh"], self.out / snap["model"], factors=(1, 2), views=3)
        self.assertEqual(len(r["views"]), 3)
        self.assertEqual(set(r["factors"]), {"1", "2"})
        self.assertEqual(r["factors"]["1"]["change"]["psnr"], 0.0)
        import errsplit
        self.assertEqual(set(r["factors"]["2"]["change"]["classes"]), set(errsplit.CLASSES))
        with self.assertRaises(ValueError):
            aliasing.analyse(self.scene, self.out / snap["mesh"], self.out / snap["model"], factors=(2,), views=1)

    def test_init_starts_from_a_snapshot_with_a_fresh_adam(self):
        """A fit with "init" starts on the snapshot's mesh, and at a vanishing rate ends on its image (log density
        loaded through sigma); init refuses refinement and the corner switch."""
        import tetloop
        import tetref
        import torch
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        init = {"mesh": str(self.out / snap["mesh"]), "model": str(self.out / snap["model"])}
        with self.assertRaises(ValueError):
            self.fitmod.merged(dict(self.recipe, init=init))  # the fixture's refine and corner_at
        recipe = self.fitmod.merged({"size": SIZE, "iterations": 4, "snapshots": [], "renderer": "torch",
                                     "jitter": True, "density_param": "log", "lr_density": 1e-12, "lr_sh0": 1e-12,
                                     "lr_sh1": 1e-12, "lr_final": 1.0, "holdout": [1, 5], "init": init})
        out = self.root / "init"
        self.fitmod.run(self.scene, out, recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        self.assertEqual(log["init"], {"model": snap["model"], "iterations": 40, "tets": snap["tets"]})
        end = log["snapshots"][-1]
        self.assertEqual(end["mesh"], snap["mesh"])
        cam = tetloop.camera(blender.load_split(self.scene, "test", SIZE, with_images=False), 0)
        mesh = tetmesh.load(self.out / snap["mesh"])
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        images = []
        for path in (self.out / snap["model"], out / end["model"]):
            arrays, _ = tetloop.load_model(path)
            with torch.no_grad():
                images.append(tetref.render(prepared, {k: torch.as_tensor(v) for k, v in arrays.items()}, cam))
        torch.testing.assert_close(images[1], images[0], atol=1e-4, rtol=0)

    def test_split_renders_feed_errsplit_and_aliasing_on_train(self):
        """score --split-renders keeps the fitted and held-out renders; errsplit --split train reads them back to the
        score's PSNR (uint8 copies: within 0.1 dB); aliasing's train subsets are the fitted and held-out views."""
        import aliasing
        import errsplit
        import score
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        kept = self.root / "split-renders"
        sc = score.score(self.scene, self.out / snap["mesh"], self.out / snap["model"], self.root / "s.npz",
                         train_views=None, device="cpu", holdout=[1, 5], split_renders=kept)
        for name, part in (("train", "train"), ("heldout", "heldout")):
            with np.load(kept / f"{name}.npz") as z:
                self.assertEqual([Path(str(n)).stem for n in z["names"]], sc[part]["names"])
            rep = errsplit.run(self.scene, [kept / f"{name}.npz"], self.root / f"es-{name}", split_name="train")
            self.assertEqual(rep["split"], "train")
            self.assertAlmostEqual(rep["renders"][f"{name}.npz"]["psnr"], sc[part]["psnr"], delta=0.1)
        with self.assertRaises(ValueError):
            errsplit.run(self.scene, [kept / "train.npz"], self.root / "es-wrong")  # train views, test split
        held = aliasing.analyse(self.scene, self.out / snap["mesh"], self.out / snap["model"], factors=(1,), views=5,
                                split_name="train", holdout=[1, 5], subset="heldout")
        self.assertEqual(held["views"], ["r_1", "r_5"])
        fitted = aliasing.analyse(self.scene, self.out / snap["mesh"], self.out / snap["model"], factors=(1,),
                                  views=3, split_name="train", holdout=[1, 5], subset="fitted")
        self.assertEqual(len(fitted["views"]), 3)
        self.assertFalse({"r_1", "r_5"} & set(fitted["views"]))

    def test_the_density_layouts_render_and_fit(self):
        """lindens: the "tet" layout is tetref's image; constant fields give one image in every layout; a segment's
        tau is the integral of exp of the linear log density; phi is continuous at 0; a short fit of each layout lowers
        its loss and scores every part."""
        import torch
        import lindens
        import tetloop
        import tetref
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        arrays, _ = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        cam = tetloop.camera(blender.load_split(self.scene, "test", SIZE, with_images=False), 0)
        p = {k: torch.as_tensor(v) for k, v in arrays.items()}
        with torch.no_grad():
            ref = tetref.render(prepared, p, cam)
            logd = torch.log(torch.nn.functional.softplus(p["density"].double())).float()
            torch.testing.assert_close(lindens.render(prepared, "tet", logd, p["sh"], cam), ref, atol=1e-5, rtol=0)
            T, V = len(mesh.tets), len(mesh.vertices)
            images = [lindens.render(prepared, layout, torch.full(shape, 1.3), p["sh"], cam)
                      for layout, shape in (("tet", (T,)), ("vertex", (V,)), ("corner", (T, 4)))]
        for img in images[1:]:
            torch.testing.assert_close(img, images[0], atol=1e-5, rtol=0)
        xs = np.linspace(0.0, 1.0, 200001)
        exact = 0.3 * np.trapezoid(np.exp(-2.0 + 5.0 * xs), xs)
        tau = lindens.segment_tau(torch.tensor([0.3]), torch.tensor([-2.0]), torch.tensor([3.0]))
        self.assertAlmostEqual(float(tau), exact, places=6)
        x = torch.tensor([-2e-4, -5e-5, 0.0, 5e-5, 2e-4], dtype=torch.float64)
        np.testing.assert_allclose(lindens.phi(x).numpy(), [np.expm1(v) / v if v else 1.0 for v in x.tolist()],
                                   rtol=1e-9)
        for layout in lindens.LAYOUTS:
            r = lindens.fit_frozen(self.scene, mesh, layout, SIZE, 30, holdout=[1, 5], jitter=True)
            self.assertLess(np.mean(r["losses"][-5:]), np.mean(r["losses"][:5]), layout)
            s = lindens.score(self.scene, r["prepared"], layout, r["logd"], r["sh"], SIZE, holdout=[1, 5])
            self.assertEqual(set(s), {"test", "train", "heldout"})
        with self.assertRaises(ValueError):
            lindens.fit_frozen(self.scene, mesh, "face", SIZE, 1)

    def test_vertex_colour_over_the_vertex_field(self):
        """density_layout vertex with colour vertex (decision 23), refined with error placement: each re-mesh keeps the
        image (the vertex colours carried and interpolated as the field is), the cross-check against vdensity's exact
        colour term holds, the snapshot holds vertex_sh [V, 4, 3] and score.py scores it."""
        import score
        import tetloop
        import vdensity
        recipe = self.fitmod.merged({
            "size": SIZE, "iterations": 60, "points": 400, "snapshots": [], "renderer": "torch", "jitter": True,
            "density_param": "log", "density_layout": "vertex", "color": "vertex", "holdout": [1, 5],
            "crosscheck_every": 20,
            "refine": {"every": 20, "until": 40, "growth": 1.5, "score_views": 6, "place": "error"}})
        out = self.root / "vertex-colour-refine"
        self.fitmod.run(self.scene, out, recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        for x in log["remesh"]:
            self.assertGreater(x["added"], 0)
            self.assertGreater(x["check_psnr"], 25.0)
        self.assertGreater(log["crosscheck_min"]["psnr"], 100.0)
        last = log["snapshots"][-1]
        arrays, meta = tetloop.load_model(out / last["model"])
        mesh = tetmesh.load(out / last["mesh"])
        self.assertEqual((meta["density"], meta["color"]), ("vertex", "vertex"))
        self.assertEqual(arrays["vertex_sh"].shape, (len(mesh.vertices), 4, 3))
        self.assertEqual(arrays[vdensity.KEY].shape, (len(mesh.vertices),))
        sc = score.score(self.scene, out / last["mesh"], out / last["model"], self.root / "vc.npz", train_views=None,
                         device="cpu", holdout=[1, 5])
        self.assertTrue(math.isfinite(sc["test"]["psnr"]))

    def test_a_cheap_colour_term_fit(self):
        """colour_term const (Book, 2026-11-26): the fit trains and cross-checks under it, the snapshot's recipe carries
        it, and score.py renders the model under it; check() refuses a cheap term outside per-vertex colour over the
        vertex field, and an unknown one."""
        import torch
        import score
        import tetloop
        import vdensity
        recipe = self.fitmod.merged({
            "size": SIZE, "iterations": 40, "points": 400, "snapshots": [], "renderer": "torch", "jitter": True,
            "density_param": "log", "density_layout": "vertex", "color": "vertex", "holdout": [1, 5],
            "crosscheck_every": 20, "colour_term": "const",
            "refine": {"every": 20, "until": 20, "growth": 1.5, "score_views": 6, "place": "error"}})
        out = self.root / "vertex-colour-const"
        self.fitmod.run(self.scene, out, recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        self.assertGreater(log["crosscheck_min"]["psnr"], 100.0)
        last = log["snapshots"][-1]
        arrays, meta = tetloop.load_model(out / last["model"])
        self.assertEqual(vdensity.colour_term(meta), "const")
        sc = score.score(self.scene, out / last["mesh"], out / last["model"], self.root / "vc-const.npz",
                         train_views=None, device="cpu", holdout=[1, 5])
        self.assertEqual(sc["colour_term"], "const")
        mesh = tetmesh.load(out / last["mesh"])
        import tetref
        import visuals
        prep = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        params = {k: torch.as_tensor(v) for k, v in arrays.items()}
        data = blender.load_split(self.scene, "test", SIZE)
        with torch.no_grad():
            img = vdensity.render(prep, params, tetloop.camera(data, 0), colour_term="const").clamp(0, 1)
        kept = np.load(self.root / "vc-const.npz")["images"][0]
        np.testing.assert_array_equal(kept, visuals.to_uint8(img.double().numpy()))
        for bad in ({"colour_term": "const"}, {"colour_term": "linear"},
                    {"colour_term": "mid", "density_layout": "vertex", "density_param": "log", "renderer": "torch"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.fitmod.check(self.fitmod.merged(dict({"size": SIZE, "iterations": 40, "snapshots": []}, **bad)))

    def test_a_guarded_fit_plans_each_remesh_under_the_ratio(self):
        """Ship r3 (Book, 2026-11-26): each re-mesh row says whether another follows it and the ratio it planned
        under; off the card no peak is read, so the ratio is 1 and the budget the guarded one."""
        base = {"size": SIZE, "iterations": 40, "points": 400, "snapshots": [], "renderer": "torch", "jitter": True,
                "density_param": "log", "density_layout": "vertex", "holdout": [1, 5], "crosscheck_every": 20,
                "refine": {"every": 10, "until": 30, "growth": 1.5, "score_views": 6, "place": "error",
                           "budget_mib": 8600}}
        out = self.root / "guarded-remesh"
        self.fitmod.run(self.scene, out, self.fitmod.merged(base), "cpu", guard_mib=9000)
        rows = json.loads((out / "fit.json").read_text())["remesh"]
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual([r["remesh_follows"] for r in rows], [True] * (len(rows) - 1) + [False])
        for r in rows:
            self.assertEqual((r["guard_mib"], r["overhead_mib"], r["remesh_ratio_used"], r["score_peak_reserved_mib"]),
                             (9000, self.fitmod.OVERHEAD_FALLBACK_MIB, 1.0, None))
            self.assertEqual(r["budget_mib"], 9000 - self.fitmod.OVERHEAD_FALLBACK_MIB - self.fitmod.GUARD_MARGIN_MIB)
            self.assertNotIn("peak_reserved_mib", r)  # the card's alone

    def test_growth_credit_makes_up_what_the_budget_held(self):
        """growth_credit (2026-11-26, drums vcol-10k): stage 0's peak (6876 reserved, the empty space re-mesh 1 then
        prunes) held re-mesh 1 to 1.105 under 7600; with the credit re-mesh 2 may take up to 1.4 * 1.4 / 1.105, still
        under budget / peak. Off by default: every arm's recipe is as it was."""
        import refine
        self.assertEqual(refine.growth_credit(1.4, []), 1.0)
        self.assertAlmostEqual(refine.growth_credit(1.4, [7600 / 6876]), 1.4 / (7600 / 6876))
        self.assertEqual(refine.growth_credit(1.4, [1.4, 1.4]), 1.0)
        self.assertEqual(refine.growth_credit(1.4, [1.0, 1.0, 1.0]), 1.4)  # at most growth: a step is at most growth^2
        held = refine.growth_plan(200000, 1337878, 6876, 1.4, 7600, 6_000_000)
        self.assertEqual(held["reason"], "budget")
        credit = refine.growth_credit(1.4, [held["g"]])
        up = refine.growth_plan(168000, 1116959, 4116, 1.4, 7600, 6_000_000, credit)
        self.assertAlmostEqual(up["g"], 1.4 * credit)
        self.assertEqual(up["reason"], "growth")
        self.assertAlmostEqual(held["g"] * up["g"], 1.4 ** 2)
        bound = refine.growth_plan(168000, 1116959, 5000, 1.4, 7600, 6_000_000, credit)  # budget / peak binds first
        self.assertEqual((bound["g"], bound["reason"]), (7600 / 5000, "budget"))
        self.assertEqual(refine.growth_plan(168000, 1116959, 4116, 1.4, 7600, 6_000_000, 0.5)["g"], 1.4)  # floor 1
        self.assertFalse(self.fitmod.merged({"size": SIZE, "iterations": 40, "snapshots": [],
                                              "refine": {"every": 10, "until": 30}})["refine"]["growth_credit"])
        with self.assertRaises(ValueError):
            self.fitmod.merged({"size": SIZE, "iterations": 40, "snapshots": [],
                                "refine": {"every": 10, "until": 30, "growth_credit": 1}})
        out = self.root / "credit-on"
        self.fitmod.run(self.scene, out, self.fitmod.merged(
            {"size": SIZE, "iterations": 40, "points": 400, "snapshots": [], "renderer": "torch", "jitter": True,
             "density_param": "log", "density_layout": "vertex", "holdout": [1, 5], "crosscheck_every": 20,
             "refine": {"every": 10, "until": 30, "growth": 1.5, "score_views": 6, "growth_credit": True}}), "cpu")
        rows = json.loads((out / "fit.json").read_text())["remesh"]
        self.assertEqual([r["growth_credit"] for r in rows], [1.0] * len(rows))  # off the card no peak holds growth

    def test_a_vcol_fit_counts_the_rows_the_colour_guard_takes(self):
        """fit.json's per-stage colour_rows_guarded (Book, 2026-11-27): 0 on a clean mesh; with a zero-sum entry row
        forced into every band of every render, the fit runs finite (the guard takes the row: no nonfinite stop) and
        the stages' counts sum to the rows forced in the training forwards (not the backward's recomputation, not
        the cross-check's); no count for a per-tet-colour fit."""
        import torch
        import trainer
        import vdensity
        base = {"size": SIZE, "iterations": 20, "points": 400, "snapshots": [], "renderer": "torch", "jitter": True,
                "density_param": "log", "density_layout": "vertex", "color": "vertex", "colour_term": "const",
                "holdout": [1, 5], "crosscheck_every": 10, "refine": {"every": 10, "until": 10, "growth": 1.5,
                                                                      "score_views": 6, "place": "error"}}
        out = self.root / "guard-count-clean"
        self.fitmod.run(self.scene, out, self.fitmod.merged(base), "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertEqual([s["colour_rows_guarded"] for s in log["stages"]], [0, 0])
        self.assertIsNone(vdensity.GUARD_COUNT)
        band = trainer._vertex_band
        forced = {"forward": 0}

        def zero_first(*args):
            lam_in, lam_out, corners, a, b, tau = band(*args)
            if len(tau):
                lam_in = lam_in.clone()
                lam_in[0] = torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=lam_in.dtype)
                if vdensity.GUARD_COUNT is not None:
                    forced["forward"] += 1
            return lam_in, lam_out, corners, a, b, tau
        trainer._vertex_band = zero_first
        try:
            out = self.root / "guard-count-forced"
            self.fitmod.run(self.scene, out, self.fitmod.merged(base), "cpu")
        finally:
            trainer._vertex_band = band
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        self.assertNotIn("nonfinite", log)
        self.assertGreaterEqual(forced["forward"], 20)  # at least one band with hits a training render
        self.assertEqual(sum(s["colour_rows_guarded"] for s in log["stages"]), forced["forward"])
        self.assertTrue(all(s["colour_rows_guarded"] > 0 for s in log["stages"]))
        self.assertIsNone(vdensity.GUARD_COUNT)
        out = self.root / "guard-count-tet"
        self.fitmod.run(self.scene, out, self.fitmod.merged(dict(base, color="tet", colour_term="exact")), "cpu")
        self.assertTrue(all("colour_rows_guarded" not in s for s in json.loads((out / "fit.json").read_text())["stages"]))

    def test_stop_at_is_the_full_runs_prefix(self):
        """stop_at (Book, 2026-11-26: the vcol arm's first 10k): the run stops there under the full run's schedule, so
        its last snapshot is the full run's snapshot at that iteration on a fixed mesh, to float32's last place, not
        a shorter fit's; with refinement, the same stages and re-meshes (a re-mesh isn't bit-reproducible run to run)."""
        import tetloop
        base = {"size": SIZE, "iterations": 40, "points": 400, "snapshots": [20], "renderer": "torch", "jitter": True,
                "density_param": "log", "density_layout": "vertex", "color": "vertex", "colour_term": "const",
                "holdout": [1, 5], "crosscheck_every": 20}
        refine = {"refine": {"every": 10, "until": 10, "growth": 1.5, "score_views": 6, "place": "error"}}
        logs, models = {}, {}
        for name, extra in (("full", {}), ("stop", {"stop_at": 20}), ("full-r", refine),
                            ("stop-r", dict(refine, stop_at=20))):
            out = self.root / f"stop-at-{name}"
            self.fitmod.run(self.scene, out, self.fitmod.merged(dict(base, **extra)), "cpu")
            logs[name] = json.loads((out / "fit.json").read_text())
            models[name] = tetloop.load_model(out / "model-000020.npz")[0]
        for f, s in (("full", "stop"), ("full-r", "stop-r")):
            full, stop = logs[f], logs[s]
            self.assertEqual([x["iteration"] for x in full["snapshots"]], [20, 40])
            self.assertEqual([x["iteration"] for x in stop["snapshots"]], [20])
            self.assertEqual((stop["iterations_run"], stop["truncated"], stop["stopped_at"]), (20, False, 20))
            self.assertIsNone(full["stopped_at"])
            self.assertFalse(stop["snapshots"][0]["truncated"])
            self.assertEqual([x["stage"] for x in stop["remesh"]], [x["stage"] for x in full["remesh"]])
            self.assertEqual(sorted(models[s]), sorted(models[f]))
        self.assertEqual(len(logs["stop-r"]["remesh"]), 1)
        self.assertEqual(logs["stop"]["snapshots"][0]["mesh"], logs["full"]["snapshots"][0]["mesh"])
        out = self.root / "stop-at-short"  # a 20-iteration fit: its rates decay over 20, so a different model
        self.fitmod.run(self.scene, out, self.fitmod.merged(dict(base, iterations=20, snapshots=[])), "cpu")
        short = tetloop.load_model(out / "model-000020.npz")[0]
        for k in models["full"]:  # float32 sums on the CPU's threads differ in the last place run to run
            np.testing.assert_allclose(models["stop"][k], models["full"][k], rtol=1e-6, atol=1e-6, err_msg=k)
            self.assertGreater(float(np.abs(short[k] - models["full"][k]).max()), 1e-3, k)
        for bad in ({"stop_at": 0}, {"stop_at": 40}, {"stop_at": 41}, {"stop_at": 20.0}, {"stop_at": True},
                    {"stop_at": 20, "renderer": "torch", "vertices": {}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.fitmod.merged(dict({"size": SIZE, "iterations": 40, "snapshots": []}, **bad))

    def test_gsplat_renders_are_scores_views_for_errsplit(self):
        """gsplat_renders (Book, 2026-11-26): score.py's test, fitted and held-out views, in its split-renders
        layout, so errsplit reads them back to the summary's PSNR (uint8 copies: within 0.1 dB). A stand-in renderer
        here; the gsplat one needs its env and a card."""
        import errsplit
        import gsplat_renders
        import score
        self.assertEqual(gsplat_renders.HOLDOUT, self.fitmod.HOLDOUT)
        self.assertEqual(gsplat_renders.split_views(16, [5, 1], 3), ([0, 2, 3], [1, 5]))
        self.assertEqual(gsplat_renders.split_views(16, [5, 1, 20], None), ([i for i in range(16) if i not in (1, 5)],
                                                                            [1, 5]))
        snap = [x for x in self.log["snapshots"] if x["color"] == "tet"][-1]
        sc = score.score(self.scene, self.out / snap["mesh"], self.out / snap["model"], self.root / "gs-s.npz",
                         train_views=3, device="cpu", holdout=[1, 5])
        rng = np.random.default_rng(3)

        def render(data, i):
            return data.images[i] / 255.0 + rng.normal(0.0, 0.03, data.images[i].shape)
        out = self.root / "gsplat-renders"
        summary = gsplat_renders.write_splits(self.scene, SIZE, out, render, [1, 5], 3)
        for name, part in (("test", "test"), ("train", "train"), ("heldout", "heldout")):
            self.assertEqual(summary[name]["names"], sc[part]["names"], name)
            with np.load(out / f"{name}.npz") as z:
                self.assertEqual([Path(str(n)).stem for n in z["names"]], sc[part]["names"])
                self.assertEqual(z["images"].dtype, np.uint8)
            rep = errsplit.run(self.scene, [out / f"{name}.npz"], self.root / f"gs-es-{name}",
                               split_name="test" if name == "test" else "train")
            self.assertAlmostEqual(rep["renders"][f"{name}.npz"]["psnr"], summary[name]["psnr"], delta=0.1)
            self.assertLess(summary[name]["psnr"], 40.0)
        with self.assertRaises(FileExistsError):
            gsplat_renders.write_splits(self.scene, SIZE, out, render, [1, 5], 3)
        self.assertEqual(gsplat_renders.main([str(self.root / "none.npz"), "--scene-dir", str(self.scene), "--out",
                                              str(out)]), 2)
        self.assertEqual(gsplat_renders.main([str(self.root / "none.npz"), "--scene-dir", str(self.scene), "--out",
                                              str(self.root / "gs-fail")]), 1)
        self.assertEqual(gsplat_renders.main([str(self.root / "none.npz"), "--scene-dir", str(self.scene), "--out",
                                              str(self.root / "gs-bad"), "--holdout", "a,b"]), 2)

    def test_shscale_scales_the_linear_terms_only(self):
        """shscale (Book, 2026-11-26: ficus's view dependence): scale 0 is degree 0 and renders as the model with its
        linear terms zeroed, scale 1 is the model; density, the DC terms and the meta are kept, for every layout, and
        score.py scores the copy."""
        import torch
        import score
        import shscale
        import tetloop
        import tetref
        import vdensity
        from tetref import spec
        cam = tetloop.camera(blender.load_split(self.scene, "test", SIZE, with_images=False), 0)
        for snap in (self.log["snapshots"][0], self.log["snapshots"][-1]):  # tet colour, then corner
            arrays, meta = tetloop.load_model(self.out / snap["model"])
            key = spec.COLOR_KEYS[spec.color_kind(arrays)]
            for scale in (0.0, 0.5, 1.0):
                path = self.root / f"shscale-{snap['iteration']}-{scale}.npz"
                self.assertEqual(shscale.main(["--model", str(self.out / snap["model"]), "--scale", str(scale),
                                               "--out", str(path)]), 0)
                got, gmeta = tetloop.load_model(path)
                np.testing.assert_array_equal(got["density"], arrays["density"])
                np.testing.assert_array_equal(got[key][..., :1, :], arrays[key][..., :1, :])
                np.testing.assert_array_equal(got[key][..., 1:, :],
                                              (arrays[key][..., 1:, :].astype(np.float64) * scale).astype(np.float32))
                self.assertEqual((gmeta["sh1_scale"], gmeta["scaled_from"]), (scale, snap["model"]))
                self.assertEqual({k: v for k, v in gmeta.items() if k not in ("sh1_scale", "scaled_from")}, meta)
            zeroed = dict(arrays, **{key: np.concatenate([arrays[key][..., :1, :],
                                                          np.zeros_like(arrays[key][..., 1:, :])], axis=-2)})
            mesh = tetmesh.load(self.out / snap["mesh"])
            prep = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
            got, _ = tetloop.load_model(self.root / f"shscale-{snap['iteration']}-0.0.npz")
            with torch.no_grad():
                a = tetref.render(prep, {k: torch.as_tensor(v) for k, v in got.items()}, cam)
                b = tetref.render(prep, {k: torch.as_tensor(v) for k, v in zeroed.items()}, cam)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        snap = self.log["snapshots"][0]
        sc = score.score(self.scene, self.out / snap["mesh"], self.root / f"shscale-{snap['iteration']}-0.0.npz",
                         self.root / "shscale-s.npz", train_views=2, device="cpu", holdout=[1, 5])
        self.assertTrue(math.isfinite(sc["test"]["psnr"]))
        V = 30
        rng = np.random.default_rng(2)
        params = {vdensity.KEY: rng.normal(0, 1, V).astype(np.float32),
                  "vertex_sh": rng.normal(0, 1, (V, 4, 3)).astype(np.float32)}
        p2, m2 = shscale.scaled(params, {"recipe": {"colour_term": "const"}, "mesh_sha256": "x"}, 0.0, "v.npz")
        shscale.write(self.root / "shscale-v.npz", p2, m2)
        got, gmeta = tetloop.load_model(self.root / "shscale-v.npz")
        self.assertEqual((gmeta["density"], gmeta["color"], vdensity.colour_term(gmeta)), ("vertex", "vertex", "const"))
        np.testing.assert_array_equal(got[vdensity.KEY], params[vdensity.KEY])
        np.testing.assert_array_equal(got["vertex_sh"][:, 0], params["vertex_sh"][:, 0])
        self.assertFalse(got["vertex_sh"][:, 1:].any())
        for bad in (-0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                shscale.scaled(params, {}, bad)
        with self.assertRaises(ValueError):
            shscale.scaled(p2, m2, 0.5)  # already a scaled copy
        self.assertEqual(shscale.main(["--model", "m", "--scale", "0", "--out", str(self.root / "shscale-v.npz")]), 2)
        self.assertEqual(shscale.main(["--model", str(self.root / "none.npz"), "--scale", "0", "--out",
                                       str(self.root / "shscale-none.npz")]), 1)

    def test_a_vertex_density_fit_on_a_given_mesh(self):
        """density_layout vertex, from scratch on a snapshot's mesh (init mesh only): the fit learns, its cross-checks
        agree with vdensity, its snapshot is a per-vertex model score.py scores; from a per-tet snapshot it starts on
        each vertex's mean log sigma; check() refuses what the layout does not take (moving vertices, the corner
        switch, another density parameter, tetref as the training renderer)."""
        import torch
        import score
        import tetloop
        import vdensity
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        mesh = tetmesh.load(self.out / snap["mesh"])
        base = {"size": SIZE, "iterations": 40, "snapshots": [20], "renderer": "torch", "jitter": True,
                "density_param": "log", "density_layout": "vertex", "holdout": [1, 5], "crosscheck_every": 10,
                "init": {"mesh": str(self.out / snap["mesh"])}}
        out = self.root / "vertex-fit"
        self.fitmod.run(self.scene, out, self.fitmod.merged(base), "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        self.assertEqual(log["init"]["model"], None)
        self.assertGreater(log["crosscheck_min"]["psnr"], 100.0)
        last = log["snapshots"][-1]
        arrays, meta = tetloop.load_model(out / last["model"])
        self.assertEqual((arrays[vdensity.KEY].shape, meta["density"]), ((len(mesh.vertices),), "vertex"))
        sc = score.score(self.scene, out / last["mesh"], out / last["model"], self.root / "vf.npz", train_views=None,
                         device="cpu", holdout=[1, 5])
        first = tetloop.load_model(out / log["snapshots"][0]["model"])[0]
        self.assertNotEqual(float(np.abs(arrays[vdensity.KEY] - first[vdensity.KEY]).max()), 0.0)
        self.assertTrue(math.isfinite(sc["test"]["psnr"]))
        # From the per-tet snapshot, at a vanishing rate: the image of each vertex's mean log sigma.
        warm = dict(base, init={"mesh": str(self.out / snap["mesh"]), "model": str(self.out / snap["model"])},
                    lr_density=1e-12, lr_sh0=1e-12, lr_sh1=1e-12, lr_final=1.0, iterations=2, snapshots=[])
        out2 = self.root / "vertex-warm"
        self.fitmod.run(self.scene, out2, self.fitmod.merged(warm), "cpu")
        got = tetloop.load_model(out2 / json.loads((out2 / "fit.json").read_text())["snapshots"][-1]["model"])[0]
        tet_arrays = tetloop.load_model(self.out / snap["model"])[0]
        want = vdensity.field_from_tets(mesh.tets, len(mesh.vertices), tet_arrays["density"])
        np.testing.assert_allclose(got[vdensity.KEY], want, atol=1e-5)
        for bad in ({"density_param": "softplus"}, {"renderer": "tetref", "jitter": False},
                    {"vertices": {}, "init": None}, {"corner_at": 30, "init": None}, {"density_layout": "face"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.fitmod.merged(dict(base, **bad))
        f = self.fitmod.Fit(self.fitmod.merged(base), mesh, "cpu")
        self.assertEqual(tuple(f.params["density"].shape), (len(mesh.vertices),))
        self.assertEqual(tuple(f.sigma().shape), (len(mesh.tets),))
        torch.testing.assert_close(f.sigma(), torch.full((len(mesh.tets),), 0.05), atol=1e-7, rtol=0)

    def test_a_vertex_density_fit_refines(self):
        """density_layout vertex with refinement, both placements: each re-mesh keeps the image (the field carried to
        the kept vertices and interpolated at the added ones), the demand accumulates per tet, and the params stay
        one log per vertex; an added vertex's log is the old field at its point."""
        import torch
        import vdensity
        for place in ("dirichlet", "error"):
            recipe = self.fitmod.merged({
                "size": SIZE, "iterations": 60, "points": 400, "snapshots": [], "renderer": "torch", "jitter": True,
                "density_param": "log", "density_layout": "vertex", "holdout": [1, 5], "crosscheck_every": 20,
                "refine": {"every": 20, "until": 40, "growth": 1.5, "score_views": 6, "place": place}})
            out = self.root / f"vertex-refine-{place}"
            self.fitmod.run(self.scene, out, recipe, "cpu")
            log = json.loads((out / "fit.json").read_text())
            self.assertTrue(log["complete"])
            self.assertEqual([x["stage"] for x in log["remesh"]], [1, 2])
            for x in log["remesh"]:
                self.assertGreater(x["added"], 0)
                self.assertGreater(x["density_demand_sum"], 0.0)
                self.assertGreater(x["check_psnr"], 25.0, place)
            self.assertGreater(log["crosscheck_min"]["psnr"], 100.0)
            last = log["snapshots"][-1]
            self.assertEqual(last["tets"], log["remesh"][-1]["tets_after"])
        # The transfer itself, on a Fit: refine.remesh with one added point, through fit.remap and remap_vertices.
        mesh = tetmesh.load(self.out / self.log["snapshots"][0]["mesh"])
        f = self.fitmod.Fit(recipe, mesh, "cpu")
        with torch.no_grad():
            f.params["density"].copy_(torch.as_tensor(np.random.default_rng(3).normal(0, 2, len(mesh.vertices))))
        old = f.params["density"].detach().numpy().copy()
        picked = np.array([5])
        pts, lam = refine.sample_in_tets(mesh.vertices, mesh.tets, picked, np.random.default_rng(4), 2.0,
                                         with_barycentrics=True)
        drop = np.zeros(len(mesh.vertices), bool)
        new, index, _ = refine.remesh(mesh, pts, drop)
        f.set_mesh(new)
        f.remap(index, footprint=np.ones(len(new.tets)), moments="zero")
        kept = np.arange(refine.CORNERS, len(mesh.vertices))
        vmap = np.concatenate([np.arange(refine.CORNERS), kept, [-1]])
        fill = {"density": lam @ np.clip(old, -vdensity.LOG_MAX, vdensity.LOG_MAX)[mesh.tets[picked]].T}
        f.remap_vertices(vmap, {"density": np.einsum("kj,kj->k", lam, old[mesh.tets[picked]])})
        got = f.params["density"].detach().numpy()
        self.assertEqual(len(got), len(new.vertices))
        np.testing.assert_allclose(got[:len(mesh.vertices)], old, atol=0)
        self.assertAlmostEqual(float(got[-1]), float(np.diag(fill["density"])[0]), places=5)
        self.assertEqual(tuple(f.params["sh0"].shape[:1]), (len(new.tets),))

    def test_calib_vertex_runs_on_the_ball(self):
        """calib_vertex on the CPU (torch backend): the forward agrees, every prefix mode's gradients pass, both steps
        time, and the vertex field is each vertex's mean log sigma."""
        import calib_vertex
        import tetloop
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        out = self.root / "calib-vertex.json"
        code = calib_vertex.main(["--scene-dir", str(self.scene), "--mesh", str(self.out / snap["mesh"]), "--model",
                                  str(self.out / snap["model"]), "--out", str(out), "--views", "2", "--grad-size", "12",
                                  "--grad-views", "1", "--iterations", "3", "--device", "cpu", "--backend", "torch"])
        rep = json.loads(out.read_text())
        self.assertEqual(code, 0, rep.get("error"))
        self.assertGreater(rep["forward"]["vertex"]["psnr_min"], 100.0)
        self.assertTrue(all(rep["gradients"]["passed"].values()))
        for k in ("tet_log", "vertex"):
            self.assertGreater(rep["speed"][k]["seconds_per_iteration"], 0.0)
            self.assertGreater(rep["speed"][k]["hits_mean"], 0.0)
        arrays, _ = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        field = calib_vertex.vertex_field(mesh, arrays["density"])
        v = int(mesh.tets[0, 0])
        around = np.nonzero((mesh.tets == v).any(1))[0]
        raw = np.asarray(arrays["density"], np.float64)[around]
        self.assertAlmostEqual(float(field[v]), float(np.mean(np.log(np.log1p(np.exp(raw))))), places=4)

    def test_calib_vcolour_runs_on_the_ball(self):
        """calib_vcolour on the CPU (torch backend) on a vden snapshot: both forwards agree, the constant-colour check
        holds, every prefix mode's gradients pass, both steps time; the vertex colours are the mean of the tets'."""
        import calib_vcolour
        import tetloop
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        vden = self.root / "vden-for-calib"
        self.fitmod.run(self.scene, vden, self.fitmod.merged({
            "size": SIZE, "iterations": 4, "snapshots": [], "renderer": "torch", "jitter": True,
            "density_param": "log", "density_layout": "vertex", "holdout": [1, 5], "crosscheck_every": 100,
            "init": {"mesh": str(self.out / snap["mesh"])}}), "cpu")
        last = json.loads((vden / "fit.json").read_text())["snapshots"][-1]
        out = self.root / "calib-vcolour.json"
        code = calib_vcolour.main(["--scene-dir", str(self.scene), "--mesh", str(vden / last["mesh"]), "--model",
                                   str(vden / last["model"]), "--out", str(out), "--views", "2", "--grad-size", "12",
                                   "--grad-views", "1", "--iterations", "3", "--device", "cpu", "--backend", "torch",
                                   "--colour-terms", "exact,const,mid"])
        rep = json.loads(out.read_text())
        self.assertEqual(code, 0, rep.get("error"))
        self.assertEqual(rep["colour_terms"], ["exact", "const", "mid"])
        for t in ("exact", "const", "mid"):
            f = rep["forward"]["terms"][t]
            self.assertGreater(f["vertex_colour"]["psnr_min"], 100.0, t)
            self.assertLessEqual(f["constant"]["max_abs"], calib_vcolour.CONSTANT_ABS, t)
            self.assertGreater(f["vdensity_ms_ratio"], 0.0)
            self.assertGreater(f["trainer_ms_ratio"], 0.0)
            self.assertIn("trainer_ms", f["vertex_colour"]["views"][0])
            self.assertTrue(all(rep["gradients"]["passed"][t].values()), t)
            self.assertIn(t, rep["gradients"]["cases"][0]["terms"])
            self.assertGreater(rep["speed"]["terms"][t]["seconds_per_iteration"], 0.0)
            self.assertGreater(rep["speed"]["terms"][t]["vertex_colour_over_vden"]["seconds"], 0.0)
        self.assertTrue(rep["forward"]["passed"])
        self.assertTrue(all(rep["gradients"]["vden_passed"].values()))
        self.assertIn("vden", rep["gradients"]["cases"][0])
        self.assertGreater(rep["speed"]["vden"]["seconds_per_iteration"], 0.0)
        self.assertEqual(calib_vcolour.main(["--scene-dir", str(self.scene), "--mesh", "m", "--model", "m", "--out",
                                             str(out), "--backend", "torch", "--colour-terms", "exact,linear"]), 2)
        arrays, _ = tetloop.load_model(vden / last["model"])
        mesh = tetmesh.load(vden / last["mesh"])
        vsh = calib_vcolour.vertex_colours(mesh, arrays["sh"])
        v = int(mesh.tets[0, 0])
        around = np.nonzero((mesh.tets == v).any(1))[0]
        np.testing.assert_allclose(vsh[v], np.asarray(arrays["sh"], np.float64)[around].mean(0), atol=1e-6)

    def test_the_drift_check_on_the_ball(self):
        """The trainer on float64 planes is the fixed path, tetref on render_geom's float32 planes is render_geom: the
        planes' rounding is all that separates them; repairing every tet's planes gives the fixed path back."""
        import drift_check
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        self.assertEqual(drift_check.CHECK_VIEW, self.fitmod.CHECK_VIEW)
        for orient in ("index", "sign"):
            r = drift_check.analyse(self.scene, self.out / snap["mesh"], self.out / snap["model"], orient=orient,
                                    shares=(1e-3, 1.0))
            rd = r["renders"]
            self.assertAlmostEqual(rd["geom64"]["psnr"], rd["fixed"]["psnr"], delta=1.0)
            self.assertAlmostEqual(rd["tetref32"]["psnr"], rd["geom"]["psnr"], delta=1.0)
            self.assertGreater(rd["fixed"]["psnr"], 120.0)
            for by in ("rel", "tau"):
                full = r["repaired"][by]["1.0"]
                self.assertEqual(full["tets"], r["tets"])
                self.assertAlmostEqual(full["psnr"], rd["fixed"]["psnr"], delta=1.0)
            self.assertEqual(r["shape"]["hmin"]["n"], r["tets"])
            self.assertEqual(r["shape"]["under_hard"], 0)

    def arm2_fit(self):
        """A Fit on the last tet-colour snapshot (torch renderer), the train split, and its own renders as photos."""
        import torch
        import tetloop
        snap = [s for s in self.log["snapshots"] if s["color"] == "tet"][-1]
        arrays, _ = tetloop.load_model(self.out / snap["model"])
        mesh = tetmesh.load(self.out / snap["mesh"])
        recipe = dict(self.recipe, renderer="torch", corner_at=None)
        f = self.fitmod.Fit(recipe, mesh, "cpu")
        with torch.no_grad():
            f.params["density"].copy_(torch.as_tensor(arrays["density"]))
            f.params["sh0"].copy_(torch.as_tensor(arrays["sh"][:, :1]))
            f.params["sh1"].copy_(torch.as_tensor(arrays["sh"][:, 1:]))
        train = blender.load_split(self.scene, "train", SIZE)
        with torch.no_grad():
            own = torch.stack([f.render(tetloop.camera(train, i)).detach() for i in range(len(train.names))])
        return f, train, own

    def test_the_consistent_score_counts_error_in_many_views_not_one(self):
        """No error, no score; one wrong view moves the sum but not the median; the same error in every view makes
        the consistent probe the sum's over C0 (the quantile of equal per-view errors is that error)."""
        import place
        from tetref import spec
        f, train, own = self.arm2_fit()
        views = list(range(len(train.names)))
        zero, seen = place.consistent_score(f, train, own, views)
        self.assertEqual(float(np.abs(zero).max()), 0.0)
        self.assertGreater(int((seen >= place.MIN_VIEWS).sum()), 0)
        one = own.clone()
        one[0] += 0.3
        _, s_probe = self.fitmod.score(f, train, one, views, np.zeros(len(f.mesh.tets)), 0.0)
        c_one, _ = place.consistent_score(f, train, one, views)
        self.assertGreater(s_probe.max(), 0.0)
        self.assertLessEqual(float(np.abs(c_one).max()), 1e-9 * s_probe.max())
        every = own + 0.3
        _, s_every = self.fitmod.score(f, train, every, views, np.zeros(len(f.mesh.tets)), 0.0)
        c_every, seen = place.consistent_score(f, train, every, views)
        ok = seen >= place.MIN_VIEWS
        np.testing.assert_allclose(c_every[ok], s_every[ok] / spec.SH_C0, rtol=2e-3, atol=1e-9)
        self.assertTrue(np.all(c_every[~ok] == 0.0))

    def test_error_points_land_where_the_error_rays_end(self):
        import torch
        import place
        import tetloop
        # termination: the middle of a clear segment, the entry of an opaque one, the closed form between
        l = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)
        sig = torch.tensor([1e-6, 1e6, 0.7], dtype=torch.float64)
        m = place.termination(sig, l, sig * l)
        self.assertAlmostEqual(float(m[0]), 1.0, places=5)
        self.assertLess(float(m[1]), 1e-5)
        t = torch.linspace(0, 2, 200001, dtype=torch.float64)
        dens = 0.7 * torch.exp(-0.7 * t)
        self.assertAlmostEqual(float(m[2]), float(torch.trapezoid(t * dens, t) / torch.trapezoid(dens, t)), places=5)
        f, train, own = self.arm2_fit()
        W = SIZE
        bad = own.clone()
        bad[0, :, : W // 2] += 0.4  # error on the left half of view 0 only
        picked = np.arange(0, len(f.mesh.tets), 7)
        old = place.SHRINK
        place.SHRINK = 0.0
        try:
            pts, lam, on = place.error_points(f, train, bad, [0], picked, np.random.default_rng(0))
        finally:
            place.SHRINK = old
        self.assertTrue(on.any() and not on.all())
        self.assertTrue(np.all(lam >= -1e-6), lam.min())  # inside its tet
        cam = tetloop.camera(train, 0)
        p = pts[on] @ cam["w2c"][:3, :3].T + cam["w2c"][:3, 3]
        x = p[:, 0] / p[:, 2] * cam["K"][0, 0] + cam["K"][0, 2]
        self.assertTrue(np.all(x <= W / 2 + 1e-6), x.max())  # where the error rays are
        pts2, lam2, on2 = place.error_points(f, train, bad, [0], picked, np.random.default_rng(0))
        np.testing.assert_array_equal(on2, on)
        self.assertGreater(float(lam2[on2].min()), place.SHRINK / 4 - 1e-6)  # pulled off the faces

    def test_the_arm2_refinement_runs_and_logs(self):
        out = self.root / "arm2"
        recipe = self.fitmod.merged(dict(self.recipe, renderer="torch", corner_at=None, snapshots=[],
                                         refine=dict(self.recipe["refine"], score="consistent", place="error")))
        self.fitmod.run(self.scene, out, recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        for r in log["remesh"]:
            self.assertGreater(r["added"], 0)
            self.assertGreater(r["placed_on_error"], 0.0)
            self.assertGreater(r["scored_tets_share"], 0.0)
            self.assertGreater(r["check_psnr"], 30.0)
        for bad in ({"score": "median"}, {"place": "worst"}, {"score_quantile": 1.5}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.fitmod.merged(dict(self.recipe, refine=dict(self.recipe["refine"], **bad)))

    def test_the_ficus_checks_on_the_ball(self):
        import ficus_checks
        import hull
        out = self.root / "checks"
        r = ficus_checks.reproject(self.scene, out, views=3)
        self.assertEqual(len(r["views"]), 3)
        self.assertGreater(r["recall_min"], 0.95)  # a ball's hull covers its masks
        self.assertGreaterEqual(r["recall_dilated_min"], r["recall_min"])
        self.assertTrue((out / f"reproject-{r['views'][0]['view']}.png").exists())
        snap = self.log["snapshots"][-1]
        o = ficus_checks.opacity(self.scene, self.out / snap["mesh"], self.out / snap["model"], out, canopy_z=0.0)
        self.assertGreater(o["region"]["tets"], o["canopy"]["tets"])
        self.assertEqual(sum(map(sum, o["region"]["counts"])), o["region"]["tets"])
        # placement.place at outer_voxels 1 is hull.place point for point; at 4 more of the points sit in the margin
        import placement
        n = 16
        core = hull.scene_hull(self.scene, n)
        region = hull.dilate(core, n, hull.MARGIN_VOXELS)
        a = hull.place(region, n, 500, np.random.default_rng(3), hull=core)
        b = placement.place(region, n, 500, np.random.default_rng(3), hull_mask=core, outer_voxels=1.0)
        c = placement.place(region, n, 500, np.random.default_rng(3), hull_mask=core, outer_voxels=4.0)
        np.testing.assert_array_equal(a, b)
        self.assertGreater((~hull.lookup(core, n, c[:400])).sum(), (~hull.lookup(core, n, a[:400])).sum())
        # build() without outer_voxels is hull.build itself; with it, the same meta and another mesh
        m0 = placement.build(self.scene, "ball", 300, None, region=hull.scene_hull(self.scene))
        h0 = hull.build(self.scene, "ball", 300, hull=hull.scene_hull(self.scene))
        self.assertEqual(m0.meta["sha256"], h0.meta["sha256"])
        m4 = placement.build(self.scene, "ball", 300, dict(hull.PLACEMENT, outer_voxels=4.0),
                             region=hull.scene_hull(self.scene))
        self.assertNotEqual(m4.meta["sha256"], h0.meta["sha256"])
        self.assertEqual(m4.meta["placement"]["outer_voxels"], 4.0)
        self.assertEqual(m4.meta["hull"]["sha256"], h0.meta["hull"]["sha256"])

    def test_a_masked_fit_goes_on_past_a_nonfinite_step(self):
        real = self.fitmod.Fit.render
        calls = {"n": 0, "always": False}

        def render(fit, camera, params=None, fixed=False, background=1.0):
            img = real(fit, camera, params, fixed, background)
            if not fixed:
                calls["n"] += 1
                if calls["n"] == 5 or calls["always"]:
                    img = img * float("nan")
            return img
        base = dict(self.recipe, renderer="torch", refine=None, corner_at=None, snapshots=[], nonfinite="mask")
        self.fitmod.Fit.render = render
        try:
            out = self.root / "masked"
            self.fitmod.run(self.scene, out, self.fitmod.merged(base), "cpu")
            log = json.loads((out / "fit.json").read_text())
            self.assertTrue(log["complete"])
            m = log["nonfinite_masked"]
            self.assertEqual((m["steps"], m["loss"], m["first"], m["longest"]), (1, 1, 4, 1))
            self.assertGreater(m["rows"]["density"], 0)
            self.assertTrue((out / "nonfinite.npz").exists())
            self.assertIn("masked", log["nonfinite"]["kind"])
            import tetloop  # the model stays finite
            params, _ = tetloop.load_model(out / log["snapshots"][-1]["model"])
            self.assertTrue(all(np.isfinite(v).all() for v in params.values()))
            calls.update(n=0, always=True)
            old = self.fitmod.MASK_STOP
            self.fitmod.MASK_STOP = 3
            try:
                with self.assertRaisesRegex(RuntimeError, "3 steps in a row"):
                    self.fitmod.run(self.scene, self.root / "masked-run", self.fitmod.merged(base), "cpu")
            finally:
                self.fitmod.MASK_STOP = old
        finally:
            self.fitmod.Fit.render = real
        with self.assertRaises(ValueError):
            self.fitmod.merged(dict(base, nonfinite="ignore"))

    def test_the_density_parameterisations(self):
        """"log" and "tau" train another parameter for the same sigma: init_density at the start, tetref's softplus
        raw density in the saved model, sigma kept through a re-mesh; "softplus" is the parameter itself."""
        import torch
        from tetref import spec
        mesh = tetmesh.build(200, seed=3)
        base = dict(self.recipe, renderer="torch", refine=None, corner_at=None, snapshots=[])
        plain = self.fitmod.Fit(self.fitmod.merged(base), mesh, "cpu")
        self.assertIs(plain.raw_density(), plain.params["density"])
        np.testing.assert_array_equal(plain.params["density"].detach().numpy(),
                                      np.full(len(mesh.tets), spec.softplus_inverse(base["init_density"]), np.float32))
        for kind in ("log", "tau"):
            f = self.fitmod.Fit(self.fitmod.merged(dict(base, density_param=kind)), mesh, "cpu")
            torch.testing.assert_close(f.sigma(), torch.full((len(mesh.tets),), base["init_density"]), rtol=1e-5,
                                       atol=0)
            with torch.no_grad():
                f.params["density"].add_(torch.linspace(-1, 3, len(mesh.tets)))
            sig = f.sigma().detach().clone()
            torch.testing.assert_close(torch.nn.functional.softplus(f.raw_density()), sig, rtol=1e-5, atol=1e-6)
            saved = f.to_numpy()["density"]
            np.testing.assert_allclose(spec.softplus(saved), sig.numpy(), rtol=1e-5, atol=1e-6)
            # a re-mesh to a finer mesh: each new tet takes its source's sigma
            fine = tetmesh.build(600, seed=4)
            idx = refine.locate(mesh.vertices, mesh.tets, mesh.neighbors, refine.centroids(fine.vertices, fine.tets))[0]
            f.set_mesh(fine)
            f.remap(idx, footprint=np.zeros(len(fine.tets)))
            torch.testing.assert_close(f.sigma().detach(), sig[torch.as_tensor(idx)], rtol=1e-4, atol=1e-6)
        out = self.root / "logd"
        self.fitmod.run(self.scene, out, self.fitmod.merged(dict(base, density_param="log", crosscheck_every=20)),
                        "cpu")
        log = json.loads((out / "fit.json").read_text())
        self.assertTrue(log["complete"])
        for c in log["crosscheck"]:  # tetref renders the saved raw density as the trainer rendered sigma
            self.assertGreater(c["psnr"], self.fitmod.CROSSCHECK_DB)
        for bad in ({"density_param": "linear"}, {"density_param": "tau", "vertices": {}},
                    {"density_param": "log", "tv": {"density": 1e-3, "color": 1e-3}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.fitmod.merged(dict(base, **bad))
        self.fitmod.merged(dict(base, density_param="log", vertices={"freeze_last": 10}))  # log with motion is fine

    def test_the_tv_penalty(self):
        import torch
        pairs = torch.as_tensor(self.fitmod.face_pairs(np.array([[1, -1, 2, -1], [0, -1, -1, -1], [0, -1, -1, -1]])))
        self.assertEqual(pairs.tolist(), [[0, 1], [0, 2]])  # each shared face once
        p = {"density": torch.tensor([1.0, 3.0, 1.0]), "sh0": torch.zeros(3, 1, 3), "sh1": torch.zeros(3, 3, 3)}
        p["sh0"][1] = 1.0
        v = self.fitmod.tv_penalty(p, pairs, {"density": 0.5, "color": 2.0})
        # density: mean(4, 0) = 2, times 0.5; colour: sh0 squared-differences sum 3 and 0, mean 1.5, times 2.
        self.assertAlmostEqual(float(v), 1.0 + 3.0)
        pv = dict(p, sh0=torch.zeros(5, 1, 3), sh1=torch.zeros(5, 3, 3))  # vertex layout: no colour term
        self.assertAlmostEqual(float(self.fitmod.tv_penalty(pv, pairs, {"density": 0.5, "color": 2.0})), 1.0)

    def test_recipe_refusals(self):
        m = self.fitmod.merged
        for bad in ({"tv": {"density": 1.0}}, {"tv": {"density": -1.0, "color": 0.0}}, {"holdout": [1, 1]},
                    {"color": "corner"}, {"color": "vertex", "corner_at": 50, "refine": {"until": 40, "every": 20}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                m(bad)
        for bad in ({"jitter": True}, {"background": "random"}, {"background": "black"}, {"jitter": 1},
                    {"renderer": "torch", "background": "grey"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                m(bad)
        self.assertTrue(m({"jitter": True, "renderer": "torch"})["jitter"])
        for bad in ({"renderer": "metal"}, {"crosscheck_every": 0}):
            with self.assertRaises(ValueError):
                m(bad)
        with self.assertRaises(ValueError):
            self.fitmod.run(self.scene, self.root / "nobuild", m({"renderer": "cuda"}), "cpu")
        with self.assertRaises(ValueError):
            m({"refine": {"grad_sign": "less"}})
        for bad in ({"nope": 1}, {"refine": {"nope": 1}}, {"snapshots": [20000]}, {"lr_final": 0},
                    {"refine": {"every": 9000, "until": 1500}}, {"corner_at": 5000, "refine": {}}):
            with self.assertRaises(ValueError, msg=str(bad)):
                m(bad)
        self.assertEqual(self.fitmod.refine_at(m({"refine": {}})), [1500, 3000, 4500, 6000, 7500, 9000])
        self.assertAlmostEqual(self.fitmod.lr_scale(m({}), 10000), math.sqrt(0.1))


class StudyPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(CAMPAIGN / "node"))
        import study
        cls.study = study

    def test_every_arm_merges(self):
        if not HAVE_TORCH and importlib.util.find_spec("scipy") is None:
            self.skipTest("needs scipy")
        for name in self.study.ARMS:
            arm = self.study.arm_plan(name)
            r = arm["merged"]
            self.assertLess(max(r["snapshots"]), r["iterations"])
            self.assertGreater(arm["fit_seconds"], 0)
        refine_corner = self.study.arm_plan("refine-corner")["merged"]
        self.assertEqual((refine_corner["corner_at"], refine_corner["refine"]["until"]), (9000, 9000))
        self.assertEqual(refine_corner["refine"]["budget_mib"], 5600)  # room for corner colour's measured 1.21x
        with self.assertRaisesRegex(ValueError, "never grow"):
            old = self.study.ARMS["refine"]
            self.study.ARMS["refine"] = dict(old, recipe=dict(old["recipe"], refine={"budget_mib": 4000}))
            try:
                self.study.arm_plan("refine")
            finally:
                self.study.ARMS["refine"] = old
        self.assertEqual(self.study.arm_plan("fixed-400k")["merged"]["points"], 400_000)
        self.assertIsNone(self.study.arm_plan("fixed-200k")["merged"]["refine"])
        self.assertEqual(self.study.arm_plan("refine")["merged"]["refine"]["moments"], "zero")

    def test_the_next_lego_arms(self):
        import fit
        self.assertEqual(self.study.HOLDOUT, fit.HOLDOUT)
        base = self.study.arm_plan("refine-holdout")["merged"]
        self.assertEqual(base["holdout"], fit.HOLDOUT)
        for name, diff in (("refine-tv-hi", {"tv": {"density": 1e-2, "color": 1e-2}}),
                           ("refine-tv-lo", {"tv": {"density": 2.5e-3, "color": 2.5e-3}}),
                           ("refine-sh1lo", {"lr_sh1": 0.0005}), ("refine-vertex", {"color": "vertex"})):
            m = self.study.arm_plan(name)["merged"]
            self.assertEqual({k: m[k] for k in diff}, diff, name)
            self.assertEqual({k: v for k, v in m.items() if k not in diff},
                             {k: v for k, v in base.items() if k not in diff}, name)
        self.assertAlmostEqual(base["lr_sh1"] * 0.1, 0.0005)

    def test_refine_move_differs_from_refine_cuda_only_in_its_vertices(self):
        base = self.study.arm_plan("refine-holdout")["merged"]
        cuda = self.study.arm_plan("refine-cuda")["merged"]
        move = self.study.arm_plan("refine-move")["merged"]
        self.assertEqual({k for k in move if move[k] != cuda[k]}, {"vertices"})
        self.assertIsNone(cuda["vertices"])
        self.assertTrue(move["vertices"]["async"])
        # refine-cuda against refine-holdout: the renderer and the cap on growth, nothing else.
        self.assertEqual({k for k in cuda if cuda[k] != base[k]}, {"renderer", "refine"})
        self.assertEqual({k for k in cuda["refine"] if cuda["refine"][k] != base["refine"][k]}, {"max_tets"})
        self.assertEqual((cuda["renderer"], cuda["refine"]["max_tets"]), ("cuda", 6_000_000))
        self.assertLess(self.study.ARMS["refine-cuda"]["fit_seconds"], self.study.ARMS["refine-move"]["fit_seconds"])

    def test_the_bar_arms_differ_from_refine_cuda_in_one_field(self):
        cuda = self.study.arm_plan("refine-cuda")["merged"]
        self.assertNotIn("refine-cuda-bg", self.study.ARMS)  # the ball's sign was negative (BAR.md)
        for name, diff in (("refine-cuda-jitter", {"jitter": True}),):
            m = self.study.arm_plan(name)["merged"]
            self.assertEqual({k for k in m if m[k] != cuda[k]}, set(diff), name)
            self.assertEqual({k: m[k] for k in diff}, diff, name)
            self.assertEqual(self.study.ARMS[name]["fit_seconds"], self.study.ARMS["refine-cuda"]["fit_seconds"])
        self.assertEqual((cuda["jitter"], cuda["background"]), (False, "white"))

    def test_the_cuda_generalisation_arms_differ_from_refine_cuda_in_one_field(self):
        cuda = self.study.arm_plan("refine-cuda")["merged"]
        for name, tetref_arm in (("refine-cuda-tv-lo", "refine-tv-lo"), ("refine-cuda-tv-hi", "refine-tv-hi"),
                                 ("refine-cuda-sh1lo", "refine-sh1lo"), ("refine-cuda-vertex", "refine-vertex")):
            m = self.study.arm_plan(name)["merged"]
            t = self.study.arm_plan(tetref_arm)["merged"]
            diff = {k for k in m if m[k] != cuda[k]}
            self.assertEqual(len(diff), 1, (name, diff))
            # the same one field, at the same value, as its tetref arm against refine-holdout
            base = self.study.arm_plan("refine-holdout")["merged"]
            self.assertEqual(diff, {k for k in t if t[k] != base[k]}, name)
            k = diff.pop()
            self.assertEqual(m[k], t[k], name)
            self.assertGreaterEqual(self.study.ARMS[name]["fit_seconds"], self.study.ARMS["refine-cuda"]["fit_seconds"])

    def test_the_jitter_arms_differ_from_refine_jit_in_one_field(self):
        """Book (2026-11-21): the base is refine-cuda-jitter's recipe at 40k (refine-jit); each arm adds one field,
        the one its non-jitter twin adds to refine-cuda, at the same value."""
        st = self.study
        self.assertEqual(st._JIT, st.ARMS["refine-cuda-jitter"]["recipe"])
        jit = st.arm_plan("refine-jit")["merged"]
        cj = st.arm_plan("refine-cuda-jitter")["merged"]
        self.assertEqual({k for k in jit if jit[k] != cj[k]}, {"iterations", "snapshots"})
        self.assertEqual((jit["iterations"], jit["snapshots"]), (40000, [10000, 20000, 30000]))
        for name, cuda_arm in (("refine-jit-tv-lo", "refine-cuda-tv-lo"), ("refine-jit-tv-hi", "refine-cuda-tv-hi"),
                               ("refine-jit-sh1lo", "refine-cuda-sh1lo"), ("refine-jit-vertex", "refine-cuda-vertex"),
                               ("refine-jit-move", "refine-move")):
            m = st.arm_plan(name)["merged"]
            c = st.arm_plan(cuda_arm)["merged"]
            diff = {k for k in m if m[k] != jit[k]}
            self.assertEqual(len(diff), 1, (name, diff))
            self.assertEqual({k for k in c if c[k] != m[k]}, {"jitter", "iterations", "snapshots"}, name)
            self.assertTrue(m["jitter"], name)
            # 40k at least 1.5 times the measured or scaled loop (refine-cuda-jitter-40k 6638 s, refine-move 6753 s
            # for 20k)
            self.assertGreaterEqual(st.ARMS[name]["fit_seconds"], 1.5 * 2 * (6753 if name.endswith("move") else 3320))
            self.assertLess(st.planned_seconds(st.arm_plan(name)), 6.5 * 3600, name)

    def test_the_js_arms_differ_from_refine_js_in_one_field(self):
        """Book (2026-11-21): refine-js is refine-jit-sh1lo's recipe; each js arm adds one field to it."""
        st = self.study
        js = st.arm_plan("refine-js")["merged"]
        self.assertEqual(js, st.arm_plan("refine-jit-sh1lo")["merged"])
        self.assertEqual(js["lr_sh1"], 0.0005)
        for name, field, value in (("refine-js-sh1x", "lr_sh1", 0.00015), ("refine-js-vertex", "color", "vertex")):
            m = st.arm_plan(name)["merged"]
            self.assertEqual({k for k in m if m[k] != js[k]}, {field}, name)
            self.assertEqual(m[field], value, name)
        m2 = st.arm_plan("refine-js-move2")["merged"]
        self.assertEqual({k for k in m2 if m2[k] != js[k]}, {"vertices"})
        self.assertEqual(m2["vertices"], st.arm_plan("refine-jit-move2")["merged"]["vertices"])
        self.assertEqual((st.ARMS["refine-js-vertex"]["fit_seconds"], st.ARMS["refine-js-move2"]["fit_seconds"]),
                         (18000, 21000))

    def test_move4_and_the_density_arms(self):
        st = self.study
        m3, m4 = st.arm_plan("refine-jit-move3")["merged"], st.arm_plan("refine-jit-move4")["merged"]
        self.assertEqual({k for k in m4 if m4[k] != m3[k]}, {"nonfinite"})
        self.assertEqual((m3["nonfinite"], m4["nonfinite"]), ("stop", "mask"))
        js = st.arm_plan("refine-js")["merged"]
        for name, value in (("refine-js-logd", "log"), ("refine-js-tau", "tau")):
            m = st.arm_plan(name)["merged"]
            self.assertEqual({k for k in m if m[k] != js[k]}, {"density_param"}, name)
            self.assertEqual(m["density_param"], value)
        self.assertEqual(js["density_param"], "softplus")

    def test_move5_is_move4_with_the_anchor_rule_and_index_orientation(self):
        st = self.study
        m4, m5 = st.arm_plan("refine-jit-move4")["merged"], st.arm_plan("refine-jit-move5")["merged"]
        self.assertEqual({k for k in m5 if m5[k] != m4[k]}, {"vertices"})
        self.assertEqual({k for k in m5["vertices"] if m5["vertices"][k] != m4["vertices"][k]},
                         {"degenerate_rule", "orient"})
        self.assertEqual((m5["vertices"]["degenerate_rule"], m5["vertices"]["orient"]), ("anchor", "index"))
        self.assertLess(st.planned_seconds(st.arm_plan("refine-jit-move5")), 20.8 * 3600)  # inside 09:10 to 06:00

    def test_logd_move5_is_logd_with_move5s_motion(self):
        st = self.study
        lm = st.arm_plan("refine-js-logd-move5")["merged"]
        logd, m5 = st.arm_plan("refine-js-logd")["merged"], st.arm_plan("refine-jit-move5")["merged"]
        self.assertEqual({k for k in lm if lm[k] != logd[k]}, {"vertices", "nonfinite"})
        self.assertEqual({k for k in lm if lm[k] != m5[k]}, {"lr_sh1", "density_param"})
        self.assertEqual(lm["vertices"], m5["vertices"])
        self.assertEqual((lm["density_param"], lm["nonfinite"], lm["lr_sh1"]), ("log", "mask", 0.0005))
        self.assertEqual((st.ARMS["refine-js-logd-move5"]["fit_seconds"],
                          st.ARMS["refine-js-logd-move5"]["expect_tets"]), (36000, 6_000_000))
        self.assertLess(st.planned_seconds(st.arm_plan("refine-js-logd-move5")), 20.8 * 3600)  # inside 09:10 to 06:00

    def test_logd_t75_raises_only_the_tet_cap_and_the_budget(self):
        st = self.study
        a, b = st.arm_plan("refine-js-logd")["merged"], st.arm_plan("refine-js-logd-t75")["merged"]
        self.assertEqual({k for k in b if b[k] != a[k]}, {"refine"})
        self.assertEqual({k for k in b["refine"] if b["refine"][k] != a["refine"][k]}, {"max_tets", "budget_mib"})
        self.assertEqual((b["refine"]["max_tets"], b["refine"]["budget_mib"]), (7_500_000, 7200))
        self.assertLess(b["refine"]["budget_mib"], st.LIMIT_MIB)
        self.assertLess(st.planned_seconds(st.arm_plan("refine-js-logd-t75")), 20.8 * 3600)

    def test_the_place_arms_change_only_placement_and_scoring(self):
        st = self.study
        logd = st.arm_plan("refine-js-logd")["merged"]
        self.assertNotIn("refine-js-logd-place", st.ARMS)  # the consistent score tested clearly worse on the ball
        for name, want in (("refine-js-logd-place-sum", {"place": "error"}),):
            m = st.arm_plan(name)["merged"]
            self.assertEqual({k for k in m if m[k] != logd[k]}, {"refine"}, name)
            self.assertEqual({k: m["refine"][k] for k in m["refine"] if m["refine"][k] != logd["refine"][k]}, want, name)
            self.assertEqual(m["refine"]["max_tets"], 6_000_000)
            self.assertLess(st.planned_seconds(st.arm_plan(name)), 20.8 * 3600)
        self.assertEqual((logd["refine"]["place"], logd["refine"]["score"]), ("dirichlet", "sum"))

    def test_refine_jit_move3_adds_the_degenerate_guard_to_move2(self):
        st = self.study
        a, b = st.arm_plan("refine-jit-move2")["merged"], st.arm_plan("refine-jit-move3")["merged"]
        self.assertEqual({k for k in b if b[k] != a[k]}, {"vertices"})
        self.assertEqual({k for k in b["vertices"] if b["vertices"][k] != a["vertices"][k]}, {"degenerate"})
        self.assertTrue(b["vertices"]["degenerate"])

    def test_the_placement_arms_differ_from_refine_js_in_placement(self):
        import hull
        st = self.study
        js = st.arm_plan("refine-js")["merged"]
        for name, diff in (("refine-js-margin", {"outer_voxels": 4.0}), ("refine-js-fill", {"mode": "fill"})):
            m = st.arm_plan(name)["merged"]
            self.assertEqual({k for k in m if m[k] != js[k]}, {"placement"}, name)
            self.assertEqual(m["placement"], dict(hull.PLACEMENT, **diff), name)
        self.assertNotIn("outer_voxels", hull.PLACEMENT)  # the frozen placement is unchanged

    def test_the_ship_budget_arm_differs_from_refine_jit_in_its_budget(self):
        st = self.study
        a, b = st.arm_plan("refine-jit")["merged"], st.arm_plan("refine-jit-ship-b7200")["merged"]
        self.assertEqual({k for k in b if b[k] != a[k]}, {"refine"})
        self.assertEqual({k for k in b["refine"] if b["refine"][k] != a["refine"][k]}, {"budget_mib"})
        self.assertEqual((a["refine"]["budget_mib"], b["refine"]["budget_mib"]), (6800, 7200))
        self.assertLess(b["refine"]["budget_mib"], st.LIMIT_MIB - 600)

    def test_refine_jit_move2_differs_from_refine_jit_move_in_its_motion(self):
        st = self.study
        a, b = st.arm_plan("refine-jit-move")["merged"], st.arm_plan("refine-jit-move2")["merged"]
        self.assertEqual({k for k in b if b[k] != a[k]}, {"vertices"})
        self.assertEqual({k for k in b["vertices"] if b["vertices"][k] != a["vertices"][k]}, {"revert", "guard", "budget"})
        self.assertEqual((b["vertices"]["revert"], b["vertices"]["guard"], b["vertices"]["budget"]), ("local", "local", 0.5))
        self.assertEqual((a["vertices"]["revert"], a["vertices"]["guard"], a["vertices"]["budget"]), ("all", "all", 0.3))
        self.assertEqual(st.ARMS["refine-jit-move2"]["fit_seconds"], 21000)
        self.assertEqual(st.ARMS["refine-jit-move"]["fit_seconds"], 21000)

    def test_a_longer_jitter_run_by_override(self):
        """Book (2026-11-21): refine-cuda-jitter at 40k by the overrides. The rate decays over the 40k (to lr_final at
        the end, sqrt(lr_final) at 20k), the re-meshes stay at 1500 to 9000, and it fits between the windows."""
        import fit
        import windows
        st = self.study
        arm = st.arm_plan("refine-cuda-jitter", 40000, [10000, 20000, 30000], 12000)
        m = arm["merged"]
        self.assertEqual((m["iterations"], m["snapshots"], arm["fit_seconds"]), (40000, [10000, 20000, 30000], 12000))
        self.assertEqual(fit.refine_at(m), fit.refine_at(st.arm_plan("refine-cuda-jitter")["merged"]))
        self.assertEqual(fit.refine_at(m), [1500, 3000, 4500, 6000, 7500, 9000])
        self.assertAlmostEqual(fit.lr_scale(m, 40000), m["lr_final"])
        self.assertAlmostEqual(fit.lr_scale(m, 20000), math.sqrt(m["lr_final"]))
        self.assertEqual({k for k in m if m[k] != st.arm_plan("refine-cuda-jitter")["merged"][k]},
                         {"iterations", "snapshots"})
        plan = st.planned_seconds(arm)
        self.assertLess(plan, 5 * 3600)
        start = windows.planned_start(windows.datetime(2026, 11, 21, 9, 15, tzinfo=windows.PACIFIC), plan)
        self.assertEqual(start.astimezone(windows.PACIFIC).hour, 9)

    def test_the_renderer_override(self):
        arm = self.study.arm_plan("refine", renderer="cuda")
        self.assertEqual((arm["merged"]["renderer"], arm["override"]), ("cuda", {"renderer": "cuda"}))
        self.assertEqual(self.study.arm_plan("refine")["merged"]["renderer"], "tetref")

    def test_overrides_are_checked_and_recorded(self):
        arm = self.study.arm_plan("refine", 60000, [20000, 40000], 36000)
        self.assertEqual(arm["override"], {"iterations": 60000, "snapshots": [20000, 40000], "fit_seconds": 36000})
        self.assertEqual(arm["merged"]["iterations"], 60000)
        st = self.study
        scoring = 2 * st.score_limit(10_000_000, 225) + st.score_limit(10_000_000, 225 + 24 + 3) + st.lpips_limit(3)
        self.assertAlmostEqual(st.planned_seconds(arm), 36000 + st.PAUSE_SECONDS + scoring)
        self.assertAlmostEqual(st.planned_seconds(arm, rescore=True), scoring)

    def test_score_limits_grow_with_the_mesh(self):
        st = self.study
        self.assertLess(st.score_limit(100_000, 10), st.score_limit(6_000_000, 10))
        # Every measured scoring step (lego's arms, wall seconds) is under its limit by at least 1.4x.
        for tets, renders, color, wall in ((5_487_885, 225, "tet", 69), (5_487_885, 252, "tet", 75),
                                           (1_343_382, 225, "tet", 68), (1_343_382, 252, "tet", 74),
                                           (1_218_761, 225, "corner", 56), (1_218_761, 252, "corner", 61),
                                           (1_744_425, 50, "tet", 21), (2_386_825, 61, "tet", 22)):
            self.assertGreater(st.score_limit(tets, renders, color), 1.4 * wall, (tets, renders, color))
        for snapshots, wall in ((2, 17), (5, 75), (6, 91)):
            self.assertGreater(st.lpips_limit(snapshots), 1.4 * wall)
        self.assertEqual(st.last_color(st.arm_plan("refine-corner")["merged"]), "corner")
        self.assertEqual(st.last_color(st.arm_plan("refine-cuda-vertex")["merged"]), "vertex")
        arm = st.arm_plan("smoke")
        self.assertEqual((st.snapshot_renders(arm, False), st.snapshot_renders(arm, True)), (50, 61))
        for bad in (("nope",), ("refine", 1000, None), ("refine", None, [5]), ("refine", 1000, [2000])):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.study.arm_plan(*bad)

    def test_the_cuda_arms_plan_under_three_and_a_half_hours(self):
        """Book (2026-11-21): planned spans from measured scoring, so a CUDA arm leaves the night's gaps usable."""
        st = self.study
        for name in ("refine-cuda", "refine-cuda-jitter", "refine-cuda-tv-lo", "refine-cuda-tv-hi", "refine-cuda-sh1lo"):
            self.assertLess(st.planned_seconds(st.arm_plan(name)), 3.5 * 3600, name)
        self.assertLess(st.planned_seconds(st.arm_plan("refine-move")), 3.5 * 3600)
        self.assertLess(st.planned_seconds(st.arm_plan("refine-cuda-vertex")), 3.6 * 3600)
        # The plan is the sum of the children's limits: fit plus pause, each snapshot's scoring, LPIPS.
        arm = st.arm_plan("refine-cuda")
        self.assertGreater(st.planned_seconds(arm), arm["fit_seconds"] + st.PAUSE_SECONDS)

    def test_a_ten_hour_lego_run_fits_between_the_windows(self):
        import windows
        arm = self.study.arm_plan("refine", 60000, [20000, 40000], 36000)
        start = windows.planned_start(windows.datetime(2026, 11, 20, 9, 15, tzinfo=windows.PACIFIC),
                                      self.study.planned_seconds(arm))
        self.assertEqual(start.astimezone(windows.PACIFIC).hour, 9)  # starts at once after the Strata window

    def test_project_puts_the_target_at_the_principal_point(self):
        K = blender.intrinsics(ANGLE, 40, 40)
        w2c = np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.3)))
        uv = self.study.project(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 40.0]]), {"w2c": w2c, "K": K})
        np.testing.assert_allclose(uv[0], [19.5, 19.5], atol=1e-9)
        self.assertTrue(np.isnan(uv[1]).all())  # behind the camera


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class StudyRunTest(unittest.TestCase):
    """The smoke's path end to end on the CPU ball: fit, scoring, figures; NVML stubbed (no card here)."""

    def test_a_tiny_arm_runs_end_to_end(self):
        sys.path.insert(0, str(CAMPAIGN / "node"))
        import study

        class FakeNvml:
            def card(self, uuid):
                return None

            def processes(self, handle):
                return []

        old_nvml, old_arms, old_views = study.memcap.Nvml, dict(study.ARMS), study.FIGURE_VIEWS
        self.assertEqual(study.ADDED_VIEWS, ("r_0", "r_50", "r_100"))
        study.memcap.Nvml = FakeNvml
        study.ARMS["tiny"] = {"recipe": {"size": SIZE, "iterations": 30, "points": 300, "snapshots": [15],
                                         "refine": {"every": 10, "until": 20, "score_views": 4}},
                              "fit_seconds": 300, "test_views": 3, "train_views": 2, "timing_views": 2}
        study.FIGURE_VIEWS = ("r_0",)
        try:
            with tempfile.TemporaryDirectory() as d:
                scene = write_ball_scene(Path(d))
                out = Path(d) / "study"
                code = study.run("tiny", scene, out, study.arm_plan("tiny"), None, False, device="cpu")
                report = json.loads((out / "study.json").read_text())
                self.assertEqual(code, 0, report["steps"]["fit"]["stderr_tail"])
                self.assertTrue(report["complete"] and not report["failed"])
                self.assertEqual([s["iteration"] for s in report["snapshots"]], [15, 30])
                last = report["snapshots"][-1]["score"]
                self.assertEqual((last["test"]["views"], last["train"]["views"], last["timing"]["views"]), (3, 2, 2))
                self.assertIsNone(report["snapshots"][0]["score"].get("timing"))
                self.assertEqual(len(report["fit"]["remesh"]), 2)
                for x in report["fit"]["remesh"]:
                    self.assertEqual(sorted(x["figures"]), ["r_0"])  # the ball's test split has no r_50 or r_100
                    self.assertEqual(x["figures"]["r_0"]["points"], x["added"])
                    self.assertTrue((out / "figures" / f"added-{x['stage']}-r_0.png").is_file())
                    self.assertLessEqual(x["transparent_outside_hull"], x["added_outside_hull"])
                    self.assertLessEqual(x["added_outside_hull"], x["added"])
                self.assertTrue((out / "figures" / "r_0.png").is_file())
                with np.load(out / "renders" / "test-000030.npz") as z:
                    self.assertEqual(z["images"].shape, (3, SIZE, SIZE, 3))
                # A snapshot whose scoring failed is scored again by --rescore; the scored ones are kept as they are.
                report["snapshots"][0]["score"] = None
                kept = report["snapshots"][1]["score"]
                (out / "study.json").write_text(json.dumps(report))
                self.assertEqual(study.main(["--arm", "tiny", "--scene-dir", str(scene), "--out", str(out), "--rescore",
                                             "--no-window-check", "--device", "cpu"]), 0)
                again = json.loads((out / "study.json").read_text())
                self.assertEqual(again["snapshots"][0]["score"]["test"]["views"], 3)
                self.assertEqual(again["snapshots"][1]["score"], kept)
                self.assertEqual(len(again["rescored"]), 1)
                self.assertEqual(study.main(["--arm", "tiny", "--scene-dir", str(scene), "--out", str(out),
                                             "--no-window-check"]), 2)  # exists
                self.assertEqual(study.main(["--arm", "tiny", "--scene-dir", str(scene), "--out", str(out / "none"),
                                             "--rescore", "--no-window-check"]), 2)  # nothing to rescore
        finally:
            study.memcap.Nvml, study.FIGURE_VIEWS = old_nvml, old_views
            study.ARMS.clear()
            study.ARMS.update(old_arms)


class OutsideTheFreezeTest(unittest.TestCase):
    """hqref/ holds test-photo scores and study code: never a CODE directory, so a synced hqref/ changes neither
    freezepkg's manifest nor its --check (Book, 2026-11-19, before the new freeze)."""

    def test_freezepkg_hashes_no_hqref_file(self):
        import freezepkg
        self.assertNotIn("hqref", freezepkg.CODE_DIRS)
        self.assertFalse(any(f.startswith("hqref/") for f in freezepkg.CODE_FILES))
        with tempfile.TemporaryDirectory() as d:
            code = Path(d)
            for sub in freezepkg.CODE_DIRS + ("hqref",):
                (code / sub).mkdir()
                (code / sub / "x.py").write_text(sub)
            (code / "phase0" / "env").mkdir(parents=True)
            (code / "phase0" / "env" / "versions.env").write_text("v")
            (code / "workflows").mkdir()
            for f in freezepkg.CODE_FILES:
                if f.startswith("workflows/"):
                    (code / f).write_text("{}")
            before = freezepkg.code_hashes(code)
            (code / "hqref" / "y.py").write_text("more")
            self.assertEqual(freezepkg.code_hashes(code), before)
            self.assertFalse(any(k.startswith("hqref/") for k in before))


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class TrainerTest(unittest.TestCase):
    """trainer.py's "torch" backend, the CUDA kernels' arithmetic: its image is tetref's and its hand-written
    backward is tetref's autograd, in float64, in both layouts, for densities from transparent (the series branch
    of B) to opaque, across band boundaries. The CUDA backend itself is checked against tetref on the card
    (calibrate.py) and against this backend when a card is present (CudaTrainerTest)."""

    @classmethod
    def setUpClass(cls):
        import torch
        import trainer
        from tetref import vectorized as tv
        cls.torch, cls.trainer, cls.tv = torch, trainer, tv
        cls.mesh = tetmesh.build(250, seed=5)
        cls.m64 = tv.prepare(cls.mesh.vertices, cls.mesh.tets, dtype=torch.float64)
        cls.cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.7, elevation=0.2))),
                   "K": blender.intrinsics(ANGLE, 26, 22), "width": 26, "height": 22}

    def compare(self, density_mean, density_sd, key, band_rows, seed=0):
        torch = self.torch
        rng = np.random.default_rng(seed)
        T = len(self.mesh.tets)
        shape = (T, 4, 3) if key == "sh" else (T, 4, 4, 3)
        base = {"density": rng.normal(density_mean, density_sd, T), key: rng.normal(0, 0.4, shape)}
        w = torch.as_tensor(rng.normal(size=(22, 26, 3)))
        grads, images = [], []
        old = self.trainer.BAND_ROWS
        self.trainer.BAND_ROWS = band_rows
        try:
            for which in ("tetref", "trainer"):
                p = {k: torch.tensor(v, requires_grad=True) for k, v in base.items()}
                img = (self.tv.render(self.m64, p, self.cam) if which == "tetref"
                       else self.trainer.render(self.m64, p, self.cam, backend="torch"))
                (img * w).sum().backward()
                images.append(img.detach())
                grads.append({k: v.grad for k, v in p.items()})
        finally:
            self.trainer.BAND_ROWS = old
        torch.testing.assert_close(images[1], images[0], rtol=0, atol=1e-11)
        for k in base:
            scale = float(grads[0][k].abs().max())
            self.assertGreater(scale, 0)
            torch.testing.assert_close(grads[1][k], grads[0][k], rtol=0, atol=1e-10 * scale, msg=k)

    def test_tet_layout_matches_tetref(self):
        for mean, sd, rows in ((0.0, 1.5, 7), (-6.0, 1.0, 22), (4.0, 1.0, 5), (-1.0, 3.0, 1)):
            with self.subTest(mean=mean, rows=rows):
                self.compare(mean, sd, "sh", rows)

    def test_corner_layout_matches_tetref(self):
        # mean -6: tau far below SERIES_BELOW, B's series and its derivative; mean 4: opaque, closed forms.
        for mean, sd, rows in ((0.0, 1.5, 7), (-6.0, 1.0, 22), (4.0, 1.0, 9)):
            with self.subTest(mean=mean, rows=rows):
                self.compare(mean, sd, "corner_sh", rows)

    def test_linear_segment_derivative(self):
        torch = self.torch
        x = torch.tensor([1e-6, 1e-3, 9.99e-3, 1.001e-2, 0.3, 2.0, 30.0], dtype=torch.float64, requires_grad=True)
        A, B = self.tv.linear_segment(x)
        B.sum().backward()
        torch.testing.assert_close(self.trainer.linear_segment_dB(x.detach()), x.grad, rtol=1e-6, atol=1e-9)

    def test_vertex_layout_matches_tetref(self):
        """Shared vertex colour: gathered to the corners under autograd, then the corner path."""
        torch = self.torch
        rng = np.random.default_rng(4)
        T, V = len(self.mesh.tets), len(self.mesh.vertices)
        base = {"density": rng.normal(0, 1.5, T), "vertex_sh": rng.normal(0, 0.4, (V, 4, 3))}
        w = torch.as_tensor(rng.normal(size=(22, 26, 3)))
        out = []
        for which in ("tetref", "trainer"):
            p = {k: torch.tensor(v, requires_grad=True) for k, v in base.items()}
            img = (self.tv.render(self.m64, p, self.cam) if which == "tetref"
                   else self.trainer.render(self.m64, p, self.cam, backend="torch"))
            (img * w).sum().backward()
            out.append((img.detach(), {k: v.grad for k, v in p.items()}))
        torch.testing.assert_close(out[1][0], out[0][0], rtol=0, atol=1e-11)
        for k in base:
            torch.testing.assert_close(out[1][1][k], out[0][1][k], rtol=0, atol=1e-10 * float(out[0][1][k].abs().max()))

    def test_jitter_is_a_shifted_principal_point(self):
        """One offset for every pixel is the camera with its principal point moved the other way, which tetref
        renders: the jittered rays and the widened boxes give the image and gradients exactly (BAR.md lever 1).
        At +-0.5 a pixel's ray reaches tets whose boxes hold only the neighbouring centre."""
        torch = self.torch
        rng = np.random.default_rng(6)
        T = len(self.mesh.tets)
        base = {"density": rng.normal(0.5, 1.5, T), "sh": rng.normal(0, 0.4, (T, 4, 3))}
        w = torch.as_tensor(rng.normal(size=(22, 26, 3)))
        for dx, dy in ((0.5, -0.5), (-0.5, 0.31), (0.0, 0.0)):
            out = []
            for which in ("tetref", "trainer"):
                p = {k: torch.tensor(v, requires_grad=True) for k, v in base.items()}
                if which == "tetref":
                    K = np.array(self.cam["K"], dtype=np.float64)
                    K[0, 2] -= dx
                    K[1, 2] -= dy
                    img = self.tv.render(self.m64, p, dict(self.cam, K=K))
                else:
                    jit = torch.tensor([dx, dy], dtype=torch.float64).expand(22, 26, 2)
                    img = self.trainer.render(self.m64, p, dict(self.cam, jitter=jit), backend="torch")
                (img * w).sum().backward()
                out.append((img.detach(), {k: v.grad for k, v in p.items()}))
            torch.testing.assert_close(out[1][0], out[0][0], rtol=0, atol=1e-11)
            for k in base:
                torch.testing.assert_close(out[1][1][k], out[0][1][k], rtol=0,
                                           atol=1e-10 * float(out[0][1][k].abs().max()))
        # Without widening, the shifted rays miss tets: the widening is what makes it exact.
        c0, c1, r0, r1 = self.trainer.widened((torch.tensor([0, 5, 30]), torch.tensor([25, 4, 31]),
                                               torch.tensor([0, 3, 0]), torch.tensor([21, 3, -1])), 26, 22)
        self.assertEqual((c0.tolist(), c1.tolist(), r0.tolist(), r1.tolist()),
                         ([0, 4, 29], [25, 5, 25], [0, 2, 0], [21, 4, 0]))

    def test_random_jitter_moves_the_image_and_is_refused_out_of_range(self):
        torch = self.torch
        T = len(self.mesh.tets)
        p = {"density": torch.full((T,), 1.0, dtype=torch.float64),
             "sh": torch.as_tensor(np.random.default_rng(1).normal(0, 0.4, (T, 4, 3)))}
        plain = self.trainer.render(self.m64, p, self.cam, backend="torch")
        jit = torch.rand((22, 26, 2), generator=torch.Generator().manual_seed(0), dtype=torch.float64) - 0.5
        moved = self.trainer.render(self.m64, p, dict(self.cam, jitter=jit), backend="torch")
        self.assertGreater(float((moved - plain).abs().max()), 1e-3)
        self.assertLess(float((moved - plain).abs().mean()), 0.1)
        for bad in (torch.full((22, 26, 2), 0.6, dtype=torch.float64), torch.zeros(22, 26, 3)):
            with self.assertRaises(ValueError):
                self.trainer.render(self.m64, p, dict(self.cam, jitter=bad), backend="torch")

    def test_refusals(self):
        torch = self.torch
        T = len(self.mesh.tets)
        with self.assertRaises(ValueError):
            self.trainer.render(self.m64, {"density": torch.zeros(T), "sh": torch.zeros(T, 4, 3)}, self.cam, backend="x")


@unittest.skipUnless(HAVE_TORCH and importlib.util.find_spec("torch") and __import__("torch").cuda.is_available(),
                     "needs the card and nvcc (the node)")
class CudaTrainerTest(unittest.TestCase):
    def test_cuda_matches_the_torch_backend(self):
        import torch
        import trainer
        from tetref import vectorized as tv
        with tempfile.TemporaryDirectory() as d:
            trainer.build(d)
            trainer.load_extension(d)
            mesh = tetmesh.build(2000, seed=5)
            m = tv.prepare(mesh.vertices, mesh.tets, device="cuda")
            cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.7))),
                   "K": blender.intrinsics(ANGLE, 64, 48), "width": 64, "height": 48}
            rng = np.random.default_rng(0)
            T = len(mesh.tets)
            for key, shape in (("sh", (T, 4, 3)), ("corner_sh", (T, 4, 4, 3))):
                base = {"density": rng.normal(0, 2, T), key: rng.normal(0, 0.4, shape)}
                w = torch.as_tensor(rng.normal(size=(48, 64, 3)), dtype=torch.float32, device="cuda")
                out = []
                for backend in ("torch", "cuda"):
                    p = {k: torch.tensor(v, dtype=torch.float32, device="cuda", requires_grad=True) for k, v in base.items()}
                    img = trainer.render(m, p, cam, backend=backend)
                    (img * w).sum().backward()
                    out.append((img.detach(), {k: v.grad for k, v in p.items()}))
                torch.testing.assert_close(out[1][0], out[0][0], rtol=1e-4, atol=1e-4)
                for k in base:
                    a, b = out[1][1][k], out[0][1][k]
                    self.assertLess(float((a - b).norm() / b.norm()), 1e-4, k)
                # Stage 2: the plane backward, through to the vertices.
                vg = []
                for backend in ("torch", "cuda"):
                    v = torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda", requires_grad=True)
                    p = {k: torch.tensor(x, dtype=torch.float32, device="cuda") for k, x in base.items()}
                    (trainer.render_geom(v, mesh.tets, p, cam, backend=backend) * w).sum().backward()
                    vg.append(v.grad)
                self.assertLess(float((vg[1] - vg[0]).norm() / vg[0].norm()), 1e-4)


class CalibrateHelpersTest(unittest.TestCase):
    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_grazing_pixels(self):
        import calibrate
        mesh = tetmesh.build(150, seed=4)
        cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.5))), "K": blender.intrinsics(ANGLE, 24, 22),
               "width": 24, "height": 22}
        old = calibrate.GRAZING
        try:
            calibrate.GRAZING = 0.0
            self.assertFalse(calibrate.grazing_pixels(mesh, cam, "cpu").any())
            calibrate.GRAZING = 1e9  # every hit: every pixel the mesh covers, which is all of them (the cube)
            self.assertTrue(calibrate.grazing_pixels(mesh, cam, "cpu").all())
            calibrate.GRAZING = 0.01
            m = calibrate.grazing_pixels(mesh, cam, "cpu")
            self.assertEqual(tuple(m.shape), (22, 24))
        finally:
            calibrate.GRAZING = old

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_visibility_and_where_bad(self):
        import calibrate
        mesh = tetmesh.build(150, seed=4)
        cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.5))), "K": blender.intrinsics(ANGLE, 24, 22),
               "width": 24, "height": 22}
        T = len(mesh.tets)
        clear = {"density": np.full(T, -30.0), "sh": np.zeros((T, 4, 3))}
        vis = calibrate.tet_visibility(mesh, clear, cam, "cpu")
        self.assertTrue(((vis == 0) | (np.abs(vis - 1) < 1e-9)).all())  # transparent: every hit tet sees T = 1
        self.assertTrue((vis > 0).any())
        dense = {"density": np.full(T, 8.0), "sh": np.zeros((T, 4, 3))}
        vis2 = calibrate.tet_visibility(mesh, dense, cam, "cpu")
        self.assertLess(np.median(vis2[vis2 > 0]), 1e-3)  # behind opaque tets most see almost nothing
        b = np.array([1.0, 1e-9, 0.5, 2.0])
        a = b.copy()
        a[1] = 0.1  # far off on a tiny element
        w = calibrate.where_bad(a, b, np.array([1.0, 0.0, 0.3, 1.0]))
        self.assertEqual((w["bad"], w["elements"]), (1, 4))
        self.assertEqual(sum(w["log10_g_bad"]), 1)
        self.assertEqual(w["visibility_bad"][0], 1)  # its tet is unseen (visibility 0)
        self.assertEqual(sum(w["visibility_all"]), 4)
        w3 = calibrate.where_bad(np.zeros((2, 3)), np.ones((2, 3)), np.array([1.0, 0.5]))
        self.assertEqual(w3["bad"], 6)

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_the_control_and_the_truth(self):
        import calibrate
        import torch
        mesh = tetmesh.build(150, seed=4)
        cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.5))), "K": blender.intrinsics(ANGLE, 16, 16),
               "width": 16, "height": 16}
        p = calibrate.random_params(len(mesh.tets), 0)
        w = np.random.default_rng(0).normal(size=(16, 16, 3))
        ref = calibrate.gradients("geomref64", mesh, p, cam, w, "cpu")
        ctl = calibrate.gradients("tetref32", mesh, p, cam, w, "cpu")
        self.assertIn("vertices", ref)
        self.assertNotIn("vertices", ctl)
        m = calibrate.grad_metrics(ctl["density"], ref["density"])
        self.assertLess(m["rel_l2"], 1e-4)  # float32 against float64 on an easy mesh
        vctl = calibrate.gradients("geomref32", mesh, p, cam, w, "cpu")
        mv = calibrate.grad_metrics(vctl["vertices"], ref["vertices"])
        self.assertGreater(mv["rel_l2"], 0)  # float32, not the truth itself
        self.assertLess(mv["rel_l2"], 0.1)
        torch.testing.assert_close(torch.as_tensor(vctl["density"]), torch.as_tensor(ref["density"]), rtol=1e-3,
                                   atol=1e-4 * float(np.abs(ref["density"]).max()))
        with self.assertRaises(ValueError):
            calibrate.gradients("geomref16", mesh, p, cam, w, "cpu")

    def test_prefix_decision(self):
        import calibrate

        def case(**modes):
            return {"grad": {"modes": {m: {"passed_strict": v[0], "passed_control": v[1]} for m, v in modes.items()}}}

        def speed(f, k, d):
            return {"speed": {"cuda-float": {"seconds_per_iteration": f}, "cuda-kahan": {"seconds_per_iteration": k},
                              "cuda-double": {"seconds_per_iteration": d}}}
        # Only double is strict, but it costs 30%: the cheapest control-passing mode (float) is chosen.
        r = {"cases": [case(float=(False, True), kahan=(False, True), double=(True, True)), speed(0.1, 0.105, 0.13)]}
        d = calibrate.prefix_decision(r)
        self.assertEqual(d["choice"], "float")
        self.assertAlmostEqual(d["modes"]["double"]["cost_vs_float"], 1.3)
        # Kahan strict at 5%: kept regardless.
        r = {"cases": [case(float=(False, True), kahan=(True, True), double=(True, True)), speed(0.1, 0.105, 0.13)]}
        self.assertEqual(calibrate.prefix_decision(r)["choice"], "kahan")
        # Nothing passes: no choice.
        r = {"cases": [case(float=(False, False), kahan=(False, False), double=(False, False)), speed(0.1, 0.1, 0.1)]}
        self.assertIsNone(calibrate.prefix_decision(r)["choice"])
        # calib-3: --grad-only --prefix-modes float, no speed cases: float alone is decided.
        d = calibrate.prefix_decision({"cases": [case(float=(False, True))]})
        self.assertEqual((list(d["modes"]), d["choice"]), (["float"], "float"))

    def test_the_vertex_rule(self):
        """calib-3's verdict: the params against tetref32 as on calib-2, the vertices against geomref32 within
        VERTEX_MARGIN (or under the strict bar)."""
        import calibrate

        def g(rel, bad):
            return {"rel_l2": rel, "bad_fraction": bad}
        grad = {"tetref32_bad_fraction_max": 4e-3, "geomref32_rel_l2_max": 3e-3, "geomref32_bad_fraction_max": 4e-3}
        ok = [{"density": g(1e-4, 3e-3), "sh": g(1e-4, 2e-3), "vertices": g(4e-3, 5e-3)}]
        r = calibrate.judge(ok, "sh", grad)
        self.assertTrue(r["params_passed_control"] and r["vertices_passed_control"] and r["passed_control"])
        self.assertFalse(r["passed_strict"])
        worse = [dict(ok[0], vertices=g(5e-3, 5e-3))]  # 1.67x geomref32's rel L2
        r = calibrate.judge(worse, "sh", grad)
        self.assertTrue(r["params_passed_control"])
        self.assertFalse(r["vertices_passed_control"] or r["passed_control"])
        tiny = dict(grad, geomref32_rel_l2_max=1e-5, geomref32_bad_fraction_max=1e-5)
        self.assertTrue(calibrate.judge([dict(ok[0], vertices=g(9e-4, 9e-4))], "sh", tiny)["vertices_passed_control"])
        bad_params = [dict(ok[0], density=g(1e-4, 5e-3))]
        self.assertFalse(calibrate.judge(bad_params, "sh", grad)["params_passed_control"])

    def test_vertex_where_bad(self):
        import calibrate
        mesh = tetmesh.build(60, seed=2)
        V = len(mesh.vertices)
        rng = np.random.default_rng(0)
        b = rng.normal(size=(V, 3))
        a = b.copy()
        a[5] += 10.0  # one vertex far off: all of the error
        a[7, 0] += 0.01 * abs(b[7, 0]) + 1.0  # a second, smaller
        vis = np.ones(len(mesh.tets))
        w = calibrate.vertex_where_bad(mesh, a, b, vis)
        self.assertEqual(sum(w["size_all"]), V)
        self.assertEqual(sum(w["size_bad"]), 2)
        self.assertGreater(w["top_share"], 0.99)
        self.assertEqual(w["visibility_all"][-1], 3 * V)  # every star sees visibility 1

    def test_metrics_and_cameras(self):
        import calibrate
        a = np.zeros((4, 4, 3))
        b = a.copy()
        b[0, 0, 0] = 0.5
        m = calibrate.image_metrics(a, b)
        self.assertEqual((m["max_abs"], m["bad_share"]), (0.5, 1 / 48))
        g = calibrate.grad_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
        self.assertEqual((g["rel_l2"], g["bad_fraction"]), (0.0, 0.0))
        g = calibrate.grad_metrics(np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(g["rel_l2"], 1 / math.sqrt(14))
        self.assertAlmostEqual(g["bad_fraction"], 1 / 3)
        cam = {"w2c": np.eye(4), "K": blender.intrinsics(ANGLE, 400, 400), "width": 400, "height": 400}
        s = calibrate.scaled(cam, 200)
        self.assertEqual((s["width"], s["height"]), (200, 200))
        np.testing.assert_allclose(s["K"][:2], cam["K"][:2] / 2)
        p = calibrate.random_params(10, 0)
        c = calibrate.to_corner(p, 1)
        self.assertEqual(c["corner_sh"].shape, (10, 4, 4, 3))
        self.assertLess(np.abs(c["corner_sh"] - p["sh"][:, None]).max(), 1.0)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class TrainerBuildTest(unittest.TestCase):
    """The build's environment and refusals; the build itself needs nvcc and a card (calibrate.py on the node)."""

    def fake_env(self, root: Path, with_nvcc: bool = True) -> str:
        prefix = root / "env"
        (prefix / "bin").mkdir(parents=True)
        if with_nvcc:
            nvcc = prefix / "bin" / "nvcc"
            nvcc.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 12.8, V12.8.93'\n")
            nvcc.chmod(0o755)
        return str(prefix)

    def test_the_environment_is_a_candidate_builds(self):
        import trainer
        env = trainer.build_env("/opt/env", Path("/b/work"))
        self.assertEqual(env["PATH"], "/opt/env/bin:/usr/bin:/bin")
        self.assertEqual((env["CUDA_HOME"], env["TORCH_CUDA_ARCH_LIST"], env["MAX_JOBS"]), ("/opt/env", "7.5", "3"))
        for k in ("HOME", "TMPDIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR"):
            self.assertTrue(env[k].startswith("/b/work/"), k)

    def test_it_refuses_an_nvcc_not_the_envs(self):
        import trainer
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "not the env's"):
                trainer.build(Path(d) / "b", prefix=self.fake_env(Path(d), with_nvcc=False))
            self.assertFalse((Path(d) / "b" / "build.json").exists())

    def test_a_failed_build_is_recorded_and_raises(self):
        import build as refbuild
        import trainer
        with tempfile.TemporaryDirectory() as d:
            prefix = self.fake_env(Path(d))
            seen = {}
            real = refbuild.run_child

            def fake_run(argv, env, preexec, log, limit):
                seen.update(argv=argv, env=env, limit=limit)
                log.write_text("nvcc fatal: something\n")
                return 1, 0.5
            refbuild.run_child = fake_run
            try:
                with self.assertRaisesRegex(RuntimeError, "exited 1"):
                    trainer.build(Path(d) / "b", prefix=prefix)
            finally:
                refbuild.run_child = real
            failed = json.loads((Path(d) / "b" / "build.failed.json").read_text())
            self.assertEqual(failed["toolchain"]["nvcc"], "Cuda compilation tools, release 12.8, V12.8.93")
            self.assertEqual(failed["sources"], trainer.sources_sha256())
            self.assertEqual(seen["argv"][-2:], ["--build", str((Path(d) / "b" / "ext").resolve())])
            self.assertEqual(seen["env"]["CUDA_HOME"], prefix)
            self.assertIn("nvcc fatal", failed["log_tail"])
            self.assertFalse((Path(d) / "b" / "build.json").exists())

    def test_load_refuses_a_build_of_other_sources(self):
        import trainer
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "build.json").write_text(json.dumps({"format": trainer.BUILD_FORMAT, "sources": {"x": "y"}}))
            old = trainer._ext
            trainer._ext = None
            try:
                with self.assertRaisesRegex(RuntimeError, "other sources"):
                    trainer.load_extension(d)
            finally:
                trainer._ext = old

    def test_the_child_entry_refuses_other_arguments(self):
        import subprocess
        r = subprocess.run([sys.executable, "-I", str(CAMPAIGN / "hqref" / "trainer.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class GeometryTest(unittest.TestCase):
    """Stage 2's vertex gradients: geomref.render is tetref's image, its params' gradients are tetref's, and its
    vertex gradients are central finite differences of its own image (float64); trainer.render_geom's hand-written
    plane backward ("torch") is geomref's autograd, in both layouts and every density regime."""

    @classmethod
    def setUpClass(cls):
        import torch
        import geomref
        import trainer
        from tetref import vectorized as tv
        cls.torch, cls.geomref, cls.trainer, cls.tv = torch, geomref, trainer, tv
        cls.mesh = tetmesh.build(150, seed=4)
        cls.cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(ring_camera_gl(0.5, elevation=0.3))),
                   "K": blender.intrinsics(ANGLE, 24, 22), "width": 24, "height": 22}

    def params(self, key, mean, seed):
        torch = self.torch
        rng = np.random.default_rng(seed)
        T = len(self.mesh.tets)
        shape = (T, 4, 3) if key == "sh" else (T, 4, 4, 3)
        return {"density": torch.tensor(rng.normal(mean, 1.5, T)), key: torch.tensor(rng.normal(0, 0.4, shape))}

    def test_the_image_and_param_gradients_are_tetrefs(self):
        torch, tv = self.torch, self.tv
        w = torch.as_tensor(np.random.default_rng(9).normal(size=(22, 24, 3)))
        for key in ("sh", "corner_sh"):
            base = self.params(key, 0.0, 1)
            grads = []
            for which in ("tetref", "geomref"):
                p = {k: v.clone().requires_grad_(True) for k, v in base.items()}
                if which == "tetref":
                    img = tv.render(tv.prepare(self.mesh.vertices, self.mesh.tets, dtype=torch.float64), p, self.cam)
                else:
                    img = self.geomref.render(torch.tensor(self.mesh.vertices, dtype=torch.float64), self.mesh.tets,
                                              p, self.cam)
                (img * w).sum().backward()
                grads.append((img.detach(), {k: v.grad for k, v in p.items()}))
            torch.testing.assert_close(grads[1][0], grads[0][0], rtol=0, atol=1e-12)
            for k in base:
                torch.testing.assert_close(grads[1][1][k], grads[0][1][k], rtol=1e-10, atol=1e-12)

    def test_vertex_gradients_are_finite_differences(self):
        torch = self.torch
        rng = np.random.default_rng(2)
        w = torch.as_tensor(rng.normal(size=(22, 24, 3)))
        V = len(self.mesh.vertices)
        for key in ("sh", "corner_sh"):
            p = self.params(key, 0.0, 3)
            v = torch.tensor(self.mesh.vertices, dtype=torch.float64, requires_grad=True)
            (self.geomref.render(v, self.mesh.tets, p, self.cam) * w).sum().backward()
            pairs = []
            eps = 1e-6
            for vi in rng.choice(np.arange(8, V), 12, replace=False):
                for c in range(3):
                    vv = self.mesh.vertices.astype(np.float64)
                    f = []
                    for s in (eps, -eps):
                        x = vv.copy()
                        x[vi, c] += s
                        f.append(float((self.geomref.render(torch.tensor(x), self.mesh.tets, p, self.cam) * w).sum()))
                    pairs.append((float(v.grad[vi, c]), (f[0] - f[1]) / (2 * eps)))
            a, fd = np.array(pairs).T
            rel = np.abs(a - fd) / (np.abs(fd) + 1e-6 * np.abs(fd).max())
            self.assertGreater(np.abs(fd).max(), 0)
            # A finite step can move a ray across an edge, which the within-topology derivative leaves out: one of
            # the 36 may miss. Measured (seeds 2 to 4, both layouts): none missed, the median 1.5e-7 to 2.3e-7, the
            # largest 1.5e-5; the median's bar keeps a broad regression from hiding under the allowance.
            misses = int((rel >= 1e-4).sum())
            self.assertLessEqual(misses, 1, f"{key}: {misses} of {len(rel)} coordinates miss")
            self.assertLess(np.median(rel), 1e-6, key)

    def test_the_hand_written_plane_backward_is_geomrefs(self):
        torch = self.torch
        w = torch.as_tensor(np.random.default_rng(5).normal(size=(22, 24, 3)))
        old = self.trainer.BAND_ROWS
        self.trainer.BAND_ROWS = 7
        try:
            for key in ("sh", "corner_sh"):
                for mean in (0.0, -6.0, 4.0):
                    base = self.params(key, mean, 6)
                    out = []
                    for which in ("geomref", "torch"):
                        v = torch.tensor(self.mesh.vertices, dtype=torch.float64, requires_grad=True)
                        p = {k: x.clone().requires_grad_(True) for k, x in base.items()}
                        img = (self.geomref.render(v, self.mesh.tets, p, self.cam) if which == "geomref"
                               else self.trainer.render_geom(v, self.mesh.tets, p, self.cam, backend="torch"))
                        (img * w).sum().backward()
                        out.append((img.detach(), v.grad, {k: x.grad for k, x in p.items()}))
                    with self.subTest(key=key, mean=mean):
                        torch.testing.assert_close(out[1][0], out[0][0], rtol=0, atol=1e-11)
                        scale = float(out[0][1].abs().max())
                        torch.testing.assert_close(out[1][1], out[0][1], rtol=0, atol=1e-10 * scale)
                        for k in base:
                            s = float(out[0][2][k].abs().max())
                            torch.testing.assert_close(out[1][2][k], out[0][2][k], rtol=0, atol=1e-10 * s)
        finally:
            self.trainer.BAND_ROWS = old

    def test_jittered_vertex_gradients_are_geomrefs_at_a_shifted_principal_point(self):
        torch = self.torch
        w = torch.as_tensor(np.random.default_rng(8).normal(size=(22, 24, 3)))
        dx, dy = -0.5, 0.5
        K = np.array(self.cam["K"], dtype=np.float64)
        K[0, 2] -= dx
        K[1, 2] -= dy
        for key in ("sh", "corner_sh"):
            base = self.params(key, 0.0, 6)
            out = []
            for which in ("geomref", "torch"):
                v = torch.tensor(self.mesh.vertices, dtype=torch.float64, requires_grad=True)
                p = {k: x.clone().requires_grad_(True) for k, x in base.items()}
                if which == "geomref":
                    img = self.geomref.render(v, self.mesh.tets, p, dict(self.cam, K=K))
                else:
                    jit = torch.tensor([dx, dy], dtype=torch.float64).expand(22, 24, 2)
                    img = self.trainer.render_geom(v, self.mesh.tets, p, dict(self.cam, jitter=jit), backend="torch")
                (img * w).sum().backward()
                out.append((img.detach(), v.grad))
            torch.testing.assert_close(out[1][0], out[0][0], rtol=0, atol=1e-11)
            torch.testing.assert_close(out[1][1], out[0][1], rtol=0, atol=1e-10 * float(out[0][1].abs().max()))

    def test_index_orientation_matches_the_sign_test_and_survives_a_flat_tet(self):
        torch = self.torch
        v = torch.tensor(self.mesh.vertices, dtype=torch.float64)
        a, b = self.geomref.planes(v, self.mesh.tets), self.trainer.oriented_planes(v, self.mesh.tets)
        for k in ("normals", "offsets", "heights", "centroids"):
            torch.testing.assert_close(b[k], a[k], rtol=0, atol=1e-12)
        flat = np.array([[0.30, 0.20, 0.50], [0.31, 0.20, 0.50], [0.30, 0.21, 0.50], [0.303, 0.203, 0.50 + 1e-9]])
        t = np.array([[0, 1, 2, 3]])
        if tetmesh.signed_volumes(flat, t)[0] < 0:
            t = np.array([[1, 0, 2, 3]])
        n64 = self.geomref.planes(torch.tensor(flat), t)["normals"]
        n32 = self.geomref.planes(torch.tensor(flat, dtype=torch.float32), t)["normals"].double()
        i32 = self.trainer.oriented_planes(torch.tensor(flat, dtype=torch.float32), t)["normals"].double()
        self.assertTrue(bool(((n32 * n64).sum(-1) < 0).any()))  # the sign test flips a face in float32
        self.assertTrue(bool(((i32 * n64).sum(-1) > 0).all()))  # orientation by index does not
        p = self.params("sh", 0.0, 3)
        w = torch.as_tensor(np.random.default_rng(4).normal(size=(22, 24, 3)))
        out = []
        for orient in ("sign", "index"):
            vv = v.clone().requires_grad_(True)
            img = self.trainer.render_geom(vv, self.mesh.tets, p, self.cam, backend="torch", orient=orient)
            (img * w).sum().backward()
            out.append((img.detach(), vv.grad))
        torch.testing.assert_close(out[1][0], out[0][0], rtol=0, atol=1e-12)
        torch.testing.assert_close(out[1][1], out[0][1], rtol=0, atol=1e-10 * float(out[0][1].abs().max()))

    def test_fixed_planes_ask_for_no_plane_gradient(self):
        """render() on a prepared mesh: the planes need no gradient, so the backward skips them (the fast path)."""
        torch = self.torch
        m = self.tv.prepare(self.mesh.vertices, self.mesh.tets, dtype=torch.float64)
        p = {k: v.requires_grad_(True) for k, v in self.params("sh", 0.0, 7).items()}
        img = self.trainer.render(m, p, self.cam, backend="torch")
        img.sum().backward()
        self.assertFalse(m["normals"].requires_grad)
        self.assertIsNotNone(p["density"].grad)


class VDensityTest(unittest.TestCase):
    """vdensity: the per-vertex density model (decision 21), staged in hqref."""

    @staticmethod
    def case(seed: int, points: int = 10, size: int = 7):
        rng = np.random.default_rng(seed)
        mesh = tetmesh.build(points, seed=seed, extent=1.0)
        V, T = len(mesh.vertices), len(mesh.tets)
        vlog = rng.normal(0.0, 1.2, size=V)
        sh = rng.normal(0.0, 0.3, size=(T, 4, 3))
        sh[:, 0] += 0.2
        c2w = ring_camera_gl(rng.uniform(0, 2 * math.pi), elevation=rng.uniform(0.2, 1.0))
        cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(c2w)), "K": blender.intrinsics(ANGLE, size, size),
               "width": size, "height": size}
        return mesh, vlog, sh, cam

    def prepared(self, mesh, dtype):
        import torch
        import tetref
        return tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                              dtype=dtype)

    def test_the_render_is_the_oracle(self):
        """Face planes and the float64 scan against the per-ray oracle (barycentric segments), at three seeds (the
        third steeper); a vertex past LOG_MAX renders as one at LOG_MAX (clamped per vertex, then interpolated)."""
        import torch
        import vdensity
        for seed in (0, 1, 2):
            mesh, vlog, sh, cam = self.case(seed)
            if seed == 2:
                vlog = vlog * 3.0
            want = vdensity.oracle_render(mesh.vertices, mesh.tets, vlog, sh, cam)
            got = vdensity.render(self.prepared(mesh, torch.float64),
                                  {vdensity.KEY: torch.as_tensor(vlog), "sh": torch.as_tensor(sh)}, cam)
            np.testing.assert_allclose(got.numpy(), want, atol=1e-9, err_msg=f"seed {seed}")
            self.assertLess(np.abs(want - 1.0).max(axis=-1).min(), 1e-12)  # a ray misses: background
            self.assertGreater(np.abs(want - 1.0).max(), 0.05)  # and some see the mesh
        mesh, vlog, sh, cam = self.case(2)
        prepared = self.prepared(mesh, torch.float64)
        steep = vlog * 40.0
        self.assertGreater(np.abs(steep).max(), vdensity.LOG_MAX)
        a = vdensity.render(prepared, {vdensity.KEY: torch.as_tensor(steep), "sh": torch.as_tensor(sh)}, cam)
        b = vdensity.render(prepared, {vdensity.KEY: torch.as_tensor(np.clip(steep, -30, 30)),
                                       "sh": torch.as_tensor(sh)}, cam)
        self.assertTrue(torch.equal(a, b))

    def test_a_tet_model_is_tetrefs_render_and_a_constant_field_is_a_tet_model(self):
        import torch
        import tetref
        import vdensity
        mesh, vlog, sh, cam = self.case(3)
        prepared = self.prepared(mesh, torch.float32)
        raw = torch.as_tensor(np.random.default_rng(4).normal(0, 1, len(mesh.tets)), dtype=torch.float32)
        tet = {"density": raw, "sh": torch.as_tensor(sh, dtype=torch.float32)}
        self.assertTrue(torch.equal(vdensity.render(prepared, tet, cam), tetref.render(prepared, tet, cam)))
        level = 0.7
        field = {vdensity.KEY: torch.full((len(mesh.vertices),), level), "sh": tet["sh"]}
        flat = {"density": torch.full((len(mesh.tets),), spec_softplus_inverse(math.exp(level))), "sh": tet["sh"]}
        torch.testing.assert_close(vdensity.render(prepared, field, cam), tetref.render(prepared, flat, cam),
                                   atol=2e-6, rtol=0)

    def test_the_segment_and_the_layouts(self):
        import torch
        import vdensity
        xs = np.linspace(0.0, 1.0, 200001)
        exact = 0.3 * np.trapezoid(np.exp(-2.0 + 5.0 * xs), xs)
        tau = vdensity.segment_tau(torch.tensor([0.3]), torch.tensor([-2.0]), torch.tensor([3.0]))
        self.assertAlmostEqual(float(tau), exact, places=6)
        same = vdensity.segment_tau(torch.tensor([0.3], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64),
                                    torch.tensor([1.0], dtype=torch.float64))
        self.assertAlmostEqual(float(same), 0.3 * math.e, places=12)
        clamped = vdensity.segment_tau(torch.tensor([1.0]), torch.tensor([40.0]), torch.tensor([40.0]))
        self.assertAlmostEqual(float(clamped), math.exp(vdensity.LOG_MAX), delta=1e-3 * math.exp(30))
        x = torch.tensor([-2e-4, -5e-5, 0.0, 5e-5, 2e-4], dtype=torch.float64)
        np.testing.assert_allclose(vdensity.phi(x).numpy(), [np.expm1(v) / v if v else 1.0 for v in x.tolist()],
                                   rtol=1e-9)
        self.assertEqual(vdensity.layout({"density": 0, "sh": 0}), "tet")
        self.assertEqual(vdensity.layout({vdensity.KEY: 0, "sh": 0}), "vertex")
        for bad in ({"sh": 0}, {"density": 0, vdensity.KEY: 0, "sh": 0}):
            with self.assertRaises(ValueError):
                vdensity.layout(bad)
        mesh, vlog, sh, cam = self.case(5)
        corners = np.repeat(sh[:, None], 4, axis=1)
        with self.assertRaises(ValueError):
            vdensity.render(self.prepared(mesh, torch.float64),
                            {vdensity.KEY: torch.as_tensor(vlog), "corner_sh": torch.as_tensor(corners)}, cam)

    def test_the_prototype_and_the_score_read_the_same_field(self):
        """lindens' "vertex" layout is this render; score.py scores a saved per-vertex model through it."""
        import torch
        import lindens
        import score
        import tetloop
        import vdensity
        mesh, vlog, sh, cam = self.case(6)
        prepared = self.prepared(mesh, torch.float32)
        v = torch.as_tensor(vlog, dtype=torch.float32)
        s = torch.as_tensor(sh, dtype=torch.float32)
        with torch.no_grad():
            torch.testing.assert_close(lindens.render(prepared, "vertex", v, s, cam),
                                       vdensity.render(prepared, {vdensity.KEY: v, "sh": s}, cam), atol=1e-5, rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = write_ball_scene(root)
            ball = tetmesh.build(60, seed=1)
            mesh_path = root / "mesh.npz"
            tetmesh.save(ball, mesh_path)
            rng = np.random.default_rng(7)
            arrays = {vdensity.KEY: rng.normal(0, 1, len(ball.vertices)).astype(np.float32),
                      "sh": rng.normal(0, 0.3, (len(ball.tets), 4, 3)).astype(np.float32)}
            model = root / "model.npz"
            vdensity.save_model(model, arrays, {"recipe": {"size": SIZE}, "mesh_sha256": ball.meta["sha256"]})
            loaded, meta = tetloop.load_model(model)
            self.assertEqual((sorted(loaded), meta["density"]), (sorted([vdensity.KEY, "sh"]), "vertex"))
            r = score.score(scene, mesh_path, model, root / "r.npz", train_views=2, device="cpu")
            self.assertEqual(r["test"]["views"], 4)
            self.assertTrue(math.isfinite(r["test"]["psnr"]))


class VertexTrainerTest(unittest.TestCase):
    """trainer.render_vertex (step 2): the kernels fed per-hit tau. Torch backend here; the CUDA one is the same
    kernels' existing entry points (no source changed), checked in calib on the card."""

    def setUp(self):
        import torch
        import tetref
        mesh, vlog, sh, cam = VDensityTest.case(11, points=14, size=9)
        self.mesh, self.cam = mesh, cam
        self.vlog, self.sh = vlog, sh
        self.prep64 = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                     dtype=torch.float64)

    def test_the_image_is_vdensitys(self):
        import torch
        import trainer
        import vdensity
        p = {vdensity.KEY: torch.as_tensor(self.vlog), "sh": torch.as_tensor(self.sh)}
        with torch.no_grad():
            got = trainer.render_vertex(self.prep64, p, self.cam, backend="torch")
            want = vdensity.render(self.prep64, p, self.cam)
        torch.testing.assert_close(got, want, atol=1e-12, rtol=0)
        steep = {vdensity.KEY: torch.as_tensor(self.vlog * 40.0), "sh": p["sh"]}
        with torch.no_grad():
            torch.testing.assert_close(trainer.render_vertex(self.prep64, steep, self.cam, backend="torch"),
                                       vdensity.render(self.prep64, steep, self.cam), atol=1e-9, rtol=0)
        with self.assertRaises(ValueError):
            trainer.render_vertex(self.prep64, {"density": p[vdensity.KEY], "sh": p["sh"]}, self.cam, backend="torch")

    def test_the_gradients_are_autograds(self):
        """dL/d(vertex logs) and dL/d(SH) against float64 autograd through vdensity.render, for a random linear loss.
        With a vertex past the clamp (sigma e^30 around it) the clamped vertex gets none, and the rest agree to 1e-6:
        the kernels' dL/dtau of an opaque segment is C - prefix, rounding about 1e-16 in float64, and dtau/dl there is
        tau itself (about 1e10), the same amplification a per-tet log density has through dsigma/dparam = sigma."""
        import torch
        import trainer
        import vdensity
        G = torch.as_tensor(np.random.default_rng(12).normal(0, 1, (9, 9, 3)))

        def both(vlog):
            grads = []
            for f in (lambda q: trainer.render_vertex(self.prep64, q, self.cam, backend="torch"),
                      lambda q: vdensity.render(self.prep64, q, self.cam)):
                v = torch.tensor(vlog, requires_grad=True)
                s = torch.tensor(self.sh, requires_grad=True)
                (f({vdensity.KEY: v, "sh": s}) * G).sum().backward()
                grads.append((v.grad.clone(), s.grad.clone()))
            return grads
        (gv, gs), (wv, ws) = both(self.vlog)
        self.assertGreater(float(wv.abs().max()), 1e-3)
        torch.testing.assert_close(gv, wv, atol=1e-12, rtol=1e-9)
        torch.testing.assert_close(gs, ws, atol=1e-12, rtol=1e-9)
        steep = self.vlog.copy()
        steep[0] = 35.0
        (gv, gs), (wv, ws) = both(steep)
        torch.testing.assert_close(gv, wv, atol=1e-6, rtol=0)
        torch.testing.assert_close(gs, ws, atol=1e-12, rtol=1e-9)
        self.assertEqual((float(gv[0]), float(wv[0])), (0.0, 0.0))

    def test_jitter_moves_the_rays_and_float32_runs(self):
        import torch
        import tetref
        import trainer
        import vdensity
        prep = tetref.prepare(torch.as_tensor(self.mesh.vertices), torch.as_tensor(self.mesh.tets, dtype=torch.long))
        v = torch.tensor(self.vlog, dtype=torch.float32, requires_grad=True)
        p = {vdensity.KEY: v, "sh": torch.as_tensor(self.sh, dtype=torch.float32)}
        cam = dict(self.cam, jitter=torch.zeros(9, 9, 2, dtype=torch.float64))
        torch.testing.assert_close(trainer.render_vertex(prep, p, cam, backend="torch"),
                                   trainer.render_vertex(prep, p, self.cam, backend="torch"), atol=1e-6, rtol=0)
        off = dict(self.cam, jitter=torch.full((9, 9, 2), 0.3, dtype=torch.float64))
        img = trainer.render_vertex(prep, p, off, backend="torch")
        with torch.no_grad():
            moved = float((img - trainer.render_vertex(prep, p, self.cam, backend="torch")).abs().max())
        self.assertGreater(moved, 1e-4)
        img.sum().backward()
        self.assertTrue(bool(torch.isfinite(v.grad).all()))


def spec_softplus_inverse(y: float) -> float:
    return float(y + math.log(-math.expm1(-y)))


class EdgeBallTest(unittest.TestCase):
    def test_rays_hit_the_solids_and_the_scene_loads(self):
        """A ray straight down onto a stud's centre ends on its cap; one down the slab's corner misses the studs and
        hits the slab's top; the camera's centre pixel sees a solid and its corner the background; the written scene
        loads, with fractional alpha where the box average straddles a silhouette."""
        import edgeball
        xy = edgeball.STUDS[0]
        o = np.array([[xy[0], xy[1], 1.0]])
        d = np.array([[0.0, 0.0, -1.0]])
        t, n, ring = edgeball.hit_stud(o, d, xy)
        self.assertAlmostEqual(float(t[0]), 1.0 - edgeball.STUD_TOP, places=12)
        np.testing.assert_allclose(n[0], [0, 0, 1])
        self.assertFalse(bool(ring[0]))
        centre, half, rot = edgeball.BOXES[0][:3]
        corner = np.array([[centre[0] - 0.95 * half[0], centre[1] + 0.95 * half[1], 1.0]])
        t_box, n_box, _, _ = edgeball.hit_box(corner, d, centre, half, rot)
        self.assertAlmostEqual(float(t_box[0]), 1.0 - (centre[2] + half[2]), places=12)
        np.testing.assert_allclose(n_box[0], [0, 0, 1], atol=1e-12)
        img = edgeball.render(edgeball.camera_gl(0.3, 0.45), 8, 2)
        self.assertEqual(img.shape, (16, 16, 4))
        self.assertEqual(img[8, 8, 3], 1.0)
        self.assertEqual(img[0, 0, 3], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            sc = edgeball.write_scene(Path(tmp), size=12, train=6, test=3, sub=4)
            tr = blender.load_split(sc, "train", 12)
            te = blender.load_split(sc, "test", 12)
            self.assertEqual((tr.images.shape, te.images.shape), ((6, 12, 12, 3), (3, 12, 12, 3)))
            import errsplit
            a = errsplit.alphas(sc, "train", 12, tr.names)[tr.names[0]]
            self.assertTrue(((a > 0) & (a < 1)).any())
            self.assertEqual(edgeball.write_scene(Path(tmp), size=12, train=6, test=3, sub=4), sc)

    def test_the_gate_runs_a_base_and_a_layout(self):
        """edgegate's two runs on a tiny edge ball: each row has the three parts and errsplit's three classes."""
        import edgeball
        import edgegate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = edgeball.write_scene
            edgeball.write_scene = lambda r, size=12, **kw: real(r, size=size, train=36, test=3, sub=2)
            try:
                b = edgegate.base(root, "b", 0, size=12, iterations=40, max_tets=2000, points=150, until=20, every=20)
                lay = edgegate.layout(root, root / "b-0", "vertex", 0, iterations=10, size=12)
                col = edgegate.layout(root, root / "b-0", "vertex", 0, iterations=10, size=12, color="vertex")
                dis = edgegate.layout(root, root / "b-0", "vertex", 0, iterations=10, size=12, distortion=0.01)
            finally:
                edgeball.write_scene = real
        for row in (b, lay, col):
            self.assertEqual({"test", "train", "heldout"} <= set(row), True)
            for part in ("test", "train", "heldout"):
                self.assertEqual(len(row[part]["edges"]), 3)
        self.assertEqual(lay["tets"], b["tets"])
        self.assertEqual((lay["color"], col["color"]), ("tet", "vertex"))
        self.assertEqual(set(col["test"]["edge_parts"]), {"rim", "interior"})
        self.assertEqual(dis["distortion"], 0.01)
        self.assertGreater(dis["distortion_mean"]["first_100"], 0.0)
        self.assertNotIn("distortion", lay)


class ErrSplitTest(unittest.TestCase):
    """errsplit.py (numpy and Pillow): disjoint classes that cover the image, and error put in one class lands there."""

    @classmethod
    def setUpClass(cls):
        import errsplit
        cls.es = errsplit
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scene = Path(cls.tmp.name) / "box"
        (cls.scene / "test").mkdir(parents=True)
        from PIL import Image
        frames = []
        for k in range(2):
            rgba = np.zeros((40, 40, 4), np.uint8)
            rgba[..., :3] = 255
            rgba[10:30, 14 + k:34 + k, :3] = 128  # a flat grey square, fully opaque, on transparent white
            rgba[10:30, 14 + k:34 + k, 3] = 255
            Image.fromarray(rgba, "RGBA").save(cls.scene / "test" / f"r_{k}.png")
            frames.append({"file_path": f"./test/r_{k}", "transform_matrix": np.eye(4).tolist()})
        (cls.scene / "transforms_test.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def photos(self):
        data = blender.load_split(self.scene, "test", 20)
        a = self.es.alphas(self.scene, "test", 20, data.names)
        return data, data.images.astype(np.float64) / 255.0, np.stack([a[n] for n in data.names])

    def test_classes(self):
        _, photos, a = self.photos()
        cls = self.es.classes(photos[0], a[0])
        names = self.es.CLASSES
        self.assertEqual(set(np.unique(cls)), {0, 1, 2})
        self.assertEqual(cls[0, 0], names.index("outside"))
        self.assertEqual(cls[10, 12], names.index("inside"))  # the square's middle, 3 px from its border
        self.assertEqual(cls[5, 7], names.index("edges"))  # on the border
        self.assertEqual(cls[5, 4], names.index("edges"))  # within EDGE_RADIUS of it
        self.assertEqual(cls[5, 3], names.index("outside"))

    def test_error_lands_in_its_class(self):
        _, photos, a = self.photos()
        for name, (r, c) in (("outside", (1, 1)), ("inside", (10, 12)), ("edges", (5, 7))):
            renders = photos.copy()
            renders[:, r, c] -= 0.2
            res = self.es.split(photos, renders, a)
            got = res["classes"][name]
            self.assertAlmostEqual(got["error_share"], 1.0, msg=name)
            self.assertAlmostEqual(got["psnr_without"], self.es.PSNR_CAP, msg=name)
            self.assertAlmostEqual(got["gain_db"], self.es.PSNR_CAP - res["psnr"], msg=name)
            self.assertAlmostEqual(sum(x["pixel_share"] for x in res["classes"].values()), 1.0)
            self.assertAlmostEqual(res["outside_darker_share"], 1.0 if name == "outside" else 0.0)
            # each view's PSNR is quality.psnr's: an MSE of 0.04 over one pixel of 400
            self.assertAlmostEqual(res["psnr"], -10 * math.log10(0.04 / 400), places=6)

    def test_run_writes_the_report_and_figures(self):
        data, photos, _ = self.photos()
        out = Path(self.tmp.name) / "out"
        renders = Path(self.tmp.name) / "test-000100.npz"
        imgs = data.images.copy()
        imgs[:, 0:3, 0:3] = 200
        np.savez(renders, names=np.array(data.names), images=imgs)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(self.es.main(["--scene-dir", str(self.scene), "--renders", str(renders), "--out",
                                           str(out), "--figure-views", "r_1"]), 0)
        self.assertIn("test-000100.npz", json.loads(printed.getvalue()))
        rep = json.loads((out / "errsplit.json").read_text())
        res = rep["renders"]["test-000100.npz"]
        self.assertEqual(res["names"], ["r_0", "r_1"])
        self.assertAlmostEqual(res["classes"]["outside"]["error_share"], 1.0)
        self.assertTrue((out / "r_1-test-000100.png").exists())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.es.main(["--scene-dir", str(self.scene), "--renders", str(out / "nope.npz"),
                                           "--out", str(out)]), 1)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class MovingTest(unittest.TestCase):
    """Stage 2 step 3 (moving.py): budgets, the inversion guard, rebuilds and their transfer, the freeze."""

    @classmethod
    def setUpClass(cls):
        import torch
        import fit
        import moving
        cls.torch, cls.fitmod, cls.moving = torch, fit, moving
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.scene = write_ball_scene(cls.root)
        cls.recipe = fit.merged({"size": SIZE, "iterations": 60, "points": 300, "snapshots": [30],
                                 "lr_density": 0.1, "lr_sh0": 0.05, "lr_sh1": 0.02, "renderer": "torch",
                                 "crosscheck_every": 30, "vertices": {"freeze_last": 10, "async": False}})
        # A mesh that is its own Delaunay triangulation at float32 vertices, so a rebuild of it at rest is exact.
        m = tetmesh.build(200, seed=3)
        cls.mesh = moving.triangulate(m.vertices, tetmesh.EXTENT)
        cls.train = blender.load_split(cls.scene, "train", SIZE)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def new_fit(self, **vertices):
        recipe = dict(self.recipe, vertices=self.moving.merged(dict(self.recipe["vertices"], **vertices)))
        f = self.fitmod.Fit(recipe, self.mesh, "cpu")
        log = {}
        f.motion = self.moving.Motion(f, recipe["vertices"], recipe["iterations"], log)
        return f, log

    def step(self, f, it=0):
        import tetloop
        img = f.render(tetloop.camera(self.train, it % len(self.train.names)))
        gt = self.torch.as_tensor(self.train.images[it % len(self.train.names)]).float() / 255.0
        f.optimizer.zero_grad(set_to_none=True)
        ((img - gt).abs().mean()).backward()
        f.optimizer.step()
        f.motion.step(it)

    def test_the_rate_is_scaled_to_the_cube(self):
        f, log = self.new_fit()
        self.assertAlmostEqual(log["vertices"]["lr_scaled"], 2e-4 * 2 * tetmesh.EXTENT)
        self.assertEqual(log["vertices"]["edge"], 3.0)

    def test_a_rebuild_at_rest_changes_nothing(self):
        """Zero motion: the rebuilt mesh, the image, every param and every moment, bit for bit."""
        torch = self.torch
        import tetloop
        f, log = self.new_fit()
        for p in f.params.values():
            p.grad = torch.randn_like(p)
        f.optimizer.step()
        cam = tetloop.camera(self.train, 0)
        with torch.no_grad():
            before = f.render(cam).clone()
        params = {k: v.detach().clone() for k, v in f.params.items()}
        moments = {k: {m: f.optimizer.state[p][m].clone() for m in ("exp_avg", "exp_avg_sq")} for k, p in f.params.items()}
        tets = f.mesh.tets.copy()
        f.motion.rebuild_now(1)
        self.assertEqual(log["vertices"]["rebuilds"][-1]["matched"], 1.0)
        self.assertEqual(log["vertices"]["rebuilds"][-1]["lag_iterations"], 0)  # asked and applied at once
        np.testing.assert_array_equal(f.mesh.tets, tets)
        with torch.no_grad():
            self.assertTrue(torch.equal(f.render(cam), before))
        for k, p in f.params.items():
            self.assertTrue(torch.equal(p.detach(), params[k]), k)
            for m in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(f.optimizer.state[p][m], moments[k][m]), (k, m))

    def test_steps_stay_inside_their_budgets_and_the_cube(self):
        torch = self.torch
        f, log = self.new_fit(lr=5e-2, rebuild_min=1000, rebuild_max=1000, rebuild_used=1.0)
        for it in range(5):
            self.step(f, it)
            d = (f.motion.verts.detach() - f.motion.anchor).norm(dim=1)
            self.assertTrue(bool((d <= f.motion.budgets * (1 + 1e-5) + 1e-7).all()))
            self.assertTrue(bool((f.motion.verts.detach().abs() <= tetmesh.EXTENT).all()))
            self.assertTrue(torch.equal(f.motion.verts.detach()[:8], f.motion.anchor[:8]))  # corners fixed

    def test_the_guard_undoes_an_inverting_step(self):
        torch = self.torch
        f, log = self.new_fit(budget=50.0, lr=1.0, rebuild_min=1000, rebuild_max=1000, rebuild_used=1.0)
        for it in range(6):
            self.step(f, it)
            self.assertTrue(bool((f.motion.volumes(f.motion.verts.detach()) > 0).all()))
        self.assertGreater(log["vertices"]["guard_undos"], 0)

    def test_log_density_keeps_sigma_through_a_sync_and_a_swap(self):
        """refine-js-logd-move5: sigma = exp(param) moves with its tet; no size rescale, unlike tau. A sync keeps every
        sigma; a swap gives each matched tet its own and each new tet its source's; tetref still renders the saved
        softplus raw density as the trainer renders sigma after motion."""
        torch = self.torch
        vertices = self.moving.merged(dict(self.recipe["vertices"], revert="local", guard="local", budget=0.5,
                                           degenerate=True, degenerate_rule="anchor", orient="index"))
        recipe = self.fitmod.merged(dict(self.recipe, density_param="log", nonfinite="mask", vertices=vertices))
        f = self.fitmod.Fit(recipe, self.mesh, "cpu")
        log = {}
        f.motion = self.moving.Motion(f, recipe["vertices"], recipe["iterations"], log)
        with torch.no_grad():
            f.params["density"].add_(torch.linspace(-2, 3, len(self.mesh.tets)))
        sig = f.sigma().detach().clone()
        f.motion.sync()
        self.assertTrue(torch.equal(f.sigma().detach(), sig))
        rng = np.random.default_rng(5)
        with torch.no_grad():  # inside vertices off their Delaunay positions, so some tets change
            f.motion.verts[8:] += torch.as_tensor(rng.normal(0, 0.03, (len(self.mesh.vertices) - 8, 3)),
                                                  dtype=f.motion.verts.dtype)
        snap = f.motion.positions()
        new = self.moving.triangulate(snap, tetmesh.EXTENT)
        old_tets = f.mesh.tets.copy()
        index = refine.match_tets(old_tets, new.tets)
        matched = index >= 0
        self.assertTrue(matched.any() and not matched.all())
        f.motion.swap(new, snap, 0, 1, 0.0)
        r = log["vertices"]["rebuilds"][-1]
        self.assertFalse(r["reverted"] or r["local"])
        np.testing.assert_array_equal(f.mesh.tets, new.tets)
        after = f.sigma().detach()
        self.assertTrue(torch.equal(after[torch.as_tensor(matched)], sig[torch.as_tensor(index[matched])]))
        old_sig = set(sig.tolist())  # a new tet takes some old tet's sigma, bit for bit
        self.assertTrue(all(x in old_sig for x in after[torch.as_tensor(~matched)].tolist()))
        torch.testing.assert_close(torch.nn.functional.softplus(f.raw_density()), after, rtol=1e-5, atol=1e-6)
        out = self.root / "logd-move5"
        self.fitmod.run(self.scene, out, recipe, "cpu")
        flog = json.loads((out / "fit.json").read_text())
        self.assertTrue(flog["complete"])
        self.assertGreater(len(flog["vertices"]["rebuilds"]), 0)
        for c in flog["crosscheck"]:
            self.assertGreater(c["psnr"], self.fitmod.CROSSCHECK_DB)

    def test_a_swap_inverted_at_the_current_positions_reverts(self):
        torch = self.torch
        f, log = self.new_fit()
        snap = f.motion.positions().copy()
        new = self.moving.triangulate(snap, tetmesh.EXTENT)
        with torch.no_grad():  # move an inside vertex far past its star, as no budget would allow
            f.motion.verts[8] = -f.motion.verts[8]
        f.motion.swap(new, snap, 0, 1, 0.0)
        self.assertEqual(log["vertices"]["swap_reverts"], 1)
        self.assertTrue(log["vertices"]["rebuilds"][-1]["reverted"])
        np.testing.assert_array_equal(f.motion.positions(), snap)
        self.assertTrue((tetmesh.signed_volumes(f.mesh.vertices, f.mesh.tets) > 0).all())

    def test_a_nonfinite_gradient_or_step_never_reaches_the_vertices(self):
        """refine-jit-move2-lego (a33f559) died on a vertex the depth test refused, inside the cube: a NaN."""
        torch = self.torch
        f, log = self.new_fit(revert="local", guard="local", budget=0.5)
        m = f.motion
        self.step(f, 0)  # Adam has moments now
        m.verts.grad = torch.zeros_like(m.verts)
        m.verts.grad[9:] = 1e-3
        m.verts.grad[8] = float("nan")
        m.verts.grad[10, 1] = float("inf")
        m.step(1)
        self.assertTrue(bool(torch.isfinite(m.verts).all()))
        self.assertEqual(log["vertices"]["nonfinite_grads"], 2)
        # A step Adam itself makes non-finite: undone whole, counted, the moments of those vertices zeroed.
        prev = m.verts.detach().clone()
        m.verts.grad = torch.full_like(m.verts, 1e-3)
        real = m.opt.step

        def poisoned():
            real()
            with torch.no_grad():
                m.verts[12] = float("nan")
        m.opt.step = poisoned
        m.step(2)
        self.assertTrue(torch.equal(m.verts.detach(), prev))
        self.assertEqual(log["vertices"]["nonfinite_steps"], 1)
        self.assertEqual(float(m.opt.state[m.verts]["exp_avg_sq"][12].abs().sum()), 0.0)
        with torch.no_grad():  # and the guard's volume test refuses NaN: the local guard sends it back
            m.verts[13] = float("nan")
            self.assertFalse(m.guard(prev))
        self.assertTrue(torch.equal(m.verts.detach()[13], prev[13]))
        self.assertTrue(bool(torch.isfinite(m.verts).all()))

    def test_a_tet_made_degenerate_counts_as_inverted(self):
        """"degenerate": a step that leaves a tet positive but under the height floor is sent back like an
        inverting one; a tet already under the floor at the step's start is not."""
        torch = self.torch
        for degenerate in (True, False):
            f, log = self.new_fit(guard="local", degenerate=degenerate)
            m = f.motion
            tets = np.asarray(f.mesh.tets)
            pos = m.positions().astype(np.float64)
            t = int(np.nonzero((tets == 8).any(1))[0][0])
            j = int(np.nonzero(tets[t] == 8)[0][0])
            face = [tets[t][k] for k in range(4) if k != j]
            n = np.cross(pos[face[1]] - pos[face[0]], pos[face[2]] - pos[face[0]])
            n /= np.linalg.norm(n)
            toward = -np.sign(np.dot(pos[8] - pos[face[0]], n)) * n  # toward the opposite face
            star = refine.vertex_budgets(pos, tets, 1.0)[8]
            with torch.no_grad():
                prev = m.verts.detach().clone()
                m.verts[8] += torch.as_tensor(0.1 * star * toward, dtype=m.verts.dtype)
            now = m.positions().astype(np.float64)
            self.assertTrue((tetmesh.signed_volumes(now, tets) > 0).all())  # nothing inverted
            h_prev = refine.tet_heights(prev.double().numpy(), tets).min(1)
            h_now = refine.tet_heights(now, tets).min(1)
            m.h_floor = float(h_now[t]) * 1.0001
            self.assertGreater(h_prev[t], m.h_floor)  # tet t went under the floor in this step
            self.assertTrue((h_prev < m.h_floor).any())  # and some tets were under it already: exempt
            np.testing.assert_array_equal(m.degenerate_mask(m.verts.detach()).numpy(),
                                          self.moving.degenerate_np(now, tets, m.vol_floor, m.h_floor))
            with torch.no_grad():
                self.assertFalse(m.guard(prev))
            moved_back = torch.equal(m.verts.detach()[8], prev[8])
            self.assertEqual(moved_back, degenerate, degenerate)

    def test_the_anchor_rule_holds_a_hard_floor_and_does_not_compound(self):
        """degenerate_rule "anchor": no tet may be moved under H_HARD unless it was already under it at the anchor,
        and then not lower; floors and exemptions are the anchor's, computed once per swap."""
        torch = self.torch
        f, log = self.new_fit(guard="local", degenerate=True, degenerate_rule="anchor")
        m = f.motion
        tets = np.asarray(f.mesh.tets)
        self.assertEqual((len(m.anchor_degenerate), len(m.anchor_h)), (len(tets), len(tets)))
        pos = m.positions().astype(np.float64)
        t = int(np.nonzero((tets == 8).any(1))[0][0])
        j = int(np.nonzero(tets[t] == 8)[0][0])
        face = [tets[t][k] for k in range(4) if k != j]
        n = np.cross(pos[face[1]] - pos[face[0]], pos[face[2]] - pos[face[0]])
        n /= np.linalg.norm(n)
        toward = -np.sign(np.dot(pos[8] - pos[face[0]], n)) * n
        star = refine.vertex_budgets(pos, tets, 1.0)[8]
        with torch.no_grad():
            prev = m.verts.detach().clone()
            m.verts[8] += torch.as_tensor(0.1 * star * toward, dtype=m.verts.dtype)
        now = m.positions().astype(np.float64)
        self.assertTrue((tetmesh.signed_volumes(now, tets) > 0).all())
        h_now = refine.tet_heights(now, tets).min(1)
        h_anchor = m.anchor_h.numpy()
        old = self.moving.H_HARD
        try:
            self.moving.H_HARD = float(h_now[t]) * 1.0001  # tet t went under the hard floor in this step
            self.assertGreater(h_anchor[t], self.moving.H_HARD)
            with torch.no_grad():
                self.assertFalse(m.guard(prev))
            self.assertTrue(torch.equal(m.verts.detach()[8], prev[8]))
            # already under the floor at the anchor, and not shrunk below it: exempt
            with torch.no_grad():
                m.verts[8] += torch.as_tensor(0.1 * star * toward, dtype=m.verts.dtype)
                star_t = torch.as_tensor(np.nonzero((tets == 8).any(1))[0])
                m.anchor_h[star_t] = torch.as_tensor(h_now[star_t.numpy()] * 0.5, dtype=m.anchor_h.dtype)
                m.anchor_degenerate[star_t] = True
                self.assertFalse(m.guard(prev))
            self.assertFalse(torch.equal(m.verts.detach()[8], prev[8]))  # kept its step
        finally:
            self.moving.H_HARD = old

    def test_motion_times_its_phases(self):
        f, log = self.new_fit(rebuild_min=1, rebuild_max=1)
        for it in range(3):
            self.step(f, it)
        sec = log["vertices"]["seconds"]
        self.assertGreater(sec["step"], 0.0)
        self.assertGreaterEqual(sec["step"], sec["guard"])
        self.assertGreater(sec["swap"], 0.0)

    def test_slivers_are_counted(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1e-9], [2, 0, 0], [0, 2, 0], [0, 0, 2]], float)
        tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 5, 6, 7], [1, 5, 6, 7]])
        self.assertEqual(self.moving.slivers(v, tets), 1)  # the flat one over the base triangle
        self.assertEqual(self.moving.slivers(v, tets[:0]), 0)

    def test_a_requests_positions_do_not_follow_the_vertices(self):
        """On the CPU .numpy() shares the tensor's memory: the request's snapshot must be a copy."""
        torch = self.torch
        f, log = self.new_fit(lag_min=1000)
        m = f.motion
        m.request(1)
        snap = m.pending[3].copy()
        with torch.no_grad():
            m.verts[8:] += 1e-3
        np.testing.assert_array_equal(m.pending[3], snap)
        self.assertFalse(torch.equal(m.pending_snap, m.verts.detach()))

    def test_a_local_guard_undoes_only_the_inverting_vertices(self):
        torch = self.torch
        for guard in ("local", "all"):
            f, log = self.new_fit(guard=guard)
            m = f.motion
            with torch.no_grad():
                prev = m.verts.detach().clone()
                m.verts[8:] += 1e-6  # a harmless shift of every inside vertex
                m.verts[8] = -prev[8]  # and one far past its star
                undone = m.guard(prev)
            v = m.verts.detach()
            self.assertTrue(bool((m.volumes(v) > 0).all()), guard)
            self.assertTrue(torch.equal(v[8], prev[8]), guard)
            star = set(m.tets[(m.tets == 8).any(1)].reshape(-1).tolist())
            far = [i for i in range(9, len(v)) if i not in star]
            if guard == "local":
                self.assertFalse(undone)
                self.assertEqual((log["vertices"]["guard_local"], log["vertices"]["guard_undos"]), (1, 0))
                self.assertTrue(bool((v[far] != prev[far]).all()))  # the rest keep their step
            else:
                self.assertTrue(undone)
                self.assertTrue(torch.equal(v, prev))

    def test_a_local_revert_keeps_the_motion_away_from_the_inversion(self):
        torch = self.torch
        f, log = self.new_fit(revert="local")
        m = f.motion
        snap = m.positions().copy()
        new = self.moving.triangulate(snap, tetmesh.EXTENT)
        with torch.no_grad():
            m.verts[8:] += 1e-6
            m.verts[8] = -m.verts[8]
        now = m.positions().copy()
        m.swap(new, snap, 0, 1, 0.0)
        r = log["vertices"]["rebuilds"][-1]
        self.assertTrue(r["local"] and not r["reverted"])
        self.assertGreater(r["inverted"], 0)
        self.assertEqual(log["vertices"]["swap_reverts"], 0)
        pos = m.positions()
        np.testing.assert_array_equal(pos[8], snap[8])
        kept = np.all(pos == now, axis=1)
        self.assertGreater(kept.sum(), len(pos) // 2)  # most vertices keep the motion made while Qhull ran
        self.assertEqual(r["vertices_back"], int((~kept).sum()))
        self.assertLess(r["lost_sum"], r["moved_sum"])
        self.assertTrue((tetmesh.signed_volumes(f.mesh.vertices, f.mesh.tets) > 0).all())

    def test_a_pending_budget_holds_the_vertices_near_the_request(self):
        torch = self.torch
        f, log = self.new_fit(lr=5e-2, pending_budget=0.5, lag_min=1000, rebuild_min=1, rebuild_max=1)
        m = f.motion
        self.step(f, 0)  # asks for a rebuild, which lag_min holds back
        self.assertIsNotNone(m.pending)
        snap = m.pending_snap.clone()
        for it in range(1, 4):
            self.step(f, it)
            d = (m.verts.detach() - snap).norm(dim=1)
            self.assertTrue(bool((d <= 0.5 * m.budgets * (1 + 1e-5) + 1e-7).all()))
        self.assertEqual(len(log["vertices"]["rebuilds"]), 0)
        self.assertGreater(len(log["vertices"]["at_budget"]), 0)

    def test_a_fit_moves_rebuilds_freezes_and_ends_delaunay(self):
        import tetloop
        out = self.root / "fit"
        self.fitmod.run(self.scene, out, self.recipe, "cpu")
        log = json.loads((out / "fit.json").read_text())
        v = log["vertices"]
        self.assertTrue(log["complete"])
        self.assertGreater(len(v["rebuilds"]), 2)
        self.assertEqual(v["freeze"]["iteration"], 50)
        self.assertIn("revert_share", v)
        self.assertTrue(all("slivers" in r for r in v["rebuilds"]))
        snap = log["snapshots"][-1]
        mesh = tetmesh.load(out / snap["mesh"])
        self.assertTrue((tetmesh.signed_volumes(mesh.vertices, mesh.tets) > 0).all())
        again = self.moving.triangulate(mesh.vertices, tetmesh.EXTENT)
        self.assertTrue((refine.match_tets(mesh.tets, again.tets) >= 0).all())  # the final mesh is Delaunay
        first = tetmesh.load(out / log["snapshots"][0]["mesh"])  # no refinement here: the same vertex set
        self.assertEqual(len(first.vertices), len(mesh.vertices))
        moved = np.abs(mesh.vertices - first.vertices).max(axis=1)
        self.assertGreater(moved.max(), 0.0)
        self.assertEqual(moved[:refine.CORNERS].max(), 0.0)  # the cube's corners stay put
        for c in log["crosscheck"]:
            self.assertGreater(c["psnr"], self.fitmod.CROSSCHECK_DB)
        self.assertGreater(tetloop.evaluate(__import__("tetref"), self.scene, out / snap["mesh"], out / snap["model"],
                                            "test", "cpu")["psnr"], 10.0)

    def test_refusals(self):
        m = self.fitmod.merged
        for bad in ({"vertices": {}, "renderer": "tetref"}, {"vertices": {"nope": 1}, "renderer": "torch"},
                    {"vertices": {"freeze_last": 20000}, "renderer": "torch"},
                    {"vertices": {"budget": 0}, "renderer": "torch"},
                    {"vertices": {"guard": "some"}, "renderer": "torch"}, {"vertices": {"revert": 1}, "renderer": "torch"},
                    {"vertices": {"pending_budget": 0}, "renderer": "torch"},
                    {"vertices": {"lag_min": -1}, "renderer": "torch"},
                    {"vertices": {"degenerate": 1}, "renderer": "torch"},
                    {"vertices": {"degenerate_rule": "start"}, "renderer": "torch"},
                    {"vertices": {"orient": "auto"}, "renderer": "torch"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                m(bad)


@unittest.skipUnless(HAVE_TORCH, "torch")
class StageMemoryTest(unittest.TestCase):
    def test_a_stage_releases_the_cache_before_its_peaks_reset(self):
        # refine-js-logd-vden-lego: without the release, reserved kept stage 1's high-water mark through stage 5
        import torch
        import fit
        calls = []
        names = ("synchronize", "empty_cache", "reset_peak_memory_stats")
        saved = {n: getattr(torch.cuda, n) for n in names}
        try:
            for n in names:
                setattr(torch.cuda, n, lambda *a, _n=n, **k: calls.append(_n))
            fit.fresh_stage_memory()
        finally:
            for n, f in saved.items():
                setattr(torch.cuda, n, f)
        self.assertEqual(calls, list(names))


class InsideGapTest(unittest.TestCase):
    """insidegap.py (numpy only; Book, 2026-11-26, after Jobs A and B): per gap third, a set's pooled inside PSNR
    against the reference's, from errsplit.json rows and camgap's gaps."""

    def setUp(self):
        import insidegap
        self.ig = insidegap
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.scene = self.root / "ring"
        self.scene.mkdir()
        f = CamGapTest.frame
        train = [f("train", f"r_{k}", 60 * k, 0) for k in range(6)]  # r_1 held out
        test = [f("test", f"r_{k}", 0, 10 * k) for k in range(6)]  # gaps 0, 10, ..., 50 degrees
        for split, frames in (("train", train), ("test", test)):
            (self.scene / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))

    def tearDown(self):
        self.tmp.cleanup()

    def errsplit(self, name, inside_sse, names, extra=False):
        rows = [{"psnr": 30.0 + k, "inside": {"pixels": 100, "sse": e}, "edges": {"pixels": 50, "sse": 1.0},
                 "outside": {"pixels": 10, "sse": 0.0}} for k, e in enumerate(inside_sse)]
        renders = {"test-040000.npz": {"names": names, "per_view": rows}}
        if extra:
            renders["test-010000.npz"] = {"names": names, "per_view": rows}
        path = self.root / f"{name}.json"
        path.write_text(json.dumps({"renders": renders}))
        return str(path)

    def test_thirds_and_the_reference(self):
        names = [f"r_{k}" for k in range(6)]
        ref = self.errsplit("s1", [1.0] * 6, names, extra=True)
        far = self.errsplit("s0", [2.0, 2.0, 1.0, 1.0, 0.5, 0.5], names)  # loses near, wins far
        held_ref = self.errsplit("h1", [1.0], ["r_1"])
        held = self.errsplit("h0", [4.0], ["r_1"])
        with self.assertRaises(ValueError):  # two renders, none named
            self.ig.run(self.scene, [("s1", ref, None), ("s0", far, None)], self.root / "o", "s1", [1])
        rep = self.ig.run(self.scene, [("s1", ref + "::test-040000.npz", held_ref), ("s0", far, held),
                                       ("gs", far, None)], self.root / "out", "s1", [1])
        t = rep["groups"]["test"]
        self.assertEqual((t["views"], [x["views"] for x in t["thirds"]]), (6, [2, 2, 2]))
        self.assertAlmostEqual(t["thirds"][0]["gap_deg"]["max"], 10.0, places=5)
        self.assertAlmostEqual(t["thirds"][0]["sets"]["s1"]["inside"], -10 * math.log10(1.0 / 100))
        a = t["against_reference"]["s0"]
        self.assertAlmostEqual(a["by_third"][0]["inside_db"], -10 * math.log10(2.0))
        self.assertAlmostEqual(a["by_third"][1]["inside_db"], 0.0)
        self.assertAlmostEqual(a["by_third"][2]["inside_db"], 10 * math.log10(2.0))
        self.assertEqual([x["inside_win_share"] for x in a["by_third"]], [0.0, 0.0, 1.0])
        self.assertAlmostEqual(a["by_third"][0]["edges_db"], 0.0)
        self.assertGreater(a["gap_vs_inside_db"]["spearman"], 0.9)
        self.assertEqual(rep["groups"]["heldout"]["sets"], ["s0", "s1"])  # gs has no held-out file
        self.assertAlmostEqual(rep["groups"]["heldout"]["against_reference"]["s0"]["by_third"][0]["inside_db"],
                               -10 * math.log10(4.0))
        self.assertTrue((self.root / "out" / "insidegap.json").exists())
        with self.assertRaises(ValueError):
            self.ig.run(self.scene, [("s0", far, None)], self.root / "o2", "s1", [1])  # no reference
        with self.assertRaises(ValueError):
            self.ig.run(self.scene, [("s1", ref + "::none.npz", None)], self.root / "o3", "s1", [1])
        argv = ["--scene-dir", str(self.scene), "--out", str(self.root / "cli"), "--reference", "s1", "--holdout", "1",
                "--set", "s1", ref + "::test-040000.npz", "-", "--set", "s0", far, "-"]
        self.assertEqual(self.ig.main(argv), 0)
        self.assertEqual(self.ig.main(argv[:-4] + ["--set", "s0", str(self.root / "none.json"), "-"]), 1)
        self.assertEqual(self.ig.main(["--scene-dir", str(self.scene), "--out", str(self.root / "x"), "--reference",
                                       "s1", "--holdout", "a", "--set", "s1", ref, "-"]), 2)


class CamGapTest(unittest.TestCase):
    """camgap.py (numpy only): the gap to the nearest fitted camera skips held-out ones, and the change's correlation
    with it comes out of the study's per-view scores."""

    @staticmethod
    def frame(split, name, azimuth, elevation, radius=4.0):
        a, e = math.radians(azimuth), math.radians(elevation)
        m = np.eye(4)
        m[:3, 3] = radius * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        return {"file_path": f"./{split}/{name}", "transform_matrix": m.tolist()}

    def setUp(self):
        import camgap
        self.cg = camgap
        self.tmp = tempfile.TemporaryDirectory()
        self.scene = Path(self.tmp.name) / "ring"
        self.scene.mkdir()
        train = [self.frame("train", f"r_{k}", 60 * k, 0) for k in range(6)]  # r_1 (azimuth 60) is held out
        test = [self.frame("test", "r_0", 0, 0), self.frame("test", "r_1", 60, 0), self.frame("test", "r_2", 0, 30)]
        for split, frames in (("train", train), ("test", test)):
            (self.scene / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))

        def score(test_psnr, held_psnr):
            return {"test": {"names": ["r_0", "r_1", "r_2"], "psnr_per_view": test_psnr},
                    "heldout": {"names": ["r_1"], "psnr_per_view": held_psnr}}
        self.study = {"arm": "a", "scene": "ring", "plan": {"merged": {"holdout": [1]}},
                      "snapshots": [{"iteration": 10, "score": score([30.0, 30.0, 30.0], [29.0])},
                                    {"iteration": 20, "score": score([31.0, 29.0, 30.0], [29.5])},
                                    {"iteration": 30, "score": None}]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_gaps_and_the_change(self):
        rep = self.cg.run(self.scene, self.study, Path(self.tmp.name) / "out", 10, 20)
        self.assertEqual(rep["fitted_views"], 5)
        self.assertAlmostEqual(rep["groups"]["fitted"]["gap_deg"]["median"], 60.0)  # to its nearest other fitted one
        rows = {r["name"]: r for r in rep["per_view"]["test"]}
        self.assertAlmostEqual(rows["r_0"]["gap_deg"], 0.0, places=5)
        self.assertAlmostEqual(rows["r_1"]["gap_deg"], 60.0, places=5)  # the held-out camera is not a neighbour
        self.assertAlmostEqual(rows["r_2"]["gap_deg"], 30.0, places=5)
        self.assertAlmostEqual(rows["r_2"]["elevation_deg"], 30.0, places=5)
        self.assertAlmostEqual(rows["r_1"]["distance"], 4.0)
        ch = rep["change"]["test"]
        self.assertAlmostEqual(ch["mean_db"], 0.0)
        self.assertAlmostEqual(ch["worse_share"], 1 / 3)
        self.assertAlmostEqual(ch["correlation"]["gap_deg"]["spearman"], -1.0)
        self.assertIsNone(ch["correlation"]["distance"]["pearson"])  # every camera at the same distance
        self.assertEqual([t["mean_db"] for t in ch["by_gap_third"]], [1.0, 0.0, -1.0])
        self.assertEqual([t["psnr_to"] for t in ch["by_gap_third"]], [31.0, 30.0, 29.0])  # the far third's level
        self.assertEqual([t["psnr_from"] for t in ch["by_gap_third"]], [30.0, 30.0, 30.0])
        held = rep["per_view"]["heldout"][0]
        self.assertEqual(held["name"], "r_1")
        self.assertAlmostEqual(held["gap_deg"], 60.0, places=5)
        self.assertAlmostEqual(rep["change"]["heldout"]["mean_db"], 0.5)
        self.assertTrue((Path(self.tmp.name) / "out" / "camgap.json").exists())

    def test_main_fails_on_an_unscored_snapshot(self):
        import contextlib
        import io
        path = Path(self.tmp.name) / "study.json"
        path.write_text(json.dumps(self.study))
        args = ["--scene-dir", str(self.scene), "--study", str(path), "--out", str(Path(self.tmp.name) / "o")]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.cg.main(args + ["--from", "10", "--to", "20"]), 0)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.cg.main(args + ["--from", "10", "--to", "30"]), 1)


@unittest.skipUnless(HAVE_TORCH, "needs torch (matrix_exp); CPU only")
class BakeTest(unittest.TestCase):
    """bake.py: a per-vertex model to per-tet density, the volume mean exact for any corner spread."""

    @classmethod
    def setUpClass(cls):
        import bake
        cls.bk = bake

    def test_the_volume_mean_is_exact(self):
        bk = self.bk
        rng = np.random.default_rng(0)
        x = rng.uniform(-20, 20, size=(50, 4))  # well separated: the explicit divided difference is accurate
        explicit = np.array([6 * sum(math.exp(r[i]) / np.prod([r[i] - r[j] for j in range(4) if j != i])
                                     for i in range(4)) for r in x])
        np.testing.assert_allclose(bk.volume_mean_exp(x), explicit, rtol=1e-9)
        same = np.array([[1.5] * 4, [-30.0] * 4, [30.0] * 4])
        np.testing.assert_allclose(bk.volume_mean_exp(same), np.exp(same[:, 0]), rtol=1e-12)
        near = 0.3 + np.array([[0.0, 1e-9, 2e-9, -1e-9]])  # where the explicit form cancels
        np.testing.assert_allclose(bk.volume_mean_exp(near), [math.exp(0.3)], rtol=1e-8)
        lam = rng.dirichlet(np.ones(4), size=400_000)  # uniform over the tet, in barycentric coordinates
        r = np.array([-3.0, 0.5, 2.0, 4.0])
        self.assertAlmostEqual(bk.volume_mean_exp(r[None])[0] / np.exp(lam @ r).mean(), 1.0, delta=0.01)

    def test_centroid_and_the_raw_density(self):
        bk = self.bk
        rng = np.random.default_rng(1)
        tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        vlog = rng.uniform(-5, 5, size=5)
        vol, cen = bk.tet_sigma(tets, vlog, "volume"), bk.tet_sigma(tets, vlog, "centroid")
        np.testing.assert_allclose(cen, np.exp(vlog[tets].mean(1)), rtol=1e-12)
        self.assertTrue((cen <= vol).all())  # Jensen
        clamped = bk.tet_sigma(np.array([[0, 1, 2, 3]]), np.array([40.0] * 4), "volume")
        np.testing.assert_allclose(clamped, [math.exp(30.0)], rtol=1e-12)  # clamped per vertex first
        with self.assertRaises(ValueError):
            bk.tet_sigma(tets, vlog, "mean")
        sigma = np.exp(np.linspace(-30, 30, 61))
        import torch
        back = torch.nn.functional.softplus(torch.as_tensor(bk.raw_of_sigma(sigma), dtype=torch.float64)).numpy()
        np.testing.assert_allclose(back, sigma, rtol=1e-6)

    def test_a_model_bakes_and_renders_as_its_field_where_the_field_is_flat(self):
        import torch
        import tetloop
        import tetref
        import vdensity
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        mesh = tetmesh.build(12, seed=5, extent=1.0)
        tetmesh.save(mesh, d / "mesh.npz")
        rng = np.random.default_rng(2)
        V, T = len(mesh.vertices), len(mesh.tets)
        sh = rng.normal(0.0, 0.3, size=(T, 4, 3)).astype(np.float32)
        meta = {"mesh_sha256": mesh.meta["sha256"], "iterations": 7, "recipe": {"x": 1}}
        vdensity.save_model(d / "flat.npz", {vdensity.KEY: np.full(V, 0.4, np.float32), "sh": sh}, meta)
        rep = self.bk.bake(d / "mesh.npz", d / "flat.npz", d / "baked.npz")
        self.assertEqual((rep["tets"], rep["mode"], rep["spread"]["1.0"]), (T, "volume", 0.0))
        params, got = tetloop.load_model(d / "baked.npz")
        self.assertEqual(vdensity.layout(params), "tet")
        self.assertEqual((got["iterations"], got["mesh_sha256"], got["baked"]),
                         (7, mesh.meta["sha256"], {"mode": "volume", "model": "flat.npz"}))
        np.testing.assert_allclose(torch.nn.functional.softplus(torch.as_tensor(params["density"])).numpy(),
                                   math.exp(0.4), rtol=1e-6)
        np.testing.assert_array_equal(params["sh"], sh)
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                  dtype=torch.float64)
        c2w = ring_camera_gl(0.7, elevation=0.5)
        cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(c2w)), "K": blender.intrinsics(ANGLE, 6, 6),
               "width": 6, "height": 6}
        a = vdensity.render(prepared, {vdensity.KEY: torch.full((V,), 0.4, dtype=torch.float64),
                                       "sh": torch.as_tensor(sh, dtype=torch.float64)}, cam)
        b = vdensity.render(prepared, {k: torch.as_tensor(v, dtype=torch.float64) for k, v in params.items()}, cam)
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)
        # refusals: a per-tet source, another mesh, an existing output (usage)
        with self.assertRaises(ValueError):
            self.bk.bake(d / "mesh.npz", d / "baked.npz", d / "again.npz")
        other = tetmesh.build(12, seed=6, extent=1.0)
        tetmesh.save(other, d / "other.npz")
        with self.assertRaises(ValueError):
            self.bk.bake(d / "other.npz", d / "flat.npz", d / "again.npz")
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.bk.main(["--mesh", str(d / "mesh.npz"), "--model", str(d / "flat.npz"),
                                           "--out", str(d / "baked.npz")]), 2)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(self.bk.main(["--mesh", str(d / "mesh.npz"), "--model", str(d / "flat.npz"),
                                           "--out", str(d / "c.npz"), "--mode", "centroid"]), 0)
        self.assertEqual(json.loads(printed.getvalue())["mode"], "centroid")


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class VertexColourTest(unittest.TestCase):
    """lindens' per-vertex colour (MEMO-edges.md's next lever 1): segment_b exact against quadrature, the render
    against the per-ray oracle and, under per-tet density, against tetref's own vertex-colour layout."""

    @staticmethod
    def case(seed: int, size: int = 7):
        rng = np.random.default_rng(seed)
        mesh = tetmesh.build(10, seed=seed, extent=1.0)
        V = len(mesh.vertices)
        vlog = rng.normal(0.0, 1.2, size=V) * (3.0 if seed == 2 else 1.0)
        vsh = rng.normal(0.0, 0.3, size=(V, 4, 3))
        vsh[:, 0] += 0.2
        c2w = ring_camera_gl(rng.uniform(0, 2 * math.pi), elevation=rng.uniform(0.2, 1.0))
        cam = {"w2c": np.linalg.inv(blender.opengl_to_opencv(c2w)), "K": blender.intrinsics(ANGLE, size, size),
               "width": size, "height": size}
        return mesh, vlog, vsh, cam, rng

    def test_segment_b_is_exact(self):
        """Against quadrature in tau (scipy), over entry log densities, slopes of both signs either side of Q_SMALL,
        and lengths; within 1e-7 relative or 1e-11 absolute (B tiny where tau is: M and exp(-X) cancel)."""
        import torch
        import lindens
        from scipy import integrate
        for L in (1e-3, 0.05, 1.0):
            for a in (-30.0, -8.0, -1.0, 0.5, 3.0, 8.0, 20.0):
                for q in (-40.0, -8.0, -1.0, -0.04, -1e-6, 0.0, 1e-6, 0.03, 0.06, 1.0, 8.0, 40.0):
                    if not -30 <= a + q <= 30:
                        continue
                    t = [torch.tensor([v], dtype=torch.float64) for v in (L, a, a + q)]
                    X, B = (x.item() for x in lindens.segment_b(*t))
                    p = L * math.exp(a)
                    top = min(X, 750.0)
                    M = integrate.quad(lambda s: math.exp(-s) / (p + q * s), 0, top, epsabs=1e-15, epsrel=1e-12,
                                       limit=1000, points=[min(top, x) for x in (1e-6, 1e-3, 1.0, 10.0)])[0]
                    want = M - math.exp(-X)
                    self.assertTrue(abs(B - want) <= max(1e-7 * abs(want), 1e-11), (L, a, q, B, want))
        # constant density: spec's linear_segment
        from tetref import spec
        X, B = lindens.segment_b(torch.tensor([0.4, 2.0], dtype=torch.float64),
                                 torch.tensor([0.3, -1.0], dtype=torch.float64),
                                 torch.tensor([0.3, -1.0], dtype=torch.float64))
        np.testing.assert_allclose(B.numpy(), spec.linear_segment(X.numpy())[1], rtol=1e-12)

    def test_gradients(self):
        import torch
        import lindens
        L = torch.tensor([0.05, 0.3, 1.0, 0.2, 0.1], dtype=torch.float64, requires_grad=True)
        a = torch.tensor([0.5, -2.0, 1.0, 3.0, -1.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([3.0, -6.0, 1.02, 2.99, -1.0], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda *x: lindens.segment_b(*x)[1], (L, a, b), eps=1e-6, atol=1e-7))
        z = torch.tensor([0.3, 5.0, 49.0, 51.0, 200.0, -0.3, -5.0, -49.0, -51.0, -300.0], dtype=torch.float64,
                         requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lindens.e1s, (z,), eps=1e-6, atol=1e-7))
        np.testing.assert_allclose(lindens.e1s_numpy(np.array([49.999999, -49.999999])),
                                   lindens.e1s_numpy(np.array([50.0, -50.0])), rtol=1e-6)  # the switch

    def test_the_render_is_the_oracle(self):
        import torch
        import tetref
        import lindens
        from tetref import spec
        for seed in (0, 1, 2):
            mesh, vlog, vsh, cam, rng = self.case(seed)
            prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                      dtype=torch.float64)
            img = lindens.render(prepared, "vertex", torch.as_tensor(vlog), torch.as_tensor(vsh), cam, color="vertex")
            ora = lindens.oracle_render(mesh.vertices, mesh.tets, vlog, vsh, cam)
            self.assertGreater(np.abs(ora - 1.0).max(), 0.3)  # the mesh is in the picture
            np.testing.assert_allclose(img.numpy(), ora, atol=1e-10)
            # per-tet density with vertex colour is tetref's own vertex layout
            ltet = rng.normal(0.0, 1.2, size=len(mesh.tets))
            a = lindens.render(prepared, "tet", torch.as_tensor(ltet), torch.as_tensor(vsh), cam, color="vertex")
            raw = torch.as_tensor([spec.softplus_inverse(math.exp(x)) for x in ltet], dtype=torch.float64)
            b = tetref.render(prepared, {"density": raw, "vertex_sh": torch.as_tensor(vsh)}, cam)
            np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-10)
        # differentiable in the field and the colours, through the render
        mesh, vlog, vsh, cam, _ = self.case(0, size=4)
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                  dtype=torch.float64)
        l = torch.tensor(vlog, requires_grad=True)
        s = torch.tensor(vsh, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda l, s: lindens.render(prepared, "vertex", l, s, cam, color="vertex"), (l, s), eps=1e-6, atol=1e-6))

    def test_edge_parts(self):
        import lindens
        photo = np.ones((1, 12, 12, 3))
        alpha = np.zeros((1, 12, 12))
        alpha[0, 2:10, 2:10] = 1.0
        photo[0, 2:10, 2:10] = 0.5
        photo[0, 2:10, 6:10] = 0.1  # a colour edge at column 6, inside the object
        render = photo.copy()
        render[0, 5, 6] += 0.2  # on the stripe, 4 px from the rim
        render[0, 2, 3] += 0.2  # on the rim
        parts = lindens.edge_parts(photo, render, alpha)
        self.assertAlmostEqual(parts["rim"]["error_share"] + parts["interior"]["error_share"], 1.0)
        self.assertAlmostEqual(parts["interior"]["error_share"], 0.5)
        self.assertAlmostEqual(parts["rim"]["pixel_share"] + parts["interior"]["pixel_share"], 1.0)


class ErrSplitEdgePartsTest(unittest.TestCase):
    """errsplit.split reports the edges class split into rim and interior (edge_parts, which lindens re-exports)."""

    def test_split_reports_edge_parts(self):
        import errsplit
        photo = np.ones((1, 12, 12, 3))
        alpha = np.zeros((1, 12, 12))
        alpha[0, 2:10, 2:10] = 1.0
        photo[0, 2:10, 2:10] = 0.5
        photo[0, 2:10, 6:10] = 0.1  # a colour edge inside the object
        render = photo.copy()
        render[0, 5, 6] += 0.2  # interior
        render[0, 2, 3] += 0.1  # rim
        res = errsplit.split(photo, render, alpha)
        parts = res["edge_parts"]
        self.assertAlmostEqual(parts["interior"]["error_share"], 0.8)  # 0.04 against 0.01
        self.assertAlmostEqual(parts["rim"]["error_share"], 0.2)
        self.assertAlmostEqual(parts["rim"]["pixel_share"] + parts["interior"]["pixel_share"], 1.0)
        if HAVE_TORCH:
            import lindens
            self.assertIs(lindens.edge_parts, errsplit.edge_parts)


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class DistortionTest(unittest.TestCase):
    """lindens.ray_distortion (MEMO-edges.md's rim candidate 2) against the double sum, and through the render."""

    def test_against_the_double_sum(self):
        import torch
        import lindens
        rng = np.random.default_rng(3)
        counts = [0, 1, 3, 5, 2]
        starts = torch.tensor(np.concatenate([[0], np.cumsum(counts)]), dtype=torch.long)
        n = int(sum(counts))
        w = torch.tensor(rng.uniform(0, 0.5, n), dtype=torch.float64)
        L = torch.tensor(rng.uniform(0.01, 0.3, n), dtype=torch.float64)
        mid = torch.zeros(n, dtype=torch.float64)
        k = 0
        for c in counts:  # contiguous segments front to back within each pixel
            t = 1.0 + rng.uniform(0, 0.1)
            for _ in range(c):
                mid[k] = t + L[k] / 2
                t += float(L[k])
                k += 1
        got = lindens.ray_distortion(w, mid, L, starts, len(counts)).numpy()
        want, k = [], 0
        for c in counts:
            sl = slice(k, k + c)
            ww, mm, ll = w[sl].numpy(), mid[sl].numpy(), L[sl].numpy()
            want.append(float((ww[:, None] * ww[None, :] * np.abs(mm[:, None] - mm[None, :])).sum()
                               + (ww * ww * ll).sum() / 3))
            k += c
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)

    def test_the_render_returns_it_and_keeps_the_image(self):
        import torch
        import tetref
        import lindens
        mesh, vlog, vsh, cam, _ = VertexColourTest.case(1)
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                  dtype=torch.float64)
        sh = torch.as_tensor(np.random.default_rng(4).normal(0, 0.3, (len(mesh.tets), 4, 3)))
        plain = lindens.render(prepared, "vertex", torch.as_tensor(vlog), sh, cam)
        img, dist = lindens.render(prepared, "vertex", torch.as_tensor(vlog), sh, cam, distortion=True)
        np.testing.assert_array_equal(img.numpy(), plain.numpy())
        self.assertEqual(tuple(dist.shape), (7, 7))
        self.assertTrue((dist >= 0).all() and (dist > 0).any())


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class TetrefVertexPortTest(unittest.TestCase):
    """The freeze port's S1 (decision 25): tetref.render of a vertex-density model is vdensity.render's image bit for
    bit, under per-tet colour and under per-vertex colour with the const term (the reference fits' own), in float32
    as score.py renders and in float64, so the reference's test means stand."""

    def test_tetref_is_vdensity_bit_for_bit(self):
        import torch
        import tetref
        import vdensity
        for seed in (0, 1, 2):
            mesh, vlog, vsh, cam, rng = VertexColourTest.case(seed, size=9)
            sh = rng.normal(0.0, 0.3, size=(len(mesh.tets), 4, 3))
            for dtype in (torch.float32, torch.float64):
                prepared = tetref.prepare(torch.as_tensor(mesh.vertices),
                                          torch.as_tensor(mesh.tets, dtype=torch.long), dtype=dtype)
                for key, colour, term in (("vertex_sh", vsh, "const"), ("sh", sh, "exact")):
                    with self.subTest(seed=seed, dtype=dtype, key=key):
                        p = {vdensity.KEY: torch.as_tensor(vlog, dtype=dtype), key: torch.as_tensor(colour, dtype=dtype)}
                        want = vdensity.render(prepared, p, cam, colour_term=term)
                        self.assertTrue(torch.equal(tetref.render(prepared, p, cam), want))
                        self.assertGreater(float((want - 1).abs().max()), 1e-3)


class RefBuildTest(unittest.TestCase):
    """refbuild (the freeze port's S4): a fit's snapshot made into the reference's freeze inputs: the mesh as it was,
    the model in tetloop's vertex layout with its log densities clipped to the render's clamp (the image unchanged
    bit for bit), and the fits record freezepkg reads."""

    def run_dir(self, root: Path, colour: str = "vertex", term: str = "const") -> Path:
        import vdensity
        mesh = tetmesh.build(12, seed=3, extent=1.0)
        rng = np.random.default_rng(5)
        V, T = len(mesh.vertices), len(mesh.tets)
        vlog = rng.normal(0.0, 1.0, V).astype(np.float32)
        vlog[:3] = [33.0, -41.0, 30.0]
        colour_arr = rng.normal(0.0, 0.3, (V if colour == "vertex" else T, 4, 3)).astype(np.float32)
        run = root / "refine-js-logd-vcol-lego"
        (run / "fit").mkdir(parents=True)
        tetmesh.save(mesh, run / "fit" / "mesh-x.npz")
        vdensity.save_model(run / "fit" / "model-040000.npz",
                            {vdensity.KEY: vlog, ("vertex_sh" if colour == "vertex" else "sh"): colour_arr},
                            {"recipe": {"colour_term": term, "size": 400}, "iterations": 40000,
                             "mesh_sha256": mesh.meta["sha256"]})
        score = {s: {"psnr": 30.0 + k, "ssim": 0.95, "views": 200 if s == "test" else 10, "psnr_per_view": [1.0]}
                 for k, s in enumerate(("test", "heldout", "train"))}
        snaps = [{"iteration": 10000, "model": "model-040000.npz", "mesh": "mesh-x.npz", "score": None},
                 {"iteration": 40000, "model": "model-040000.npz", "mesh": "mesh-x.npz", "score": score,
                  "lpips": {"views": 200, "lpips_vgg": 0.02}}]
        (run / "study.json").write_text(json.dumps({"scene": "lego", "arm": "refine-js-logd-vcol", "snapshots": snaps}))
        return run

    def test_a_reference_fit(self):
        import torch
        import tetref
        import tetloop
        import refbuild
        import scorechild
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = self.run_dir(tmp)
            rec = refbuild.build(run, "lego", tmp / "out")
            self.assertEqual(rec["clipped"], {"vertices": 2, "max_abs_before": 41.0})
            self.assertEqual(rec["quality"]["test"], {"psnr": 30.0, "ssim": 0.95, "views": 200})
            self.assertEqual(rec["quality"]["lpips"]["lpips_vgg"], 0.02)
            self.assertEqual(rec["source"]["iteration"], 40000)
            self.assertEqual(json.loads((tmp / "out" / "lego.json").read_text()), rec)
            mesh = tetmesh.load(tmp / "out" / "lego-mesh.npz")
            self.assertEqual(mesh.meta["sha256"], rec["mesh_sha256"])
            params, meta = tetloop.load_model(tmp / "out" / "lego-model.npz")
            self.assertEqual((meta["density"], meta["color"], meta["recipe"]["colour_term"]), ("vertex", "vertex", "const"))
            self.assertEqual(meta["reference"]["clipped"], 2)
            # The model file is agent-visible (frozen-models/lego.npz): no score in its meta.
            self.assertFalse([w for w in ("psnr", "ssim", "lpips", "quality") if w in json.dumps(meta).lower()])
            self.assertLessEqual(float(np.abs(params["vertex_log_density"]).max()), 30.0)
            orig, _ = tetloop.load_model(run / "fit" / "model-040000.npz")
            cam = VertexColourTest.case(0, size=9)[3]
            prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
            a = tetref.render(prepared, {k: torch.as_tensor(v) for k, v in orig.items()}, cam)
            b = tetref.render(prepared, {k: torch.as_tensor(v) for k, v in params.items()}, cam)
            self.assertTrue(torch.equal(a, b))  # the clip is the render's own clamp
            scorechild.check_model(tmp / "out" / "lego-model.npz", mesh,
                                   {"recipe": None, "mesh_sha256": mesh.meta["sha256"], "max_bytes": 1 << 30})
            with self.assertRaisesRegex(ValueError, "already holds"):
                refbuild.build(run, "lego", tmp / "out")
            with self.assertRaisesRegex(ValueError, "study, not"):
                refbuild.build(run, "ship", tmp / "out2")
            with self.assertRaisesRegex(ValueError, "no scored snapshot at 10000"):
                refbuild.build(run, "lego", tmp / "out3", iteration=10000)

    def test_only_decision_25s_layout(self):
        import refbuild
        for colour, term in (("tet", "exact"), ("vertex", "exact")):
            with self.subTest(colour=colour, term=term), tempfile.TemporaryDirectory() as tmp:
                run = self.run_dir(Path(tmp), colour, term)
                with self.assertRaisesRegex(ValueError, "not decision 25's layout"):
                    refbuild.build(run, "lego", Path(tmp) / "out")


class VertexColourTrainerTest(unittest.TestCase):
    """trainer.render_vertex with per-vertex colour (decision 23): the effective colour fed to the unchanged kernels.
    Torch backend here; the CUDA kernels' entry points are the same (calib_vcolour on the card)."""

    def setUp(self):
        import torch
        import tetref
        mesh, vlog, sh, cam = VDensityTest.case(11, points=14, size=9)
        self.mesh, self.cam, self.vlog, self.sh = mesh, cam, vlog, sh
        self.vsh = np.random.default_rng(5).normal(0.0, 0.3, (len(mesh.vertices), 4, 3))
        self.vsh[:, 0] += 0.2
        self.prep = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                   dtype=torch.float64)

    def test_the_image_and_gradients_are_vdensitys(self):
        import torch
        import trainer
        import vdensity
        p = {vdensity.KEY: torch.as_tensor(self.vlog), "vertex_sh": torch.as_tensor(self.vsh)}
        with torch.no_grad():
            torch.testing.assert_close(trainer.render_vertex(self.prep, p, self.cam, backend="torch"),
                                       vdensity.render(self.prep, p, self.cam), atol=1e-12, rtol=0)
        G = torch.as_tensor(np.random.default_rng(12).normal(0, 1, (9, 9, 3)))
        grads = []
        for f in (lambda q: trainer.render_vertex(self.prep, q, self.cam, backend="torch"),
                  lambda q: vdensity.render(self.prep, q, self.cam)):
            v = torch.tensor(self.vlog, requires_grad=True)
            s = torch.tensor(self.vsh, requires_grad=True)
            (f({vdensity.KEY: v, "vertex_sh": s}) * G).sum().backward()
            grads.append((v.grad.clone(), s.grad.clone()))
        (gv, gs), (wv, ws) = grads
        self.assertGreater(float(wv.abs().max()), 1e-3)
        torch.testing.assert_close(gv, wv, atol=1e-12, rtol=1e-9)
        torch.testing.assert_close(gs, ws, atol=1e-12, rtol=1e-9)

    def test_a_constant_colour_per_tet_is_the_tet_path(self):
        """Book (2026-11-26): corner colours equal within each tet give the per-tet path's image, to rounding."""
        import torch
        import trainer
        from tetref import vectorized as tv
        origin, dirs, w2c, K = tv.camera_rays(self.cam, torch.float64, "cpu")
        rgb = tv.colors(self.prep, torch.as_tensor(self.sh), origin)
        args = (self.prep["normals"].contiguous(), self.prep["offsets"].contiguous(),
                self.prep["heights"].contiguous(), self.prep["tets"], origin.contiguous(), dirs.contiguous(),
                tv.screen_boxes(self.prep, w2c, K, 9, 9), 9, 9, 1.0, "torch")
        v = torch.as_tensor(self.vlog)
        with torch.no_grad():
            per_tet = trainer.VertexComposite.apply(v, rgb.contiguous(), *args)
            corners = trainer.VertexComposite.apply(v, rgb[:, None, :].expand(-1, 4, -1).contiguous(), *args)
        torch.testing.assert_close(corners, per_tet, atol=1e-14, rtol=0)

    def test_the_small_slope_branch_has_its_gradient(self):
        import torch
        import vdensity
        X = torch.tensor([1e-6, 0.3, 2.0, 40.0, 0.0], dtype=torch.float64, requires_grad=True)
        q = torch.tensor([0.01, -0.04, 0.03, -0.02, 0.001], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(vdensity.mean_transmittance_small, (X, q), eps=1e-7, atol=1e-8))

    def test_e1s_is_scipys(self):
        import torch
        import lindens
        import vdensity
        z = np.concatenate([np.geomspace(1e-12, 49.99, 300), -np.geomspace(1e-12, 49.99, 300),
                            [50.0, -50.0, 80.0, -80.0, 1e3, -1e3, 0.999999, 1.0, 1.000001]])
        got = vdensity._e1s_forward(torch.tensor(z)).numpy()
        np.testing.assert_allclose(got, lindens.e1s_numpy(z), rtol=1e-13)


class StudyBudgetTest(unittest.TestCase):
    """study.py's refine budget is derived from the guard (Book, 2026-11-26): no arm's budget leaves room for the
    process's memory beyond reserved to reach LIMIT_MIB, and arm_plan refuses one that would."""

    def test_the_budget_stays_under_the_guard(self):
        import study
        self.assertEqual(study.MAX_BUDGET_MIB, study.LIMIT_MIB - study.CONTEXT_MIB - study.BUDGET_MARGIN_MIB)
        self.assertGreater(study.MAX_BUDGET_MIB, study.MIN_BUDGET_MIB)
        for name in study.ARMS:
            r = study.arm_plan(name)["merged"]["refine"]
            if r is not None:
                self.assertLessEqual(r["budget_mib"] + study.CONTEXT_MIB, study.LIMIT_MIB, name)
        self.assertEqual(study.arm_plan("refine-js-logd-vden")["merged"]["refine"]["budget_mib"],
                         study.MAX_BUDGET_MIB)
        # per card (Book, 2026-11-26): the vden arm takes the budget its card's guard allows
        self.assertEqual(study.arm_plan("refine-js-logd-vden", limit_mib=9000)["merged"]["refine"]["budget_mib"],
                         9000 - study.CONTEXT_MIB - study.BUDGET_MARGIN_MIB)
        self.assertEqual((study.card_limit("NVIDIA GeForce RTX 2080 Ti"), study.card_limit("NVIDIA GeForce RTX 3080"),
                          study.card_limit("Tesla T4"), study.card_limit(None)), (8000, 9000, study.LIMIT_MIB,
                                                                                study.LIMIT_MIB))
        old = study.ARMS["refine"]
        study.ARMS["refine"] = dict(old, recipe=dict(old["recipe"], refine={"budget_mib": 8200}))
        try:
            with self.assertRaisesRegex(ValueError, "MAX_BUDGET_MIB"):
                study.arm_plan("refine")
            self.assertEqual(study.arm_plan("refine", limit_mib=9000)["merged"]["refine"]["budget_mib"], 8200)
        finally:
            study.ARMS["refine"] = old


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class P2DensityTest(unittest.TestCase):
    """lindens' P2 layout (MEMO-edges.md's rim candidate 1): quadratic log density on vertex and edge nodes, its
    optical depth exact, the render against a quadrature oracle, a linear P2 field equal to the vertex layout."""

    def setup_case(self, seed):
        import torch
        import tetref
        import lindens
        mesh, vlog, _, cam, rng = VertexColourTest.case(seed)
        edges, E = lindens.p2_edges(mesh.tets)
        T = len(mesh.tets)
        sh = rng.normal(0.0, 0.3, (T, 4, 3))
        sh[:, 0] += 0.2
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                  dtype=torch.float64)
        prepared["p2_edges"] = torch.as_tensor(edges)
        return mesh, vlog, sh, cam, rng, edges, E, prepared

    def test_the_edges_are_shared(self):
        import lindens
        mesh, *_ = self.setup_case(0)
        edges, E = lindens.p2_edges(mesh.tets)
        self.assertEqual(edges.shape, (len(mesh.tets), 6))
        self.assertEqual(int(edges.max()) + 1, E)
        self.assertLess(E, 6 * len(mesh.tets))  # interior edges are shared
        a, b = lindens.P2_EDGES[0]
        t = 0
        pair = tuple(sorted(mesh.tets[t, [a, b]]))
        for u in range(len(mesh.tets)):
            for k, (i, j) in enumerate(lindens.P2_EDGES):
                if tuple(sorted(mesh.tets[u, [i, j]])) == pair:
                    self.assertEqual(edges[u, k], edges[t, 0])

    def test_tau_is_exact(self):
        import torch
        import lindens
        from scipy import integrate, special
        x = np.concatenate([np.linspace(-15, 15, 301), [6.999, 7.0, 7.001, -7.0]])
        np.testing.assert_allclose(lindens._dawson_forward(torch.tensor(x)).numpy(), special.dawsn(x), rtol=1e-12,
                                   atol=1e-300)
        d = torch.float64
        for L in (0.01, 1.0):
            for l0 in (-30.0, 0.0, 20.0):
                for c1 in (-40.0, -0.01, 0.0, 3.0, 40.0):
                    for c2 in (-60.0, -1.0, -0.04, 0.0, 1e-4, 0.06, 8.0, 60.0):
                        l1, lm = l0 + c1 + c2, l0 + c1 / 2 + c2 / 4
                        if max(abs(l0), abs(l1), abs(lm)) > 30:
                            continue
                        got = lindens.p2_tau(*(torch.tensor([v], dtype=d) for v in (L, l0, lm, l1))).item()
                        pts = [min(max(-c1 / (2 * c2), 0.0), 1.0)] if c2 else None
                        want = L * integrate.quad(lambda u: math.exp(l0 + c1 * u + c2 * u * u), 0, 1, epsabs=0,
                                                  epsrel=1e-13, limit=500, points=pts)[0]
                        self.assertLess(abs(got - want) / want, 1e-9, (L, l0, c1, c2))
        args = [torch.tensor(v, dtype=d, requires_grad=True) for v in
                ([0.1, 0.4, 0.2, 0.3, 0.5], [0.0, -2.0, 1.0, 0.3, -1.0], [1.5, -1.0, 1.01, 2.0, -0.5],
                 [0.5, 2.0, 1.02, -1.0, 3.0])]
        self.assertTrue(torch.autograd.gradcheck(lindens.p2_tau, args, eps=1e-6, atol=1e-7))
        z = torch.tensor([0.1, 3.0, 6.9, 7.1, 20.0, -2.0], dtype=d, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lindens.dawson, (z,), eps=1e-6, atol=1e-7))

    def test_the_render_is_the_oracle_and_linear_p2_is_the_vertex_layout(self):
        import torch
        import lindens
        for seed in (0, 1, 2):
            mesh, vlog, sh, cam, rng, edges, E, prepared = self.setup_case(seed)
            nodes = np.concatenate([vlog, rng.normal(0.0, 1.5 if seed < 2 else 4.0, E)])
            img = lindens.render(prepared, "p2", torch.as_tensor(nodes), torch.as_tensor(sh), cam).numpy()
            ora = lindens.p2_oracle_render(mesh.vertices, mesh.tets, nodes, sh, cam)
            self.assertGreater(np.abs(ora - 1.0).max(), 0.3)
            np.testing.assert_allclose(img, ora, atol=1e-10)
            pairs = np.unique(np.stack([np.sort(mesh.tets[:, [i, j]], 1) for i, j in lindens.P2_EDGES], 1)
                              .reshape(-1, 2), axis=0)
            linear = np.concatenate([vlog, (vlog[pairs[:, 0]] + vlog[pairs[:, 1]]) / 2])
            a = lindens.render(prepared, "p2", torch.as_tensor(linear), torch.as_tensor(sh), cam)
            b = lindens.render(prepared, "vertex", torch.as_tensor(vlog), torch.as_tensor(sh), cam)
            torch.testing.assert_close(a, b, atol=1e-12, rtol=0)
        mesh, vlog, sh, cam, rng, edges, E, prepared = self.setup_case(0)
        nodes = torch.tensor(np.concatenate([vlog, rng.normal(0.0, 1.5, E)]), requires_grad=True)
        small = dict(cam, width=4, height=4, K=blender.intrinsics(ANGLE, 4, 4))
        self.assertTrue(torch.autograd.gradcheck(
            lambda n: lindens.render(prepared, "p2", n, torch.as_tensor(sh), small), (nodes,), eps=1e-6, atol=1e-6))
        with self.assertRaises(ValueError):
            lindens.render(prepared, "p2", nodes, torch.as_tensor(sh), cam, color="vertex")

    def test_stats_see_curvature_and_peaks(self):
        import torch
        import lindens
        mesh, vlog, sh, cam, rng, edges, E, prepared = self.setup_case(1)
        pairs = np.unique(np.stack([np.sort(mesh.tets[:, [i, j]], 1) for i, j in lindens.P2_EDGES], 1)
                          .reshape(-1, 2), axis=0)
        flat = np.full(len(vlog) + E, 2.0)
        st = lindens.p2_stats(prepared, torch.as_tensor(flat))
        self.assertEqual((st["curved_share"], st["peak_share"]), (0.0, 0.0))
        self.assertEqual(st["tets"], len(mesh.tets))
        bump = flat.copy()
        bump[len(vlog) + edges[0, 0]] = 6.0  # one edge node far over its ends: a peak inside the tets around it
        st = lindens.p2_stats(prepared, torch.as_tensor(bump))
        self.assertGreater(st["peak_share"], 0.0)
        self.assertGreater(st["curved_share"], 0.0)
        self.assertGreater(st["active"], 0)


class PrebuiltTrainerTest(unittest.TestCase):
    """A trainer build made on the node for another card (Book, 2026-11-26: the borrowed 3080, sm_86, no nvcc): the
    arch override reaches the build's environment, and study hands fit.py a given build dir rather than OUT/build."""

    def test_the_arch_reaches_the_build_env(self):
        import trainer
        with tempfile.TemporaryDirectory() as d:
            env = trainer.build_env(sys.prefix, Path(d) / "work")
            self.assertEqual(env["TORCH_CUDA_ARCH_LIST"], "7.5")  # reference/build.py's, unchanged
            env = trainer.build_env(sys.prefix, Path(d) / "work", "7.5;8.6")
            self.assertEqual(env["TORCH_CUDA_ARCH_LIST"], "7.5;8.6")
            for bad in ("sm_86", "7.5 8.6", "7.5;", ""):
                with self.assertRaises(ValueError, msg=bad):
                    trainer.build_env(sys.prefix, Path(d) / "work", bad)

    def test_study_passes_the_build_dir(self):
        sys.path.insert(0, str(CAMPAIGN / "node"))
        import study
        seen = []

        def fake_watched(cmd, seconds, env=None, limit_mib=None):
            seen.append(cmd)
            return {"exit": 1, "timed_out": False, "wall_seconds": 0.0, "nvml": {}, "stderr_tail": "stub"}
        old = study.watched
        study.watched = fake_watched
        try:
            with tempfile.TemporaryDirectory() as d:
                arm = study.arm_plan("refine-js-logd-vden")
                study.run("refine-js-logd-vden", Path(d), Path(d) / "a", arm, None, False, device="cpu",
                          build_dir=Path(d) / "shipped")
                study.run("refine-js-logd-vden", Path(d), Path(d) / "b", arm, None, False, device="cpu")
        finally:
            study.watched = old
        builds = [c[c.index("--build-dir") + 1] for c in seen]
        self.assertEqual(Path(builds[0]).name, "shipped")
        self.assertEqual(Path(builds[1]), Path(d) / "b" / "build")


class GuardedBudgetTest(unittest.TestCase):
    """fit's re-mesh budget under the guard (Book, 2026-11-26): the process's measured overhead beyond torch's
    reserved pool, from NVML for our pid, caps the budget; without NVML the fallback; study passes its limit."""

    def test_the_overhead_and_the_budget(self):
        import fit

        class FakeNvml:
            def __init__(self, used):
                self.used = used

            def processes(self, handle):
                return [(123, 999 * 2 ** 20), (42, self.used * 2 ** 20)]
        reserved = {"mib": 6000.0}
        m = fit.ProcessMemory(FakeNvml(6420), "h", lambda: reserved["mib"], pid=42)
        self.assertAlmostEqual(m.sample(), 420.0)
        reserved["mib"] = 7000.0
        m.nvml.used = 7380
        self.assertAlmostEqual(m.sample(), 380.0)
        self.assertEqual((m.samples, m.overhead_mib()), (2, 420.0))  # the largest seen
        self.assertEqual(fit.guarded_budget(8600, 9000, m.overhead_mib()), 9000 - 420 - fit.GUARD_MARGIN_MIB)
        self.assertEqual(fit.guarded_budget(7000, 9000, 420), 7000)  # the recipe's when it is lower
        self.assertEqual(fit.guarded_budget(8200, None, 420), 8200)  # no guard: as before
        blind = fit.ProcessMemory(None, None, lambda: 0.0)
        self.assertIsNone(blind.sample())
        self.assertEqual(blind.overhead_mib(), fit.OVERHEAD_FALLBACK_MIB)
        gone = fit.ProcessMemory(FakeNvml(100), "h", lambda: 0.0, pid=7)  # NVML lists no memory for our pid
        self.assertIsNone(gone.sample())
        self.assertEqual(gone.record()["samples"], 0)

    def test_the_remesh_ratio_and_the_window_overhead(self):
        """Ship r3 on the 3080 (2026-11-26): NVML 8948 MiB against a largest stage peak of 8274 reserved and 306 of
        sampled overhead. A stage that a re-mesh follows is capped so the re-mesh fits (guarded_budget's ratio), and a
        window's NVML peak over its reserved peak raises the overhead."""
        import fit
        top = 9000 - 306 - fit.GUARD_MARGIN_MIB
        self.assertEqual(fit.guarded_budget(8600, 9000, 306), top)
        self.assertAlmostEqual(fit.guarded_budget(8600, 9000, 306, 8642 / 8112), top * 8112 / 8642)
        self.assertEqual(fit.guarded_budget(8600, 9000, 306, 0.9), top)  # a ratio under 1 is 1
        self.assertEqual(fit.guarded_budget(8000, 9000, 306, 1.01), 8000)  # the recipe's when it is lower
        self.assertEqual(fit.guarded_budget(8600, None, 306, 2.0), 8600)  # no guard: as before
        self.assertEqual(fit.remesh_ratio(None, None, 8112), 1.0)
        self.assertEqual(fit.remesh_ratio(None, 8642, None), 1.0)
        self.assertAlmostEqual(fit.remesh_ratio(None, 8642, 8112), 8642 / 8112)
        self.assertEqual(fit.remesh_ratio(1.2, 8642, 8112), 1.2)  # the largest seen
        self.assertEqual(fit.remesh_ratio(None, 7000, 8112), 1.0)

        class FakeNvml:
            used = 6306

            def processes(self, handle):
                return [(42, self.used * 2 ** 20)]
        m = fit.ProcessMemory(FakeNvml(), "h", lambda: 6000.0, pid=42)
        self.assertAlmostEqual(m.sample(), 306.0)
        self.assertEqual(m.used_mib(), 6306.0)
        m.window(None, 8274)
        m.window(8948, None)
        self.assertEqual(m.overhead_mib(), 306.0)  # nothing to compare
        m.window(8580, 8274)
        self.assertEqual(m.overhead_mib(), 306.0)
        m.window(8948, 8274)
        self.assertEqual(m.overhead_mib(), 674.0)  # the guard saw more than the samples did
        m.window(8500, 8274)
        self.assertEqual((m.overhead_mib(), m.record()["window_overhead_max_mib"], m.record()["overhead_max_mib"]),
                         (674.0, 674.0, 306.0))
        blind = fit.ProcessMemory(None, None, lambda: 0.0)
        self.assertIsNone(blind.used_mib())
        blind.window(500.0, 100.0)
        self.assertEqual(blind.overhead_mib(), 400.0)

    def test_the_peak_watch_keeps_each_windows_peak(self):
        import threading
        import fit
        values = iter([100.0, None, 300.0, 200.0, 50.0])
        w = fit.PeakWatch(lambda: next(values))
        w.poll()
        w.poll()
        w.poll()
        self.assertEqual(w.take(), 300.0)  # 100, nothing, 300, then take's own 200
        self.assertEqual(w.take(), 50.0)  # a fresh window
        seen = threading.Event()

        def read():
            seen.set()
            return 7.0
        live = fit.PeakWatch(read, interval=0.001).start()
        self.assertTrue(seen.wait(5.0))
        live.close()
        self.assertFalse(live.thread.is_alive())
        self.assertEqual(live.take(), 7.0)
        fit.PeakWatch(lambda: None).close()  # never started: nothing to join

    def test_study_passes_its_guard(self):
        sys.path.insert(0, str(CAMPAIGN / "node"))
        import study
        seen = []

        def fake_watched(cmd, seconds, env=None, limit_mib=None):
            seen.append((cmd, limit_mib))
            return {"exit": 1, "timed_out": False, "wall_seconds": 0.0, "nvml": {}, "stderr_tail": "stub"}
        old = study.watched
        study.watched = fake_watched
        try:
            with tempfile.TemporaryDirectory() as d:
                arm = study.arm_plan("refine-js-logd-vden", limit_mib=9000)
                study.run("refine-js-logd-vden", Path(d), Path(d) / "a", arm, None, False, device="cpu")
                report = json.loads((Path(d) / "a" / "study.json").read_text())
        finally:
            study.watched = old
        cmd, limit = seen[0]
        self.assertEqual((float(cmd[cmd.index("--guard-mib") + 1]), limit, report["limit_mib"]), (9000.0, 9000, 9000))


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class UnitSumTest(unittest.TestCase):
    """trainer._effective_colour's colour weights sum to 1 (calib_vcolour's constant check on the 6M meshes): a
    constant colour comes through exactly however far the float32 barycentrics' sum is off."""

    def test_a_constant_colour_survives_an_off_sum(self):
        import torch
        import trainer
        lam = torch.tensor([[0.2, 0.3, 0.1, 0.4 + 1e-4], [0.25, 0.25, 0.25, 0.25 - 2e-4]], dtype=torch.float32)
        c = torch.tensor([[0.3, 0.6, 0.9], [0.1, 0.2, 0.7]], dtype=torch.float32)
        corners = c[:, None, :].expand(-1, 4, -1).contiguous()
        X, ceff = trainer._effective_colour(corners, torch.arange(2), lam, lam.flip(1), torch.tensor([0.1, 0.2]),
                                            torch.tensor([0.5, -1.0], dtype=torch.float64),
                                            torch.tensor([2.0, 1.0], dtype=torch.float64))
        torch.testing.assert_close(ceff, c, atol=1e-7, rtol=0)
        torch.testing.assert_close(trainer.unit_sum(lam).sum(1), torch.ones(2), atol=1e-7, rtol=0)

    def test_a_zero_sum_row_gives_a_nonfinite_pixel_unguarded_and_none_guarded(self):
        """ficus vcol-10k (2026-11-27): a sliver's float32 plane barycentrics can sum to exactly 0, and lam / 0 is
        inf and NaN; the effective colour then poisons its pixel (3 image values) and the backward spreads it. The
        guarded weights keep the colour, the pixel and every gradient finite."""
        import torch
        import trainer
        import vdensity
        lam_bad = torch.tensor([[0.5, -0.5, 0.0, 0.0]], dtype=torch.float32)
        self.assertEqual(float(lam_bad.sum()), 0.0)
        self.assertFalse(torch.isfinite(lam_bad / lam_bad.sum(1, keepdim=True)).all())
        lam_in = torch.cat([torch.tensor([[0.1, 0.2, 0.3, 0.4]]), lam_bad])
        lam_out = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]])
        length = torch.tensor([0.3, 0.2], dtype=torch.float32)
        a = torch.tensor([0.5, 1.0], dtype=torch.float64)
        b = torch.tensor([1.0, 0.2], dtype=torch.float64)
        starts = torch.tensor([0, 2])  # one pixel, both hits
        t_in = torch.tensor([0.1, 0.5])
        corner_rgb = torch.rand(2, 4, 3, generator=torch.Generator().manual_seed(0))
        results = {}
        for name, fn in (("plain", lambda lam: lam / lam.sum(1, keepdim=True)), ("guarded", trainer.unit_sum)):
            old = trainer.unit_sum
            trainer.unit_sum = fn
            try:
                cr = corner_rgb.clone().requires_grad_(True)
                aa, bb = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
                X, c = trainer._effective_colour(cr, torch.arange(2), lam_in, lam_out, length, aa, bb, "const")
                img = trainer._vertex_forward("torch", {}, None, None, 0, 1, starts, t_in, X.detach().float(),
                                              c.detach().contiguous(), 1.0)
                torch.autograd.backward([X, c], [torch.ones_like(X), torch.ones_like(c)])
            finally:
                trainer.unit_sum = old
            results[name] = (img, cr.grad, aa.grad)
        img, g_c, g_a = results["plain"]
        self.assertEqual(int((~torch.isfinite(img)).sum()), 3)
        self.assertFalse(torch.isfinite(g_c).all())
        img, g_c, g_a = results["guarded"]
        self.assertTrue(torch.isfinite(img).all() and torch.isfinite(g_c).all() and torch.isfinite(g_a).all())
        w = vdensity.colour_weights(lam_bad)
        torch.testing.assert_close(w, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=0, rtol=0)  # clamped, scaled

    def test_ficus_vcol_10ks_sliver_hit(self):
        """The real hit (vcol_nonfinite.py on ficus vcol-10k's nonfinite.npz, 2026-11-27): the mesh's thinnest tet
        (486291, smallest height 6.76e-7, 1e-4 of the median) at pixel [217, 196], where the 18,172 non-finite
        gradient vertices centre (217.3, 197.3). The ray crosses it in one float32 ulp of t (t_in 4.42, length
        4.77e-7), and each barycentric moves by its swing, up to 0.71, per ulp. The node CPU's rows pass the guard bit
        for bit. The 2080 Ti's rows at that pixel (--device cuda, confirmed on the card) are the CPU's moved one ulp
        step on: the card's all-zero entry row, and an exit row that sums to 0 on the card (1.5e-8 in torch's CPU
        order; the CPU's own rows are the card's at [218, 196]). Those are NaN unguarded (3 image values, the run's 3) and finite guarded."""
        import torch
        import trainer
        import vdensity
        cpu_in = torch.tensor([[0.5852135419845581, 0.295818030834198, 0.0, 0.0]], dtype=torch.float32)
        cpu_out = torch.tensor([[0.0, 0.0, 0.7057739496231079, 0.1752576380968094]], dtype=torch.float32)
        card_in = torch.zeros(1, 4)
        card_out = torch.tensor([[-0.5852135419845581, -0.295818030834198, 0.7057739496231079, 0.1752576380968094]],
                                dtype=torch.float32)
        length = torch.tensor([4.76837158203125e-07], dtype=torch.float32)
        t_in = torch.tensor([4.419266223907471], dtype=torch.float32)
        self.assertEqual(float(length[0]), float(torch.nextafter(t_in, torch.tensor(9.0))[0] - t_in[0]))  # one ulp
        self.assertAlmostEqual(float(cpu_in.sum()), 0.8810315728187561, places=6)
        self.assertGreater(float((cpu_out - cpu_in).abs().max()), vdensity.LAM_SLACK)
        for lam in (cpu_in, cpu_out):
            self.assertTrue(torch.equal(vdensity.colour_weights(lam), lam / lam.sum(1, keepdim=True)))
        self.assertTrue(torch.equal(card_in, cpu_in - cpu_in) and torch.equal(card_out, cpu_out - cpu_in))  # one step on
        self.assertEqual(float(card_in.sum()), 0.0)
        self.assertLess(abs(float(card_out.sum())), 2e-8)  # 0 in the card's summation order
        a = torch.tensor([0.0], dtype=torch.float64)  # the card's end logs
        b = torch.tensor([0.8120703232548361], dtype=torch.float64)
        corners = torch.rand(1, 4, 3, generator=torch.Generator().manual_seed(1))
        starts = torch.tensor([0, 1])
        images = {}
        for name, fn in (("plain", lambda lam: lam / lam.sum(1, keepdim=True)), ("guarded", trainer.unit_sum)):
            old = trainer.unit_sum
            trainer.unit_sum = fn
            try:
                X, c = trainer._effective_colour(corners, torch.arange(1), card_in, card_out, length, a, b, "const")
                images[name] = trainer._vertex_forward("torch", {}, None, None, 0, 1, starts, t_in, X.float(),
                                                       c.contiguous(), 1.0)
            finally:
                trainer.unit_sum = old
        self.assertEqual(int((~torch.isfinite(images["plain"])).sum()), 3)
        self.assertTrue(torch.isfinite(images["guarded"]).all())

    def test_the_guards_gradient_is_finite_on_a_zero_sum_row(self):
        """colour_weights' plain branch divides by the sum only where the sum is within LAM_SLACK of 1 (Book,
        2026-11-27, before item 5's vertex motion gives lam a gradient). torch.where drops the plain branch on a
        zero-sum row in the forward, but autograd still differentiates it, and lam / 0 there gave NaN gradients. Now
        every row's gradient is finite, the forward is bit for bit 36d1a89's, and so is every barycentric row's
        gradient."""
        import torch
        import vdensity
        S = vdensity.LAM_SLACK

        def before(lam):  # 36d1a89's colour_weights: the same forward, with lam / s on every row
            s = lam.sum(1, keepdim=True)
            plain = lam / s
            ok = ((lam >= -S) & (lam <= 1 + S)).all(1, keepdim=True) & ((s - 1).abs() <= S)
            ok = ok & torch.isfinite(plain).all(1, keepdim=True)
            c = torch.nan_to_num(lam, nan=0.0).clamp(0.0, 1.0)
            cs = c.sum(1, keepdim=True)
            fallback = torch.where(cs > 0, c / torch.where(cs > 0, cs, torch.ones_like(cs)), torch.full_like(c, 0.25))
            return torch.where(ok, plain, fallback)
        rng = np.random.default_rng(3)
        for dtype in (torch.float32, torch.float64):
            good = torch.as_tensor(rng.dirichlet(np.ones(4), 200), dtype=dtype)
            good = good + torch.as_tensor(rng.normal(0, 1e-4, good.shape), dtype=dtype)
            good[:20, 0] -= 0.2  # still within the slack
            bad = torch.tensor([[0.0, 0.0, 0.0, 0.0],  # the card's entry row
                                [-0.5852135419845581, -0.295818030834198, 0.7057739496231079, 0.1752576380968094],
                                [0.5, -0.5, 0.0, 0.0],
                                [1.3, -0.3, 0.0, 0.0],
                                [0.5, 0.5, 0.5, 0.5],
                                [-0.1, -0.1, -0.1, -0.1]], dtype=dtype)
            lam0 = torch.cat([good, bad])
            G = torch.as_tensor(rng.normal(0, 1, lam0.shape), dtype=dtype)
            got = {}
            for name, fn in (("before", before), ("now", vdensity.colour_weights)):
                lam = lam0.clone().requires_grad_(True)
                w = fn(lam)
                (w * G).sum().backward()
                got[name] = (w.detach(), lam.grad)
            self.assertTrue(torch.equal(got["before"][0], got["now"][0]), dtype)
            self.assertFalse(torch.isfinite(got["before"][1][200:203]).all(), dtype)
            self.assertTrue(torch.isfinite(got["now"][1]).all(), dtype)
            self.assertTrue(torch.equal(got["before"][1][:200], got["now"][1][:200]), dtype)
            self.assertGreater(float(got["now"][1][:200].abs().max()), 0.1)

    def test_the_guard_only_touches_rows_that_are_not_barycentrics(self):
        import torch
        import vdensity
        S = vdensity.LAM_SLACK
        rng = np.random.default_rng(7)
        for dtype in (torch.float32, torch.float64):
            lam = torch.as_tensor(rng.dirichlet(np.ones(4), 5000), dtype=dtype)
            lam = lam + torch.as_tensor(rng.normal(0, 1e-4, lam.shape), dtype=dtype)  # thin tets' float32 error
            lam[:50, 0] -= 0.2  # still within the slack
            lam[50:100, 1] += 0.2
            torch.testing.assert_close(vdensity.colour_weights(lam), lam / lam.sum(1, keepdim=True), atol=0, rtol=0)
        bad = torch.tensor([[1.3, -0.3, 0.0, 0.0],           # sums to 1, values past the slack
                            [0.5, 0.5, 0.5, 0.5],            # sum 2
                            [0.1, 0.1, 0.1, 0.1],            # sum 0.4
                            [-0.1, -0.1, -0.1, -0.1],        # nothing left after the clamp
                            [float("nan"), 0.5, 0.5, 0.0],
                            [float("inf"), 0.0, 0.0, 0.0]])
        w = vdensity.colour_weights(bad)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue(((w >= 0) & (w <= 1)).all())
        torch.testing.assert_close(w.sum(1), torch.ones(len(bad)), atol=1e-7, rtol=0)
        torch.testing.assert_close(w[0], torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=0, rtol=0)
        torch.testing.assert_close(w[1], torch.full((4,), 0.25), atol=0, rtol=0)
        torch.testing.assert_close(w[3], torch.full((4,), 0.25), atol=0, rtol=0)
        torch.testing.assert_close(w[4], torch.tensor([0.0, 0.5, 0.5, 0.0]), atol=0, rtol=0)
        edge = torch.tensor([[-S, 1.0 + S, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25 + S]], dtype=torch.float64)
        torch.testing.assert_close(vdensity.colour_weights(edge), edge / edge.sum(1, keepdim=True), atol=0, rtol=0)

    def test_the_guard_is_a_noop_on_a_normal_render(self):
        """On a mesh with no sliver the guarded weights change nothing, bit for bit: the trainer's image and both
        gradients (float32, the card's arithmetic, and float64) and vdensity.render's image, under each colour term."""
        import torch
        import tetref
        import trainer
        import vdensity
        mesh, vlog, _, cam = VDensityTest.case(11, points=14, size=9)
        vsh = np.random.default_rng(5).normal(0.0, 0.3, (len(mesh.vertices), 4, 3))
        vsh[:, 0] += 0.2
        G = np.random.default_rng(12).normal(0, 1, (9, 9, 3))
        guarded = vdensity.colour_weights

        def plain(lam):
            return lam / lam.sum(1, keepdim=True)
        for dtype in (torch.float32, torch.float64):
            prep = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                  dtype=dtype)
            for term in vdensity.COLOUR_TERMS:
                got = []
                for fn in (plain, guarded):
                    vdensity.colour_weights = fn  # trainer.unit_sum and vdensity.render both call it
                    try:
                        v = torch.tensor(vlog, dtype=dtype, requires_grad=True)
                        s = torch.tensor(vsh, dtype=dtype, requires_grad=True)
                        img = trainer.render_vertex(prep, {vdensity.KEY: v, "vertex_sh": s}, cam, backend="torch",
                                                    colour_term=term)
                        (img * torch.as_tensor(G, dtype=dtype)).sum().backward()
                        with torch.no_grad():
                            ref = vdensity.render(prep, {vdensity.KEY: v.detach(), "vertex_sh": s.detach()}, cam,
                                                  colour_term=term)
                    finally:
                        vdensity.colour_weights = guarded
                    got.append((img.detach(), v.grad, s.grad, ref))
                self.assertGreater(float(got[0][1].abs().max()), 1e-4, (dtype, term))
                for x, y in zip(*got):
                    self.assertTrue(torch.equal(x, y), (dtype, term))

    def test_vcol_nonfinite_finds_the_zero_sum_hit(self):
        """vcol_nonfinite.py on a dump, through trainer.render_vertex itself (the path --device cuda takes on the card,
        here its torch backend): no non-finite pixel or gradient on a normal mesh either way; a watched tet's hits as
        the render computed them are the CPU's plane test's; with one hit's entry barycentrics forced to a zero-sum
        row in every render, the plain weights' non-finite pixel at that hit's pixel and non-finite gradients, and
        nothing non-finite guarded."""
        import torch
        import trainer
        import vcol_nonfinite
        import vdensity
        mesh, vlog, _, cam = VDensityTest.case(11, points=14, size=9)
        V = len(mesh.vertices)
        rng = np.random.default_rng(5)
        vsh = rng.normal(0.0, 0.3, (V, 4, 3)).astype(np.float32)
        vsh[:, 0] += 0.2
        grad = np.zeros(V, np.float32)
        grad[[1, 2]] = np.nan
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            np.savez(out / "nonfinite.npz", vertices=mesh.vertices, tets=mesh.tets, iteration=np.int64(881),
                     view=np.int64(14), background=np.float64(1.0), w2c=cam["w2c"], K=cam["K"],
                     width=np.int64(9), height=np.int64(9), jitter=rng.uniform(-0.5, 0.5, (9, 9, 2)),
                     param_density=vlog.astype(np.float32), param_sh0=vsh[:, :1], param_sh1=vsh[:, 1:],
                     grad_density=grad)
            (out / "fit.json").write_text(json.dumps({"recipe": {"colour_term": "const"}}))
            r = vcol_nonfinite.analyse(out / "nonfinite.npz", backward=True)
            self.assertEqual((r["colour_term"], r["device"]), ("const", "cpu"))
            self.assertGreater(r["counts"]["hits"], 0)
            for way in ("plain", "guarded"):
                w = r["ways"][way]
                self.assertEqual((w["nonfinite_pixels"], w["nonfinite_colour_hits"]), ([], 0), way)
                self.assertEqual(w["backward"]["image_nonfinite"], 0, way)
                self.assertEqual(w["backward"][vdensity.KEY]["nonfinite"], 0, way)
                self.assertEqual(w["backward"]["vertex_sh"]["nonfinite"], 0, way)
            self.assertEqual((r["counts"]["rows_guarded"], r["pixels_differing"], r["image_diff_max_on_finite"]),
                             (0, 0, 0.0))
            self.assertEqual(r["nonfinite_grad_vertices"]["vertices"], 2)
            t = r["smallest_sums"][0]["tet"]
            r2 = vcol_nonfinite.analyse(out / "nonfinite.npz", tets=[t])
            w = r2["watched"][str(t)]
            self.assertGreater(len(w["render"]), 0)
            key = sorted  # rows as dicts: compare in pixel order

            def order(rows):
                return key(rows, key=lambda x: x["pixel"])
            self.assertEqual(order(w["render"]), order(w["cpu"]))
            band = trainer._vertex_band
            hit = {}

            def zero_first(*args):
                lam_in, lam_out, corners, a, b, tau = band(*args)
                if len(tau) and ("pixel" not in hit or int(args[7][0]) == hit["pixel"]):
                    hit.setdefault("pixel", int(args[7][0]))
                    lam_in = lam_in.clone()
                    lam_in[0] = torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=lam_in.dtype)
                return lam_in, lam_out, corners, a, b, tau
            trainer._vertex_band = zero_first
            try:
                r = vcol_nonfinite.analyse(out / "nonfinite.npz", backward=True)
            finally:
                trainer._vertex_band = band
            p = hit["pixel"]
            self.assertEqual(r["ways"]["plain"]["nonfinite_pixels"], [[p // 9, p % 9]])
            self.assertEqual(r["ways"]["plain"]["nonfinite_colour_hits"], 1)
            self.assertGreater(r["ways"]["plain"]["backward"]["vertex_sh"]["nonfinite"], 0)
            g = r["ways"]["guarded"]
            self.assertEqual((g["nonfinite_pixels"], g["nonfinite_colour_hits"], g["backward"]["image_nonfinite"],
                              g["backward"][vdensity.KEY]["nonfinite"], g["backward"]["vertex_sh"]["nonfinite"]),
                             ([], 0, 0, 0, 0))
            self.assertEqual((r["counts"]["sum_zero"], r["counts"]["rows_guarded"], r["abs_sum_min"]), (1, 1, 0.0))
            self.assertEqual(r["smallest_sums"][0]["pixel"], [p // 9, p % 9])
            self.assertEqual(r["nonfinite_plain_hits"][0]["sum_in"], 0.0)
            self.assertEqual(vcol_nonfinite.main(["--dump", str(out / "none.npz")]), 1)
            self.assertEqual(vcol_nonfinite.main(["--dump", str(out / "nonfinite.npz"), "--device", "cuda"]), 2)
            with self.assertRaises(SystemExit):  # argparse's usage error (status 2)
                vcol_nonfinite.main(["--dump", str(out / "nonfinite.npz"), "--device", "gpu"])

@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class ColourTermTest(unittest.TestCase):
    """lindens' cheap colour terms for per-vertex colour (Book, 2026-11-26): "const" is the exact term where the
    density is flat, "mid" puts the colour at the segment's midpoint, and both differ from it where it is not."""

    def test_the_terms(self):
        import torch
        import tetref
        import lindens
        mesh, vlog, vsh, cam, _ = VertexColourTest.case(1)
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                  dtype=torch.float64)
        s = torch.as_tensor(vsh)

        def img(field, term):
            return lindens.render(prepared, "vertex", torch.as_tensor(field), s, cam, color="vertex", colour_term=term)
        flat = np.full_like(vlog, 0.7)
        torch.testing.assert_close(img(flat, "const"), img(flat, "exact"), atol=1e-12, rtol=0)
        self.assertGreater(float((img(vlog * 3, "const") - img(vlog * 3, "exact")).abs().max()), 1e-6)
        self.assertGreater(float((img(flat, "mid") - img(flat, "exact")).abs().max()), 1e-6)
        with self.assertRaises(ValueError):
            img(flat, "simpson")


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class MovingVdenTest(unittest.TestCase):
    """lindens' moving vertices over the vertex field (Book, 2026-11-26): the image's gradient in the positions, the
    inversion guard, and a short moving fit with the cube's corners fixed."""

    def test_the_position_gradient_is_the_image_s(self):
        import torch
        from tetref import vectorized as tv
        import lindens
        mesh, vlog, _, cam, rng = VertexColourTest.case(0, size=6)
        sh = torch.as_tensor(rng.normal(0.0, 0.3, (len(mesh.tets), 4, 3)))
        G = torch.as_tensor(rng.normal(0.0, 1.0, (6, 6, 3)))
        tets = torch.as_tensor(mesh.tets, dtype=torch.long)

        def loss(p):
            prep = tv.prepare(p, tets, dtype=torch.float64)
            return (lindens.render(prep, "vertex", torch.as_tensor(vlog), sh, cam, geometry_grad=True) * G).sum()
        pos = torch.tensor(np.asarray(mesh.vertices, np.float64), requires_grad=True)
        loss(pos).backward()
        g = pos.grad.clone()
        checked = 0
        for v in range(8, len(mesh.vertices)):
            for axis in range(3):
                if abs(float(g[v, axis])) < 1e-6:
                    continue
                e = torch.zeros_like(pos)
                e[v, axis] = 1e-6
                with torch.no_grad():
                    fd = (loss(pos + e) - loss(pos - e)) / 2e-6
                self.assertAlmostEqual(float(fd), float(g[v, axis]), delta=1e-4 * max(1.0, abs(float(fd))))
                checked += 1
        self.assertGreater(checked, 3)

    def test_the_guard_reverts_an_inversion(self):
        import torch
        import lindens
        mesh = tetmesh.build(10, seed=0, extent=1.0)
        vol0 = lindens.tetmesh_volumes(mesh.vertices, mesh.tets)
        pos = torch.tensor(np.asarray(mesh.vertices, np.float64))
        before = pos.clone()
        t = mesh.tets[0]
        with torch.no_grad():  # push vertex 0 of tet 0 through its opposite face
            centre = pos[t[1:]].mean(0)
            pos[t[0]] = centre + 1.5 * (centre - pos[t[0]])
        reverted, passes = lindens.move_guard(pos, before, mesh.tets, vol0)
        self.assertGreaterEqual(reverted, 1)
        self.assertGreaterEqual(passes, 1)
        self.assertTrue((lindens.tetmesh_volumes(pos.numpy(), mesh.tets) >= 0.1 * vol0).all())

    def test_a_short_moving_fit(self):
        import refine
        import lindens
        with tempfile.TemporaryDirectory() as d:
            scene = write_ball_scene(Path(d))
            mesh = tetmesh.build(60, seed=1)
            r = lindens.fit_frozen(scene, mesh, "vertex", SIZE, 20, holdout=[1], move_lr=0.01)
            self.assertLess(np.mean(r["losses"][-4:]), np.mean(r["losses"][:4]))
            moved = r["prepared"]["vertices"].double().numpy()
            np.testing.assert_array_equal(moved[:refine.CORNERS], mesh.vertices[:refine.CORNERS].astype(np.float32))
            self.assertGreater(r["moves"]["displacement_max"], 0.0)
            self.assertGreaterEqual(r["moves"]["min_volume_ratio"], 0.1 - 1e-9)
            s = lindens.score(scene, r["prepared"], "vertex", r["logd"], r["sh"], SIZE, holdout=[1])
            self.assertTrue(math.isfinite(s["test"]["psnr"]))


    def test_the_laplacian_energy_and_its_gradient(self):
        """laplacian_energy (item 5, Book 2026-11-27): 0 at the start and for any common translation, positive when
        one vertex moves alone, and its position gradient is the central differences'."""
        import torch
        import lindens
        mesh = tetmesh.build(10, seed=0, extent=1.0)
        edges = torch.as_tensor(lindens.mesh_edges(mesh.tets))
        self.assertEqual(len(edges), len({tuple(sorted((int(t[i]), int(t[j])))) for t in mesh.tets
                                          for i, j in lindens.P2_EDGES}))
        edge = lindens.mean_edge(mesh.vertices, mesh.tets)
        start = torch.tensor(np.asarray(mesh.vertices, np.float64))
        self.assertEqual(float(lindens.laplacian_energy(start, start, edges, edge)), 0.0)
        self.assertAlmostEqual(float(lindens.laplacian_energy(start + torch.tensor([0.3, -0.2, 0.1]), start, edges,
                                                              edge)), 0.0, places=12)
        one = start.clone()
        one[9, 0] += 0.1 * edge
        self.assertGreater(float(lindens.laplacian_energy(one, start, edges, edge)), 0.0)
        rng = np.random.default_rng(4)
        pos = (start + torch.as_tensor(rng.normal(0, 0.05 * edge, start.shape))).requires_grad_(True)
        lindens.laplacian_energy(pos, start, edges, edge).backward()
        for v, axis in ((3, 0), (9, 1), (12, 2)):
            e = torch.zeros_like(start)
            e[v, axis] = 1e-6
            with torch.no_grad():
                fd = (lindens.laplacian_energy(pos + e, start, edges, edge)
                      - lindens.laplacian_energy(pos - e, start, edges, edge)) / 2e-6
            self.assertAlmostEqual(float(fd), float(pos.grad[v, axis]), delta=1e-6 * max(1.0, abs(float(fd))))

    def test_vertex_colour_through_the_guard_is_bit_identical(self):
        """lindens' per-vertex colour now takes vdensity.colour_weights: on a normal mesh the image and the gradients
        in the field and the colours are lam / sum(lam)'s, bit for bit, under every colour term."""
        import torch
        import lindens
        import vdensity
        from tetref import vectorized as tv
        mesh, vlog, vsh, cam, rng = VertexColourTest.case(1)
        prep = tv.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long))
        G = torch.as_tensor(rng.normal(0, 1, (7, 7, 3)), dtype=torch.float32)
        guarded = vdensity.colour_weights
        for term in ("exact", "const", "mid"):
            got = []
            for fn in (lambda lam: lam / lam.sum(1, keepdim=True), guarded):
                vdensity.colour_weights = fn
                try:
                    logd = torch.tensor(vlog, requires_grad=True)
                    sh = torch.tensor(vsh, dtype=torch.float32, requires_grad=True)
                    img = lindens.render(prep, "vertex", logd, sh, cam, color="vertex", colour_term=term)
                    (img * G).sum().backward()
                finally:
                    vdensity.colour_weights = guarded
                got.append((img.detach(), logd.grad, sh.grad))
            self.assertGreater(float(got[0][1].abs().max()), 0.0, term)
            for x, y in zip(*got):
                self.assertTrue(torch.equal(x, y), term)

    def test_a_zero_sum_row_under_motion_keeps_the_positions_finite(self):
        """Under geometry_grad the barycentrics carry the positions' gradient: a zero-sum entry row (a squeezed
        sliver's, ficus vcol-10k's on the card) gives NaN position gradients through lam / sum(lam), and finite
        ones through the guarded weights, which count the row."""
        import torch
        import lindens
        import vdensity
        from tetref import vectorized as tv
        mesh, vlog, vsh, cam, rng = VertexColourTest.case(0, size=6)
        tets = torch.as_tensor(mesh.tets, dtype=torch.long)
        G = torch.as_tensor(rng.normal(0.0, 1.0, (6, 6, 3)))
        real = tv.plane_barycentrics

        def zero_first(*args):
            lam_in, lam_out = real(*args)
            if len(lam_in):
                keep = torch.ones_like(lam_in)
                keep[0] = 0.0
                lam_in = lam_in * keep  # still in the positions' graph
            return lam_in, lam_out
        guarded = vdensity.colour_weights
        grads = {}
        tv.plane_barycentrics = zero_first
        try:
            for name, fn in (("plain", lambda lam: lam / lam.sum(1, keepdim=True)), ("guarded", guarded)):
                vdensity.colour_weights = fn
                vdensity.GUARD_COUNT = torch.zeros((), dtype=torch.int64)
                try:
                    pos = torch.tensor(np.asarray(mesh.vertices, np.float64), requires_grad=True)
                    prep = tv.prepare(pos, tets, dtype=torch.float64)
                    img = lindens.render(prep, "vertex", torch.as_tensor(vlog), torch.as_tensor(vsh), cam,
                                         color="vertex", colour_term="const", geometry_grad=True)
                    (img * G).sum().backward()
                    grads[name] = (pos.grad, int(vdensity.GUARD_COUNT))
                finally:
                    vdensity.colour_weights = guarded
                    vdensity.GUARD_COUNT = None
        finally:
            tv.plane_barycentrics = real
        self.assertFalse(torch.isfinite(grads["plain"][0]).all())
        self.assertTrue(torch.isfinite(grads["guarded"][0]).all())
        self.assertGreaterEqual(grads["guarded"][1], 1)

    def test_a_stiff_laplacian_holds_the_motion(self):
        """A short moving fit with per-vertex colour (const) and lap_weight: the row's new measures, nothing inverted,
        no guarded rows on a normal mesh, and a stiff Laplacian moves the vertices less than none; lap_weight needs
        moving vertices."""
        import lindens
        with tempfile.TemporaryDirectory() as d:
            scene = write_ball_scene(Path(d))
            mesh = tetmesh.build(60, seed=1)
            runs = {lap: lindens.fit_frozen(scene, mesh, "vertex", SIZE, 20, holdout=[1], move_lr=0.01, color="vertex",
                                            colour_term="const", lap_weight=lap) for lap in (0.0, 1e4)}
            for lap, r in runs.items():
                m = r["moves"]
                self.assertEqual((m["inverted_tets"], m["tets_under_floor"], r["colour_rows_guarded"]), (0, 0, 0), lap)
                self.assertEqual(m["lap_weight"], lap)
                self.assertGreater(m["height_rel_min"], 0.0)
                self.assertGreater(m["height_rel_min_start"], 0.0)
                self.assertGreater(m["lap_energy_end"], 0.0)
            self.assertNotIn("lap_energy_first_100", runs[0.0]["moves"])
            self.assertGreater(runs[1e4]["moves"]["lap_energy_first_100"], 0.0)
            self.assertLess(runs[1e4]["moves"]["displacement_median"], runs[0.0]["moves"]["displacement_median"])
            self.assertLess(runs[1e4]["moves"]["lap_energy_end"], runs[0.0]["moves"]["lap_energy_end"])
            with self.assertRaises(ValueError):
                lindens.fit_frozen(scene, mesh, "vertex", SIZE, 2, holdout=[1], color="vertex", lap_weight=1.0)


@unittest.skipUnless(HAVE_TORCH, "needs torch; CPU only")
class HitChunkTest(unittest.TestCase):
    """trainer.HIT_CHUNK (ship vcol-10k's stage-0 overrun, 2026-11-27): per-vertex colour's per-hit work a chunk of
    hits at a time is the unchunked render, the image bit for bit and the gradients to float rounding (only the order
    of the sums into the vertex logs and corner colours changes); per-tet colour (vden) doesn't chunk."""

    def setUp(self):
        import trainer
        mesh, vlog, sh, cam = VDensityTest.case(11, points=14, size=9)
        self.mesh, self.cam, self.vlog, self.sh = mesh, cam, vlog, sh
        self.vsh = np.random.default_rng(5).normal(0.0, 0.3, (len(mesh.vertices), 4, 3))
        self.vsh[:, 0] += 0.2
        self.G = np.random.default_rng(12).normal(0, 1, (9, 9, 3))
        self.chunk = trainer.HIT_CHUNK

    def tearDown(self):
        import trainer
        trainer.HIT_CHUNK = self.chunk

    def run_render(self, chunk, dtype, layout, term, jitter=None):
        import torch
        import tetref
        import trainer
        import vdensity
        trainer.HIT_CHUNK = chunk
        prep = tetref.prepare(torch.as_tensor(self.mesh.vertices), torch.as_tensor(self.mesh.tets, dtype=torch.long),
                              dtype=dtype)
        cam = dict(self.cam, jitter=jitter) if jitter is not None else self.cam
        v = torch.tensor(self.vlog, dtype=dtype, requires_grad=True)
        key, colour = ("vertex_sh", self.vsh) if layout == "vertex" else ("sh", self.sh)
        c = torch.tensor(colour, dtype=dtype, requires_grad=True)
        img = trainer.render_vertex(prep, {vdensity.KEY: v, key: c}, cam, backend="torch",
                                    colour_term=term if layout == "vertex" else "exact")
        (img * torch.as_tensor(self.G, dtype=dtype)).sum().backward()
        return img.detach(), v.grad, c.grad, trainer.STATS["hits"]

    def test_hit_chunks(self):
        import trainer
        trainer.HIT_CHUNK = 3
        self.assertEqual(trainer.hit_chunks(0), [(0, 0)])
        self.assertEqual(trainer.hit_chunks(3), [(0, 3)])
        self.assertEqual(trainer.hit_chunks(7), [(0, 3), (3, 6), (6, 7)])
        trainer.HIT_CHUNK = self.chunk
        self.assertEqual(trainer.HIT_CHUNK, 4_000_000)

    def test_vertex_colour_chunked_is_the_unchunked_render(self):
        import torch
        import vdensity
        jitter = np.random.default_rng(3).uniform(-0.5, 0.5, (9, 9, 2))
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
            for term in vdensity.COLOUR_TERMS:
                for jit in (None, jitter):
                    whole = self.run_render(10 ** 9, dtype, "vertex", term, jit)
                    self.assertGreater(whole[3], 20)
                    self.assertGreater(float(whole[1].abs().max()), 1e-4)
                    for chunk in (1, 7, whole[3] - 1, whole[3]):
                        got = self.run_render(chunk, dtype, "vertex", term, jit)
                        what = (dtype, term, jit is None, chunk)
                        self.assertTrue(torch.equal(got[0], whole[0]), what)
                        self.assertEqual(got[3], whole[3], what)
                        for g, w in zip(got[1:3], whole[1:3]):
                            torch.testing.assert_close(g, w, rtol=tol, atol=tol * float(w.abs().max()), msg=str(what))
                    # the whole band in one chunk takes the unchunked path: gradients bit for bit too
                    one = self.run_render(whole[3], dtype, "vertex", term, jit)
                    self.assertTrue(all(torch.equal(g, w) for g, w in zip(one[:3], whole[:3])), (dtype, term))

    def test_per_tet_colour_does_not_chunk(self):
        import torch
        for dtype in (torch.float32, torch.float64):
            whole = self.run_render(10 ** 9, dtype, "tet", None)
            got = self.run_render(1, dtype, "tet", None)
            self.assertGreater(float(whole[1].abs().max()), 1e-4)
            self.assertTrue(all(torch.equal(g, w) for g, w in zip(got[:3], whole[:3])), dtype)

    def test_the_guard_count_is_the_unchunked_count(self):
        """vdensity.GUARD_COUNT counts the forward's guarded rows: the chunks' counts sum to the band's."""
        import torch
        import tetref
        import trainer
        import vdensity
        band = trainer._vertex_band
        counts = {}

        def zero_some(*args):  # a zero-sum entry row on every third hit, wherever the chunks fall
            lam_in, lam_out, corners, a, b, tau = band(*args)
            lam_in = lam_in.clone()
            rows = (args[7] % 3) == 0
            lam_in[rows] = torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=lam_in.dtype)
            return lam_in, lam_out, corners, a, b, tau
        trainer._vertex_band = zero_some
        try:
            prep = tetref.prepare(torch.as_tensor(self.mesh.vertices),
                                  torch.as_tensor(self.mesh.tets, dtype=torch.long), dtype=torch.float64)
            params = {vdensity.KEY: torch.as_tensor(self.vlog), "vertex_sh": torch.as_tensor(self.vsh)}
            for chunk in (10 ** 9, 5):
                trainer.HIT_CHUNK = chunk
                vdensity.GUARD_COUNT = torch.zeros((), dtype=torch.int64)
                try:  # the forward only, as fit.py counts it
                    img = trainer.render_vertex(prep, params, self.cam, backend="torch", colour_term="const")
                finally:
                    counts[chunk], vdensity.GUARD_COUNT = int(vdensity.GUARD_COUNT), None
                self.assertTrue(torch.isfinite(img).all())
        finally:
            trainer._vertex_band = band
        self.assertGreater(counts[10 ** 9], 0)
        self.assertEqual(counts[5], counts[10 ** 9])


class CheapColourTermTrainerTest(unittest.TestCase):
    """Per-vertex colour's cheap colour terms in the trainer and the scoring render (Book, 2026-11-26, after the edge
    ball's screen): "const" (B of a constant density of the segment's depth) and "mid" (B = A / 2), each the same
    image and gradients in trainer.render_vertex as in vdensity.render, which defines them."""

    def setUp(self):
        import torch
        import tetref
        mesh, vlog, sh, cam = VDensityTest.case(11, points=14, size=9)
        self.mesh, self.cam, self.vlog, self.sh = mesh, cam, vlog, sh
        self.vsh = np.random.default_rng(5).normal(0.0, 0.3, (len(mesh.vertices), 4, 3))
        self.vsh[:, 0] += 0.2
        self.prep = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                   dtype=torch.float64)

    def test_each_term_is_vdensitys_image_and_gradients(self):
        import torch
        import trainer
        import vdensity
        G = torch.as_tensor(np.random.default_rng(12).normal(0, 1, (9, 9, 3)))
        images = {}
        for term in ("const", "mid"):
            grads = []
            for f in (lambda q: trainer.render_vertex(self.prep, q, self.cam, backend="torch", colour_term=term),
                      lambda q: vdensity.render(self.prep, q, self.cam, colour_term=term)):
                v = torch.tensor(self.vlog, requires_grad=True)
                s = torch.tensor(self.vsh, requires_grad=True)
                img = f({vdensity.KEY: v, "vertex_sh": s})
                (img * G).sum().backward()
                grads.append((img.detach(), v.grad.clone(), s.grad.clone()))
            (gi, gv, gs), (wi, wv, ws) = grads
            torch.testing.assert_close(gi, wi, atol=1e-12, rtol=0)
            self.assertGreater(float(wv.abs().max()), 1e-3, term)
            torch.testing.assert_close(gv, wv, atol=1e-12, rtol=1e-9)
            torch.testing.assert_close(gs, ws, atol=1e-12, rtol=1e-9)
            images[term] = wi
        with torch.no_grad():
            exact = vdensity.render(self.prep, {vdensity.KEY: torch.as_tensor(self.vlog),
                                                "vertex_sh": torch.as_tensor(self.vsh)}, self.cam)
        for term in ("const", "mid"):  # a different image, but not far: the terms are approximations of exact
            gap = float((images[term] - exact).abs().max())
            self.assertGreater(gap, 1e-9, term)
            self.assertLess(gap, 0.2, term)

    def test_const_is_exact_where_the_density_is_constant(self):
        """With l_in = l_out the exact B is the constant-density one, which "const" takes for every segment."""
        import torch
        import vdensity
        length = torch.tensor([0.01, 0.2, 1.0, 3.0, 0.5], dtype=torch.float64)
        l = torch.tensor([-3.0, 0.0, 1.0, 0.5, 2.0], dtype=torch.float64)
        X0, B0 = vdensity.segment_b(length, l, l)
        X1, B1 = vdensity.segment_colour_b(length, l, l, "const")
        torch.testing.assert_close(X1, X0, atol=1e-14, rtol=1e-12)
        torch.testing.assert_close(B1, B0, atol=1e-12, rtol=1e-9)
        X2, B2 = vdensity.segment_colour_b(length, l, l + 1.0, "mid")
        torch.testing.assert_close(B2, -torch.expm1(-X2) / 2, atol=0, rtol=0)
        self.assertTrue(torch.allclose(X2, vdensity.segment_tau(length, l, l + 1.0)))

    def test_a_constant_colour_per_tet_is_the_tet_path_under_each_term(self):
        import torch
        import trainer
        from tetref import vectorized as tv
        origin, dirs, w2c, K = tv.camera_rays(self.cam, torch.float64, "cpu")
        rgb = tv.colors(self.prep, torch.as_tensor(self.sh), origin)
        args = (self.prep["normals"].contiguous(), self.prep["offsets"].contiguous(),
                self.prep["heights"].contiguous(), self.prep["tets"], origin.contiguous(), dirs.contiguous(),
                tv.screen_boxes(self.prep, w2c, K, 9, 9), 9, 9, 1.0, "torch")
        v = torch.as_tensor(self.vlog)
        with torch.no_grad():
            per_tet = trainer.VertexComposite.apply(v, rgb.contiguous(), *args)
            for term in ("const", "mid"):
                corners = trainer.VertexComposite.apply(v, rgb[:, None, :].expand(-1, 4, -1).contiguous(), *args,
                                                        term)
                torch.testing.assert_close(corners, per_tet, atol=1e-14, rtol=0)

    def test_a_cheap_term_is_per_vertex_colours_only(self):
        import torch
        import trainer
        import vdensity
        tet_colour = {vdensity.KEY: torch.as_tensor(self.vlog), "sh": torch.as_tensor(self.sh)}
        vertex_colour = {vdensity.KEY: torch.as_tensor(self.vlog), "vertex_sh": torch.as_tensor(self.vsh)}
        for f in (lambda q, t: trainer.render_vertex(self.prep, q, self.cam, backend="torch", colour_term=t),
                  lambda q, t: vdensity.render(self.prep, q, self.cam, colour_term=t)):
            with self.assertRaises(ValueError):
                f(tet_colour, "const")
            with self.assertRaises(ValueError):
                f(vertex_colour, "linear")
        with self.assertRaises(ValueError):
            vdensity.segment_colour_b(torch.ones(1), torch.zeros(1), torch.zeros(1), "linear")

    def test_a_models_term_is_in_its_recipe(self):
        import vdensity
        self.assertEqual(vdensity.colour_term({}), "exact")
        self.assertEqual(vdensity.colour_term({"recipe": {"size": 100}}), "exact")
        self.assertEqual(vdensity.colour_term({"recipe": {"colour_term": "const"}}), "const")
        with self.assertRaises(ValueError):
            vdensity.colour_term({"recipe": {"colour_term": "linear"}})


class VcolArmTest(unittest.TestCase):
    """refine-js-logd-vcol and its -10k stop (Book, 2026-11-26, after calib r2): vden's recipe with colour per vertex
    under the const term, and the -10k arm the same run stopped at 10k, planned with its one snapshot."""

    def test_the_vcol_arms_are_vden_with_vertex_colour(self):
        import study
        vden = study.arm_plan("refine-js-logd-vden")["merged"]
        for name, stop in (("refine-js-logd-vcol", None), ("refine-js-logd-vcol-10k", 10000)):
            arm = study.arm_plan(name)
            r = arm["merged"]
            changed = {"color", "colour_term"} | ({"stop_at"} if stop else set())
            self.assertEqual({k for k in r if r[k] != vden[k]}, changed, name)
            self.assertEqual((r["color"], r["colour_term"], r["stop_at"]), ("vertex", "const", stop))
            self.assertEqual(r["refine"]["budget_mib"], study.MAX_BUDGET_MIB)
            self.assertEqual(study.arm_plan(name, limit_mib=9000)["merged"]["refine"]["budget_mib"],
                             9000 - study.CONTEXT_MIB - study.BUDGET_MARGIN_MIB)
            self.assertEqual(arm["expect_tets"], 6_000_000)
        self.assertEqual((study.ARMS["refine-js-logd-vcol"]["fit_seconds"],
                          study.ARMS["refine-js-logd-vcol-10k"]["fit_seconds"]), (53000, 11000))

    def test_the_vden_control_is_vden_stopped_at_10k(self):
        """refine-js-logd-vden-10k (Book, 2026-11-27, ship vcol-10k r2's control): vden's recipe with stop_at 10000,
        the budget from the card's guard as vcol-10k's, so the pair differs only in colour."""
        import study
        vden = study.arm_plan("refine-js-logd-vden")["merged"]
        arm = study.arm_plan("refine-js-logd-vden-10k")
        r = arm["merged"]
        self.assertEqual({k for k in r if r[k] != vden[k]}, {"stop_at"})
        self.assertEqual(r["stop_at"], 10000)
        vcol = study.arm_plan("refine-js-logd-vcol-10k")["merged"]
        self.assertEqual({k for k in r if r[k] != vcol[k]}, {"color", "colour_term"})
        for limit in (8000, 9000):
            self.assertEqual(study.arm_plan("refine-js-logd-vden-10k", limit_mib=limit)["merged"]["refine"],
                             study.arm_plan("refine-js-logd-vcol-10k", limit_mib=limit)["merged"]["refine"])
        self.assertEqual((arm["fit_seconds"], arm["expect_tets"]), (6000, 6_000_000))

    @unittest.skipUnless(HAVE_TORCH, "score.py's renders count needs the tet env")
    def test_the_stopped_arm_plans_one_snapshot(self):
        import study
        arm = study.arm_plan("refine-js-logd-vcol-10k")
        last = study.score_limit(6_000_000, study.snapshot_renders(arm, True), "vertex")
        self.assertAlmostEqual(study.planned_seconds(arm),
                               11000 + study.PAUSE_SECONDS + last + study.lpips_limit(1), places=6)
        self.assertLess(study.planned_seconds(arm), 3.5 * 3600)
        full = study.arm_plan("refine-js-logd-vcol")
        self.assertAlmostEqual(study.planned_seconds(full) - 53000 - study.PAUSE_SECONDS,
                         study.planned_seconds(study.arm_plan("refine-js-logd-vden")) - 26000 - study.PAUSE_SECONDS
                         + 0.5 * sum(study.score_limit(6_000_000, study.snapshot_renders(full, k == 3), "tet")
                                     for k in range(4)), places=6)
