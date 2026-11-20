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
            self.assertLessEqual(x["transparent_outside_hull"], min(x["added_outside_hull"], x["added_in_transparent_tets"]))

    def test_recipe_refusals(self):
        m = self.fitmod.merged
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
        self.assertEqual(refine_corner["refine"]["budget_mib"], 4000)  # room for corner colour's 1.7x
        self.assertEqual(self.study.arm_plan("fixed-400k")["merged"]["points"], 400_000)
        self.assertIsNone(self.study.arm_plan("fixed-200k")["merged"]["refine"])
        self.assertEqual(self.study.arm_plan("refine")["merged"]["refine"]["moments"], "zero")

    def test_overrides_are_checked_and_recorded(self):
        arm = self.study.arm_plan("refine", 60000, [20000, 40000], 36000)
        self.assertEqual(arm["override"], {"iterations": 60000, "snapshots": [20000, 40000], "fit_seconds": 36000})
        self.assertEqual(arm["merged"]["iterations"], 60000)
        st = self.study
        scoring = 2 * st.score_limit(10_000_000, 225) + st.score_limit(10_000_000, 225 + 24 + 3) + 3 * st.LPIPS_SECONDS
        self.assertAlmostEqual(st.planned_seconds(arm), 36000 + st.PAUSE_SECONDS + scoring)
        self.assertAlmostEqual(st.planned_seconds(arm, rescore=True), scoring)

    def test_score_limits_grow_with_the_mesh(self):
        st = self.study
        self.assertEqual(st.score_limit(100_000, 10), st.SCORE_BASE_SECONDS + 10 * st.SCORE_RENDER_MIN)
        # Twice tetref's measured 244 ms a frame at 1.34M tets, about; and four million tets get 1.6 s a render.
        self.assertAlmostEqual((st.score_limit(1_343_382, 1) - st.SCORE_BASE_SECONDS) / 0.244, 2.2, delta=0.1)
        self.assertAlmostEqual(st.score_limit(4_000_000, 252), st.SCORE_BASE_SECONDS + 252 * 1.6)
        arm = st.arm_plan("smoke")
        self.assertEqual((st.snapshot_renders(arm, False), st.snapshot_renders(arm, True)), (50, 61))
        for bad in (("nope",), ("refine", 1000, None), ("refine", None, [5]), ("refine", 1000, [2000])):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.study.arm_plan(*bad)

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
