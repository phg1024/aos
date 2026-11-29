"""Tests for reference/tetref: the spec's oracle (numpy, everywhere) and the vectorized PyTorch renderer
(where torch is installed: the tet env, CPU only).

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_tetref.py'

The analytic cases put a camera on the z axis looking down at tets whose crossing of the axis is
known, so the center pixel's value is closed form: one tet, two tets in a row, a ray that misses,
and a cube of one density (the lengths a ray spends in the tets sum to the cube's side, whatever the
tessellation). The renderer is checked against the oracle on random meshes and cameras, against
itself across chunk sizes, by autograd against finite differences in float64, and for the absence of
a Python loop over tets.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None

# One tet whose crossing of the z axis runs from z = -0.5 to 0.7, and one below it sharing its base,
# from z = -1.5 to -0.5.
BASE = [[-1.0, -1.0, -0.5], [2.0, -1.0, -0.5], [-1.0, 2.0, -0.5]]
TWO_TETS_VERTICES = np.array(BASE + [[0.0, 0.0, 0.7], [0.0, 0.0, -1.5]])
UPPER, LOWER = [0, 1, 2, 3], [0, 2, 1, 4]


def look_at(position, size: int, focal: float, up=(0.0, 0.0, 1.0)) -> dict:
    """An OpenCV camera at position looking at the origin; size x size pixels."""
    pos = np.asarray(position, np.float64)
    z = -pos / np.linalg.norm(pos)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)  # camera axes in world columns
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = R.T, -R.T @ pos
    K = np.array([[focal, 0.0, size / 2.0], [0.0, focal, size / 2.0], [0.0, 0.0, 1.0]])
    return {"w2c": w2c, "K": K, "width": size, "height": size}


def top_camera(size: int = 5, focal: float = 2.0) -> dict:
    """On the z axis at 4, looking down; with an odd size the center pixel's ray is the axis."""
    return look_at([0.0, 0.0, 4.0], size, focal, up=(0.0, 1.0, 0.0))


def oriented(vertices, tets):
    tets = np.array(tets)
    vol = tetmesh.signed_volumes(np.asarray(vertices, np.float32), tets)
    tets[vol < 0, 2], tets[vol < 0, 3] = tets[vol < 0, 3].copy(), tets[vol < 0, 2].copy()
    return tets


def expected_two(sigmas, lengths, rgbs, background=1.0):
    acc, T = np.zeros(3), 1.0
    for s, l, c in zip(sigmas, lengths, rgbs):
        a = math.exp(-s * l)
        acc += T * (1 - a) * np.asarray(c)
        T *= a
    return acc + T * background


def dc_sh(rgb) -> np.ndarray:
    """Degree-1 SH with only the DC term, giving rgb from every direction."""
    sh = np.zeros((4, 3))
    sh[0] = (np.asarray(rgb, np.float64) - 0.5) / spec.SH_C0
    return sh


def linear_case():
    """One tet on the axis (apex z = 0.7, base at z = -0.5) with a DC color per mesh vertex; the center
    ray enters at the apex (vertex 3) and leaves through the base at barycentric (1/3, 1/3, 1/3)."""
    rgb = np.array([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9], [0.95, 0.95, 0.2], [0.5, 0.5, 0.5]])
    vertex_sh = np.stack([dc_sh(c) for c in rgb])
    c_in, c_out = rgb[3], rgb[:3].mean(0)
    A, B = spec.linear_segment(0.8 * 1.2)
    return vertex_sh, c_in * A + (c_out - c_in) * B + math.exp(-0.96)


def sh_for_gray(value: float) -> np.ndarray:
    sh = np.zeros((4, 3))
    sh[0] = (value - 0.5) / spec.SH_C0
    return sh


class SpecTest(unittest.TestCase):
    def test_softplus_and_inverse(self):
        for y in (1e-3, 0.2, 1.0, 30.0):
            self.assertAlmostEqual(float(spec.softplus(spec.softplus_inverse(y))), y, places=9)

    def test_rays_through_pixel_centers(self):
        cam = top_camera(5, 2.0)
        origin, dirs = spec.rays(cam)
        np.testing.assert_allclose(origin, [0, 0, 4], atol=1e-12)
        np.testing.assert_allclose(dirs[12], [0, 0, -1], atol=1e-12)  # row 2, column 2: the axis
        # Row 0, column 4: (4.5 - 2.5, 0.5 - 2.5) / 2 = (1, -1) in the camera, x right and y down.
        d = np.array([1.0, 1.0, -1.0]) / math.sqrt(3)  # camera y is world -y here
        np.testing.assert_allclose(dirs[4], d, atol=1e-12)

    def test_sh_color_is_dc_plus_linear(self):
        sh = np.zeros((4, 3))
        sh[0], sh[2] = 0.3, [1.0, 0.0, -1.0]
        down = spec.sh_color(sh, np.array([0.0, 0.0, -1.0]))
        np.testing.assert_allclose(down, spec.SH_C0 * 0.3 - spec.SH_C1 * np.array([1.0, 0.0, -1.0]) + 0.5)
        self.assertTrue((spec.sh_color(np.full((4, 3), -9.0), np.array([1.0, 0, 0])) >= 0).all())

    def test_barycentric_segment_matches_sampling(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            tet = rng.normal(size=(4, 3))
            o = rng.normal(size=3) * 3
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            seg = spec.segment_barycentric(tet, o, d)
            ts = np.linspace(0, 8, 4001)
            M = np.stack([tet[1] - tet[0], tet[2] - tet[0], tet[3] - tet[0]], 1)
            lam3 = np.linalg.solve(M, (o + ts[:, None] * d - tet[0]).T).T
            inside = (lam3 >= 0).all(1) & (lam3.sum(1) <= 1)
            if seg is None or seg[1] > 8:
                if seg is None:
                    self.assertFalse(inside.any())
                continue
            self.assertTrue(inside[(ts > seg[0] + 0.003) & (ts < seg[1] - 0.003)].all())
            self.assertFalse(inside[(ts < seg[0] - 0.003) | (ts > seg[1] + 0.003)].any())

    def test_linear_segment_against_quadrature(self):
        s_ = np.linspace(0.0, 1.0, 400_001)
        trapezoid = getattr(np, "trapezoid", None) or np.trapz  # trapz is deprecated in NumPy 2
        for x in (1e-4, 5e-3, 0.0099, 0.0101, 0.3, 2.0, 8.0):
            f = x * np.exp(-x * s_)
            A_num = trapezoid(f, s_)
            B_num = trapezoid(f * s_, s_)  # c(s) = s / l with l = 1: c_in 0, c_out 1
            A, B = spec.linear_segment(x)
            self.assertAlmostEqual(float(A), A_num, delta=1e-9 * max(1.0, A_num))
            self.assertAlmostEqual(float(B), B_num, delta=1e-9 * max(1.0, B_num), msg=f"x {x}")

    def test_series_meets_the_closed_form_at_the_switch(self):
        x = spec.SERIES_BELOW
        series = x / 2 - x ** 2 / 3 + x ** 3 / 8 - x ** 4 / 30 + x ** 5 / 144
        exact = -math.expm1(-x) / x - math.exp(-x)
        self.assertLess(abs(series - exact) / exact, 1e-10)
        below, above = spec.linear_segment(np.nextafter(x, 0))[1], spec.linear_segment(x)[1]
        self.assertLess(abs(below - above) / above, 1e-10)
        self.assertEqual(float(spec.linear_segment(0.0)[1]), 0.0)

    def test_color_kind(self):
        self.assertEqual(spec.color_kind({"density": 0, "vertex_sh": 0}), "vertex")
        with self.assertRaises(ValueError):
            spec.color_kind({"density": 0, "sh": 0, "corner_sh": 0})
        with self.assertRaises(ValueError):
            spec.color_kind({"density": 0})

    def test_oracle_linear_color_on_the_axis(self):
        vertex_sh, want = linear_case()
        tets = oriented(TWO_TETS_VERTICES, [UPPER])
        raw = [spec.softplus_inverse(0.8)]
        img = spec.oracle_render(TWO_TETS_VERTICES, tets, raw, vertex_sh, top_camera(), color="vertex")
        np.testing.assert_allclose(img[2, 2], want, atol=1e-12)
        corner = vertex_sh[tets]  # the same colors as per-corner SH
        img_c = spec.oracle_render(TWO_TETS_VERTICES, tets, raw, corner, top_camera(), color="corner")
        np.testing.assert_allclose(img_c, img, atol=1e-12)

    def test_oracle_uniform_corners_are_the_constant_model(self):
        mesh, raw, _, cam = random_case(4)
        rgb = np.random.default_rng(3).uniform(0.1, 0.9, size=(len(mesh.tets), 3))
        tet_sh = np.stack([dc_sh(c) for c in rgb])
        constant = spec.oracle_render(mesh.vertices, mesh.tets, raw, tet_sh, cam)
        corners = np.repeat(tet_sh[:, None], 4, axis=1)
        np.testing.assert_allclose(spec.oracle_render(mesh.vertices, mesh.tets, raw, corners, cam, color="corner"),
                                   constant, atol=1e-12)

    def test_oracle_one_tet(self):
        cam = top_camera()
        tets = oriented(TWO_TETS_VERTICES, [UPPER])
        sh = np.zeros((1, 4, 3))
        sh[0, 0] = 0.4
        sh[0, 2] = [0.2, 0.0, -0.1]
        raw = np.array([spec.softplus_inverse(0.8)])
        img = spec.oracle_render(TWO_TETS_VERTICES, tets, raw, sh, cam)
        # The centroid is straight below the camera: direction (0, 0, -1), so z = -1.
        c = spec.SH_C0 * 0.4 - spec.SH_C1 * np.array([0.2, 0.0, -0.1]) + 0.5
        np.testing.assert_allclose(img[2, 2], expected_two([0.8], [1.2], [c]), atol=1e-12)
        np.testing.assert_allclose(img[0, 4], [1.0, 1.0, 1.0])  # a ray that misses: the background

    def test_oracle_two_tets_in_order(self):
        tets = oriented(TWO_TETS_VERTICES, [LOWER, UPPER])  # listed back to front: the oracle sorts
        raw = np.array([spec.softplus_inverse(2.0), spec.softplus_inverse(0.5)])
        sh = np.stack([sh_for_gray(0.1), sh_for_gray(0.9)])
        img = spec.oracle_render(TWO_TETS_VERTICES, tets, raw, sh, top_camera())
        np.testing.assert_allclose(img[2, 2], expected_two([0.5, 2.0], [1.2, 1.0], [[0.9] * 3, [0.1] * 3]), atol=1e-12)

    def test_oracle_cube_of_one_density(self):
        mesh = tetmesh.build(12, seed=3, extent=1.5)
        T = len(mesh.tets)
        raw = np.full(T, spec.softplus_inverse(0.3))
        sh = np.repeat(sh_for_gray(0.25)[None], T, axis=0)
        img = spec.oracle_render(mesh.vertices, mesh.tets, raw, sh, top_camera(3, 2.0))
        np.testing.assert_allclose(img[1, 1], expected_two([0.3], [3.0], [[0.25] * 3]), atol=1e-9)


def random_case(seed: int, points: int = 8, size: int = 7):
    rng = np.random.default_rng(seed)
    mesh = tetmesh.build(points, seed=seed, extent=1.0)
    T = len(mesh.tets)
    raw = rng.normal(0.0, 1.0, size=T)
    sh = rng.normal(0.0, 0.3, size=(T, 4, 3))
    sh[:, 0] += 0.2
    elev, azim = rng.uniform(0.2, 1.2), rng.uniform(0, 2 * math.pi)
    pos = 4.0 * np.array([math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)])
    return mesh, raw, sh, look_at(pos, size, focal=size * 1.6)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class VectorizedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import tetref
        cls.torch, cls.tetref = torch, tetref

    def render(self, vertices, tets, raw, sh, camera, dtype=None, **kw):
        torch = self.torch
        dtype = dtype or torch.float64
        mesh = self.tetref.prepare(vertices, tets, dtype=dtype)
        params = {"density": torch.as_tensor(raw, dtype=dtype), "sh": torch.as_tensor(sh, dtype=dtype)}
        return self.tetref.render(mesh, params, camera, **kw)

    def test_analytic_cases(self):
        cam = top_camera()
        tets = oriented(TWO_TETS_VERTICES, [UPPER])
        sh = np.zeros((1, 4, 3))
        sh[0, 0], sh[0, 2] = 0.4, [0.2, 0.0, -0.1]
        img = self.render(TWO_TETS_VERTICES, tets, [spec.softplus_inverse(0.8)], sh, cam).numpy()
        c = spec.SH_C0 * 0.4 - spec.SH_C1 * np.array([0.2, 0.0, -0.1]) + 0.5
        np.testing.assert_allclose(img[2, 2], expected_two([0.8], [1.2], [c]), atol=1e-12)
        np.testing.assert_allclose(img[0, 4], [1.0, 1.0, 1.0])
        two = oriented(TWO_TETS_VERTICES, [LOWER, UPPER])
        img = self.render(TWO_TETS_VERTICES, two, [spec.softplus_inverse(2.0), spec.softplus_inverse(0.5)],
                          np.stack([sh_for_gray(0.1), sh_for_gray(0.9)]), cam).numpy()
        np.testing.assert_allclose(img[2, 2], expected_two([0.5, 2.0], [1.2, 1.0], [[0.9] * 3, [0.1] * 3]), atol=1e-12)

    def test_early_termination_probe(self):
        # gradcheck's probe, not the reference: the front tet (x = 12) leaves T = 6e-6 at the back one.
        torch = self.torch
        two = oriented(TWO_TETS_VERTICES, [LOWER, UPPER])
        mesh = self.tetref.prepare(TWO_TETS_VERTICES, two, dtype=torch.float64)
        sh = torch.as_tensor(np.stack([sh_for_gray(0.1), sh_for_gray(0.9)]))

        def run(**kw):
            density = torch.tensor([spec.softplus_inverse(2.0), spec.softplus_inverse(10.0)], dtype=torch.float64,
                                   requires_grad=True)
            img = self.tetref.render(mesh, {"density": density, "sh": sh}, top_camera(), **kw)
            img[2, 2].sum().backward()
            return img[2, 2].detach().numpy(), density.grad.numpy()

        full, g_full = run()
        stopped, g_stopped = run(stop_below=1e-4)
        np.testing.assert_allclose(full, expected_two([10.0, 2.0], [1.2, 1.0], [[0.9] * 3, [0.1] * 3]), atol=1e-12)
        np.testing.assert_allclose(stopped, expected_two([10.0], [1.2], [[0.9] * 3]), atol=1e-12)
        self.assertLess(np.abs(full - stopped).max(), 1e-4)
        self.assertEqual(g_stopped[0], 0.0)  # the back tet: no gradient past the stop
        self.assertNotEqual(g_full[0], 0.0)
        np.testing.assert_array_equal(run(stop_below=1e-30)[0], full)
        with self.assertRaises(ValueError):
            self.tetref.render(mesh, {"density": torch.zeros(2, dtype=torch.float64),
                                      "corner_sh": torch.zeros(2, 4, 4, 3, dtype=torch.float64)}, top_camera(),
                               stop_below=1e-4)

    def test_cube_of_one_density(self):
        mesh = tetmesh.build(200, seed=4, extent=1.5)
        T = len(mesh.tets)
        img = self.render(mesh.vertices, mesh.tets, np.full(T, spec.softplus_inverse(0.3)),
                          np.repeat(sh_for_gray(0.25)[None], T, axis=0), top_camera(3, 2.0)).numpy()
        np.testing.assert_allclose(img[1, 1], expected_two([0.3], [3.0], [[0.25] * 3]), atol=1e-6)

    def test_matches_the_oracle(self):
        for seed in range(6):
            mesh, raw, sh, cam = random_case(seed)
            want = spec.oracle_render(mesh.vertices, mesh.tets, raw, sh, cam)
            got64 = self.render(mesh.vertices, mesh.tets, raw, sh, cam).numpy()
            np.testing.assert_allclose(got64, want, atol=1e-9, err_msg=f"seed {seed}")
            got32 = self.render(mesh.vertices, mesh.tets, raw, sh, cam, dtype=self.torch.float32).numpy()
            np.testing.assert_allclose(got32, want, atol=2e-5, err_msg=f"seed {seed}, float32")
            self.assertLess(np.abs(want - 1.0).max(), 1.0)  # something was drawn
            self.assertGreater(np.abs(want - 1.0).max(), 1e-3)

    def test_chunk_size_changes_nothing(self):
        mesh, raw, sh, cam = random_case(11, points=30, size=9)
        images = [self.render(mesh.vertices, mesh.tets, raw, sh, cam, chunk_rows=k).numpy() for k in (1, 2, 4, 9, 64)]
        for img in images[1:]:
            np.testing.assert_allclose(img, images[0], atol=1e-12)

    def test_gradients_against_finite_differences(self):
        torch = self.torch
        mesh, raw, sh, cam = random_case(5, points=5, size=5)
        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
        weights = torch.as_tensor(np.random.default_rng(1).normal(size=(5, 5, 3)))

        def loss(density, sh_):
            return (self.tetref.render(prepared, {"density": density, "sh": sh_}, cam) * weights).sum()

        d = torch.as_tensor(raw, dtype=torch.float64).requires_grad_()
        s = torch.as_tensor(sh, dtype=torch.float64).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(loss, (d, s), eps=1e-6, atol=1e-6, rtol=1e-4))
        loss(d, s).backward()
        self.assertGreater(d.grad.abs().max().item(), 0)
        self.assertGreater(s.grad.abs().max().item(), 0)

    def test_variants_give_the_same_images(self):
        torch = self.torch
        mesh, raw, sh, cam = random_case(21, points=300, size=24)
        base = self.render(mesh.vertices, mesh.tets, raw, sh, cam).numpy()  # float64, two sorts, float64 scan
        for sort in ("two", "key"):
            for scan in ("float64", "float32"):
                with self.subTest(sort=sort, scan=scan):
                    img64 = self.render(mesh.vertices, mesh.tets, raw, sh, cam, sort=sort, scan=scan).numpy()
                    np.testing.assert_allclose(img64, base, atol=1e-12)
                    img32 = self.render(mesh.vertices, mesh.tets, raw, sh, cam, dtype=torch.float32, sort=sort,
                                        scan=scan).numpy()
                    np.testing.assert_allclose(img32, base, atol=2e-5)
        with self.assertRaises(ValueError):
            self.render(mesh.vertices, mesh.tets, raw, sh, cam, sort="three")
        with self.assertRaises(ValueError):
            self.render(mesh.vertices, mesh.tets, raw, sh, cam, scan="float16")

    def test_float32_scan_gradients(self):
        torch = self.torch
        mesh, raw, sh, cam = random_case(5, points=5, size=5)
        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
        weights = torch.as_tensor(np.random.default_rng(2).normal(size=(5, 5, 3)))

        def loss(density, sh_):
            return (self.tetref.render(prepared, {"density": density, "sh": sh_}, cam, sort="key",
                                       scan="float32") * weights).sum()

        d = torch.as_tensor(raw, dtype=torch.float64).requires_grad_()
        s_ = torch.as_tensor(sh, dtype=torch.float64).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(loss, (d, s_), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_profile_names_the_stages(self):
        mesh, raw, sh, cam = random_case(3)
        profile = {}
        self.render(mesh.vertices, mesh.tets, raw, sh, cam, chunk_rows=3, profile=profile)
        self.assertEqual(sorted(profile), ["bands", "candidate_pairs", "candidates", "composite", "hit_segments",
                                           "rays", "segments", "sort"])
        self.assertEqual(profile["bands"], 3)  # 7 rows at 3 a band, far within the pair budget
        self.assertTrue(all(v >= 0 for v in profile.values()))
        self.assertGreater(profile["hit_segments"], 0)
        self.assertGreaterEqual(profile["candidate_pairs"], profile["hit_segments"])

    def test_the_default_is_the_key_sort_and_the_float64_scan(self):
        from tetref import vectorized
        self.assertEqual((vectorized.SORT, vectorized.SCAN), ("key", "float64"))

    def render_kind(self, mesh, raw, color_sh, cam, kind, dtype=None, **kw):
        torch = self.torch
        dtype = dtype or torch.float64
        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=dtype)
        params = {"density": torch.as_tensor(raw, dtype=dtype), spec.COLOR_KEYS[kind]: torch.as_tensor(color_sh, dtype=dtype)}
        return self.tetref.render(prepared, params, cam, **kw)

    def linear_params(self, mesh, kind, seed=0):
        rng = np.random.default_rng(seed)
        n = len(mesh.vertices) if kind == "vertex" else len(mesh.tets)
        shape = (n, 4, 3) if kind == "vertex" else (n, 4, 4, 3)
        sh = rng.normal(0.0, 0.3, size=shape)
        sh[..., 0, :] += 0.2
        return sh

    def test_plane_barycentrics_match_the_oracles(self):
        torch = self.torch
        from tetref import vectorized as v
        mesh, _, _, cam = random_case(8, points=30, size=9)
        m = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
        W, H = cam["width"], cam["height"]
        origin, dirs, w2c, K = v.camera_rays(cam, torch.float64, None)
        c0, c1, r0, r1 = v.screen_boxes(m, w2c, K, W, H)
        pix, tet = v.band_pairs(c0, c1, r0, r1, 0, H, W)
        t_in, length, hit, nd, room = v.segments(m, origin, dirs, pix, tet, planes=True)
        pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
        lam_in, lam_out = v.plane_barycentrics(m, tet, t_in, length, nd[hit], room[hit])
        self.assertGreater(len(tet), 50)
        np.testing.assert_allclose(lam_in.sum(1).numpy(), 1.0, atol=1e-12)
        np.testing.assert_allclose(lam_out.sum(1).numpy(), 1.0, atol=1e-12)
        self.assertGreater(lam_in.min().item(), -1e-9)
        self.assertGreater(lam_out.min().item(), -1e-9)
        o, d = origin.numpy(), dirs.numpy()
        verts = mesh.vertices.astype(np.float64)
        for k in range(0, len(tet), max(1, len(tet) // 60)):
            t, px = int(tet[k]), int(pix[k])
            seg = spec.segment_barycentric(verts[mesh.tets[t]], o, d[px], full=True)
            self.assertIsNotNone(seg)
            np.testing.assert_allclose(lam_in[k].numpy(), seg[2], atol=1e-12)
            np.testing.assert_allclose(lam_out[k].numpy(), seg[3], atol=1e-12)

    def test_linear_color_on_the_axis(self):
        vertex_sh, want = linear_case()
        tets = oriented(TWO_TETS_VERTICES, [UPPER])
        mesh = tetmesh.TetMesh(TWO_TETS_VERTICES.astype(np.float32), tets, np.full((1, 4), -1), {})
        img = self.render_kind(mesh, [spec.softplus_inverse(0.8)], vertex_sh, top_camera(), "vertex").numpy()
        np.testing.assert_allclose(img[2, 2], want, atol=1e-12)

    def test_linear_layouts_match_the_oracle(self):
        for kind in ("corner", "vertex"):
            for seed in range(3):
                with self.subTest(kind=kind, seed=seed):
                    mesh, raw, _, cam = random_case(seed)
                    sh = self.linear_params(mesh, kind, seed)
                    want = spec.oracle_render(mesh.vertices, mesh.tets, raw, sh, cam, color=kind)
                    np.testing.assert_allclose(self.render_kind(mesh, raw, sh, cam, kind).numpy(), want, atol=1e-9)
                    got32 = self.render_kind(mesh, raw, sh, cam, kind, dtype=self.torch.float32).numpy()
                    np.testing.assert_allclose(got32, want, atol=3e-5)

    def test_uniform_corners_are_the_constant_model(self):
        mesh, raw, sh, cam = random_case(6)
        constant = self.render(mesh.vertices, mesh.tets, raw, sh, cam).numpy()
        # Per-corner SH equal to the tet's, evaluated at the vertex directions, differ through the linear terms;
        # with DC only every direction gives the same color.
        dc = np.zeros_like(sh)
        dc[:, 0] = sh[:, 0]
        constant = self.render(mesh.vertices, mesh.tets, raw, dc, cam).numpy()
        corners = np.repeat(dc[:, None], 4, axis=1)
        np.testing.assert_allclose(self.render_kind(mesh, raw, corners, cam, "corner").numpy(), constant, atol=1e-12)

    def test_linear_gradients_against_finite_differences(self):
        torch = self.torch
        for kind in ("corner", "vertex"):
            with self.subTest(kind=kind):
                mesh, raw, _, cam = random_case(5, points=5, size=5)
                sh = self.linear_params(mesh, kind, 1)
                prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
                weights = torch.as_tensor(np.random.default_rng(2).normal(size=(5, 5, 3)))
                key = spec.COLOR_KEYS[kind]

                def loss(density, color):
                    return (self.tetref.render(prepared, {"density": density, key: color}, cam) * weights).sum()

                d = torch.as_tensor(raw, dtype=torch.float64).requires_grad_()
                c = torch.as_tensor(sh, dtype=torch.float64).requires_grad_()
                self.assertTrue(torch.autograd.gradcheck(loss, (d, c), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_small_optical_depths_cross_the_series_switch_smoothly(self):
        torch = self.torch
        from tetref import vectorized
        x = torch.tensor([spec.SERIES_BELOW * (1 - 1e-9), spec.SERIES_BELOW, 1e-6, 0.0, 3.0], dtype=torch.float64,
                         requires_grad=True)
        A, B = vectorized.linear_segment(x)
        A_np, B_np = spec.linear_segment(x.detach().numpy())
        np.testing.assert_allclose(B.detach().numpy(), B_np, rtol=1e-12, atol=1e-15)
        B.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        np.testing.assert_allclose(x.grad[0].item(), x.grad[1].item(), rtol=1e-6)  # dB/dx is continuous there
        self.assertAlmostEqual(x.grad[3].item(), 0.5)  # dB/dx at 0 is 1/2

    def test_a_camera_inside_the_mesh_is_refused(self):
        mesh, raw, sh, _ = random_case(2)
        with self.assertRaises(ValueError):
            self.render(mesh.vertices, mesh.tets, raw, sh, look_at([0.2, 0.1, 0.3], 5, 5.0))


def vertex_case(seed: int, kind: str, points: int = 8, size: int = 7):
    """random_case's mesh and camera with a log density per vertex and colour in kind's layout ("tet" or "vertex")."""
    mesh, _, sh, cam = random_case(seed, points, size)
    rng = np.random.default_rng(100 + seed)
    vlog = rng.normal(-0.5, 1.0, size=len(mesh.vertices))
    if kind == "vertex":
        sh = rng.normal(0.0, 0.3, size=(len(mesh.vertices), 4, 3))
        sh[:, 0] += 0.2
    return mesh, vlog, sh, cam


class VertexDensitySpecTest(unittest.TestCase):
    """The vertex density layout (decisions 22 and 23): a log density per vertex, linear in a tet, with tet or
    vertex colour, the latter under the const term and colour_weights."""

    def test_density_layout(self):
        self.assertEqual(spec.density_layout({"density": 0, "sh": 0}), "tet")
        self.assertEqual(spec.density_layout({"vertex_log_density": 0, "vertex_sh": 0}), "vertex")
        self.assertEqual(spec.density_layout({"vertex_log_density": 0, "sh": 0}), "vertex")
        for bad in ({"density": 0, "vertex_log_density": 0, "sh": 0}, {"sh": 0},
                    {"vertex_log_density": 0, "corner_sh": 0}):
            with self.assertRaises(ValueError):
                spec.density_layout(bad)

    def test_colour_weights(self):
        np.testing.assert_array_equal(spec.colour_weights([0.2, 0.3, 0.1, 0.4]),
                                      np.array([0.2, 0.3, 0.1, 0.4]) / 1.0)
        np.testing.assert_allclose(spec.colour_weights([0.2, 0.3, 0.1, 0.45]), np.array([0.2, 0.3, 0.1, 0.45]) / 1.05)
        np.testing.assert_allclose(spec.colour_weights([0.5, 0.5, 0.5, 0.5]), [0.25] * 4)  # sum 2: clamped, scaled
        np.testing.assert_allclose(spec.colour_weights([-1.0, 0.5, 0.5, 1.0]), [0.0, 0.25, 0.25, 0.5])
        np.testing.assert_allclose(spec.colour_weights([0.0, 0.0, 0.0, 0.0]), [0.25] * 4)
        np.testing.assert_allclose(spec.colour_weights([np.nan, 0.0, 0.0, 0.0]), [0.25] * 4)

    def test_equal_corners_are_the_per_tet_model(self):
        for kind in ("tet", "vertex"):
            with self.subTest(kind=kind):
                mesh, _, sh, cam = vertex_case(3, kind, points=6, size=5)
                sigma = 0.7
                vlog = np.full(len(mesh.vertices), math.log(sigma))
                raw = np.full(len(mesh.tets), spec.softplus_inverse(sigma))
                want = spec.oracle_render(mesh.vertices, mesh.tets, raw, sh, cam, color=kind)
                got = spec.oracle_render(mesh.vertices, mesh.tets, vlog, sh, cam, color=kind, density="vertex")
                np.testing.assert_allclose(got, want, atol=1e-12)

    def test_one_tet_ramp_against_quadrature(self):
        tets = oriented(TWO_TETS_VERTICES, [UPPER])
        vlog = np.array([0.3, -1.2, 0.9, -0.4, 0.0])
        black = np.stack([sh_for_gray(0.0)])
        cam = top_camera()
        img = spec.oracle_render(TWO_TETS_VERTICES, tets, vlog, black, cam, density="vertex")
        o, dirs = spec.rays(cam)
        d = dirs[12]  # the centre pixel of 5 x 5: the axis
        t_in, t_out, lam_in, lam_out = spec.segment_barycentric(TWO_TETS_VERTICES[tets[0]], o, d, full=True)
        s = np.linspace(0.0, 1.0, 20001)
        lam = lam_in[None] + s[:, None] * (lam_out - lam_in)[None]
        dens = np.exp(lam @ vlog[tets[0]])
        h = (t_out - t_in) / (len(s) - 1)
        tau = h / 3 * (dens[0] + dens[-1] + 4 * dens[1:-1:2].sum() + 2 * dens[2:-1:2].sum())
        np.testing.assert_allclose(img[2, 2], [math.exp(-tau)] * 3, rtol=1e-10)

    def test_the_clamp(self):
        mesh, vlog, sh, cam = vertex_case(4, "tet", points=6, size=5)
        hi = vlog.copy()
        hi[::2] = 100.0
        at = vlog.copy()
        at[::2] = spec.LOG_MAX
        np.testing.assert_array_equal(
            spec.oracle_render(mesh.vertices, mesh.tets, hi, sh, cam, density="vertex"),
            spec.oracle_render(mesh.vertices, mesh.tets, at, sh, cam, density="vertex"))
        with self.assertRaises(ValueError):
            spec.oracle_render(mesh.vertices, mesh.tets, vlog, sh, cam, color="corner", density="vertex")


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class VertexDensityVectorizedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import tetref
        cls.torch, cls.tetref = torch, tetref

    def params(self, vlog, sh, kind, dtype):
        torch = self.torch
        return {"vertex_log_density": torch.as_tensor(vlog, dtype=dtype),
                spec.COLOR_KEYS[kind]: torch.as_tensor(sh, dtype=dtype)}

    def test_matches_the_oracle(self):
        torch = self.torch
        for kind in ("tet", "vertex"):
            for seed in range(4):
                with self.subTest(kind=kind, seed=seed):
                    mesh, vlog, sh, cam = vertex_case(seed, kind)
                    want = spec.oracle_render(mesh.vertices, mesh.tets, vlog, sh, cam, color=kind, density="vertex")
                    self.assertGreater(np.abs(want - 1.0).max(), 1e-3)
                    for dtype, atol in ((torch.float64, 1e-9), (torch.float32, 3e-5)):
                        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=dtype)
                        got = self.tetref.render(prepared, self.params(vlog, sh, kind, dtype), cam).numpy()
                        np.testing.assert_allclose(got, want, atol=atol)

    def test_chunk_size_changes_nothing(self):
        torch = self.torch
        mesh, vlog, sh, cam = vertex_case(7, "vertex", points=30, size=9)
        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
        p = self.params(vlog, sh, "vertex", torch.float64)
        a = self.tetref.render(prepared, p, cam, chunk_rows=2).numpy()
        b = self.tetref.render(prepared, p, cam, chunk_rows=64).numpy()
        np.testing.assert_allclose(a, b, atol=1e-13)

    def test_gradients_against_finite_differences(self):
        torch = self.torch
        for kind in ("tet", "vertex"):
            with self.subTest(kind=kind):
                mesh, vlog, sh, cam = vertex_case(5, kind, points=5, size=5)
                prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
                weights = torch.as_tensor(np.random.default_rng(2).normal(size=(5, 5, 3)))
                key = spec.COLOR_KEYS[kind]

                def loss(v, c):
                    return (self.tetref.render(prepared, {"vertex_log_density": v, key: c}, cam) * weights).sum()

                v = torch.as_tensor(vlog, dtype=torch.float64).requires_grad_()
                c = torch.as_tensor(sh, dtype=torch.float64).requires_grad_()
                self.assertTrue(torch.autograd.gradcheck(loss, (v, c), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_refusals(self):
        torch = self.torch
        mesh, vlog, sh, cam = vertex_case(1, "vertex", points=5, size=5)
        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float64)
        p = self.params(vlog, sh, "vertex", torch.float64)
        for kw in ({"scan": "float32"}, {"profile": {}}, {"stop_below": 1e-4}):
            with self.assertRaises(ValueError):
                self.tetref.render(prepared, p, cam, **kw)


def busy_case(seed: int = 4, points: int = 300, size: int = 24):
    """random_case's model on a mesh of many tets, seen close: thousands of candidate pairs a row."""
    mesh, raw, sh, cam = random_case(seed, points=points, size=size)
    cam = look_at(np.array([2.2, 1.3, 1.0]), size, focal=size * 1.2)
    return mesh, raw, sh, cam


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class PairBudgetTest(unittest.TestCase):
    """bands(): a band over pair_budget candidate pairs is cut; within it nothing moves."""

    @classmethod
    def setUpClass(cls):
        import torch
        import tetref
        from tetref import vectorized
        cls.torch, cls.tetref, cls.V = torch, tetref, vectorized

    def boxes(self, mesh, cam, dtype=None):
        torch = self.torch
        prepared = self.tetref.prepare(mesh.vertices, mesh.tets, dtype=dtype or torch.float64)
        W, H = cam["width"], cam["height"]
        boxes = self.V.screen_boxes(prepared, torch.as_tensor(cam["w2c"]), torch.as_tensor(cam["K"]), W, H)
        return prepared, boxes

    def test_row_pairs_count_what_band_pairs_builds(self):
        mesh, _, _, cam = busy_case()
        _, (c0, c1, r0, r1) = self.boxes(mesh, cam)
        H, W = cam["height"], cam["width"]
        per_row = self.V.row_pairs(c0, c1, r0, r1, H)
        self.assertGreater(min(per_row[4:-4]), 1000)  # busy rows
        for row0, row1 in ((0, H), (0, 1), (5, 9), (H - 3, H), (11, 12)):
            pix, _ = self.V.band_pairs(c0, c1, r0, r1, row0, row1, W)
            self.assertEqual(len(pix), sum(per_row[row0:row1]), (row0, row1))

    def test_row_pairs_are_the_index_add_counts(self):
        # The histogram form against the first one, two index_add_ into a long difference array, on random boxes
        # (off screen, empty and full width among them): the same counts, so the same bands.
        torch = self.torch

        def index_add(c0, c1, r0, r1, H):
            width = c1 - c0 + 1
            w = torch.where((width > 0) & (r1 >= r0), width, torch.zeros_like(width))
            diff = torch.zeros(H + 1, dtype=torch.long)
            diff.index_add_(0, r0.clamp(max=H), w)
            diff.index_add_(0, (r1 + 1).clamp(min=0, max=H), -w)
            return torch.cumsum(diff, 0)[:H].tolist()

        rng = np.random.default_rng(5)
        for T, W, H in ((1, 5, 3), (500, 9, 7), (200_000, 400, 400)):
            with self.subTest(T=T):
                c, r = rng.integers(-60, W + 60, T), rng.integers(-60, H + 60, T)
                c0 = torch.as_tensor(c).clamp(min=0)
                c1 = torch.as_tensor(c + rng.integers(-5, W, T)).clamp(max=W - 1)
                r0 = torch.as_tensor(r).clamp(min=0)
                r1 = torch.as_tensor(r + rng.integers(-5, 80, T)).clamp(max=H - 1)
                got = self.V.row_pairs(c0, c1, r0, r1, H)
                self.assertEqual(got, index_add(c0, c1, r0, r1, H))
                self.assertTrue(all(type(x) is int for x in got))
                for budget in (1, max(max(got), 1), sum(got) // 3 + 1):
                    with mock.patch.object(self.V, "row_pairs", index_add):
                        before = self.V.bands(c0, c1, r0, r1, H, 8, budget)
                    self.assertEqual(self.V.bands(c0, c1, r0, r1, H, 8, budget), before)
        mesh, _, _, cam = busy_case()
        _, boxes = self.boxes(mesh, cam)
        self.assertEqual(self.V.row_pairs(*boxes, cam["height"]), index_add(*boxes, cam["height"]))

    def test_the_cuts(self):
        mesh, _, _, cam = busy_case()
        _, (c0, c1, r0, r1) = self.boxes(mesh, cam)
        H = cam["height"]
        per_row = self.V.row_pairs(c0, c1, r0, r1, H)
        fixed = [(a, min(a + 8, H)) for a in range(0, H, 8)]
        self.assertEqual(self.V.bands(c0, c1, r0, r1, H, 8, None), fixed)
        self.assertEqual(self.V.bands(c0, c1, r0, r1, H, 8, max(sum(per_row[a:b]) for a, b in fixed)), fixed)
        for budget in (1, max(per_row) // 2, max(per_row), 3 * max(per_row), sum(per_row[8:16]) - 1):
            with self.subTest(budget=budget):
                cuts = self.V.bands(c0, c1, r0, r1, H, 8, budget)
                self.assertEqual(cuts, self.V.bands(c0, c1, r0, r1, H, 8, budget))  # the same every time
                self.assertEqual([a for a, _ in cuts][0], 0)
                self.assertEqual([b for _, b in cuts][-1], H)
                self.assertTrue(all(b == c for (_, b), (c, _) in zip(cuts, cuts[1:])))  # contiguous, in order
                for a, b in cuts:
                    held = sum(per_row[a:b])
                    self.assertTrue(held <= budget or b - a == 1, (a, b, held))  # a row over budget alone
                    self.assertEqual(a // 8, (b - 1) // 8)  # never across a fixed band's edge
                for a, b in fixed:  # a fixed band within the budget is kept whole
                    if sum(per_row[a:b]) <= budget:
                        self.assertIn((a, b), cuts)
                    else:
                        self.assertNotIn((a, b), cuts)
        self.assertEqual(self.V.bands(c0, c1, r0, r1, H, 8, 1), [(r, r + 1) for r in range(H)])

    def test_within_the_budget_the_images_are_bit_for_bit_the_same(self):
        torch = self.torch
        mesh, raw, sh, cam = busy_case()
        prepared, (c0, c1, r0, r1) = self.boxes(mesh, cam, torch.float32)
        per_row = self.V.row_pairs(c0, c1, r0, r1, cam["height"])
        self.assertLess(sum(per_row), self.V.PAIR_BUDGET)
        _, vlog, vsh, _ = vertex_case(4, "vertex", points=300, size=24)
        for params in ({"density": torch.as_tensor(raw, dtype=torch.float32),
                        "sh": torch.as_tensor(sh, dtype=torch.float32)},
                       {"vertex_log_density": torch.as_tensor(vlog, dtype=torch.float32),
                        "vertex_sh": torch.as_tensor(vsh, dtype=torch.float32)}):
            with self.subTest(layout=sorted(params)[0]):
                fixed = self.tetref.render(prepared, params, cam, pair_budget=None)
                default = self.tetref.render(prepared, params, cam)
                exact = self.tetref.render(prepared, params, cam, pair_budget=sum(per_row))
                self.assertEqual(fixed.numpy().tobytes(), default.numpy().tobytes())
                self.assertEqual(fixed.numpy().tobytes(), exact.numpy().tobytes())

    def test_cut_bands_differ_only_by_rounding(self):
        # One fixed band holds the whole frame; a budget of a seventh of it cuts it into about seven.
        torch = self.torch
        mesh, raw, sh, cam = busy_case()
        _, vlog, vsh, _ = vertex_case(4, "vertex", points=300, size=24)
        H = cam["height"]
        for dtype, atol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
            prepared, (c0, c1, r0, r1) = self.boxes(mesh, cam, dtype)
            budget = sum(self.V.row_pairs(c0, c1, r0, r1, H)) // 7
            self.assertGreaterEqual(len(self.V.bands(c0, c1, r0, r1, H, 64, budget)), 7)
            for params in ({"density": torch.as_tensor(raw, dtype=dtype), "sh": torch.as_tensor(sh, dtype=dtype)},
                           {"vertex_log_density": torch.as_tensor(vlog, dtype=dtype),
                            "vertex_sh": torch.as_tensor(vsh, dtype=dtype)}):
                with self.subTest(dtype=str(dtype), layout=sorted(params)[0]):
                    whole = self.tetref.render(prepared, params, cam, chunk_rows=64, pair_budget=None).numpy()
                    cut = self.tetref.render(prepared, params, cam, chunk_rows=64, pair_budget=budget).numpy()
                    self.assertGreater(np.abs(whole - 1.0).max(), 0.05)  # something was drawn
                    np.testing.assert_allclose(cut, whole, rtol=0, atol=atol)

    def test_cut_bands_keep_the_gradients(self):
        torch = self.torch
        mesh, raw, sh, cam = busy_case(points=60, size=12)
        prepared, (c0, c1, r0, r1) = self.boxes(mesh, cam)
        budget = sum(self.V.row_pairs(c0, c1, r0, r1, cam["height"])) // 5
        weights = torch.as_tensor(np.random.default_rng(3).normal(size=(12, 12, 3)))
        grads = []
        for pb in (None, budget):
            d = torch.as_tensor(raw).requires_grad_()
            s_ = torch.as_tensor(sh).requires_grad_()
            (self.tetref.render(prepared, {"density": d, "sh": s_}, cam, chunk_rows=64, pair_budget=pb)
             * weights).sum().backward()
            grads.append((d.grad.numpy(), s_.grad.numpy()))
        for a, b in zip(*grads):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class BandsToolTest(unittest.TestCase):
    """tests/tetref_bands.py on a tiny scene on the CPU: its lines and summary, and the timing fields."""

    def setUp(self):
        import json
        import tempfile
        from PIL import Image
        sys.path.insert(0, str(CAMPAIGN / "tests"))
        import tetloop
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        mesh = tetmesh.build(40, seed=0, extent=1.0)
        tetmesh.save(mesh, tmp / "mesh.npz")
        rng = np.random.default_rng(0)
        V = len(mesh.vertices)
        tetloop.save_model(tmp / "model.npz", {"vertex_log_density": rng.normal(0, 1, V),
                                               "vertex_sh": rng.normal(0, 0.3, (V, 4, 3))},
                           {"recipe": dict(tetloop.RECIPE, size=400), "mesh_sha256": mesh.meta["sha256"]})
        (tmp / "test").mkdir()
        frames = []
        for k in range(2):
            a = math.pi * k
            pos = 4.0 * np.array([math.cos(0.45) * math.cos(a), math.cos(0.45) * math.sin(a), math.sin(0.45)])
            back = pos / np.linalg.norm(pos)
            right = np.cross([0.0, 0.0, 1.0], back)
            right /= np.linalg.norm(right)
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(back, right), back, pos
            Image.fromarray(np.zeros((8, 8, 4), np.uint8), "RGBA").save(tmp / "test" / f"r_{k}.png")
            frames.append({"file_path": f"./test/r_{k}", "transform_matrix": m.tolist()})
        (tmp / "transforms_test.json").write_text(json.dumps({"camera_angle_x": 0.69, "frames": frames}))
        self.scene = f"lego:{tmp / 'mesh.npz'}:{tmp / 'model.npz'}:{tmp}"

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *argv):
        import contextlib
        import io
        import json
        import tetref_bands
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = tetref_bands.main(["--scene", self.scene, *argv])
        return code, [json.loads(line) for line in out.getvalue().splitlines()]

    def test_lines_and_summary(self):
        code, lines = self.run_tool("--views", "2")
        self.assertEqual(code, 0)
        *rows, summary = lines
        self.assertEqual([r["class"] for r in rows[:2]], ["test", "test"])
        self.assertEqual(summary["poses"], len(rows))
        self.assertEqual((summary["set"], summary["cut"], summary["timed_classes_cut"]), ("guardcal", [], []))
        for r in rows:
            self.assertEqual((r["cut"], r["cut_max"]), (False, r["fixed_max"]))
            self.assertLessEqual(r["fixed_max"], r["pairs"])
        # A budget under a test pose's largest band cuts it: exit 1, and the pose is named.
        budget = rows[0]["fixed_max"] - 1
        code, lines = self.run_tool("--views", "2", "--budget", str(budget))
        self.assertEqual(code, 1)
        self.assertIn(0, lines[-1]["timed_classes_cut"])
        self.assertLessEqual(lines[0]["cut_max"], budget)
        self.assertGreater(lines[0]["bands"], rows[0]["bands"])

    def test_the_timing_fields(self):
        import tetref_bands
        args = tetref_bands.build_parser().parse_args(["--scene", self.scene, "--set", "test", "--repeats", "1"])
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            report = tetref_bands.survey(args, "cpu", True)
        self.assertTrue(report["passed"])
        for r in report["rows"]:
            self.assertGreater(r["frame_s"], 0)
            self.assertAlmostEqual(r["row_pairs_share"], r["row_pairs_s"] / r["frame_s"], places=3)
        self.assertEqual(report["summary"]["row_pairs_share_max"], max(r["row_pairs_share"] for r in report["rows"]))

    def test_time_needs_out_and_a_cap(self):
        import tetref_bands
        for argv in (["--time"], ["--time", "--out", "x.json", "--cap-mib", "9000"]):
            with contextlib_quiet():
                self.assertEqual(tetref_bands.main(["--scene", self.scene, *argv]), 2)


def contextlib_quiet():
    import contextlib
    import io
    return contextlib.redirect_stderr(io.StringIO())


class NoTetLoopTest(unittest.TestCase):
    def test_the_only_loops_are_over_faces_and_bands(self):
        tree = ast.parse((CAMPAIGN / "reference" / "tetref" / "vectorized.py").read_text())
        loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While, ast.comprehension))]
        # prepare's loop and generator over a tet's 4 faces; bands()'s over the fixed bands and a cut band's rows;
        # render's and render_vertex's over the bands.
        iters = sorted(ast.unparse(n.iter) for n in loops)
        self.assertEqual(iters, ["cuts", "cuts", "fixed", "range(0, H, chunk_rows)", "range(4)", "range(4)",
                                 "range(row0, row1)"])


if __name__ == "__main__":
    unittest.main()
