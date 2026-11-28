"""Tests for reference/start2 (Part 2's start) on the per-vertex layout and the per-tet one, CPU only: prepare and
load on either layout, the cull's bound for a vertex density, the PyTorch path against tetref and the oracle, the
card path's band fallback (with the extension faked), the refusals, and a float32 numpy model of the vertex
kernels' arithmetic (csrc/tetcand_fast: vertex_hit's tau and segment colour, composite_kernel<CAP, true>'s scan
and stop) against tetref. The card itself is card_start2.py's, on the node.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_start2.py'
"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
START2 = CAMPAIGN / "reference" / "start2"
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

HAVE_TORCH = importlib.util.find_spec("torch") is not None

if HAVE_TORCH:
    from test_tetref import random_case, vertex_case  # noqa: E402
    from tetref import spec  # noqa: E402


def load_start2():
    """start2's tetcand package under its own name, so it never meets reference/start's tetcand in sys.modules."""
    name = "start2_tetcand"
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, START2 / "tetcand" / "__init__.py",
                                               submodule_search_locations=[str(START2 / "tetcand")])
    mod = importlib.util.module_from_spec(s)
    sys.modules[name] = mod
    # No __pycache__ inside start2: its tree hash is pinned (test_photobar) and covers every file under it.
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        s.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = before
    return mod


def vertex_model(mesh, vlog, sh, torch, dtype=None):
    dtype = dtype or torch.float32
    return {"vertices": torch.as_tensor(mesh.vertices, dtype=torch.float32),
            "tets": torch.as_tensor(mesh.tets, dtype=torch.long),
            "neighbors": torch.as_tensor(mesh.neighbors, dtype=torch.long),
            "vertex_log_density": torch.as_tensor(vlog, dtype=dtype), "vertex_sh": torch.as_tensor(sh, dtype=dtype),
            "seconds": 10.0}


def tet_model(mesh, raw, sh, torch):
    return {"vertices": torch.as_tensor(mesh.vertices, dtype=torch.float32),
            "tets": torch.as_tensor(mesh.tets, dtype=torch.long),
            "neighbors": torch.as_tensor(mesh.neighbors, dtype=torch.long),
            "density": torch.as_tensor(raw, dtype=torch.float32), "sh": torch.as_tensor(sh, dtype=torch.float32),
            "seconds": 10.0}


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class Start2LayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import tetref
        cls.torch, cls.tetref, cls.s2 = torch, tetref, load_start2()

    def tetref_image(self, model, camera):
        torch = self.torch
        params = {k: model[k].float() for k in ("vertex_log_density", "vertex_sh", "density", "sh") if k in model}
        mesh = self.tetref.prepare(model["vertices"], model["tets"], dtype=torch.float32)
        return self.tetref.render(mesh, params, camera).numpy()

    def image(self, model, camera):
        with self.torch.no_grad():
            return self.s2.render(self.s2.load(self.s2.prepare(model)), camera).numpy()

    def test_prepare_keeps_either_layout(self):
        torch = self.torch
        mesh, vlog, sh, _ = vertex_case(0, "vertex")
        art = self.s2.prepare(vertex_model(mesh, vlog, sh, torch))
        self.assertEqual(sorted(art), ["neighbors", "tets", "vertex_log_density", "vertex_sh", "vertices"])
        mesh, raw, sh, _ = random_case(0)
        art = self.s2.prepare(tet_model(mesh, raw, sh, torch))
        self.assertEqual(sorted(art), ["density", "neighbors", "sh", "tets", "vertices"])

    def test_vertex_layout_is_tetref_bit_for_bit_without_cull(self):
        # Every tet above the cull: the CPU path is tetref's render_vertex, band for band.
        torch = self.torch
        for seed in range(3):
            with self.subTest(seed=seed):
                mesh, vlog, sh, cam = vertex_case(seed, "vertex")
                vlog = vlog + 3.0
                model = vertex_model(mesh, vlog, sh, torch)
                state = self.s2.load(self.s2.prepare(model))
                self.assertEqual(len(state["mesh"]["tets"]), len(mesh.tets))
                self.assertIsNone(state["fast"])  # no card here
                np.testing.assert_array_equal(self.image(model, cam), self.tetref_image(model, cam))

    def test_vertex_layout_against_the_oracle(self):
        torch = self.torch
        for seed in range(3):
            with self.subTest(seed=seed):
                mesh, vlog, sh, cam = vertex_case(seed, "vertex")
                want = spec.oracle_render(mesh.vertices, mesh.tets, vlog, sh, cam, color="vertex", density="vertex")
                got = self.image(vertex_model(mesh, vlog, sh, torch), cam)
                self.assertEqual((got.shape, got.dtype), (want.shape, np.float32))
                # The cull drops tets whose tau bound is under CULL_TAU: each moves a pixel by at most that.
                np.testing.assert_allclose(got, want, atol=4 * self.s2.CULL_TAU)

    def test_tet_layout_unchanged(self):
        torch = self.torch
        mesh, raw, sh, cam = random_case(3)
        model = tet_model(mesh, raw + 2.0, sh, torch)
        np.testing.assert_array_equal(self.image(model, cam), self.tetref_image(model, cam))

    def test_vertex_density_with_tet_colour(self):
        # Not an artifact layout, but the spec renders it: the PyTorch path, as tetref.
        torch = self.torch
        mesh, vlog, sh, cam = vertex_case(2, "tet")
        model = vertex_model(mesh, vlog + 3.0, sh, torch)
        model["sh"] = model.pop("vertex_sh")
        np.testing.assert_array_equal(self.image(model, cam), self.tetref_image(model, cam))

    def test_cull_bound_of_a_vertex_density(self):
        torch = self.torch
        mesh, vlog, sh, _ = vertex_case(4, "vertex", points=20)
        v = torch.as_tensor(mesh.vertices, dtype=torch.float64)
        t = torch.as_tensor(mesh.tets, dtype=torch.long)
        vlog = np.full(len(mesh.vertices), -30.0)
        hot = int(mesh.tets[0][0])
        vlog[hot] = 2.0
        keep = self.s2._keep_mask(v, t, vertex_log_density=torch.as_tensor(vlog))
        touches = torch.as_tensor((mesh.tets == hot).any(1))
        self.assertTrue(bool(keep[touches].all()))  # a tet with one dense corner can be dense inside
        self.assertFalse(bool(keep[~touches].any()))  # exp(-30) x an edge is far under the threshold
        # The bound itself: exp(the largest clamped corner) x the longest edge, against CULL_TAU.
        edge = self.s2._max_edge(v, t)
        for level in (-8.0, -5.0, 0.0, 40.0):
            flat = torch.full((len(mesh.vertices),), level, dtype=torch.float64)
            keep = self.s2._keep_mask(v, t, vertex_log_density=flat)
            want = math.exp(min(level, spec.LOG_MAX)) * edge >= self.s2.CULL_TAU
            self.assertTrue(torch.equal(keep, want), level)
        nan = torch.full((len(mesh.vertices),), -30.0, dtype=torch.float64)
        nan[hot] = float("nan")
        self.assertTrue(bool(self.s2._keep_mask(v, t, vertex_log_density=nan)[touches].all()))  # kept, as per tet
        with self.assertRaises(ValueError):
            self.s2._keep_mask(v, t)
        with self.assertRaises(ValueError):
            self.s2._keep_mask(v, t, density=torch.zeros(len(t)), vertex_log_density=flat)

    def test_cull_compacts_the_mesh_not_the_vertex_params(self):
        torch = self.torch
        mesh, vlog, sh, cam = vertex_case(5, "vertex", points=20)
        vlog = np.full(len(mesh.vertices), -30.0)
        vlog[mesh.tets[0]] = 1.0
        model = vertex_model(mesh, vlog, sh, torch)
        state = self.s2.load(self.s2.prepare(model))
        kept = len(state["mesh"]["tets"])
        self.assertLess(kept, len(mesh.tets))
        self.assertGreater(kept, 0)
        for k in ("normals", "offsets", "centroids", "heights"):
            self.assertEqual(len(state["mesh"][k]), kept)
        self.assertEqual(state["params"]["vertex_log_density"].shape, (len(mesh.vertices),))
        self.assertEqual(state["params"]["vertex_sh"].shape, (len(mesh.vertices), 4, 3))
        want = spec.oracle_render(mesh.vertices, mesh.tets, vlog, sh, cam, color="vertex", density="vertex")
        np.testing.assert_allclose(self.image(model, cam), want, atol=4 * self.s2.CULL_TAU)

    def test_refusals(self):
        torch = self.torch
        mesh, vlog, sh, cam = vertex_case(1, "vertex", points=5, size=5)
        model = vertex_model(mesh, vlog, sh, torch)
        both = dict(model, density=torch.zeros(len(mesh.tets)))
        with self.assertRaises(ValueError):
            self.s2.load(self.s2.prepare(both))
        neither = {k: v for k, v in model.items() if k != "vertex_log_density"}
        with self.assertRaises(ValueError):
            self.s2.load(self.s2.prepare(neither))
        corner = dict(model, corner_sh=torch.zeros(len(mesh.tets), 4, 4, 3))
        corner.pop("vertex_sh")
        with self.assertRaises(ValueError):  # a vertex density takes tet or vertex colour only
            self.s2.vectorized.render(self.s2.vectorized.prepare(model["vertices"], model["tets"]),
                                      {"vertex_log_density": corner["vertex_log_density"],
                                       "corner_sh": corner["corner_sh"]}, cam)
        state = self.s2.load(self.s2.prepare(model))
        for kw in ({"scan": "float32"}, {"profile": {}}, {"stop_below": 1e-4}):
            with self.assertRaises(ValueError):
                self.s2.vectorized.render(state["mesh"], state["params"], cam, **kw)

    def test_no_card_no_workspaces(self):
        torch = self.torch
        mesh, vlog, sh, _ = vertex_case(1, "vertex", points=5, size=5)
        prepared = self.s2.vectorized.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets))
        self.assertIsNone(self.s2.fast.for_mesh(prepared))
        self.assertIsNone(self.s2.fast.for_mesh(prepared, vertex=True))
        with mock.patch.object(self.s2.fast, "_band", None):
            with self.assertRaises(RuntimeError):
                self.s2.fast.fuse_bands({}, None, None, None, None, [(0, 1)], 1, None, None, 1.0, vertex=(None, None))

    def test_vertex_payload_needs_vertex_workspaces(self):
        fast = self.s2.fast
        with mock.patch.object(fast, "_band", object()), mock.patch.object(fast, "_composite", object()), \
                mock.patch.object(fast, "_band_vertex", object()), \
                mock.patch.object(fast, "_composite_vertex", object()):
            with self.assertRaisesRegex(RuntimeError, "vertex layout"):
                fast.fuse_bands({"vertex": False}, None, None, None, None, [(0, 1)], 1, None, None, 1.0,
                                vertex=(None, None))
        with mock.patch.object(fast, "_band", object()), mock.patch.object(fast, "_composite", object()), \
                mock.patch.object(fast, "_band_vertex", None):
            with self.assertRaisesRegex(RuntimeError, "vertex layout"):
                fast.fuse_bands({"vertex": True}, None, None, None, None, [(0, 1)], 1, None, None, 1.0,
                                vertex=(None, None))

    def test_card_path_wiring_with_a_faked_extension(self):
        # fuse_bands faked: the bands it flags are rendered by vertex_band into the same rows, the others keep
        # the card's pixels; the payload is the vertex log density and the frame's vertex colours; a fault in
        # the card's frame renders every band the PyTorch way.
        torch = self.torch
        vec = self.s2.vectorized
        mesh, vlog, sh, cam = vertex_case(6, "vertex", points=12, size=9)
        model = vertex_model(mesh, vlog + 3.0, sh, torch)
        state = self.s2.load(self.s2.prepare(model))
        want = self.tetref_image(model, cam)
        seen = {}

        def fake(fast_state, rays, centre, boxes, verts, rows, width, sigma, rgb, background, vertex=None):
            seen.update(rows=rows, vertex=vertex, sigma=sigma, rays=rays.shape, verts=verts.shape)
            image = torch.full((sum(r1 - r0 for r0, r1 in rows) * width, 3), -7.0)
            return image, [k % 2 == 1 for k in range(len(rows))]

        with mock.patch.object(vec.stage, "fuse_bands", fake):
            got = vec.render(state["mesh"], state["params"], cam, chunk_rows=2, fast={"vertex": True}).numpy()
        self.assertEqual(seen["rows"], [(0, 2), (2, 4), (4, 6), (6, 8), (8, 9)])
        self.assertIsNone(seen["sigma"])
        vl, vrgb = seen["vertex"]
        self.assertTrue(torch.equal(vl, state["params"]["vertex_log_density"]))
        self.assertEqual(tuple(vrgb.shape), (len(mesh.vertices), 4))
        self.assertEqual(seen["rays"][1], 4)
        self.assertEqual(seen["verts"], (len(mesh.vertices), 4))
        for k, (r0, r1) in enumerate(seen["rows"]):
            if k % 2 == 1:
                np.testing.assert_array_equal(got[r0:r1], want[r0:r1])
            else:
                self.assertTrue((got[r0:r1] == -7.0).all())
        # The colours handed over are corner_colors' vertex colours, before the gather by tet.
        origin = vec.camera_rays(cam, torch.float32, "cpu")[0]
        corners = vec.corner_colors(state["mesh"], state["params"], "vertex", origin)
        self.assertTrue(torch.equal(vrgb[:, :3][state["mesh"]["tets"]], corners))

        def broken(*a, **kw):
            raise RuntimeError("launch failed")
        with mock.patch.object(vec.stage, "fuse_bands", broken):
            got = vec.render(state["mesh"], state["params"], cam, chunk_rows=2, fast={"vertex": True}).numpy()
        np.testing.assert_array_equal(got, want)
        # Workspaces made for the per-tet layout never take a vertex frame.
        with mock.patch.object(vec.stage, "fuse_bands", fake):
            got = vec.render(state["mesh"], state["params"], cam, chunk_rows=2, fast={"vertex": False}).numpy()
        np.testing.assert_array_equal(got, want)


def kernel_model(tetref, mesh_t, params, camera, stop_tau=9.2104):
    """A float32 numpy model of the vertex kernels (candidates.cu vertex_hit, composite.cu composite_kernel<CAP,
    true>), on tetref's own hits: per hit tau = len exp(a) phi(b - a) and g = (A - B) c_in + B c_out in float32,
    then per pixel the sorted run composited as the kernel does - running sum S, colour += exp(-S_{i-1}) g, a
    segment entering past stop_tau masked, background exp(-the deepest S kept)."""
    import torch
    f32 = np.float32
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tetref.vectorized.camera_rays(camera, torch.float32, "cpu")
    c0, c1, r0, r1 = tetref.vectorized.screen_boxes(mesh_t, w2c, K, W, H)
    pix, tet = tetref.vectorized.band_pairs(c0, c1, r0, r1, 0, H, W)
    t_in, length, hit, nd, room = tetref.vectorized.segments(mesh_t, origin, dirs, pix, tet, planes=True)
    pix, tet, t_in, length, nd, room = (x[hit].numpy() for x in (pix, tet, t_in, length, nd, room))
    tets = mesh_t["tets"].numpy()
    inv_h = (f32(1) / mesh_t["heights"].numpy()[tet]).astype(f32)
    lc = np.clip(params["vertex_log_density"].numpy(), -30, 30).astype(f32)[tets[tet]]
    view = (mesh_t["vertices"] - origin)
    view = view / view.norm(dim=-1, keepdim=True)
    vrgb = tetref.vectorized.sh_rgb(params["vertex_sh"], view).numpy()[tets[tet]]  # [M, 4, 3]
    t_end = (t_in + length).astype(f32)
    lam_in = ((room - t_in[:, None] * nd) * inv_h).astype(f32)
    lam_out = ((room - t_end[:, None] * nd) * inv_h).astype(f32)
    a = np.clip((lam_in * lc).sum(1), -30, 30).astype(f32)
    b = np.clip((lam_out * lc).sum(1), -30, 30).astype(f32)
    q = (b - a).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ph = np.where(np.abs(q) < 1e-4, 1 + q / 2 + q * q / 6, np.expm1(q) / q).astype(f32)
    tau = (length * np.exp(a) * ph).astype(f32)
    A = (-np.expm1(-tau)).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore"):
        B = np.where(tau < 1e-2, tau / 2 - tau ** 2 / 3 + tau ** 3 / 8 - tau ** 4 / 30 + tau ** 5 / 144,
                     A / tau - np.exp(-tau)).astype(f32)
    w_in = np.stack([spec.colour_weights(r) for r in lam_in]).astype(f32)
    w_out = np.stack([spec.colour_weights(r) for r in lam_out]).astype(f32)
    c_in = (w_in[:, :, None] * vrgb).sum(1)
    c_out = (w_out[:, :, None] * vrgb).sum(1)
    g = ((A - B)[:, None] * c_in + B[:, None] * c_out).astype(f32)
    out = np.ones((H * W, 3), np.float32)
    order = np.lexsort((t_in, pix))
    pix, tau, g = pix[order], tau[order], g[order]
    starts = np.flatnonzero(np.r_[True, pix[1:] != pix[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(pix)]):
        acc, S, keep = np.zeros(3, np.float32), f32(0), f32(0)
        for i in range(s, e):
            if S <= stop_tau:
                acc += np.exp(-S) * g[i]
                keep = S + tau[i]
            S = f32(S + tau[i])
        out[pix[s]] = acc + np.exp(-keep)
    return out.reshape(H, W, 3)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
class VertexKernelArithmeticTest(unittest.TestCase):
    """What the vertex kernels compute, in float32 numpy, is tetref's render_vertex to float32's noise: the walk's
    per-hit tau and segment colour and the composite's T_in g (not the CUDA itself: card_start2.py runs that)."""

    def test_matches_tetref(self):
        import torch
        import tetref
        for seed in range(3):
            with self.subTest(seed=seed):
                mesh, vlog, sh, cam = vertex_case(seed, "vertex", points=10, size=9)
                mesh_t = tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float32)
                params = {"vertex_log_density": torch.as_tensor(vlog, dtype=torch.float32),
                          "vertex_sh": torch.as_tensor(sh, dtype=torch.float32)}
                want = tetref.render(mesh_t, params, cam).numpy()
                got = kernel_model(tetref, mesh_t, params, cam)
                self.assertGreater(np.abs(want - 1).max(), 1e-2)
                np.testing.assert_allclose(got, want, atol=2e-5)

    def test_stop_is_bounded(self):
        # A dense model: the walk stops at 1e-4 transmittance, and the image moves by at most that.
        import torch
        import tetref
        mesh, vlog, sh, cam = vertex_case(1, "vertex", points=10, size=9)
        mesh_t = tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float32)
        params = {"vertex_log_density": torch.as_tensor(vlog + 4.0, dtype=torch.float32),
                  "vertex_sh": torch.as_tensor(sh, dtype=torch.float32)}
        want = tetref.render(mesh_t, params, cam).numpy()
        np.testing.assert_allclose(kernel_model(tetref, mesh_t, params, cam), want, atol=2e-4)
        np.testing.assert_allclose(kernel_model(tetref, mesh_t, params, cam, stop_tau=math.inf), want, atol=2e-5)


class CardScriptTest(unittest.TestCase):
    """card_start2.py's CPU side: the bake, the judgement, the arguments and the refusal without a cap."""

    @classmethod
    def setUpClass(cls):
        import card_start2
        cls.card = card_start2

    @unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU only")
    def test_tet_bake(self):
        tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        vlog = np.array([0.0, 0.0, 0.0, 0.0, 4.0, ])
        sh = np.arange(5 * 12, dtype=np.float64).reshape(5, 4, 3)
        out = self.card.tet_bake(tets, vlog, sh)
        self.assertEqual((out["density"].dtype, out["sh"].dtype), (np.float32, np.float32))
        sigma = np.log1p(np.exp(out["density"].astype(np.float64)))  # softplus
        np.testing.assert_allclose(sigma, [1.0, math.exp(1.0)], rtol=1e-6)
        np.testing.assert_allclose(out["sh"], sh[tets].mean(1), rtol=1e-6)
        tiny = self.card.tet_bake(tets, np.full(5, -50.0), sh)["density"]  # clamped to -30: finite
        np.testing.assert_allclose(tiny, -30.0, atol=1e-4)

    def test_judge_and_worst(self):
        ok = {"psnr": 80.0, "max_abs": 1e-4, "bad_fraction": 0.0, "dtype": "float32"}
        self.assertEqual(self.card.judge_frame(ok, 0.0), [])
        self.assertEqual(len(self.card.judge_frame(dict(ok, psnr=40.0), 0.0)), 1)
        self.assertEqual(len(self.card.judge_frame(dict(ok, max_abs=0.5, bad_fraction=0.1), 0.0)), 2)
        self.assertEqual(len(self.card.judge_frame(dict(ok, dtype="float64"), float("nan"))), 2)
        self.assertEqual(self.card.judge_frame({"error": "not finite"}, 0.0), ["not finite"])
        rows = [{"class": "ring", "metrics": ok}, {"class": "ring", "metrics": dict(ok, psnr=70.0, max_abs=1e-3)},
                {"class": "near", "metrics": {"error": "x"}}]
        self.assertEqual(self.card.worst(rows), {"ring": {"psnr": 70.0, "max_abs": 1e-3, "bad_fraction": 0.0}})

    def test_arguments_and_refusals(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.json"
            base = ["--build", tmp, "--scene", "lego:/m.npz:/o.npz", "--out", str(out)]
            args = self.card.build_parser().parse_args(base)
            self.assertEqual(args.scene, [("lego", Path("/m.npz"), Path("/o.npz"))])
            self.assertEqual(args.cap_mib, 7600)
            import contextlib
            import io
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.card.main(base[:3] + ["lego:/m.npz", "--out", str(out)]), 2)
                self.assertEqual(self.card.main(base + ["--cap-mib", "9000"]), 2)
                import memcap
                with mock.patch.object(memcap, "Nvml", side_effect=memcap.NvmlError("no NVML")), \
                        mock.patch.object(self.card.subprocess, "Popen") as popen:
                    self.assertEqual(self.card.main(base), 2)  # no cap, no run
                popen.assert_not_called()
                out.write_text("{}")
                self.assertEqual(self.card.main(base), 2)  # never overwrites a report


if __name__ == "__main__":
    unittest.main()
