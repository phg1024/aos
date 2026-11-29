"""Tests for reference/gradcheck.py and gradchild.py.

Anywhere (numpy, scipy, Pillow): the metrics, the judging, the tolerance rule, the cases (params,
cameras, two param sets per camera), and the check and the calibration end to end with a stub child,
a numpy script in place of the Python that runs gradchild.py, and a stub confinement. The stub
"renderer" is a fixed function of the params, so the truth and the candidate agree to float32
rounding unless a test makes the candidate misbehave.

With torch (the tet env, CPU): the real gradchild, the reference in float32 against itself in float64
on the small cases; the simulated faults; and a candidate that caches its image across a change of
params.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_gradcheck.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import shutil
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import build  # noqa: E402
import gradcheck  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
LOOSE = {q: ({"rel_l2": 1e-5, "max_abs": 1e-5, "bad_fraction": 1e-3} if q == "image" else
             {"rel_l2": 1e-5, "bad_fraction": 1e-3}) for q in gradcheck.QUANTITIES}
FROZEN_LOOSE = {c: LOOSE for c in gradcheck.CLASSES}

STUB = """
import json, os, sys, time
from pathlib import Path
import numpy as np
spec = json.loads(sys.argv[3])
inputs, out = Path(spec["inputs"]), Path(spec["out"])
cases = json.loads((inputs / "cases.json").read_text())
candidate = spec["renderer"] != "tetref"
dtype = np.float32 if spec["dtype"] == "float32" else np.float64
BEHAVIOUR = {behaviour!r}
if candidate and BEHAVIOUR == "fail":
    print("candidate: boom"); raise SystemExit(3)
if candidate and BEHAVIOUR == "sleep":
    time.sleep(60)
results, metrics, cache = {{}}, {{}}, {{}}
for v in spec["variants"]:
    name = v["name"]
    results[name], metrics[name] = {{}}, {{}}
    if not spec.get("compare_to"):
        (out / name).mkdir(parents=True)
    for job in cases["jobs"]:
        z = np.load(inputs / job["params"])
        d, sh = z["density"], z["sh"]
        cot = np.load(inputs / job["cotangent"])
        s = cot.mean()
        o = {{"image": np.full(cot.shape, 1 / (1 + np.exp(-d.mean()))), "density": 2 * d * s, "sh": 3 * sh * s}}
        if job["target"]:
            t = np.load(inputs / job["target"]).mean()
            o.update(density_train=d * t, sh_train=sh * t)
        if candidate and BEHAVIOUR == "perturb_sh":
            o["sh"] = o["sh"] * 1.1
        key = json.dumps(job["camera"])
        if candidate and BEHAVIOUR == "cache":
            o = cache.setdefault(key, o)
        o = {{k: a.astype(np.float64 if candidate and BEHAVIOUR == "float64" else dtype) for k, a in o.items()}}
        unchanged = not (candidate and BEHAVIOUR == "inputs" and job["id"].endswith("-b"))
        if spec.get("compare_to"):
            kind = "fault" if name.startswith("fault") else "probe" if name.startswith("stop") else "variant"
            scale = {{"variant": 1e-6 * (1 + len(name) % 3), "probe": 2e-4 if name == "stop-1e-3" else 1e-6,
                      "fault": 0.3}}[kind]
            metrics[name][job["id"]] = {{q: dict(rel_l2=scale, bad_fraction=0.0, **({{"max_abs": scale}} if q == "image" else {{}}))
                                        for q in ("image", "density", "sh")}}
        else:
            np.savez(out / name / (job["id"] + ".npz"), **o)
        results[name][job["id"]] = {{"error": None, "inputs_unchanged": unchanged, "seconds": 0.0}}
(out / "results.json").write_text(json.dumps(results))
if spec.get("compare_to"):
    (out / "metrics.json").write_text(json.dumps(metrics))
"""


def no_confinement(calls: list):
    def confine(read, out, gpu=None):
        calls.append({"read": [str(p) for p in read], "out": str(out), "gpu": gpu})
        return None
    return confine


def ring_c2w_gl(angle: float, elevation: float = 0.45, radius: float = 4.0) -> np.ndarray:
    pos = radius * np.array([math.cos(elevation) * math.cos(angle), math.cos(elevation) * math.sin(angle),
                             math.sin(elevation)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return m


def write_scene(root: Path, views: int = 3) -> Path:
    from PIL import Image
    (root / "train").mkdir(parents=True)
    frames = []
    for k in range(views):
        rgba = np.zeros((gradcheck.SIZE, gradcheck.SIZE, 4), np.uint8)
        rgba[100:300, 100:300] = (200, 50, 50, 255)
        Image.fromarray(rgba, "RGBA").save(root / "train" / f"r_{k}.png")
        frames.append({"file_path": f"./train/r_{k}", "transform_matrix": ring_c2w_gl(2 * math.pi * k / views).tolist()})
    (root / "transforms_train.json").write_text(json.dumps({"camera_angle_x": gradcheck.ANGLE, "frames": frames}))
    return root


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        for dirpath, _, _ in os.walk(self.base):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()


class MetricsTest(unittest.TestCase):
    def test_compare(self):
        b = np.linspace(-1, 1, 1000).reshape(10, 100)
        self.assertEqual(gradcheck.compare(b.astype(np.float32), b, "density")["bad_fraction"], 0.0)
        a = b.copy()
        a[0, :10] += 1.0
        m = gradcheck.compare(a, b, "image")
        self.assertAlmostEqual(m["bad_fraction"], 0.01)
        self.assertAlmostEqual(m["max_abs"], 1.0)
        self.assertAlmostEqual(m["rel_l2"], math.sqrt(10) / np.linalg.norm(b))
        self.assertNotIn("max_abs", gradcheck.compare(a, b, "sh"))
        self.assertIn("shape", gradcheck.compare(a[:5], b, "sh")["error"])
        a[1, 1] = np.nan
        self.assertEqual(gradcheck.compare(a, b, "sh")["error"], "not finite")

    def test_the_image_is_judged_beyond_its_spread(self):
        H = W = 8
        ramp = np.linspace(0.1, 0.8, W)
        b = np.repeat(np.repeat(ramp[None, :, None], H, 0), 3, 2)  # a smooth image, 0.1 a pixel across
        spread = np.full(b.shape, 0.1 * 1e-4)  # its gradient times a jitter of 1e-4 px
        a = b.astype(np.float32).astype(np.float64)
        # A face-plane pixel: float32 takes the tie's other side, a jump the jittered truth also crosses.
        a[3, 3, 0] += 0.4
        spread[3, 3, 0] = 0.4
        # A high-sigma edge clip: the front alpha moves 3e-4, the jitter moved it 2e-4.
        a[5, 1, 1] += 3e-4
        spread[5, 1, 1] = 2e-4
        m = gradcheck.compare(a, b, "image", spread)
        self.assertGreater(m["raw_bad_fraction"], 0)
        self.assertEqual((m["bad_fraction"], m["max_abs"]), (0.0, 0.0))  # both excused
        self.assertAlmostEqual(m["excused"], 2 / b.size)
        self.assertAlmostEqual(m["raw_max_abs"], 0.4, places=6)
        self.assertEqual(m["spread_max"], 0.4)
        # A real error on a well-posed pixel is not excused.
        real = a.copy()
        real[6, 6, 2] += 1e-3
        m = gradcheck.compare(real, b, "image", spread)
        self.assertAlmostEqual(m["bad_fraction"], 1 / b.size)
        self.assertAlmostEqual(m["max_abs"], 1e-3 - gradcheck.EXCESS_K * 1e-5, delta=1e-7)  # b's float32 rounding
        # Nor is a fault that moves the whole image a pixel (renderdiff's shift_cx): about 0.1 everywhere.
        shifted = np.roll(b, 1, axis=1)
        m = gradcheck.compare(shifted, b, "image", np.full(b.shape, 1e-5))
        raw = gradcheck.compare(shifted, b, "image")
        self.assertEqual(m["bad_fraction"], raw["bad_fraction"])
        self.assertGreater(m["rel_l2"], 0.99 * raw["rel_l2"])
        # Without a spread, or for a gradient, the rule is |a - b| as before.
        self.assertNotIn("raw_rel_l2", raw)
        self.assertEqual(gradcheck.compare(a, b, "density", spread), gradcheck.compare(a, b, "density"))
        self.assertIn("spread shape", gradcheck.compare(a, b, "image", spread[:4])["error"])
        job = gradcheck.compare_job({"image": a}, {"image": b, "image_spread": spread})
        self.assertEqual(job["image"]["bad_fraction"], 0.0)  # the truth's own spread, as gradchild passes it

    def test_jittered_cameras_turn_the_rays_by_a_few_float32_ulps(self):
        cam = gradcheck.look_at([4.0, 0.0, 0.5], [0, 0, 0], 32, 32)
        moved = gradcheck.jitter_cameras(cam)
        K = np.asarray(cam["K"])
        steps = [np.asarray(c["K"]) - K for c in moved]
        fx, fy = K[0, 0], K[1, 1]
        want = gradcheck.JITTER_ULPS * gradcheck.EPS32
        self.assertEqual([(np.nonzero(d)[0].tolist(), np.nonzero(d)[1].tolist()) for d in steps],
                         [([0], [2]), ([0], [2]), ([1], [2]), ([1], [2])])
        for d, f, sign in zip(steps, (fx, fx, fy, fy), (1, -1, 1, -1)):
            self.assertAlmostEqual(d[d != 0][0], sign * want * f, delta=1e-12)
        self.assertTrue(all(c["w2c"] == cam["w2c"] for c in moved))
        # At depth 4 the ray moves about 1e-5 world units, 16 ulps of the coordinates there.
        self.assertAlmostEqual(want * 4.0, 7.6e-6, delta=1e-7)

    def test_judge(self):
        b = {"image": np.ones((4, 4, 3)), "density": np.ones(5), "sh": np.ones((5, 4, 3))}
        good = {k: v.astype(np.float32) for k, v in b.items()}
        self.assertEqual(gradcheck.judge(gradcheck.compare_job(good, b), LOOSE), [])
        bad = dict(good, sh=good["sh"] * 1.01)
        found = gradcheck.judge(gradcheck.compare_job(bad, b), LOOSE)
        self.assertEqual([f[:2] for f in found], [("sh", "rel_l2"), ("sh", "bad_fraction")])
        wide = {k: v.astype(np.float64) for k, v in b.items()}
        self.assertTrue(all("dtype float64" in f[1] for f in gradcheck.judge(gradcheck.compare_job(wide, b), LOOSE)))
        # The degenerate class judges gradients by bad_fraction alone, the image by all three.
        swap = dict(good, sh=good["sh"].copy())
        swap["sh"][0] *= 1.5  # one tet's terms, as a tie swap moves them: 12 of 60 elements
        m = gradcheck.compare_job(swap, b)
        self.assertEqual([f[:2] for f in gradcheck.judge(m, LOOSE, cls="regular")], [("sh", "rel_l2"), ("sh", "bad_fraction")])
        wide = dict(LOOSE, sh={"rel_l2": 1e-5, "bad_fraction": 0.25})
        self.assertEqual(gradcheck.judge(m, wide, cls="degenerate"), [])
        self.assertEqual([f[:2] for f in gradcheck.judge(m, wide, cls="regular")], [("sh", "rel_l2")])
        img = gradcheck.compare_job(dict(good, image=good["image"] * 1.01), b)
        # Since gd-f4b its image by bad_fraction alone too: an exact in-plane, through-an-edge pixel is reported.
        self.assertEqual({f[:2] for f in gradcheck.judge(img, LOOSE, cls="degenerate")}, {("image", "bad_fraction")})
        one = good["image"].copy()
        one[0, 0, 0] += 0.04  # one channel of 48, far off: max_abs and rel_l2 far past LOOSE's
        m = gradcheck.compare_job(dict(good, image=one), b)
        self.assertEqual(gradcheck.judge(m, dict(LOOSE, image=dict(LOOSE["image"], bad_fraction=0.03)),
                                         cls="degenerate"), [])
        self.assertEqual({f[:2] for f in gradcheck.judge(m, LOOSE, cls="regular")},
                         {("image", "rel_l2"), ("image", "max_abs"), ("image", "bad_fraction")})
        self.assertEqual(gradcheck.judged_table(["degenerate", "lego"]),
                         {"degenerate": {"image": ["bad_fraction"], "density": ["bad_fraction"],
                                         "sh": ["bad_fraction"], "density_train": ["rel_l2", "bad_fraction"],
                                         "sh_train": ["rel_l2", "bad_fraction"]},
                          "lego": {"image": ["rel_l2", "max_abs", "bad_fraction"], "density": ["rel_l2", "bad_fraction"],
                                   "sh": ["rel_l2", "bad_fraction"], "density_train": ["rel_l2", "bad_fraction"],
                                   "sh_train": ["rel_l2", "bad_fraction"]}})
        missing = gradcheck.compare_job({"image": good["image"]}, b)
        self.assertEqual(sorted(f[0] for f in gradcheck.judge(missing, LOOSE)), ["density", "sh"])

    def test_the_fitted_class_judges_all_but_the_training_gradients(self):
        b = {"image": np.ones((4, 4, 3)), "density": np.ones(5), "sh": np.ones((5, 4, 3)),
             "density_train": np.ones(5), "sh_train": np.ones((5, 4, 3))}
        good = {k: v.astype(np.float32) for k, v in b.items()}
        train = gradcheck.compare_job(dict(good, density_train=good["density_train"] * -1.0,
                                           sh_train=good["sh_train"] * 2.0), b)
        self.assertEqual(gradcheck.judge(train, LOOSE, cls="fitted"), [])
        self.assertEqual({f[0] for f in gradcheck.judge(train, LOOSE, cls="lego")}, {"density_train", "sh_train"})
        for q in ("image", "density", "sh"):
            off = gradcheck.compare_job(dict(good, **{q: good[q] * 1.01}), b)
            self.assertEqual({f[:2] for f in gradcheck.judge(off, LOOSE, cls="fitted")},
                             {(q, k) for k in gradcheck.metrics_for(q)}, q)
        self.assertEqual(gradcheck.judged_table(["fitted"]),
                         {"fitted": {"image": ["rel_l2", "max_abs", "bad_fraction"], "density": ["rel_l2", "bad_fraction"],
                                     "sh": ["rel_l2", "bad_fraction"], "density_train": [], "sh_train": []}})

    def test_the_tolerance_rule(self):
        maxima = {"image": {"rel_l2": 1e-5, "max_abs": 5e-3, "bad_fraction": 0.0},
                  "sh": {"rel_l2": 2e-2, "bad_fraction": 1e-3}}
        tol, findings = gradcheck.tolerances_from(maxima, "regular")
        self.assertEqual(tol["image"], {"rel_l2": 4e-5, "max_abs": 1e-2, "bad_fraction": 1e-4})  # 4x, ceiling, floor
        self.assertEqual(tol["sh"], {"rel_l2": 1e-2, "bad_fraction": 4e-3})
        self.assertEqual(len(findings), 1)
        self.assertIn("regular: the reference's own float32 sh.rel_l2 reaches 0.02, above the ceiling 0.01", findings[0])
        # The degenerate class's own ceilings: bad_fraction only, image 1e-2 and gradients 1e-2; its image's
        # rel_l2 and max_abs and its gradients' rel_l2 (reported, not judged) have none and are no findings.
        tol, findings = gradcheck.tolerances_from(maxima, "degenerate")
        self.assertEqual((tol["image"]["max_abs"], tol["image"]["rel_l2"], tol["sh"]["rel_l2"], tol["sh"]["bad_fraction"]),
                         (2e-2, 4e-5, 8e-2, 4e-3))
        self.assertEqual(findings, [])
        tol, findings = gradcheck.tolerances_from({"image": {"rel_l2": 1e-3, "max_abs": 0.0388, "bad_fraction": 9.2e-4}},
                                                  "degenerate")
        self.assertEqual((tol["image"]["bad_fraction"], findings), (4 * 9.2e-4, []))  # gd-f4's seed-5 pixel
        self.assertEqual(gradcheck.tolerances_from({"image": {"bad_fraction": 4e-3}}, "degenerate")[0]["image"],
                         {"bad_fraction": 1e-2})  # capped at the class's ceiling
        # The fitted class: its gradient bad_fraction ceiling is 0.02 (gd-f3's 4.0e-3 keeps its 4x), and its
        # training gradients, reported but not judged, are neither capped nor findings.
        fitted = {"image": {"rel_l2": 1e-5, "max_abs": 5e-3, "bad_fraction": 0.0},
                  "density": {"rel_l2": 1e-3, "bad_fraction": 4e-3}, "sh": {"rel_l2": 2e-2, "bad_fraction": 2.6e-3},
                  "density_train": {"rel_l2": 0.5, "bad_fraction": 0.0158}, "sh_train": {"rel_l2": 0.3, "bad_fraction": 0.03}}
        tol, findings = gradcheck.tolerances_from(fitted, "fitted")
        self.assertEqual((tol["density"]["bad_fraction"], tol["sh"]["bad_fraction"]), (1.6e-2, 1.04e-2))
        self.assertEqual((tol["image"]["max_abs"], tol["sh"]["rel_l2"]), (1e-2, 1e-2))  # the default ceilings
        self.assertEqual((tol["density_train"]["bad_fraction"], tol["sh_train"]["rel_l2"]), (4 * 0.0158, 4 * 0.3))
        self.assertEqual(findings, ["fitted: the reference's own float32 sh.rel_l2 reaches 0.02, above the ceiling 0.01"])
        lego = gradcheck.tolerances_from({"density_train": {"rel_l2": 0.5, "bad_fraction": 0.0158}}, "lego")[1]
        self.assertEqual(len(lego), 2)  # judged in lego: both are findings there
        self.assertEqual(gradcheck.CLASS_CEILINGS, {
            "degenerate": {"image": {"bad_fraction": 1e-2}, "gradient": {"bad_fraction": 1e-2}},
            "fitted": {"image": {"rel_l2": 1e-3, "max_abs": 1e-2, "bad_fraction": 1e-2},
                       "gradient": {"rel_l2": 1e-2, "bad_fraction": 2e-2}}})
        self.assertEqual(gradcheck.CLASSES, ("regular", "degenerate", "lego", "fitted"))
        self.assertEqual(gradcheck.CEILED, gradcheck.CLASSES)
        self.assertEqual(gradcheck.CEILINGS, {"image": {"rel_l2": 1e-3, "max_abs": 1e-2, "bad_fraction": 1e-2},
                                              "gradient": {"rel_l2": 1e-2, "bad_fraction": 1e-2}})


class CasesTest(Tmp):
    def test_params_reach_their_optical_depths(self):
        mesh = tetmesh.build(200, seed=3)
        rng = np.random.default_rng(0)
        p = gradcheck.sample_params(rng, mesh.vertices, mesh.tets, (1e-3, 10.0))
        h = np.cbrt(tetmesh.signed_volumes(mesh.vertices, mesh.tets).astype(np.float64))
        x = spec.softplus(p["density"]) * h
        self.assertTrue((x > 0.99e-3).all() and (x < 10.01).all())
        self.assertGreater(np.log10(x).std(), 0.8)  # spread over the decades
        colors = spec.sh_color(p["sh"], np.array([0.0, 0.0, 1.0]))
        self.assertTrue((colors == 0).any())  # the clamp is reached

    def test_the_opaque_case_reaches_its_optical_depths(self):
        cases = gradcheck.write_cases(self.base / "in", 7, Path("unused"), Path("unused"), small_only=True)
        job = next(j for j in cases["jobs"] if j["case"] == "opaque-400")
        mesh = tetmesh.load(self.base / "in" / cases["meshes"][job["mesh"]])
        h = np.cbrt(tetmesh.signed_volumes(mesh.vertices, mesh.tets).astype(np.float64))
        x = spec.softplus(np.load(self.base / "in" / job["params"])["density"]) * h
        self.assertTrue((x > 4.99).all() and (x < 10.01).all())  # 5 to 10 a tet since gd-f4b, not 30 to 60

    def test_the_centre_ray_passes_through_the_target(self):
        target = np.array([0.3, -0.2, 0.5])
        cam = gradcheck.look_at(target + np.array([3.0, 1.0, 2.0]), target, 33, 33)
        origin, dirs = spec.rays(cam)
        d = dirs.reshape(33, 33, 3)[16, 16]
        off = (target - origin) - np.dot(target - origin, d) * d
        self.assertLess(np.linalg.norm(off), 1e-12)

    def test_cases_have_two_param_sets_per_camera(self):
        scene = write_scene(self.base / "lego")
        mesh = tetmesh.build(40, seed=1)
        tetmesh.save(mesh, self.base / "lego.npz")
        cases = gradcheck.write_cases(self.base / "in", 7, self.base / "lego.npz", scene)
        names = [c["name"] for c in cases["cases"]]
        self.assertEqual({c["name"]: c["class"] for c in cases["cases"] if c["class"] != "regular"},
                         {"vertex-400": "degenerate", "face-400": "degenerate", "lego": "lego"})
        face = next(j for j in cases["jobs"] if j["case"] == "face-400")
        m = tetmesh.load(self.base / "in" / cases["meshes"][face["mesh"]])
        z = np.load(self.base / "in" / face["params"])
        shared = [(t, int(m.neighbors[t, 3])) for t in range(len(m.tets)) if m.neighbors[t, 3] >= 0
                  and z["density"][t] == z["density"][m.neighbors[t, 3]] and not z["sh"][[t, m.neighbors[t, 3]], 1:].any()]
        self.assertEqual(len(shared), 1)  # the face's two tets: one density, a view-independent colour
        self.assertEqual(names, ["ring-40", "ring-400", "close-400", "ring-4000", "vertex-400", "face-400",
                                 "thin-400", "opaque-400", "lego"])
        jobs = cases["jobs"]
        self.assertEqual(len({j["id"] for j in jobs}), len(jobs))
        by_view = {}
        for j in jobs:
            by_view.setdefault(json.dumps(j["camera"]), []).append(j)
        self.assertTrue(all(len(v) == 2 for v in by_view.values()))
        for a, b in by_view.values():
            pa, pb = np.load(self.base / "in" / a["params"]), np.load(self.base / "in" / b["params"])
            self.assertFalse(np.array_equal(pa["density"], pb["density"]))
        lego = [j for j in jobs if j["case"] == "lego"]
        self.assertEqual((len(lego), sum(j["target"] is not None for j in lego)), (6, 4))
        self.assertEqual(lego[0]["camera"]["width"], gradcheck.SIZE)
        quick = gradcheck.write_cases(self.base / "q", 7, self.base / "lego.npz", scene, quick=True)
        self.assertEqual(len([j for j in quick["jobs"] if j["case"] == "lego"]), 2)
        again = gradcheck.write_cases(self.base / "again", 7, self.base / "lego.npz", scene)
        self.assertEqual(json.dumps(again["jobs"]), json.dumps(jobs))  # a seed replays exactly
        self.assertNotIn("fitted", {j["class"] for j in jobs})  # no fitted model, no fitted class

    def test_the_fitted_set_is_its_own_class(self):
        scene = write_scene(self.base / "lego")
        mesh = tetmesh.build(40, seed=1)
        tetmesh.save(mesh, self.base / "lego.npz")
        cases = gradcheck.write_cases(self.base / "in", 7, self.base / "lego.npz", scene,
                                      fitted=fitted_model(mesh, self.base / "model.npz"))
        lego = [j for j in cases["jobs"] if j["case"] == "lego"]
        self.assertEqual({j["id"][-1]: j["class"] for j in lego}, {"a": "lego", "b": "lego", "c": "fitted"})
        self.assertEqual(len(lego), 9)
        case = next(c for c in cases["cases"] if c["name"] == "lego")
        self.assertEqual((case["class"], case["set_classes"]), ("lego", {"c": "fitted"}))
        self.assertTrue(all(c["set_classes"] == {} for c in cases["cases"] if c["name"] != "lego"))


def fitted_model(mesh, path: Path) -> Path:
    import tetloop
    rng = np.random.default_rng(3)
    T = len(mesh.tets)
    tetloop.save_model(path, {"density": rng.normal(size=T), "sh": rng.normal(0, 0.3, (T, 4, 3))},
                       {"mesh_sha256": mesh.meta["sha256"]})
    return path


class CheckTest(Tmp):
    def setUp(self):
        super().setUp()
        self.scene = write_scene(self.base / "lego")
        self.frozen = self.base / "frozen"
        (self.frozen / "meshes").mkdir(parents=True)
        tetmesh.save(tetmesh.build(40, seed=1), self.frozen / "meshes" / "lego.npz")
        (self.frozen / "freeze.json").write_text(json.dumps({"gradcheck": {"tolerances": FROZEN_LOOSE}}))
        cand = self.base / "cand"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text("")
        self.cand, self.build = cand, self.base / "build"
        self.assertTrue(build.build(cand, self.build)["passed"])
        self.work = self.base / "work"
        self.work.mkdir()

    def stub(self, behaviour: str = "") -> str:
        path = self.base / f"stub-{behaviour or 'plain'}.py"
        path.write_text(f"#!{sys.executable}\n" + STUB.format(behaviour=behaviour))
        path.chmod(0o755)
        return str(path)

    def run_check(self, behaviour: str = "", **kw) -> dict:
        self.calls = []
        with mock.patch.object(gradcheck, "lego_mesh_ok", return_value=None), \
                mock.patch.object(gradcheck, "TIME_LIMIT", kw.pop("limit", 120.0)):
            report = gradcheck.check(self.cand, self.build, self.frozen, self.scene, device="cpu",
                                     confine=no_confinement(self.calls), python=self.stub(behaviour),
                                     workdir=self.work, **kw)
        self.assertEqual(list(self.work.iterdir()), [])  # the arrays are deleted, pass or fail
        json.dumps(report)
        return report

    def test_a_matching_candidate_passes(self):
        report = self.run_check()
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertFalse(report["replay"])
        self.assertEqual(len(report["jobs"]), 28)
        cand, truth, jitter = self.calls
        self.assertIn(str(self.build.resolve()), cand["read"])
        self.assertNotIn(str(self.build.resolve()), truth["read"])
        self.assertFalse(any("truth" in p or "jitter" in p for p in cand["read"]))  # the candidate never reads a truth
        self.assertEqual([Path(p).name for p in jitter["read"][1:]], ["jitter-inputs"])  # its own inputs only
        image = report["jobs"]["ring-40-0-a"]["image"]  # the stub's image has no spread: raw and excess agree
        self.assertEqual((image["raw_rel_l2"], image["spread_max"], image["excused"]), (image["rel_l2"], 0.0, 0.0))
        self.assertLess(len(refcommon_bytes(report)), 64 * 1024)
        self.assertNotEqual(self.run_check()["seed"], report["seed"])  # fresh each time

    def test_the_fitted_jobs_are_judged_in_their_class(self):
        (self.frozen.parent / "frozen-models").mkdir()
        fitted_model(tetmesh.load(self.frozen / "meshes" / "lego.npz"),
                     self.frozen.parent / "frozen-models" / "lego.npz")
        report = self.run_check()
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertEqual(len(report["jobs"]), 31)  # the 28 and lego's fitted set, one job a view
        self.assertEqual({j for j, c in report["classes"].items() if c == "fitted"},
                         {"lego-0-c", "lego-1-c", "lego-2-c"})
        # A freeze without the fitted class's tolerances is refused, not judged against lego's.
        three = {c: LOOSE for c in ("regular", "degenerate", "lego")}
        (self.frozen / "freeze.json").write_text(json.dumps({"gradcheck": {"tolerances": three}}))
        report = self.run_check()
        self.assertFalse(report["passed"])
        self.assertIn("no gradcheck tolerances frozen for the classes ['fitted']", report["reason"])
        # Judged against the fitted class's own: a fitted job over it fails there, under lego's it would pass.
        tight = dict(LOOSE, image={"rel_l2": 0.0, "max_abs": 1.0, "bad_fraction": 1.0})
        (self.frozen / "freeze.json").write_text(json.dumps({"gradcheck": {"tolerances": dict(
            FROZEN_LOOSE, fitted=tight)}}))
        report = self.run_check()
        self.assertFalse(report["passed"])
        self.assertEqual({f[0][-1] for f in report["failures"]}, {"c"})
        self.assertTrue(all(f[0].startswith("lego-") for f in report["failures"]))

    def test_a_replay_uses_the_seed(self):
        a = self.run_check(seed=12345)
        self.assertEqual((a["seed"], a["replay"]), (12345, True))

    def test_misbehaving_candidates_fail(self):
        cases = {"perturb_sh": "'sh', 'rel_l2'", "cache": "-0-b', 'image'", "float64": "dtype float64",
                 "inputs": "changed its inputs", "fail": "exit status 3", "sleep": "past its time limit"}
        for behaviour, want in cases.items():
            with self.subTest(behaviour=behaviour):
                report = self.run_check(behaviour, limit=3.0 if behaviour == "sleep" else 120.0)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])

    def test_refusals(self):
        (self.frozen / "freeze.json").write_text("{}")
        self.assertIn("no gradcheck tolerances", self.run_check()["reason"])
        (self.frozen / "freeze.json").write_text(json.dumps({"gradcheck": {"tolerances": FROZEN_LOOSE}}))
        (self.cand / "tetcand" / "x.py").write_text("")
        self.assertIn("does not match the candidate", self.run_check()["reason"])

    def test_the_gate_form_refuses_a_seed(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = gradcheck.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen",
                                 str(self.frozen), "--train", str(self.scene), "--seed", "1", "--report",
                                 str(self.base / "r.json")])
        self.assertEqual(rc, 2)
        self.assertIn("always draws fresh", err.getvalue())
        self.assertFalse((self.base / "r.json").exists())


def refcommon_bytes(report: dict) -> bytes:
    import refcommon
    return refcommon.report_bytes(report)


class CalibrationTest(Tmp):
    def test_a_fitted_model_is_recorded(self):
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(behaviour=""))
        stub.chmod(0o755)
        fitted = self.base / "lego-model.npz"
        fitted.write_bytes(b"the fitted model")  # small_only: hashed and recorded, never loaded
        report = gradcheck.calibrate(self.base / "unused.npz", self.base / "unused", self.base / "cal", seeds=1,
                                     fitted=fitted, device="cpu", confine=no_confinement([]), python=str(stub),
                                     small_only=True)
        self.assertEqual(report["fitted_sha256"], gradcheck.refcommon.file_sha256(fitted))
        self.assertEqual(json.loads((self.base / "cal" / "calibration.json").read_text())["fitted_sha256"],
                         gradcheck.refcommon.file_sha256(fitted))

    def test_the_spread_is_the_largest_jittered_change(self):
        """add_spread with a stub child whose image is 1e3 x the principal point's x."""
        inputs = self.base / "w" / "inputs"
        inputs.parent.mkdir()
        cases = gradcheck.write_cases(inputs, 3, Path("unused"), Path("unused"), small_only=True)
        jobs = cases["jobs"][:2]
        (self.base / "w" / "truth" / "truth").mkdir(parents=True)
        for job in jobs:
            np.savez(self.base / "w" / "truth" / "truth" / f"{job['id']}.npz",
                     image=np.full((job["camera"]["height"], job["camera"]["width"], 3), 1e3 * job["camera"]["K"][0][2]),
                     density=np.zeros(3))
        stub = self.base / "jitter-stub.py"
        stub.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""
            import json, sys
            from pathlib import Path
            import numpy as np
            spec = json.loads(sys.argv[3])
            assert spec["forward"] and spec["dtype"] == "float64"
            inputs, out = Path(spec["inputs"]), Path(spec["out"])
            cases = json.loads((inputs / "cases.json").read_text())
            jobs = cases["jobs"]
            for f in cases["meshes"].values():
                np.load(inputs / f)  # every listed mesh, as gradchild prepares them
            (out / "jitter").mkdir(parents=True)
            for j in jobs:
                np.load(inputs / j["params"])  # linked into the child's own inputs
                c = j["camera"]
                np.savez(out / "jitter" / (j["id"] + ".npz"), image=np.full((c["height"], c["width"], 3), 1e3 * c["K"][0][2]))
            (out / "results.json").write_text(json.dumps({"jitter": {j["id"]: {"error": None} for j in jobs}}))
            """))
        stub.chmod(0o755)
        calls = []
        run, problem = gradcheck.add_spread(self.base / "w", jobs, "cpu", no_confinement(calls), str(stub))
        self.assertIsNone(problem, run)
        jit_cases = json.loads((self.base / "w" / "jitter-inputs" / "cases.json").read_text())
        self.assertEqual(len(jit_cases["jobs"]), 8)
        # A subset of the jobs: the cases list three meshes, these jobs use one, and only it is listed.
        self.assertEqual(len(cases["meshes"]), 3)
        self.assertEqual(sorted(jit_cases["meshes"]), sorted({j["mesh"] for j in jobs}))
        self.assertEqual(len(jit_cases["meshes"]), 1)
        for job in jobs:
            with np.load(self.base / "w" / "truth" / "truth" / f"{job['id']}.npz") as z:
                spread = z["image_spread"]
                self.assertEqual(sorted(z.files), ["density", "image", "image_spread"])
            want = 1e3 * gradcheck.JITTER_ULPS * gradcheck.EPS32 * job["camera"]["K"][0][0]
            np.testing.assert_allclose(spread, want, rtol=1e-6)
            self.assertEqual(os.stat(inputs / job["params"]).st_ino,
                             os.stat(self.base / "w" / "jitter-inputs" / job["params"]).st_ino)  # linked, not copied
        (self.base / "w" / "truth" / "truth" / f"{jobs[1]['id']}.npz").unlink()
        shutil.rmtree(self.base / "w" / "jitter")
        shutil.rmtree(self.base / "w" / "jitter-inputs")
        (self.base / "w" / "jitter.log").unlink()
        self.assertIn("the truth has no", gradcheck.add_spread(self.base / "w", jobs, "cpu", no_confinement([]),
                                                               str(stub))[1])

    def test_the_fitted_class_is_calibrated_beside_lego(self):
        scene = write_scene(self.base / "lego")
        mesh = tetmesh.build(40, seed=1)
        tetmesh.save(mesh, self.base / "lego.npz")
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(behaviour=""))
        stub.chmod(0o755)
        with mock.patch.object(gradcheck, "lego_mesh_ok", return_value=None):
            report = gradcheck.calibrate(self.base / "lego.npz", scene, self.base / "cal", seeds=1,
                                         fitted=fitted_model(mesh, self.base / "model.npz"), device="cpu",
                                         confine=no_confinement([]), python=str(stub))
        self.assertEqual(sorted(report["tolerances"]), sorted(gradcheck.CLASSES))
        self.assertEqual(sorted(report["maxima"]), sorted(gradcheck.CLASSES))
        for name in gradcheck.PROBES:
            self.assertIn("fitted", report["probes"][name])
        for name in report["faults"]:
            self.assertEqual(len(report["faults"][name]["fitted"]["per_seed"]), 1)
            self.assertIn("separation", report["faults"][name]["lego"])
        self.assertEqual(report["judged"]["fitted"]["density_train"], [])
        self.assertEqual(report["proposed"]["gradcheck"]["tolerances"]["fitted"], report["tolerances"]["fitted"])

    def test_tolerances_probes_and_faults(self):
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(behaviour=""))
        stub.chmod(0o755)
        calls = []
        report = gradcheck.calibrate(self.base / "unused.npz", self.base / "unused", self.base / "cal", seeds=2,
                                     device="cpu", confine=no_confinement(calls), python=str(stub), small_only=True)
        self.assertEqual(len(calls), 6)  # a truth, a jittered truth and a variants child per seed
        self.assertIsNone(report["fitted_sha256"])  # no fitted model: freezepkg will refuse to freeze this one
        # The stub's variants reach 3e-6 at most (1e-6 x (1 + len(name) % 3)): the tolerance is 4x that.
        self.assertEqual(sorted(report["tolerances"]), ["degenerate", "regular"])  # no lego with small_only
        for cls in ("regular", "degenerate"):
            self.assertAlmostEqual(report["tolerances"][cls]["image"]["rel_l2"], 1.2e-5)
            self.assertEqual(report["tolerances"][cls]["image"]["bad_fraction"], gradcheck.BAD_FRACTION_FLOOR)
            self.assertTrue(report["probes"]["stop-1e-4"][cls]["passes"])
            # The stub's stop-1e-3 and faults move rel_l2 only, which the degenerate class reports, not judges.
            self.assertEqual(report["probes"]["stop-1e-3"][cls]["passes"], cls == "degenerate")
            self.assertEqual(all(f[cls]["enough"] for f in report["faults"].values()), cls == "regular")
            where = "per_metric" if cls == "regular" else "reported_metric"
            self.assertAlmostEqual(report["faults"]["fault-sign_flip"][cls][where]["sh.rel_l2"], 0.3 / 1.2e-5)
            per_seed = report["faults"]["fault-sign_flip"][cls]["per_seed"]
            self.assertEqual(len(per_seed), 2)  # one best separation per seed, for the freeze review's min and median
            self.assertEqual(min(per_seed), report["faults"]["fault-sign_flip"][cls]["separation"])
        self.assertEqual(report["findings"], [])
        # The degenerate class's gradient rel_l2 is reported, not judged, in the probes and the faults.
        self.assertNotIn("sh.rel_l2", report["probes"]["stop-1e-3"]["degenerate"]["worst_ratio"])
        self.assertIn("sh.rel_l2", report["probes"]["stop-1e-3"]["degenerate"]["reported_ratio"])
        self.assertIn("sh.rel_l2", report["probes"]["stop-1e-3"]["regular"]["worst_ratio"])
        deg = report["faults"]["fault-sign_flip"]["degenerate"]
        self.assertNotIn("sh.rel_l2", deg["per_metric"])
        self.assertIn("sh.rel_l2", deg["reported_metric"])
        self.assertTrue(deg["by"].endswith(".bad_fraction"))
        self.assertIn("image.rel_l2", report["probes"]["stop-1e-3"]["degenerate"]["reported_ratio"])
        self.assertEqual(report["judged"]["degenerate"]["sh"], ["bad_fraction"])
        self.assertEqual(report["proposed"]["gradcheck"]["judged"], report["judged"])
        self.assertEqual(report["review"], [])  # every class has its ceilings now
        # Every class's jobs one by one (22 small jobs a seed), so that a finding can be attributed.
        self.assertEqual(len(report["per_job"]), 2 * 22)
        self.assertTrue({f"seed-{s}/{c}-0-{x}" for s in range(2) for c in ("face-400", "vertex-400", "ring-40")
                         for x in "ab"} <= set(report["per_job"]))
        self.assertAlmostEqual(report["per_job"]["seed-0/face-400-0-a"]["image.rel_l2"], 3e-6)
        self.assertEqual(gradcheck.PER_JOB_CLASSES, gradcheck.CLASSES)
        saved = json.loads((self.base / "cal" / "calibration.json").read_text())
        self.assertEqual(saved["proposed"]["gradcheck"]["tolerances"], report["tolerances"])
        self.assertEqual(sorted(p.name for p in (self.base / "cal").iterdir()), ["calibration.json"])
        variants = gradcheck.calibration_variants()
        self.assertEqual(sum(v["kind"] == "variant" for v in variants), 8 * gradcheck.REPEATS)
        self.assertEqual({v["name"] for v in variants if v["kind"] != "variant"},
                         {"stop-1e-4", "stop-1e-3", "fault-sh_degree0", "fault-skip_pixels", "fault-density_half",
                          "fault-sign_flip", "fault-drop_tau-1e-3", "fault-drop_tau-1e-4"})
        self.assertEqual([v["threshold"] for v in variants if v.get("fault") == "drop_tau"], [1e-3, 1e-4])


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU")
class ChildTest(Tmp):
    """The real gradchild on the small cases, on the CPU, unconfined."""

    def run_child(self, inputs: Path, name: str, spec_: dict) -> Path:
        # Its own prefix: a child's out directory never meets an input or a candidate's source by name.
        out, log = self.base / f"out-{name}", self.base / f"out-{name}.log"
        run = gradcheck.run_child(dict(spec_, inputs=str(inputs), out=str(out)), [inputs], out, log, "cpu", 600.0,
                                  no_confinement([]))
        self.assertEqual(run["status"], 0, log.read_text()[-3000:])
        return out

    def test_the_pool_is_capped_and_the_outputs_do_not_change(self):
        """gradchild.main in process: torch's pool is capped before the renderer is loaded, and every output file
        is the child's with no cap at all, byte for byte (on the card the cap is the allocator's setting alone)."""
        import gradchild
        import renderchild
        inputs = self.base / "in"
        cases = gradcheck.write_cases(inputs, 11, Path("unused"), Path("unused"), small_only=True)
        jobs = [j for j in cases["jobs"] if j["id"] in ("ring-400-0-a", "ring-400-0-b")]
        self.assertEqual(len(jobs), 2)
        (inputs / "cases.json").write_text(json.dumps(dict(cases, jobs=jobs)))
        spec_ = {"inputs": str(inputs), "renderer": "tetref", "dtype": "float64", "device": "cpu",
                 "variants": [{"name": "truth", "chunk_rows": gradcheck.TRUTH_CHUNK_ROWS}]}
        events, cap_pool, load_renderer = [], renderchild.cap_pool, gradchild.load_renderer
        with mock.patch.object(renderchild, "cap_pool",
                               side_effect=lambda *a: events.append("cap") or cap_pool(*a)) as cap, \
                mock.patch.object(gradchild, "load_renderer",
                                  side_effect=lambda *a: events.append("renderer") or load_renderer(*a)):
            self.assertEqual(gradchild.main([json.dumps(dict(spec_, out=str(self.base / "capped")))]), 0)
        self.assertEqual(events, ["cap", "renderer"])  # set once, before the renderer is loaded
        self.assertEqual(cap.call_args.args[1:], ("cpu", renderchild.POOL_MIB))
        with mock.patch.object(renderchild, "cap_pool", return_value=None) as none:
            self.assertEqual(gradchild.main([json.dumps(dict(spec_, out=str(self.base / "plain")))]), 0)
        none.assert_called_once()
        for job in jobs:
            with np.load(self.base / "capped" / "truth" / f"{job['id']}.npz") as a, \
                    np.load(self.base / "plain" / "truth" / f"{job['id']}.npz") as b:
                self.assertEqual(sorted(a.files), sorted(b.files))
                for k in a.files:
                    self.assertEqual(a[k].tobytes(), b[k].tobytes(), (job["id"], k))
        results = json.loads((self.base / "capped" / "results.json").read_text())["truth"]
        self.assertEqual([results[j["id"]]["error"] for j in jobs], [None, None])

    def test_the_jittered_truth_moves_a_well_posed_image_by_little(self):
        """add_spread with the real gradchild: a ring view's spread is its gradient times a ~1e-4 px step."""
        work = self.base / "w"
        work.mkdir()
        cases = gradcheck.write_cases(work / "inputs", 11, Path("unused"), Path("unused"), small_only=True)
        jobs = [j for j in cases["jobs"] if j["id"] in ("ring-400-0-a", "face-400-0-a")]
        (work / "inputs" / "cases.json").write_text(json.dumps(dict(cases, jobs=jobs)))
        run = gradcheck.run_child({"inputs": str(work / "inputs"), "out": str(work / "truth"), "renderer": "tetref",
                                   "dtype": "float64", "device": "cpu",
                                   "variants": [{"name": "truth", "chunk_rows": gradcheck.TRUTH_CHUNK_ROWS}]},
                                  [work / "inputs"], work / "truth", work / "truth.log", "cpu", 600.0, no_confinement([]))
        self.assertEqual(run["status"], 0, (work / "truth.log").read_text()[-3000:])
        run, problem = gradcheck.add_spread(work, jobs, "cpu", no_confinement([]), limit=600.0)
        self.assertIsNone(problem, (work / "jitter.log").read_text()[-3000:])
        spreads = {}
        for job in jobs:
            with np.load(work / "truth" / "truth" / f"{job['id']}.npz") as z:
                spreads[job["id"]] = z["image_spread"]
                self.assertEqual(z["image_spread"].shape, z["image"].shape)
        ring = spreads["ring-400-0-a"]
        print(f"ring-400 spread p50 {np.median(ring):.2e} p99 {np.quantile(ring, 0.99):.2e} max {ring.max():.2e}; "
              f"face-400 max {spreads['face-400-0-a'].max():.2e}", file=sys.stderr)
        self.assertTrue(np.isfinite(ring).all() and (ring >= 0).all())
        self.assertLess(np.median(ring), 1e-5)  # a smooth pixel's gradient (<0.1 a pixel) times ~1e-4 px

    def test_float32_reference_faults_and_a_caching_candidate(self):
        """Collects every job's metrics and prints them (stderr) before asserting anything, so one run
        gives all the data. The thresholds are measured values with a margin: the h3 diagnosis
        (numpy emulation of the float32 segment geometry, 5 seeds) put the regular cases' image rel_l2
        at 1.1e-5 at most, and the degenerate ones at 4.7e-4 (the node run, seed 11, before the
        face's tets were made equal) up to a counted-twice face. The gradient bounds are the ceilings
        until a printed run measures them."""
        inputs = self.base / "in"
        cases = gradcheck.write_cases(inputs, 11, Path("unused"), Path("unused"), small_only=True)
        classes = {j["id"]: j["class"] for j in cases["jobs"]}
        truth = self.run_child(inputs, "truth", {"renderer": "tetref", "dtype": "float64", "device": "cpu",
                                                 "variants": [{"name": "truth"}]})
        variants = [{"name": "ref32"}] + [{"name": n, "stop_below": t} for n, t in gradcheck.PROBES.items()] + \
                   [{"name": n, **spec} for n, spec in gradcheck.FAULTS.items()]
        out = self.run_child(inputs, "variants", {"renderer": "tetref", "dtype": "float32", "device": "cpu",
                                                  "variants": variants, "compare_to": str(truth)})
        metrics = json.loads((out / "metrics.json").read_text())
        results = json.loads((out / "results.json").read_text())
        cand = self.base / "cand"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text(textwrap.dedent("""\
            import tetref
            prepare = tetref.prepare
            _seen = {}
            def render(mesh, params, camera):
                key = (id(mesh), camera["w2c"].tobytes())
                img = tetref.render(mesh, params, camera)
                if key in _seen:
                    return _seen[key].detach() + 0 * img
                _seen[key] = img
                return img
            """))
        self.assertTrue(build.build(cand, self.base / "b")["passed"])
        got = self.run_child(inputs, "cand", {"renderer": str(self.base / "b"), "dtype": "float32", "device": "cpu",
                                              "variants": [{"name": "candidate"}]})
        caching = {}
        for job in cases["jobs"]:
            with np.load(got / "candidate" / f"{job['id']}.npz") as a, np.load(truth / "truth" / f"{job['id']}.npz") as b:
                caching[job["id"]] = gradcheck.compare_job({k: a[k] for k in a.files}, {k: b[k] for k in b.files})
        # Everything collected: print it, then judge.
        lines = [f"{'job':16s} {'class':10s} {'img rel':>9s} {'img max':>9s} {'img bad':>9s} {'dens rel':>9s} "
                 f"{'dens bad':>9s} {'sh rel':>9s} {'sh bad':>9s}"]
        for jid, m in metrics["ref32"].items():
            lines.append(f"{jid:16s} {classes[jid]:10s} " + " ".join(
                f"{m[q][k]:9.2e}" for q, ks in (("image", ("rel_l2", "max_abs", "bad_fraction")),
                                               ("density", ("rel_l2", "bad_fraction")), ("sh", ("rel_l2", "bad_fraction")))
                for k in ks))
        for name in [*gradcheck.PROBES, *gradcheck.FAULTS]:
            for cls in ("regular", "degenerate"):
                w = gradcheck.worst(metrics[name], classes=classes, cls=cls)
                lines.append(f"{name:16s} {cls:10s} image rel {w['image']['rel_l2']:.2e} density rel "
                             f"{w['density']['rel_l2']:.2e} sh rel {w['sh']['rel_l2']:.2e}")
        print("\n".join(lines), file=sys.stderr)
        problems = [f"{v} {j}: {r}" for v, jobs in results.items() for j, r in jobs.items()
                    if r["error"] or not r["inputs_unchanged"]]
        bounds = {"regular": {"image": 1e-4, "density": 1e-2, "sh": 1e-2},
                  "degenerate": {"image": 5e-3, "density": 1e-1, "sh": 1e-1}}
        for cls, qs in bounds.items():
            w = gradcheck.worst(metrics["ref32"], classes=classes, cls=cls)
            problems += [f"ref32 {cls} {q} rel_l2 {w[q]['rel_l2']:.2e} > {b:g}" for q, b in qs.items()
                         if w[q]["rel_l2"] > b]
        ref = gradcheck.worst(metrics["ref32"], classes=classes, cls="regular")
        for fault in gradcheck.FAULTS:
            w = gradcheck.worst(metrics[fault], classes=classes, cls="regular")
            if fault.startswith("drop_tau"):
                # Culling thin segments is a gradient fault mostly: seen if some gradient metric is past 4x the
                # reference's own (what a 4x tolerance would refuse), as stop-1e-4 is by density.bad_fraction.
                seen = any(w[q][k] > 4 * max(ref[q][k], 1e-12) for q in ("density", "sh") for k in ("rel_l2", "bad_fraction"))
            else:
                seen = max(w["density"]["rel_l2"], w["sh"]["rel_l2"]) > 1e-2
            if not seen:
                problems.append(f"{fault} not seen: {w}")
        tight = {q: {"rel_l2": 1e-3, "max_abs": 1e-2, "bad_fraction": 1e-2} for q in gradcheck.QUANTITIES}
        bad = sorted(j for j, m in caching.items() if gradcheck.judge(m, tight) and classes[j] == "regular")
        if not bad or not all(j.endswith("-b") for j in bad):
            problems.append(f"the caching candidate's failing regular jobs: {bad}")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
