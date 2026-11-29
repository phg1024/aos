"""reference/guardcal.py and distillchild.py's caller: the guard's calibration over small scenes, with the children
faked (known offsets, so every number is checked) and once through the real runner with test_renderqual's stub
python. No torch, no card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_guardcal.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender  # noqa: E402
import guardcal  # noqa: E402
import poses  # noqa: E402
import renderqual  # noqa: E402
import tetloop  # noqa: E402
import test_renderqual  # noqa: E402

TEST_ANGLE = 0.5  # the test split's camera_angle_x: a focal no fresh pose has, so the fakes can tell them apart
QUICK = renderqual.QUICK_POSES


def base(cam: dict) -> np.ndarray:
    """Every renderer's image of a camera before its model's offset."""
    w, h = int(cam["width"]), int(cam["height"])
    tone = 0.3 + 0.2 * ((abs(float(np.sum(cam["w2c"]))) * 7) % 1.0)
    img = np.full((h, w, 3), tone, np.float32)
    img += (0.2 * np.arange(h, dtype=np.float32) / h)[:, None, None]
    return img


def is_test(cam: dict) -> bool:
    return abs(cam["K"][0][0] - 0.5 * cam["width"] / math.tan(0.5 * TEST_ANGLE)) < 1e-6


def write_test_split(scene_dir: Path, views: int, seed: int) -> None:
    """A test split: ring cameras at TEST_ANGLE, each photo the base image, as RGBA PNGs."""
    from PIL import Image
    (scene_dir / "test").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(views):
        w2c = np.array(poses.ring_pose(rng)["w2c"], np.float64)
        c2w_gl = np.linalg.inv(w2c) @ blender.GL_TO_CV
        frames.append({"file_path": f"./test/r_{i}", "transform_matrix": c2w_gl.tolist()})
    (scene_dir / "transforms_test.json").write_text(json.dumps({"camera_angle_x": TEST_ANGLE, "frames": frames}))
    split = blender.load_split(scene_dir, "test", poses.SIZE, with_images=False)
    for i in range(views):
        rgb = np.clip(np.rint(base(guardcal.as_json(tetloop.camera(split, i))) * 255), 0, 255).astype(np.uint8)
        rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)
        Image.fromarray(rgba, "RGBA").save(scene_dir / "test" / f"r_{i}.png")


# Each model's offset on (test cameras, fresh poses), by a part of the path its frames come from.
OFFSETS = {"+ring-scratch": (0.002, 0.2), "+ring": (0.001, 0.05), "+distill": (0.005, 0.005),
           "collapse": (0.01, 0.02), "build": (0.0, 0.0),
           "reference": (0.0, 0.0)}


class FakeRunner:
    def __init__(self, fail: str = ""):
        self.fail, self.log, self.inits, self.cams = fail, [], {}, {}

    def model_of(self, spec: dict, out: Path) -> str:
        if "build" in spec:
            return "build"
        for kind in ("+ring-scratch", "+ring"):
            if kind in spec["params"]:
                return kind
        if "+distill" in spec["params"]:
            return "+distill"
        return "collapse" if "collapse" in spec["params"] else "reference"

    def render(self, spec, read, out, cams):
        out.mkdir(parents=True)
        model = self.model_of(spec, out)
        self.log.append(("render", model, len(cams)))
        self.cams.setdefault(model, cams)
        if self.fail and self.fail in str(out):
            return "refused", "boom", 8100.0
        for k, cam in enumerate(cams):
            img = base(cam) + np.float32(OFFSETS[model][0 if is_test(cam) else 1])
            np.save(out / f"pose-{k}.npy", img.astype(np.float32))
        return "ok", "", 5000.0

    def prepare(self, build, mesh, model, out):
        import artifact
        import tetmesh
        out.mkdir(parents=True)
        (out / "artifact").mkdir()
        m = tetmesh.load(mesh)
        params, _ = tetloop.load_model(model)
        artifact.save({"vertices": m.vertices, "tets": m.tets, "neighbors": m.neighbors, **params}, out / "artifact")
        self.log.append(("prepare", str(build)))
        return "ok", ""

    def distill(self, spec, read, out):
        out.mkdir(parents=True)
        self.log.append(("distill", Path(out).parent.name, len(spec["pool"]), spec["seconds"]))
        self.rows = spec["rows"]
        p, meta = tetloop.load_model(Path(spec["init"]))
        self.inits.setdefault(Path(out).parent.name, (p, meta, spec["pool"]))  # the first scene's: lego
        tetloop.save_model(out / "model.npz", p, meta)
        return "ok", "", {"steps": 7}


class GuardCalTest(test_renderqual.Fixture):
    LAYOUT = "tet"

    def setUp(self):
        super().setUp()
        self.tests = {}
        for k, (name, _, _) in enumerate(self.scenes):
            write_test_split(self.base / f"{name}-gtest", 3, k)
            self.tests[name] = self.base / f"{name}-gtest"
        self.four = [(n, m, o, self.tests[n]) for n, m, o in self.scenes]

    def calibrate(self, runner, **kw):
        args = dict(scenes=self.four, frozen=self.frozen, candidates=[("tet-2-r10", self.cand)], levels=(0.25, 0.5),
                    distill_seconds=60.0, seeds=2, caps=(40.0, 50.0), views=None, runner=runner,
                    workdir=self.work, counts=QUICK)
        args.update(kw)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            report = guardcal.calibrate(**args)
        self.stderr = err.getvalue()
        self.assertEqual(list(self.work.iterdir()), [])
        json.dumps(report)
        return report

    def test_the_numbers(self):
        runner = FakeRunner()
        report = self.calibrate(runner)
        self.assertTrue(report["passed"])
        lego = report["scenes"]["lego"]
        self.assertEqual(list(lego["models"]), ["reference", "tet-2-r10", "collapse-25", "collapse-25+distill",
                                                "collapse-50", "collapse-50+distill", "collapse-50+ring",
                                                "collapse-50+ring-scratch"])
        self.assertEqual((lego["test_views"], lego["fresh_poses"]), (3, [4, 4]))
        ref = lego["models"]["reference"]
        # The photos are the base images in 8 bits: the reference sits near 59 dB, and the bar is decision 24's,
        # 0.5 dB and 0.01 under it.
        self.assertGreater(ref["photo"]["psnr"], 50)
        self.assertEqual((guardcal.PSNR_DROP_DB, guardcal.SSIM_DROP), (0.5, 0.01))
        self.assertAlmostEqual(lego["bar"]["psnr"], ref["photo"]["psnr"] - 0.5)
        self.assertAlmostEqual(lego["bar"]["ssim"], ref["photo"]["ssim"] - 0.01)
        self.assertEqual((lego["layout"], ref["layout"]), (self.LAYOUT, self.LAYOUT))
        if self.LAYOUT == "tet":
            self.assertEqual(ref["bytes"], 12 * ref["vertices"] + 84 * ref["tets"])
            self.assertEqual(lego["cap"], ref["bytes"])  # the per-tet size is the cap
        self.assertEqual((ref["test"]["raw"], ref["gap"]["raw"]["mean"]), (300.0, 0.0))
        # The exact candidate: 300 dB everywhere, no gap whatever the cap.
        cand = lego["models"]["tet-2-r10"]
        self.assertEqual((cand["gap"]["raw"]["mean"], cand["gap"]["cap50"]["mean"], cand["same_mesh"]),
                         (0.0, 0.0, True))
        # A collapse: 0.01 off on the test cameras (40 dB), 0.02 on the fresh poses (33.98 dB).
        col = lego["models"]["collapse-25"]
        self.assertAlmostEqual(col["test"]["raw"], 40.0, places=3)
        self.assertAlmostEqual(col["fresh"]["raw"]["mean"], 20 * math.log10(1 / 0.02), places=3)
        self.assertAlmostEqual(col["gap"]["raw"]["mean"], 20 * math.log10(2), places=3)
        self.assertAlmostEqual(col["gap"]["cap40"]["max"], 20 * math.log10(2), places=3)
        self.assertEqual(len(col["gap"]["raw"]["draws"]), 2)
        self.assertEqual(sorted(col["fresh_classes"]), ["frame", "near", "ring"])
        # bench's spot check: every fresh pose 0.02 off, so the least ring pose of a draw is the worst of another.
        self.assertAlmostEqual(col["spot"]["margin"]["raw"], 0.0, places=4)  # float32 rounding
        self.assertEqual(len(col["spot"]["ring_worst"]), 2)
        self.assertLess(col["tets"], ref["tets"])
        # The ring-only control: right on the test cameras, 26 dB on fresh poses, so a gap the cap cannot hide.
        ring = lego["models"]["collapse-50+ring"]
        self.assertAlmostEqual(ring["gap"]["cap40"]["mean"], 40.0 - 20 * math.log10(1 / 0.05), places=3)
        self.assertAlmostEqual(ring["gap"]["raw"]["mean"], 60.0 - 20 * math.log10(1 / 0.05), places=3)
        self.assertEqual(lego["models"]["collapse-50+distill"]["distill"], {"steps": 7})
        # Distillation pools: the fresh pool for +distill, the test cameras alone for +ring.
        pools = [(name, n, s) for kind, name, n, s in (e for e in runner.log if e[0] == "distill")]
        self.assertIn(("collapse-50+ring", 3, 60.0), pools)
        self.assertIn(("collapse-50+ring-scratch", 3, 60.0), pools)
        # The scratch control starts from tetloop's initial parameters, not the collapse's, and fits the test
        # cameras alone; the other ring control starts from the collapse's own.
        recipe = tetloop.RECIPE
        p, meta, pool = runner.inits["collapse-50+ring-scratch"]
        self.assertEqual((meta["init"], meta["fraction"]), ("tetloop", 0.5))
        test_cams = [c for c in runner.inits["collapse-50+ring"][2]]
        self.assertEqual(pool, test_cams)
        self.assertTrue(all(is_test(c) for c in pool))
        own, _, _ = runner.inits["collapse-50+ring"]
        if self.LAYOUT == "tet":  # the vertex layout's start: VertexLayoutTest
            self.assertEqual(len(p["density"]), lego["models"]["collapse-50"]["tets"])
            np.testing.assert_allclose(np.log1p(np.exp(p["density"].astype(np.float64))), recipe["init_density"],
                                       rtol=1e-5)
            np.testing.assert_allclose(0.5 + tetloop.spec.SH_C0 * p["sh"][:, 0], recipe["init_color"], rtol=1e-5)
            self.assertTrue((p["sh"][:, 1:] == 0).all())
            self.assertFalse(np.allclose(own["density"], p["density"]))
        scratch = lego["models"]["collapse-50+ring-scratch"]
        # 54 dB on the test cameras (40 under the cap), 14 dB on fresh poses.
        self.assertAlmostEqual(scratch["gap"]["cap40"]["mean"], 40.0 - 20 * math.log10(1 / 0.2), places=3)
        self.assertIn(("collapse-25+distill", sum(guardcal.POOL.values()), 60.0), pools)
        self.assertEqual(report["candidates"]["tet-2-r10"]["build"]["passed"], True)

    def test_the_draws_repeat(self):
        import tetmesh
        mesh = tetmesh.load(self.scenes[0][1])
        a, b = guardcal.draws("lego", mesh, 2, QUICK), guardcal.draws("lego", mesh, 2, QUICK)
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertNotEqual(json.dumps(a[0]), json.dumps(a[1]))
        self.assertNotEqual(json.dumps(guardcal.draws("ficus", mesh, 1, QUICK)), json.dumps(a[:1]))

    def test_failures_are_rows(self):
        report = self.calibrate(FakeRunner(fail="collapse-25"), distill_seconds=0.0)
        self.assertFalse(report["passed"])
        models = report["scenes"]["lego"]["models"]
        self.assertEqual(models["collapse-25"]["error"], "render: boom")
        self.assertEqual(models["collapse-25"]["render_nvml_peak_mib"], 8100.0)
        # Each scene and model on stderr, how it ended and its card memory, never a score.
        lines = self.stderr.splitlines()
        self.assertTrue(lines and all(line.startswith("guardcal: ") for line in lines), self.stderr)
        self.assertIn("guardcal: lego collapse-25: error: render: boom (render peak 8100.0 MiB)", lines)
        self.assertIn("guardcal: lego collapse-50: measured (render peak 5000.0 MiB)", lines)
        self.assertTrue(any(line.startswith("guardcal: lego: ") and "tets" in line for line in lines))
        for m in models.values():
            if "photo" in m:
                for v in (m["photo"]["psnr"], m["photo"]["ssim"], m["test"]["raw"], m["gap"]["raw"]["mean"]):
                    self.assertNotIn(f"{v:.2f}", self.stderr.replace("8100.0", "").replace("5000.0", ""))
        # A failed distillation keeps its summary on the row.
        runner = FakeRunner()
        runner.distill = lambda spec, read, out: ("refused", "memcap: over 8000 MiB", {"nvml_peak_mib": 8012.0})
        report = self.calibrate(runner, levels=(0.5,), scenes=self.four[:1])
        row = report["scenes"]["lego"]["models"]["collapse-50+distill"]
        self.assertEqual((row["error"], row["distill"]), ("distill: memcap: over 8000 MiB", {"nvml_peak_mib": 8012.0}))
        self.assertIn("guardcal: lego collapse-50+distill: error: distill: memcap: over 8000 MiB "
                      "(distill peak 8012.0 MiB, None steps)", self.stderr.splitlines())
        self.assertNotIn("error", models["collapse-50"])
        self.assertNotIn("collapse-50+ring", models)  # no distillation asked
        # The freeze's scenes only.
        report = self.calibrate(FakeRunner(), scenes=[("lego", self.scenes[1][1], self.scenes[1][2],
                                                       self.tests["lego"])])
        self.assertEqual((report["passed"], report["scenes"]["lego"]["error"]),
                         (False, "ValueError: the mesh or model is not the freeze's"))
        self.assertIn("guardcal: lego: not measured: ValueError: the mesh or model is not the freeze's",
                      self.stderr.splitlines())
        # The reference's renders refused: the scene's row, with their peak.
        report = self.calibrate(FakeRunner(fail="reference"), scenes=self.four[:1])
        self.assertEqual(report["scenes"]["lego"]["error"], "the reference's renders: boom")
        self.assertEqual(report["scenes"]["lego"]["render_nvml_peak_mib"], 8100.0)
        self.assertIn("guardcal: lego: not measured: the reference's renders: boom", self.stderr.splitlines())
        # A scene's error is its row; the work directory is still removed.
        with mock.patch.object(guardcal, "calibrate_scene", side_effect=RuntimeError("card fell off")):
            report = self.calibrate(FakeRunner(), frozen=None)
        self.assertEqual(report["scenes"]["lego"]["error"], "RuntimeError: card fell off")

    def test_tetref_renders_in_bands(self):
        # --render-rows: tetref's renders (the reference, the collapses, the fits) as bands, joined into the frames
        # the scoring reads; the candidate's own renderer still renders whole frames.
        runner = FakeRunner()
        report = self.calibrate(runner, scenes=self.four[:1], render_rows=150)
        self.assertTrue(report["passed"], json.dumps(report)[:2000])
        self.assertEqual(report["render_rows"], 150)
        whole = runner.cams["build"]  # the test views and two draws, whole
        self.assertEqual(len(whole), 3 + 2 * sum(QUICK.values()))
        bands = [-(-int(c["height"]) // 150) for c in whole]  # 400 rows: 150, 150 and 100
        renders = [(m, n) for kind, m, n in (e for e in runner.log if e[0] == "render")]
        self.assertIn(("reference", sum(bands)), renders)
        self.assertIn(("collapse", sum(bands)), renders)
        self.assertTrue(all(int(c["height"]) <= 150 for c in runner.cams["reference"]))
        self.assertTrue(all(c["width"] == w["width"] for c, w in zip(runner.cams["reference"],
                                                                      (w for w, n in zip(whole, bands)
                                                                       for _ in range(n)))))
        models = report["scenes"]["lego"]["models"]
        self.assertTrue(all("error" not in m and m["render_nvml_peak_mib"] == 5000.0 for m in models.values()))
        self.assertIn("- tetref's renders (the reference and the collapses): bands of 150 pixel rows, joined",
                      guardcal.table(report))

    def test_the_table(self):
        report = self.calibrate(FakeRunner(fail="collapse-50+distill"))
        text = guardcal.table(report)
        self.assertIn("## lego", text)
        self.assertIn("## ficus", text)
        self.assertIn("Bar: PSNR >= ", text)
        self.assertIn("less 0.5 dB and 0.01", text)
        self.assertIn(f"in the {self.LAYOUT} layout, cap ", text)
        self.assertIn("| collapse-25 | ", text)
        self.assertIn("- Distillation: 60 s a fit, whole frames", text)
        self.assertIn("- tetref's renders (the reference and the collapses): whole frames (tetref's own chunks of "
                      "rows)", text)
        self.assertIn("gap cap 40", text)
        self.assertIn("| collapse-50+distill | ", text)
        self.assertIn("error: render: boom", text)
        header = next(line for line in text.splitlines() if line.startswith("| model"))
        rows = [line for line in text.splitlines() if line.startswith("| collapse-25 |")]
        self.assertEqual(rows[0].count("|"), header.count("|"))
        self.assertIn("6.02 [6.02, 6.02]", rows[0])

    def test_through_the_real_runner(self):
        # The confined children's commands, with test_renderqual's stub python (and a distillchild that copies
        # its start model).
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + DISTILL_STUB.format(reference=str(CAMPAIGN / "reference"))
                        + test_renderqual.STUB.format(reference=str(CAMPAIGN / "reference"), behaviour="",
                                                    test_focal=test_renderqual.TEST_FOCAL))
        stub.chmod(0o755)
        calls = []
        runner = guardcal.Runner(python=str(stub), device="cpu", confine=test_renderqual.no_confinement(calls),
                                 health=lambda: True)
        report = self.calibrate(runner, levels=(0.25,), seeds=1, scenes=self.four[:1], distill_seconds=1.0)
        self.assertTrue(report["passed"], json.dumps(report)[:2000])
        models = report["scenes"]["lego"]["models"]
        self.assertEqual(list(models), ["reference", "tet-2-r10", "collapse-25", "collapse-25+distill",
                                        "collapse-25+ring", "collapse-25+ring-scratch"])
        self.assertTrue(all("error" not in m for m in models.values()))
        # The stub's frames are a function of the camera: every model renders as the reference does.
        self.assertTrue(all(m["gap"]["raw"]["mean"] == 0.0 for m in models.values()))
        reads = [c["read"] for c in calls]
        mesh, model = str(self.scenes[0][1]), str(self.scenes[0][2])
        self.assertIn([str(guardcal.HERE), mesh, model], reads)  # the reference's renders
        self.assertTrue(any(r[0] == str(guardcal.HERE) and r[2:] == [mesh, model] and r[1].endswith("collapse-25")
                            for r in reads))  # a distillation reads the simplified model and the reference only


class VertexLayoutTest(GuardCalTest):
    """Decision 25's reference: the scenes' models a log density and SH per vertex. Every model made from them stays
    in that layout; the per-tet suite above runs again on them, and the vertex specifics here."""
    LAYOUT = "vertex"

    def setUp(self):
        super().setUp()
        import tetmesh
        scenes = []
        for k, (name, mesh_path, _) in enumerate(self.scenes):
            mesh = tetmesh.load(mesh_path)
            V = len(mesh.vertices)
            rng = np.random.default_rng(10 + k)
            model = self.base / f"{name}-vmodel.npz"
            tetloop.save_model(model, {"vertex_log_density": rng.normal(-1, 1, V).astype(np.float32),
                                       "vertex_sh": rng.normal(0, 0.3, (V, 4, 3)).astype(np.float32)},
                               {"mesh_sha256": mesh.meta["sha256"]})
            scenes.append((name, mesh_path, model))
        self.scenes = scenes
        test_renderqual.write_freeze(self.frozen, self.scenes)
        self.four = [(n, m, o, self.tests[n]) for n, m, o in self.scenes]

    def test_the_vertex_models(self):
        import artifact
        runner = FakeRunner()
        report = self.calibrate(runner)
        self.assertTrue(report["passed"])
        lego = report["scenes"]["lego"]
        ref = lego["models"]["reference"]
        self.assertEqual((lego["layout"], lego["cap"]), ("vertex", artifact.cap(lego["vertices"], lego["tets"])))
        for label, m in lego["models"].items():
            with self.subTest(label=label):
                self.assertEqual(m["layout"], "vertex")
                self.assertEqual(m["bytes"], artifact.size(m["vertices"], m["tets"], "vertex"))
                self.assertLessEqual(m["bytes"], lego["cap"])
        self.assertEqual(ref["bytes"], 64 * ref["vertices"] + 32 * ref["tets"])
        self.assertLess(lego["models"]["collapse-50"]["vertices"], lego["models"]["collapse-25"]["vertices"])
        # The distillations start in the vertex layout: the collapse's own vertices, or tetloop's grey at
        # log(init_density) per vertex for the scratch control.
        own, meta, _ = runner.inits["collapse-50+ring"]
        self.assertEqual(sorted(own), ["vertex_log_density", "vertex_sh"])
        self.assertEqual(len(own["vertex_log_density"]), lego["models"]["collapse-50"]["vertices"])
        p, meta, _ = runner.inits["collapse-50+ring-scratch"]
        self.assertEqual(sorted(p), ["vertex_log_density", "vertex_sh"])
        np.testing.assert_allclose(np.exp(p["vertex_log_density"].astype(np.float64)),
                                   tetloop.RECIPE["init_density"], rtol=1e-6)
        np.testing.assert_allclose(0.5 + tetloop.spec.SH_C0 * p["vertex_sh"][:, 0], tetloop.RECIPE["init_color"],
                                   rtol=1e-5)
        self.assertTrue((p["vertex_sh"][:, 1:] == 0).all())
        self.assertEqual(meta["density"], "vertex")
        # The candidate's prepare handed the vertex model on: its artifact is the vertex layout, the same mesh.
        cand = lego["models"]["tet-2-r10"]
        self.assertEqual((cand["layout"], cand["same_mesh"], cand["bytes"]), ("vertex", True, ref["bytes"]))
        text = guardcal.table(report)
        self.assertIn("in the vertex layout, cap ", text)
        self.assertEqual(runner.rows, None)
        runner = FakeRunner()
        report = self.calibrate(runner, levels=(0.5,), scenes=self.four[:1], distill_rows=40)
        self.assertEqual((runner.rows, report["distill_rows"]), (40, 40))
        self.assertIn("- Distillation: 60 s a fit, a band of 40 pixel rows a step", guardcal.table(report))
        row = next(line for line in text.splitlines() if line.startswith("| reference |"))
        self.assertIn(f"| {ref['bytes'] / lego['cap']:.2f} cap |", row)

    def test_a_model_not_the_mesh(self):
        # A vertex model of another mesh (the other scene's, with as many vertices) is refused before anything is
        # rendered.
        runner = FakeRunner()
        lego, ficus = self.scenes
        report = self.calibrate(runner, frozen=None, scenes=[("lego", lego[1], ficus[2], self.tests["lego"])])
        self.assertFalse(report["passed"])
        self.assertIn("fitted on another mesh", report["scenes"]["lego"]["error"])
        self.assertEqual(runner.log, [])

    def test_through_the_real_runner(self):
        # test_renderqual's stub prepare hands on a per-tet model only, so the candidate is left out here.
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + DISTILL_STUB.format(reference=str(CAMPAIGN / "reference"))
                        + test_renderqual.STUB.format(reference=str(CAMPAIGN / "reference"), behaviour="",
                                                    test_focal=test_renderqual.TEST_FOCAL))
        stub.chmod(0o755)
        runner = guardcal.Runner(python=str(stub), device="cpu", confine=test_renderqual.no_confinement([]),
                                 health=lambda: True)
        report = self.calibrate(runner, levels=(0.25,), seeds=1, scenes=self.four[:1], distill_seconds=1.0,
                                candidates=[], render_rows=128)  # and tetref's renders in bands
        self.assertTrue(report["passed"], json.dumps(report)[:2000])
        models = report["scenes"]["lego"]["models"]
        self.assertEqual(list(models), ["reference", "collapse-25", "collapse-25+distill", "collapse-25+ring",
                                        "collapse-25+ring-scratch"])
        self.assertTrue(all(m["layout"] == "vertex" and m["gap"]["raw"]["mean"] == 0.0 for m in models.values()))
        self.assertTrue(all(m["render_nvml_peak_mib"] is None for m in models.values()))  # no card here
        # The distillation's summary is the child's line and NVML's peak (None: no card here).
        self.assertEqual(models["collapse-25+distill"]["distill"], {"steps": sum(guardcal.POOL.values()),
                                                                     "nvml_peak_mib": None})


DISTILL_STUB = """
import json, sys
from pathlib import Path
if Path(sys.argv[2]).name == "renderchild.py" and json.loads(sys.argv[3]).get("poses") is None:
    # renderchild's pipe: the cameras come a line at a time; at the end the stub's batch code below saves them.
    import atexit
    piped, cams_ = json.loads(sys.argv[3]), []
    print("ready", flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("end"):
            break
        cams_.append(request["camera"])
        print("done {{}} {{}}".format(request["i"], request["nonce"]), flush=True)
    sys.argv[3] = json.dumps(dict(piped, poses=cams_))
    atexit.register(lambda: print("saved", flush=True))
if Path(sys.argv[2]).name == "distillchild.py":
    sys.path.insert(0, {reference!r})
    import tetloop
    spec = json.loads(Path(sys.argv[3]).read_text())
    p, meta = tetloop.load_model(Path(spec["init"]))
    tetloop.save_model(Path(spec["out"]) / "model.npz", p, meta)
    print(json.dumps({{"steps": len(spec["pool"])}}))
    raise SystemExit(0)
"""



class DistillRatesTest(unittest.TestCase):
    """distillchild's start and rates, without torch."""

    def test_the_start_and_the_rates(self):
        import distillchild
        V, T = 5, 7
        layout, dkey, ckey, first = distillchild.start(
            {"vertex_log_density": np.zeros(V), "vertex_sh": np.ones((V, 4, 3))}, V, T)
        self.assertEqual((layout, dkey, ckey), ("vertex", "vertex_log_density", "vertex_sh"))
        self.assertEqual((first["density"].shape, first["sh0"].shape, first["sh1"].shape), ((V,), (V, 1, 3), (V, 3, 3)))
        self.assertEqual(distillchild.start({"density": np.zeros(T), "sh": np.ones((T, 4, 3))}, V, T)[:3],
                         ("tet", "density", "sh"))
        with self.assertRaises(ValueError):  # another mesh's
            distillchild.start({"vertex_log_density": np.zeros(T), "vertex_sh": np.ones((T, 4, 3))}, V, T)
        with self.assertRaises(ValueError):  # no artifact layout
            distillchild.start({"density": np.zeros(T), "vertex_sh": np.ones((V, 4, 3))}, V, T)
        fit = {"lr_density": 0.05, "lr_sh0": 0.01, "lr_sh1": 0.0005, "adam_eps": 1e-15}
        self.assertEqual(distillchild.rates("vertex", "vertex", {"recipe": fit}), (fit, "reference"))
        ours = {k: tetloop.RECIPE[k] for k in distillchild.RATES}
        self.assertEqual(distillchild.rates("tet", "vertex", {"recipe": fit}), (ours, "tetloop"))  # a bake
        self.assertEqual(distillchild.rates("vertex", "vertex", {"recipe": {"lr_density": 0.05}}), (ours, "tetloop"))
        self.assertEqual(distillchild.rates("vertex", "vertex", {}), (ours, "tetloop"))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "needs torch (the tet env); CPU only")
class DistillChildTest(unittest.TestCase):
    """distillchild.py itself, on a tiny mesh at 16 x 16 on the CPU: it fits toward the reference's renders, in
    either layout."""

    def distil(self, base: Path, ref_layout: str, layout: str, rows: int | None = None) -> tuple:
        import distillchild
        import simplify
        import tetmesh
        from tetref import spec as tetspec
        mesh = tetmesh.build(60, seed=2)
        T, V = len(mesh.tets), len(mesh.vertices)
        rng = np.random.default_rng(2)
        tetmesh.save(mesh, base / "ref.npz")
        fit = {"lr_density": 0.05, "lr_sh0": 0.01, "lr_sh1": 0.0005, "adam_eps": 1e-15}
        if ref_layout == "vertex":
            ref = {"vertex_log_density": rng.normal(0, 0.5, V).astype(np.float32),
                   "vertex_sh": rng.normal(0, 0.5, (V, 4, 3)).astype(np.float32)}
        else:
            ref = {"density": rng.normal(1, 0.5, T).astype(np.float32),
                   "sh": rng.normal(0, 0.5, (T, 4, 3)).astype(np.float32)}
        tetloop.save_model(base / "ref-model.npz", ref, {"mesh_sha256": mesh.meta["sha256"], "recipe": fit})
        small, start, stats = simplify.simplify_model(mesh, ref, 0.25)
        if layout != ref_layout:  # a per-tet bake of a vertex reference: start grey
            init = tetloop.initial_params(stats["tets"], tetloop.RECIPE)
            start = {"density": init["density"], "sh": np.concatenate([init["sh0"], init["sh1"]], axis=-2)}
        tetmesh.save(small, base / "s.npz")
        tetloop.save_model(base / "s-model.npz", start, {"mesh_sha256": small.meta["sha256"]})
        pool = [guardcal.as_json(poses.look_at([4.0 * math.cos(a), 4.0 * math.sin(a), 1.0], [0, 0, 0], 16, 16))
                for a in (0.0, 2.0, 4.0)]
        (base / "out").mkdir()
        spec = {"mesh": str(base / "s.npz"), "init": str(base / "s-model.npz"), "ref_mesh": str(base / "ref.npz"),
                "ref_model": str(base / "ref-model.npz"), "pool": pool, "seconds": 3.0, "seed": 0,
                "device": "cpu", "out": str(base / "out"), "rows": rows}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(distillchild.main([json.dumps(spec)]), 0)
        summary = json.loads(out.getvalue().splitlines()[-1])
        self.assertGreater(summary["steps"], 0)
        self.assertLessEqual(summary["loss_last"], summary["loss_first"])
        self.assertEqual(summary["layout"], layout)
        fitted, meta = tetloop.load_model(base / "out" / "model.npz")
        self.assertEqual(meta["mesh_sha256"], small.meta["sha256"])
        self.assertEqual(sorted(fitted), sorted(start))
        for k in start:
            self.assertEqual(fitted[k].shape, start[k].shape)
        dkey = "vertex_log_density" if layout == "vertex" else "density"
        self.assertFalse(np.array_equal(fitted[dkey], start[dkey]))
        if layout == "vertex":
            self.assertLessEqual(float(np.abs(fitted[dkey]).max()), tetspec.LOG_MAX)
        self.assertEqual(meta["distilled"]["rates_from"], summary["rates_from"])
        return summary, fit

    def test_a_band_is_those_rows_of_the_frame(self):
        import distillchild
        import tetmesh
        import torch
        import tetref
        mesh = tetmesh.build(60, seed=2)
        V = len(mesh.vertices)
        rng = np.random.default_rng(4)
        params = {"vertex_log_density": torch.as_tensor(rng.normal(0, 0.5, V)),
                  "vertex_sh": torch.as_tensor(rng.normal(0, 0.5, (V, 4, 3)))}
        state = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                               neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long), dtype=torch.float64)
        cam = distillchild.camera(guardcal.as_json(poses.look_at([4.0, 1.0, 1.0], [0, 0, 0], 16, 24)))
        full = tetref.render(state, params, cam)
        part = tetref.render(state, params, distillchild.band(cam, 5, 11))
        self.assertEqual(tuple(part.shape), (11, 16, 3))
        torch.testing.assert_close(part, full[5:16], rtol=0, atol=1e-12)
        joined = distillchild.banded(lambda c: tetref.render(state, params, c), cam, 11)  # bands of 11, 11 and 2
        torch.testing.assert_close(joined, full, rtol=0, atol=1e-12)

    def test_banded_frames_are_the_whole_ones(self):
        # guardcal's --render-rows: the bands, rendered in one child and joined, are its whole frames.
        import tempfile
        import distillchild
        import tetmesh
        import torch
        import tetref
        mesh = tetmesh.build(60, seed=2)
        V = len(mesh.vertices)
        rng = np.random.default_rng(5)
        params = {"vertex_log_density": torch.as_tensor(rng.normal(0, 0.5, V)),
                  "vertex_sh": torch.as_tensor(rng.normal(0, 0.5, (V, 4, 3)))}
        state = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                               dtype=torch.float64)

        class InProcess:
            def __init__(self, broken=None):
                self.broken, self.calls = broken, []

            def render(self, spec, read, out, cams):
                out.mkdir(parents=True)
                self.calls.append(len(cams))
                for k, cam in enumerate(cams):
                    img = tetref.render(state, params, distillchild.camera(cam)).numpy().astype(np.float32)
                    if k == self.broken:
                        img[0, 0, 0] = np.nan
                    np.save(out / f"pose-{k}.npy", img)
                return "ok", "", None

        cams = [guardcal.as_json(poses.look_at(eye, [0, 0, 0], 16, 24)) for eye in ([4.0, 1.0, 1.0], [1.0, 4.0, 1.0])]
        with tempfile.TemporaryDirectory() as tmp:
            whole, bands, broken = Path(tmp) / "whole", Path(tmp) / "bands", Path(tmp) / "broken"
            self.assertEqual(guardcal.render_frames(InProcess(), {}, [], whole, cams), ("ok", "", None))
            runner = InProcess()
            self.assertEqual(guardcal.render_frames(runner, {}, [], bands, cams, rows=11), ("ok", "", None))
            self.assertEqual(runner.calls, [6])  # one child: 24 rows as 11, 11 and 2, per camera
            self.assertEqual(sorted(p.name for p in bands.iterdir()), ["pose-0.npy", "pose-1.npy"])
            for k in range(2):
                a, b = np.load(bands / f"pose-{k}.npy"), np.load(whole / f"pose-{k}.npy")
                self.assertEqual((a.shape, a.dtype), ((24, 16, 3), np.float32))
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
            kind, why, _ = guardcal.render_frames(InProcess(broken=4), {}, [], broken, cams, rows=11)
            self.assertEqual((kind, why), ("refused", "band 4 (pose 1): not finite"))
            self.assertEqual([p.name for p in broken.iterdir()], ["pose-0.npy"])

    def tiny(self, base: Path) -> dict:
        """A vertex reference on a small mesh, its 25% collapse as the start, three 16 x 16 cameras: a spec."""
        import simplify
        import tetmesh
        mesh = tetmesh.build(60, seed=2)
        V = len(mesh.vertices)
        rng = np.random.default_rng(3)
        ref = {"vertex_log_density": rng.normal(0, 0.5, V).astype(np.float32),
               "vertex_sh": rng.normal(0, 0.5, (V, 4, 3)).astype(np.float32)}
        tetmesh.save(mesh, base / "ref.npz")
        tetloop.save_model(base / "ref-model.npz", ref, {"mesh_sha256": mesh.meta["sha256"]})
        small, start, _ = simplify.simplify_model(mesh, ref, 0.25)
        tetmesh.save(small, base / "s.npz")
        tetloop.save_model(base / "s-model.npz", start, {"mesh_sha256": small.meta["sha256"]})
        pool = [guardcal.as_json(poses.look_at([4.0 * math.cos(a), 4.0 * math.sin(a), 1.0], [0, 0, 0], 16, 16))
                for a in (0.0, 2.0, 4.0)]
        (base / "out").mkdir()
        return {"mesh": str(base / "s.npz"), "init": str(base / "s-model.npz"), "ref_mesh": str(base / "ref.npz"),
                "ref_model": str(base / "ref-model.npz"), "pool": pool, "seconds": 2.0, "seed": 0, "device": "cpu",
                "out": str(base / "out"), "rows": 11}

    def run_child(self, spec: dict) -> dict:
        import distillchild
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(distillchild.main([json.dumps(spec)]), 0)
        return json.loads(out.getvalue().splitlines()[-1])

    def test_the_targets_are_the_in_loop_ones(self):
        # The target pass's images are, bit for bit, what the loop used to render per camera on first use.
        import tempfile
        import distillchild
        import tetmesh
        import torch
        import tetref
        with tempfile.TemporaryDirectory() as tmp:
            spec = self.tiny(Path(tmp))
            mesh = tetmesh.load(Path(spec["ref_mesh"]))
            ref, _ = tetloop.load_model(Path(spec["ref_model"]))
            state = tetref.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                   neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long))
            params = {k: torch.as_tensor(v) for k, v in ref.items()}
            pool = [distillchild.camera(c) for c in spec["pool"]]
            for rows in (None, 11):
                got = distillchild.reference_targets(state, params, pool, rows)
                self.assertEqual(len(got), len(pool))
                for cam, image in zip(pool, got):
                    with torch.no_grad():
                        old = distillchild.banded(lambda c: tetref.render(state, params, c), cam, rows).clamp(0.0, 1.0)
                    self.assertEqual(image.device.type, "cpu")
                    self.assertTrue(torch.equal(image, old), rows)

    def test_the_reference_leaves_before_the_first_step(self):
        import gc
        import tempfile
        import weakref
        import torch
        import tetref

        class State(dict):  # a dict that a weak reference can watch
            pass

        real_prepare, real_render = tetref.prepare, tetref.render
        refs, seen, events = [], [], []

        def prepare(vertices, tets, **kw):
            state = State(real_prepare(vertices, tets, **kw))
            if len(tets) == self.ref_tets:
                refs.append(weakref.ref(state))
            return state

        def render(state, params, cam):
            if torch.is_grad_enabled() and not seen:
                gc.collect()
                seen.append([r() is None for r in refs])
                events.append("step")
            return real_render(state, params, cam)

        with tempfile.TemporaryDirectory() as tmp:
            spec = self.tiny(Path(tmp))
            import tetmesh
            self.ref_tets = len(tetmesh.load(Path(spec["ref_mesh"])).tets)
            with mock.patch.object(tetref, "prepare", prepare), mock.patch.object(tetref, "render", render), \
                    mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: events.append("empty_cache")):
                summary = self.run_child(spec)
        self.assertGreater(summary["steps"], 0)
        self.assertEqual(len(refs), 1)
        self.assertEqual(seen, [[True]])  # the reference's state was collected before step 1
        self.assertEqual(events, ["empty_cache", "step"])

    def test_the_pool_is_capped(self):
        # The fit caps torch's allocator first, as renderchild does (a no-op off CUDA); its spec as a file, guardcal's
        # way.
        import tempfile
        import distillchild
        import renderchild
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(renderchild, "cap_pool", wraps=renderchild.cap_pool) as cap:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps(dict(self.tiny(Path(tmp)), seconds=0.5)))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(distillchild.main([str(path)]), 0)
            self.assertGreater(json.loads(out.getvalue().splitlines()[-1])["steps"], 0)
        self.assertEqual(cap.call_args.args[1:], ("cpu", renderchild.POOL_MIB))

    def test_the_budget_counts_the_target_pass(self):
        # Target renders (no_grad) slowed to 0.5 s each: three of them use the 1 s budget up, so no step is made.
        import tempfile
        import time as time_
        import torch
        import tetref
        real_render = tetref.render

        def render(state, params, cam):
            if not torch.is_grad_enabled():
                time_.sleep(0.5)
            return real_render(state, params, cam)

        with tempfile.TemporaryDirectory() as tmp:
            spec = dict(self.tiny(Path(tmp)), seconds=1.0, rows=None)
            with mock.patch.object(tetref, "render", render):
                summary = self.run_child(spec)
            fitted, _ = tetloop.load_model(Path(spec["out"]) / "model.npz")
            start, _ = tetloop.load_model(Path(spec["init"]))
        self.assertEqual((summary["steps"], summary["loss_first"]), (0, None))
        self.assertGreaterEqual(summary["target_seconds"], 1.5)
        for k in start:  # no step: the start comes back unchanged
            np.testing.assert_array_equal(fitted[k], start[k])

    def test_it_fits_toward_the_reference(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            summary, _ = self.distil(Path(tmp), "tet", "tet")
            self.assertEqual(summary["rates_from"], "reference")

    def test_the_vertex_layout(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            summary, fit = self.distil(Path(tmp), "vertex", "vertex")
            self.assertEqual((summary["rates_from"], summary["rates"]), ("reference", fit))
        with tempfile.TemporaryDirectory() as tmp:  # a per-tet bake of the vertex reference, at tetloop's rates
            summary, _ = self.distil(Path(tmp), "vertex", "tet")
            self.assertEqual(summary["rates_from"], "tetloop")
        with tempfile.TemporaryDirectory() as tmp:  # a band of rows a step
            summary, _ = self.distil(Path(tmp), "vertex", "vertex", rows=11)
            self.assertEqual(summary["rows"], 11)


class ArgvTest(unittest.TestCase):
    """No child's argument string nears Linux's MAX_ARG_STRLEN (128 KiB), at the full run's largest case: 200 test
    views and SEEDS draws of fresh poses, whole or in bands of 16 or 8 rows; the distillation's 200-camera ring pool
    at --distill-rows 16, 12 and 11."""

    @staticmethod
    def full_cams() -> list:
        import tetmesh
        mesh = tetmesh.build(200, seed=2)
        rng = np.random.default_rng(0)
        test = [guardcal.as_json(poses.ring_pose(rng)) for _ in range(200)]
        return test + [c for d in guardcal.draws("ficus", mesh, guardcal.SEEDS, renderqual.POSES) for _, c in d]

    def test_the_render_children(self):
        cams = self.full_cams()
        self.assertEqual(len(cams), 200 + guardcal.SEEDS * sum(renderqual.POSES.values()))
        self.assertGreater(len(json.dumps(cams)), 110 * 1024)  # all of them in one argument: near the cap already
        spec = {"renderer": "tetref", "mesh": "/home/phg/bench-ch13/phase2/reference/ficus-mesh.npz",
                "params": "/home/phg/bench-ch13/phase2/reference/ficus-model.npz", "dtype": "float32"}
        frame_mib = poses.SIZE * poses.SIZE * 3 * 4 / 2 ** 20
        for rows in (None, 16, 8):
            children = []

            def frames(python, spec, read, out, posed, gpu, nvml, confine, limit, warmup=3):
                argv = [python, "-I", str(guardcal.HERE / "renderchild.py"), json.dumps(spec)]
                lines = [json.dumps({"i": i, "nonce": "0" * 16, "camera": c}) + "\n" for i, c in enumerate(posed)]
                children.append({"argv": max(len(a.encode()) for a in argv), "line": max(map(len, lines)),
                                 "mib": sum(c["width"] * c["height"] * 3 * 4 for c in posed) / 2 ** 20,
                                 "spec": spec})
                return {"error": None, "status": 0, "killed_by_parent": None, "leftovers": []}

            runner = guardcal.Runner(python=sys.executable, device="cuda", health=lambda: True)
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(guardcal.childrun, "frames", frames):
                guardcal.render_frames(runner, spec, [], Path(tmp) / "frames", cams, rows)
            self.assertTrue(all(c["argv"] <= guardcal.ARGV_LIMIT and c["argv"] < 2048 for c in children), rows)
            self.assertTrue(all("poses" not in c["spec"] for c in children))  # the cameras go over the pipe
            self.assertTrue(all(c["line"] < 1024 for c in children))
            self.assertTrue(all(c["mib"] <= guardcal.GROUP_MIB + 1e-9 for c in children))
            # The children are counted by frames, not bands: 300 frames of 1.83 MiB, 139 a child.
            self.assertEqual(len(children), math.ceil(len(cams) / math.floor(guardcal.GROUP_MIB / frame_mib)), rows)

    def test_a_failed_childs_words(self):
        # An infrastructure verdict (the node check) keeps no tail in childrun's reason: guardcal adds the child's.
        def frames(python, spec, read, out, posed, gpu, nvml, confine, limit, warmup=3):
            (out / "stdout.txt").write_text("printed by the renderer")
            return {"error": None, "status": 1, "killed_by_parent": None, "leftovers": [],
                    "stderr_tail": "Traceback (most recent call last):\nValueError: no index"}

        runner = guardcal.Runner(python=sys.executable, device="cuda", health=lambda: False)
        cam = guardcal.as_json(poses.look_at([4.0, 1.0, 1.0], [0, 0, 0], 16, 12))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(guardcal.childrun, "frames", frames):
            kind, why, _ = runner.render({}, [], Path(tmp) / "f", [cam])
        self.assertEqual(kind, "infrastructure")
        self.assertTrue(why.startswith("exit status 1 and the node check failed right after (child stderr: "), why)
        self.assertIn("ValueError: no index", why)
        self.assertEqual(runner.last_failure["stdout_tail"], "printed by the renderer")

    def test_the_distill_child(self):
        ring = self.full_cams()[:200]
        self.assertGreater(len(json.dumps(ring)), guardcal.ARGV_LIMIT)  # why the spec is a file
        for rows in (16, 12, 11):
            spec = {"mesh": "/w/ficus/collapse-50/mesh.npz", "init": "/w/ficus/collapse-50/model.npz",
                    "ref_mesh": "/r/ficus-mesh.npz", "ref_model": "/r/ficus-model.npz", "pool": ring, "seconds": 600.0,
                    "seed": 0, "rows": rows}
            runner = guardcal.Runner(python=sys.executable, device="cuda", health=lambda: True)
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(guardcal.fitrun, "run", return_value={"status": 0}) as run, \
                    mock.patch.object(guardcal.fitrun, "classify", return_value=("ok", "")), \
                    mock.patch.object(guardcal.fitrun, "summary", return_value={"steps": 1}):
                out = Path(tmp) / "fit"
                self.assertEqual(runner.distill(spec, [], out)[0], "ok")
                argv = run.call_args.args[0]
                self.assertTrue(all(len(str(a).encode()) < 2048 for a in argv))
                self.assertEqual(argv[3], str(out / "spec.json"))
                self.assertEqual(json.loads((out / "spec.json").read_text()),
                                 {**spec, "device": "cuda", "out": str(out)})


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch")
class PipeTest(unittest.TestCase):
    """guardcal's renders through renderchild's pipe, in groups, against its batch: the same files."""

    def test_the_frames_are_the_batch_ones(self):
        import subprocess
        import tempfile
        import tetmesh
        mesh = tetmesh.build(60, seed=2)
        rng = np.random.default_rng(6)
        model = {"vertex_log_density": rng.normal(0, 0.5, len(mesh.vertices)).astype(np.float32),
                 "vertex_sh": rng.normal(0, 0.5, (len(mesh.vertices), 4, 3)).astype(np.float32)}
        cams = [guardcal.as_json(poses.look_at([4.0 * math.cos(a), 4.0 * math.sin(a), 1.0], [0, 0, 0], 16, 24))
                for a in (0.0, 1.2, 2.4, 3.6, 4.8)]
        runner = guardcal.Runner(python=sys.executable, device="cpu", confine=test_renderqual.no_confinement([]),
                                 health=lambda: True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tetmesh.save(mesh, tmp / "mesh.npz")
            tetloop.save_model(tmp / "model.npz", model, {"mesh_sha256": mesh.meta["sha256"]})
            spec = {"renderer": "tetref", "mesh": str(tmp / "mesh.npz"), "params": str(tmp / "model.npz"),
                    "dtype": "float32"}
            (tmp / "batch").mkdir()
            r = subprocess.run([sys.executable, "-I", str(guardcal.HERE / "renderchild.py"),
                                json.dumps(dict(spec, device="cpu", out=str(tmp / "batch"), poses=cams))],
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            with mock.patch.object(guardcal, "GROUP_MIB", 2 * 16 * 24 * 3 * 4 / 2 ** 20):  # two frames a child
                self.assertEqual(len(guardcal.groups(cams)), 3)
                self.assertEqual(runner.render(dict(spec, memlog=True), [], tmp / "pipe", cams), ("ok", "", None))
                self.assertEqual(guardcal.render_frames(runner, spec, [], tmp / "bands", cams, rows=7),
                                 ("ok", "", None))
            self.assertEqual(sorted(p.name for p in (tmp / "pipe").iterdir()),
                             ["memlog.jsonl"] + [f"pose-{k}.npy" for k in range(5)])
            for k in range(5):
                self.assertEqual((tmp / "pipe" / f"pose-{k}.npy").read_bytes(),
                                 (tmp / "batch" / f"pose-{k}.npy").read_bytes())
                np.testing.assert_allclose(np.load(tmp / "bands" / f"pose-{k}.npy"),
                                           np.load(tmp / "batch" / f"pose-{k}.npy"), rtol=0, atol=1e-6)
            log = [json.loads(line) for line in (tmp / "pipe" / "memlog.jsonl").read_text().splitlines()]
            self.assertEqual([(e["pose"], e["at"]) for e in log],
                             [(k, at) for k in range(5) for at in ("start", "end")])


class GuardcalMemTest(unittest.TestCase):
    """guardcal_mem.py prints a report's distillation memory and nothing else of it."""

    def test_only_the_memory_lines(self):
        import tempfile
        import guardcal_mem
        photo = {"psnr": 31.2468, "ssim": 0.95731, "psnr_worst": 27.1357}
        report = {"bar": {"psnr": 30.7468}, "scenes": {
            "ficus": {"bar": {"psnr": 30.7468, "ssim": 0.94731}, "models": {
                "reference": {"photo": photo, "tets": 9, "render_nvml_peak_mib": 5012.0},
                "collapse-10": {"photo": photo, "test": {"raw": 41.1111}, "render_nvml_peak_mib": 4800.0},
                "collapse-10+distill": {"photo": photo, "render_nvml_peak_mib": 4790.0,
                                        "distill": {"steps": 40, "nvml_peak_mib": 6123.5, "loss_last": 0.0123,
                                                    "target_seconds": 95.5}},
                "collapse-10+ring": {"error": "distill: memcap: over 8000 MiB",
                                     "distill": {"nvml_peak_mib": 8004.0}},
                "collapse-10+ring-scratch": {"error": "render: boom", "render_nvml_peak_mib": 8001.0}}},
            "lego": {"error": "ValueError: x"},
            "ship": {"tets": 3, "render_nvml_peak_mib": 8003.0, "models": {},
                     "error": "the reference's renders: memcap"}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(json.dumps(report))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(guardcal_mem.main([str(path)]), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(guardcal_mem.main([]), 2)
                self.assertEqual(guardcal_mem.main([str(Path(tmp) / "missing.json")]), 2)
        text = out.getvalue()
        got = [json.loads(line) for line in text.splitlines()]
        none = {"model": None, "render_peak_mib": None, "nvml_peak_mib": None, "steps": None, "target_seconds": None,
                "error": None}
        self.assertEqual(got, [
            {**none, "scene": "ficus", "model": "reference", "render_peak_mib": 5012.0},
            {**none, "scene": "ficus", "model": "collapse-10", "render_peak_mib": 4800.0},
            {**none, "scene": "ficus", "model": "collapse-10+distill", "render_peak_mib": 4790.0,
             "nvml_peak_mib": 6123.5, "steps": 40, "target_seconds": 95.5},
            {**none, "scene": "ficus", "model": "collapse-10+ring", "nvml_peak_mib": 8004.0,
             "error": "distill: memcap: over 8000 MiB"},
            {**none, "scene": "ficus", "model": "collapse-10+ring-scratch", "render_peak_mib": 8001.0,
             "error": "render: boom"},
            {**none, "scene": "lego", "error": "ValueError: x"},
            {**none, "scene": "ship", "render_peak_mib": 8003.0, "error": "the reference's renders: memcap"}])
        for number in ("31.2", "0.957", "27.1", "30.7", "0.947", "41.1", "0.0123"):
            self.assertNotIn(number, text)


class CliTest(unittest.TestCase):
    def test_the_cli(self):
        with mock.patch.object(guardcal, "calibrate", return_value={"passed": True, "scenes": {}, "seeds": 1,
                                                                     "models_note": ""}) as cal, \
                mock.patch("fitrun.subreaper"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                rc = guardcal.main(["--scene", "lego:m:o:t", "--candidate", "tet-2-r10=/c", "--levels", "0.1,0.3",
                                    "--distill-seconds", "0", "--seeds", "3", "--caps", "45", "--views", "10",
                                    "--device", "cpu", "--out", f"{tmp}/o.json", "--table", f"{tmp}/o.md"])
                self.assertEqual(rc, 0)
                self.assertTrue(Path(f"{tmp}/o.md").read_text().startswith("# Part 2 guard calibration"))
        scenes, frozen, candidates, levels, distill, seeds, caps, views, runner = cal.call_args.args
        self.assertEqual((scenes, frozen, candidates), ([("lego", Path("m"), Path("o"), Path("t"))], None,
                                                        [("tet-2-r10", Path("/c"))]))
        self.assertEqual((levels, distill, seeds, caps, views, runner.device), ((0.1, 0.3), 0.0, 3, (45.0,), 10, "cpu"))
        self.assertEqual(cal.call_args.kwargs, {"distill_rows": None, "render_rows": None})
        self.assertIn("guardcal: wrote ", err.getvalue())
        with mock.patch.object(guardcal, "calibrate", return_value={"passed": False, "scenes": {}, "seeds": 1,
                                                                     "models_note": ""}) as cal, \
                mock.patch("fitrun.subreaper"), contextlib.redirect_stderr(io.StringIO()):
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(guardcal.main(["--scene", "lego:m:o:t", "--distill-rows", "12", "--render-rows",
                                                "16", "--device", "cpu", "--out", f"{tmp}/o.json", "--table",
                                                f"{tmp}/o.md"]), 1)
        self.assertEqual(cal.call_args.kwargs, {"distill_rows": 12, "render_rows": 16})
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(guardcal.main(["--out", "o", "--table", "t"]), 2)
            self.assertEqual(guardcal.main(["--scene", "a:b:c:d", "--levels", "1.0", "--out", "o", "--table", "t"]), 2)
            self.assertEqual(guardcal.main(["--scene", "a:b:c:d", "--distill-rows", "10", "--out", "o", "--table",
                                            "t"]), 2)  # under SSIM's window
            self.assertEqual(guardcal.main(["--scene", "a:b:c:d", "--render-rows", "0", "--out", "o", "--table",
                                            "t"]), 2)


if __name__ == "__main__":
    unittest.main()
