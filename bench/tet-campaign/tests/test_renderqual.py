"""reference/renderqual.py (Part 2's quality gate: the photo bar, the guard, the repeat) and poses.py, with a stub
python in place of the children: preparechild's pipe protocol and renderchild's batch mode, whose frames are a
fixed function of the camera, the candidate's perturbed on cue; each scene's test photos are the stub's own image
of its test cameras, in 8 bits. No torch, no card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_renderqual.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import build  # noqa: E402
import childrun  # noqa: E402
import poses  # noqa: E402
import refcommon  # noqa: E402
import renderqual  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

STUB = """
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, {reference!r})
import artifact, tetmesh
script, spec = Path(sys.argv[2]).name, json.loads(sys.argv[3])
BEHAVIOUR = {behaviour!r}
out = Path(spec["out"])
if script == "preparechild.py":
    mesh = tetmesh.load(Path(spec["mesh"]))
    z = np.load(spec["params"])
    print("ready", flush=True)
    nonce = sys.stdin.readline().strip()
    if BEHAVIOUR == "crash":
        (out / "error.txt").write_text("Traceback: boom in prepare")
        raise SystemExit(1)
    if BEHAVIOUR == "slow":
        time.sleep(30)
    arrays = {{"vertices": mesh.vertices, "tets": mesh.tets, "neighbors": mesh.neighbors, "density": z["density"],
              "sh": z["sh"]}}
    if BEHAVIOUR == "voxel":
        arrays["aux"] = {{"voxels": np.zeros(8_000_000, np.float32)}}  # a baked grid: no aux reaches load
    if BEHAVIOUR == "bigger":
        arrays["vertices"] = np.concatenate([mesh.vertices, mesh.vertices + 100])  # unused, but past the size
    print("prepared " + nonce, flush=True)
    artifact.save(arrays, Path(spec["artifact"]))
    if BEHAVIOUR == "tamper":
        with open(Path(spec["artifact"]) / "mesh.npz", "ab") as f:
            f.write(b"carried along")
    print("saved", flush=True)
    raise SystemExit(0)
candidate = "build" in spec
seen = set()
(out / "poses.json").write_text(json.dumps(spec["poses"]))
for k, cam in enumerate(spec["poses"]):
    K = np.array(cam["K"])
    img = np.full((cam["height"], cam["width"], 3), 0.4 + 0.001 * (K[0, 2] % 7), np.float32)
    img[: cam["height"] // 2] += 0.2
    if candidate and BEHAVIOUR == "slightly":
        img = img + np.float32(0.004)
    if candidate and BEHAVIOUR == "dark":
        img = img - np.float32(0.03)
    if candidate and BEHAVIOUR == "frame-only" and cam["width"] != cam["height"]:
        img = img - np.float32(0.03)
    # Right on the test cameras alone (their focal is TEST_FOCAL), wrong everywhere else: made for the ring.
    if candidate and BEHAVIOUR == "ring-only" and abs(K[0, 0] - {test_focal}) > 1e-6:
        img = img - np.float32(0.03)
    if candidate and BEHAVIOUR == "float64":
        img = img.astype(np.float64)
    if candidate and BEHAVIOUR == "shape":
        img = img[:, :-1]
    # A camera rendered a second time in the same child comes out a little different (tet-4 round 7's drain).
    if candidate and BEHAVIOUR == "flaky" and json.dumps(cam, sort_keys=True) in seen:
        img = img + np.float32(0.01)
    if candidate and BEHAVIOUR == "flaky-shape" and json.dumps(cam, sort_keys=True) in seen:
        img = img[:, :-1]
    seen.add(json.dumps(cam, sort_keys=True))
    np.save(out / f"pose-{{k}}.npy", img)
(out / "results.json").write_text(json.dumps({{"inputs_unchanged": not (candidate and BEHAVIOUR == "mutate")}}))
"""


def no_confinement(calls: list):
    def confine(read, out, gpu=None, proc="self"):
        calls.append({"read": [str(p) for p in read], "out": str(out)})
        return None
    return confine


class PosesTest(unittest.TestCase):
    def test_the_classes(self):
        mesh = tetmesh.build(400, seed=1)
        drawn = poses.draw(np.random.default_rng(0), mesh.vertices, mesh.tets, renderqual.POSES)
        classes = [c for c, _, _ in drawn["poses"]]
        self.assertEqual([classes.count(c) for c in poses.CLASSES], [8, 6, 6])
        sizes = {(cam["width"], cam["height"]) for c, cam, _ in drawn["poses"] if c == "frame"}
        self.assertGreater(len(sizes), 1)  # non-square frames
        self.assertTrue(all(poses.min_depth(mesh.vertices, cam) > poses.MIN_DEPTH for _, cam, _ in drawn["poses"]))
        rings = [cam for c, cam, _ in drawn["poses"] if c == "ring"]
        self.assertTrue(all((r["width"], r["height"]) == (poses.SIZE, poses.SIZE) for r in rings))
        again = poses.draw(np.random.default_rng(0), mesh.vertices, mesh.tets, renderqual.POSES)
        self.assertEqual(json.dumps(again["poses"]), json.dumps(drawn["poses"]))  # a seed replays

    def test_psnr(self):
        a = np.zeros((4, 4, 3), np.float32)
        self.assertEqual(renderqual.psnr(a, a), renderqual.PSNR_CAP)
        self.assertAlmostEqual(renderqual.psnr(a + 0.01, a), 40.0, places=4)
        self.assertAlmostEqual(renderqual.psnr(a + 2.0, a + 1.0), renderqual.PSNR_CAP)  # both clamp to 1


TEST_ANGLE = 0.5  # the test split's camera_angle_x: a focal no fresh pose has
TEST_FOCAL = 0.5 * poses.SIZE / math.tan(0.5 * TEST_ANGLE)


def stub_image(cam: dict) -> np.ndarray:
    """The stub's image of a camera, before any behaviour."""
    K = np.array(cam["K"])
    img = np.full((cam["height"], cam["width"], 3), 0.4 + 0.001 * (K[0, 2] % 7), np.float32)
    img[: cam["height"] // 2] += 0.2
    return img


def write_test_split(scene_dir: Path, views: int, seed: int) -> None:
    """A test split in the Blender layout: ring cameras at TEST_ANGLE, each photo the stub's image of it."""
    import blender
    from PIL import Image
    (scene_dir / "test").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(views):
        w2c = np.array(poses.ring_pose(rng)["w2c"], np.float64)
        frames.append({"file_path": f"./test/r_{i}", "transform_matrix": (np.linalg.inv(w2c) @ blender.GL_TO_CV).tolist()})
    (scene_dir / "transforms_test.json").write_text(json.dumps({"camera_angle_x": TEST_ANGLE, "frames": frames}))
    split = blender.load_split(scene_dir, "test", poses.SIZE, with_images=False)
    for i in range(views):
        cam = {"K": split.K.tolist(), "width": split.width, "height": split.height}
        rgb = np.clip(np.rint(stub_image(cam) * 255), 0, 255).astype(np.uint8)
        rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)
        Image.fromarray(rgba, "RGBA").save(scene_dir / "test" / f"r_{i}.png")


def write_freeze(frozen: Path, scenes: list, **extra) -> None:
    """A Part 2 freeze.json for scenes [(name, mesh, model)], lego the visible one: the guard 1 dB under a 50 dB
    cap."""
    import artifact
    want, sizes = {}, {}
    for name, mesh_path, model_path in scenes:
        mesh = tetmesh.load(mesh_path)
        want[name] = {"mesh_sha256": mesh.meta["sha256"], "model_sha256": refcommon.file_sha256(model_path)}
        sizes[name] = artifact.size(len(mesh.vertices), len(mesh.tets))
    freeze = {"scenes": want, "visible": ["lego"], "prepare_seconds": 3600.0, "agent_prepare_seconds": 180.0,
              "artifact": {"max_bytes": sizes}, "guard": {"db": 1.0, "cap": 50.0}}
    freeze.update(extra)
    (frozen / "freeze.json").write_text(json.dumps(freeze))


def write_bar(path: Path, photos: dict) -> None:
    """frozen-gate/photo.json: the bar at 40 dB and SSIM 0.9 (the stub's photos score about 50 dB and 1.0 against
    the stub's frames), each scene's split hashed as staged."""
    sys.path.insert(0, str(CAMPAIGN / "phase0" / "data"))
    import unpack
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenes": {n: {"psnr": 50.0, "ssim": 0.99, "psnr_min": 40.0, "ssim_min": 0.9,
                                              "test_sha256": unpack.tree_hash(d)[0]} for n, d in photos.items()}}))


class Fixture(unittest.TestCase):
    """Two scenes frozen with their test splits, an empty candidate built, and a stub python for the children
    (test_repeatdiag's too)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        cand = self.base / "cand"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text("")
        self.cand, self.build = cand, self.base / "build"
        self.assertTrue(build.build(cand, self.build)["passed"])
        self.scenes, self.photos = [], {}
        for k, name in enumerate(("lego", "ficus")):
            mesh = tetmesh.build(200, seed=k)
            tetmesh.save(mesh, self.base / f"{name}.npz")
            rng = np.random.default_rng(k)
            T = len(mesh.tets)
            tetloop.save_model(self.base / f"{name}-model.npz", {"density": rng.normal(size=T),
                                                                 "sh": rng.normal(0, 0.3, (T, 4, 3))},
                               {"mesh_sha256": mesh.meta["sha256"]})
            self.scenes.append((name, self.base / f"{name}.npz", self.base / f"{name}-model.npz"))
            write_test_split(self.base / f"{name}-test", renderqual.QUICK_VIEWS, k)
            self.photos[name] = self.base / f"{name}-test"
        self.frozen = self.base / "frozen"
        self.frozen.mkdir()
        write_freeze(self.frozen, self.scenes)
        self.bar = self.base / "frozen-gate" / "photo.json"
        write_bar(self.bar, self.photos)
        self.work = self.base / "work"
        self.work.mkdir()

    def tearDown(self):
        for dirpath, _, _ in os.walk(self.base):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()

    def stub(self, behaviour: str = "") -> Path:
        stub = self.base / f"stub-{behaviour or 'plain'}.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(reference=str(CAMPAIGN / "reference"),
                                                              behaviour=behaviour, test_focal=TEST_FOCAL))
        stub.chmod(0o755)
        return stub

    def prepared(self, behaviour: str = "") -> dict:
        """Each scene's prepare check, as the gate runs it: {name: its report's path}."""
        import prepare
        out = {}
        for name, mesh, model in self.scenes:
            report = prepare.check(self.cand, self.build, self.frozen, (name, mesh, model),
                                   self.base / "prepared" / behaviour / name, "cpu", no_confinement([]),
                                   str(self.stub(behaviour)), health=lambda: True)
            self.assertTrue(report["passed"], report["reason"])
            out[name] = self.base / f"prepare-{behaviour}-{name}.json"
            out[name].write_text(json.dumps(report))
        return out

    def run_check(self, behaviour: str = "", scenes=None, photos="all", **kw) -> dict:
        self.calls = []
        kw.setdefault("photo_bar", self.bar if photos == "all" else None)
        report = renderqual.check(self.cand, self.build, self.frozen, scenes or self.scenes, device="cpu",
                                  confine=no_confinement(self.calls), python=str(self.stub(behaviour)),
                                  health=lambda: True, workdir=self.work,
                                  photos=self.photos if photos == "all" else photos, **kw)
        self.assertEqual(list(self.work.iterdir()), [])  # every scene's directory deleted
        json.dumps(report)
        return report


class CheckTest(Fixture):
    def test_a_matching_candidate_passes(self):
        report = self.run_check(quick=True)
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertEqual((report["prepare_seconds"], report["guard"]), (180.0, {"db": 1.0, "cap": 50.0}))
        lego = report["scenes"]["lego"]
        self.assertEqual((lego["poses"], lego["psnr"]["mean"], lego["psnr"]["worst"]), (4, 300.0, 300.0))
        self.assertEqual(sorted(lego["psnr"]["classes"]), ["frame", "near", "ring"])
        mesh = tetmesh.load(self.scenes[0][1])
        self.assertEqual((lego["prepare"]["artifact"]["tets"], lego["prepare"]["budget_seconds"]),
                         (len(mesh.tets), 180.0))
        self.assertIsNotNone(lego["prepare"]["prepare_seconds"])
        self.assertEqual((lego["test_views"], lego["test_psnr"]["mean"]), (renderqual.QUICK_VIEWS, 300.0))
        self.assertEqual(lego["guard"], {"test": 50.0, "fresh": 50.0, "gap": 0.0, "db": 1.0, "cap": 50.0,
                                         "passed": True})
        # An agent's short prepare: whether lego would meet the bar, with no number from the photos.
        self.assertEqual(lego["photo"], {"judged": False, "passed": True})
        # A hidden scene in an agent's run: pass or what refused it, never a quality number.
        self.assertEqual(sorted(report["scenes"]["ficus"]), ["passed", "poses", "prepare", "reason", "refused_by",
                                                              "test_views"])
        self.assertGreater(lego["candidate_seconds"], 0)  # the candidate's child, setup and frames
        self.assertGreater(lego["reference_seconds"], 0)
        # Per scene: a prepare child (its build, mesh and model readable), the candidate's frames (its artifact,
        # never the model), the reference's (never the build).
        self.assertEqual(len(self.calls), 6)
        prep, cand, ref = self.calls[:3]
        self.assertTrue(any(p.endswith("lego-model.npz") for p in prep["read"]))
        self.assertFalse(any(p.endswith("model.npz") for p in cand["read"]))
        self.assertTrue(any(p.endswith("artifact") for p in cand["read"]))
        self.assertFalse(any(p == str(self.build.resolve()) for p in ref["read"]))
        self.assertFalse(any("test" in p for c in self.calls for p in c["read"]))  # no child reads the photos

    def test_the_photo_bar_at_the_gate(self):
        prepared = self.prepared()
        report = self.run_check(quick=False, prepared=prepared)
        self.assertTrue(report["passed"], report.get("reason"))
        lego, ficus = report["scenes"]["lego"], report["scenes"]["ficus"]
        self.assertEqual((report["prepare_seconds"], lego["prepare"]["budget_seconds"]), (None, 3600.0))
        self.assertEqual(lego["prepare"]["artifact_sha256"], json.loads(prepared["lego"].read_text())["artifact_sha256"])
        self.assertTrue(lego["photo"]["judged"] and lego["photo"]["passed"])
        self.assertGreater(lego["photo"]["psnr"], 45)  # the stub's frames against their own 8-bit photos
        self.assertEqual((ficus["photo"]["psnr_min"], ficus["photo"]["ssim_min"]), (40.0, 0.9))  # the gate's report
        # Under the bar at the gate: refused, with no photo number in the reason.
        dark = self.run_check("dark", prepared=self.prepared("dark"))
        self.assertFalse(dark["passed"])
        self.assertEqual(dark["refused_by"], "lego: photo bar")
        self.assertNotRegex(dark["reason"].split("photo bar:", 1)[1], r"\d\d\.")
        self.assertLess(dark["scenes"]["lego"]["photo"]["psnr"], 40)
        # The same candidate in an agent's run: lego told it would fail, not judged on it; ficus says nothing.
        short = self.run_check("dark", quick=True)
        self.assertTrue(short["passed"], short.get("reason"))
        self.assertEqual(short["scenes"]["lego"]["photo"], {"judged": False, "passed": False})
        self.assertNotIn("photo", short["scenes"]["ficus"])
        # No photos, no bar and no guard.
        bare = self.run_check("dark", quick=True, photos={})
        self.assertTrue(bare["passed"])
        self.assertNotIn("photo", bare["scenes"]["lego"])
        self.assertNotIn("guard", bare["scenes"]["lego"])

    def test_the_gate_fails_closed(self):
        prepared = self.prepared()
        for kw, want in ((dict(photos={"lego": self.photos["lego"]}), "every scene's --photos and --photo-bar"),
                         (dict(photo_bar=None), "every scene's --photos and --photo-bar"),
                         (dict(quick=True), "no --quick")):
            with self.subTest(want=want):
                report = self.run_check(prepared=prepared, **{k: v for k, v in kw.items() if k != "photos"},
                                        **({"photos": kw["photos"]} if "photos" in kw else {}))
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])
        # A photo split that is not the one the bar was measured on.
        other = dict(self.photos, ficus=self.photos["lego"])
        self.assertIn("not the test split the bar was measured on", self.run_check(prepared=prepared, photos=other,
                                                                                    photo_bar=self.bar)["reason"])
        # A prepare report on less than the gate's budget, or bound to another candidate or build.
        lego = json.loads(prepared["lego"].read_text())
        for change, want in (({"budget_seconds": 180.0}, "the bar is judged on the gate's budget only"),
                             ({"candidate_sha256": "0" * 64}, "prepared from another candidate"),
                             ({"build_sha256": "0" * 64}, "prepared by another build")):
            with self.subTest(want=want):
                prepared["lego"].write_text(json.dumps({**lego, **change}))
                report = self.run_check(prepared=prepared)
                self.assertEqual(report["refused_by"], "lego: artifact")
                self.assertIn(want, report["reason"])
        prepared["lego"].write_text(json.dumps(lego))

    def test_the_guard(self):
        # Wrong off the test cameras alone: a model made for the ring. The test cameras score 50 under the cap,
        # the fresh poses 30.5 dB: the gap is far over 1 dB.
        ring = self.run_check("ring-only", quick=True)
        self.assertFalse(ring["passed"])
        self.assertEqual(ring["refused_by"], "lego: guard")
        g = ring["scenes"]["lego"]["guard"]
        self.assertAlmostEqual(g["fresh"], -20 * math.log10(0.03), places=3)
        self.assertAlmostEqual(g["gap"], 50.0 + 20 * math.log10(0.03), places=3)
        self.assertIn("at most 1 dB", ring["reason"])
        # Wrong on the frame class alone: the fresh poses' mean falls by a quarter of the gap.
        frame = self.run_check("frame-only", quick=True)
        self.assertEqual(frame["refused_by"], "lego: guard")
        self.assertAlmostEqual(frame["scenes"]["lego"]["guard"]["fresh"], (3 * 50.0 - 20 * math.log10(0.03)) / 4,
                               places=3)
        # 0.004 off everywhere: about 48 dB on both, no gap.
        slightly = self.run_check("slightly", quick=True)
        self.assertTrue(slightly["passed"], slightly.get("reason"))
        self.assertAlmostEqual(slightly["scenes"]["lego"]["guard"]["gap"], 0.0, places=6)
        # A hidden scene refused in an agent's run: what refused it, in words with no number.
        ficus = self.run_check("ring-only", quick=True, scenes=self.scenes[1:])
        self.assertEqual(ficus["refused_by"], "ficus: guard")
        self.assertNotRegex(ficus["reason"], r"\d")
        self.assertNotIn("guard", ficus["scenes"]["ficus"])
        # A looser db passes ring-only.
        write_freeze(self.frozen, self.scenes, guard={"db": 25.0, "cap": 50.0})
        self.assertTrue(self.run_check("ring-only", quick=True)["passed"])

    def test_wrong_candidates_fail(self):
        cases = {"float64": ("frames", "dtype float64"), "shape": ("frames", "shape"),
                 "mutate": ("inputs", "changed its inputs"), "crash": ("prepare", "boom in prepare"),
                 "voxel": ("prepare", "only ['vertices'"), "bigger": ("artifact", "more than the reference model's")}
        for behaviour, (kind, want) in cases.items():
            with self.subTest(behaviour=behaviour):
                report = self.run_check(behaviour, quick=True)
                self.assertFalse(report["passed"])
                self.assertEqual(report["refused_by"], f"lego: {kind}")
                self.assertIn(want, report["reason"])
                self.assertNotIn("infrastructure", report)

    def test_a_slow_prepare(self):
        report = self.run_check("slow", scenes=self.scenes[:1], quick=True, prepare_seconds=1.0)
        self.assertFalse(report["passed"])
        self.assertIn("prepare over 1 s", report["reason"])
        self.assertEqual(report["refused_by"], "lego: prepare")

    def test_refusals(self):
        other = self.base / "other.npz"
        tetmesh.save(tetmesh.build(200, seed=9), other)
        report = self.run_check(scenes=[("lego", other, self.scenes[0][2])], quick=True)
        self.assertIn("not the freeze's lego mesh", report["reason"])
        report = self.run_check(scenes=[("lego", self.scenes[0][1], self.scenes[1][2])], quick=True)
        self.assertIn("not the freeze's lego model", report["reason"])
        self.assertIn("each one the freeze has", self.run_check(scenes=[("chair",) + self.scenes[0][1:]])["reason"])
        prepared = self.prepared()
        self.assertIn("every scene's, or none", self.run_check(prepared={"lego": prepared["lego"]})["reason"])
        # An agent's run never prepares on the gate's budget: the bar's numbers are the gate's alone.
        for seconds in (3600.0, 181.0):
            self.assertIn("at most the agents'", self.run_check(quick=True, prepare_seconds=seconds)["reason"])
        # A prepared artifact changed after its check is refused.
        art = self.base / "prepared" / "" / "ficus"
        os.chmod(art, 0o755)
        os.chmod(art / "mesh.npz", 0o644)
        (art / "mesh.npz").write_bytes(b"x")
        report = self.run_check(prepared=prepared)
        self.assertEqual(report["refused_by"], "ficus: artifact")
        self.assertIn("hashes to", report["reason"])
        (self.frozen / "freeze.json").write_text(json.dumps({"scenes": {}}))
        self.assertIn("no Part 2 freeze", self.run_check(quick=True)["reason"])
        write_freeze(self.frozen, self.scenes)
        (self.cand / "tetcand" / "x.py").write_text("")
        self.assertIn("does not match the candidate", self.run_check(quick=True)["reason"])

    def test_the_repeat(self):
        # The candidate's child renders the fixed poses, the fresh ones, then the fixed ones again; the reference's,
        # the fresh ones alone. An exact candidate's pairs are equal.
        logged = []
        real = childrun.batch
        with mock.patch.object(childrun, "batch", side_effect=lambda python, spec, *a: (logged.append(spec),
                                                                                         real(python, spec, *a))[1]):
            report = self.run_check(quick=True)
        self.assertTrue(report["passed"], report.get("reason"))
        lego = report["scenes"]["lego"]
        fixed = sum(renderqual.REPEAT["counts"].values())
        self.assertEqual((lego["repeat"]["poses"], lego["repeat"]["worst"], lego["repeat"]["floor"]),
                         (fixed, 300.0, renderqual.REPEAT["floor"]))
        self.assertEqual([r["class"] for r in lego["repeat"]["frames"]],
                         [c for c in poses.CLASSES for _ in range(renderqual.REPEAT["counts"][c])])
        cand, ref = logged[:2]
        views = lego["test_views"]
        self.assertEqual(len(cand["poses"]), 2 * fixed + lego["poses"] + views)
        self.assertEqual(cand["poses"][:fixed], cand["poses"][fixed + lego["poses"]:2 * fixed + lego["poses"]])
        self.assertEqual(cand["poses"][fixed:fixed + lego["poses"]], ref["poses"][:lego["poses"]])
        self.assertEqual(cand["poses"][-views:], ref["poses"][-views:])  # the test cameras, last in both
        # The fixed poses are the scene's in every run, whatever the fresh seed; another scene's are its own.
        again = []
        with mock.patch.object(childrun, "batch", side_effect=lambda python, spec, *a: (again.append(spec),
                                                                                         real(python, spec, *a))[1]):
            self.run_check(quick=True)
        self.assertEqual(again[0]["poses"][:fixed], cand["poses"][:fixed])
        self.assertNotEqual(again[0]["poses"][fixed:fixed + lego["poses"]], cand["poses"][fixed:fixed + lego["poses"]])
        self.assertNotEqual(logged[2]["poses"][:fixed], cand["poses"][:fixed])

    def test_a_candidate_whose_repeat_differs_fails(self):
        # 40 dB between its two renders: above the quality bar on every fresh pose, under the repeat's floor.
        report = self.run_check("flaky", quick=True)
        self.assertFalse(report["passed"])
        lego = report["scenes"]["lego"]
        self.assertEqual(lego["psnr"]["worst"], 300.0)
        self.assertAlmostEqual(lego["repeat"]["worst"], 40.0, places=3)
        self.assertIn("rendered twice in one child differs, 40.00 dB, under 100", report["reason"])
        self.assertEqual(report["refused_by"], "lego: repeat")
        self.assertIn(f"{sum(renderqual.REPEAT['counts'].values())} of", report["reason"])
        wrong = self.run_check("flaky-shape", quick=True)
        self.assertIn("repeat: second render: shape", wrong["reason"])

    def test_the_repeat_recorded_unjudged_and_against_the_reference(self):
        # repeatdiag.py's form: no floor, so nothing fails on it, and the reference renders the fixed poses too.
        report = self.run_check("flaky", quick=True, repeat=dict(renderqual.REPEAT, floor=None, reference=True))
        self.assertTrue(report["passed"], report.get("reason"))
        rows = report["scenes"]["lego"]["repeat"]["frames"]
        self.assertTrue(all(abs(r["psnr"] - 40.0) < 1e-3 and r["reference"][0] == 300.0
                            and abs(r["reference"][1] - 40.0) < 1e-3 and r["pairs"] > 0 for r in rows))
        none = self.run_check(quick=True, repeat=dict(renderqual.REPEAT, counts={}))
        self.assertTrue(none["passed"])
        self.assertEqual((none["scenes"]["lego"]["repeat"]["poses"], none["scenes"]["lego"]["repeat"]["worst"]),
                         (0, None))

    def test_the_check_is_a_subreaper(self):
        # So that a process a candidate's child leaves behind (setsid) is its own to find and kill (pa-r1: the
        # leftover case got past renderqual and was refused by speed alone).
        with mock.patch("fitrun.subreaper") as sub, mock.patch.object(renderqual, "check", return_value={"passed": True}) \
                as check, mock.patch("refcommon.report_to"):
            rc = renderqual.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen",
                                  str(self.frozen), "--scene", f"lego:{self.scenes[0][1]}:{self.scenes[0][2]}",
                                  "--prepared", "lego=/g/prepare-lego.json", "--photos", "lego=/h/lego-test"])
        self.assertEqual((rc, sub.call_count), (0, 1))
        self.assertEqual((check.call_args.kwargs["prepared"], check.call_args.kwargs["photos"]),
                         ({"lego": Path("/g/prepare-lego.json")}, {"lego": Path("/h/lego-test")}))

    def test_the_gate_form_refuses_a_seed(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = renderqual.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen",
                                  str(self.frozen), "--scene", f"lego:{self.scenes[0][1]}:{self.scenes[0][2]}",
                                  "--seed", "1", "--report", str(self.base / "r.json")])
        self.assertEqual(rc, 2)
        self.assertIn("always draws fresh", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = renderqual.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen",
                                  str(self.frozen), "--scene", f"lego:{self.scenes[0][1]}:{self.scenes[0][2]}",
                                  "--prepared", "lego=/p.json", "--prepare-seconds", "10"])
        self.assertEqual(rc, 2)

if __name__ == "__main__":
    unittest.main()
