"""reference/renderqual.py (decision 12's quality gate) and poses.py, with a stub python in place of the
children: preparechild's pipe protocol and renderchild's batch mode, whose frames are a fixed function of the
camera, the candidate's perturbed on cue. No torch, no card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_renderqual.py'
"""

from __future__ import annotations

import contextlib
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
        arrays["aux"] = {{"voxels": np.zeros(8_000_000, np.float32)}}  # a baked grid, past the cap
    print("prepared " + nonce, flush=True)
    artifact.save(arrays, Path(spec["artifact"]))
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


class Fixture(unittest.TestCase):
    """Two scenes frozen, an empty candidate built, and a stub python for the children (test_repeatdiag's too)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        cand = self.base / "cand"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text("")
        self.cand, self.build = cand, self.base / "build"
        self.assertTrue(build.build(cand, self.build)["passed"])
        self.scenes, want = [], {}
        for k, name in enumerate(("lego", "ficus")):
            mesh = tetmesh.build(200, seed=k)
            tetmesh.save(mesh, self.base / f"{name}.npz")
            rng = np.random.default_rng(k)
            T = len(mesh.tets)
            tetloop.save_model(self.base / f"{name}-model.npz", {"density": rng.normal(size=T),
                                                                 "sh": rng.normal(0, 0.3, (T, 4, 3))},
                               {"mesh_sha256": mesh.meta["sha256"]})
            self.scenes.append((name, self.base / f"{name}.npz", self.base / f"{name}-model.npz"))
            want[name] = {"mesh_sha256": mesh.meta["sha256"],
                          "model_sha256": refcommon.file_sha256(self.base / f"{name}-model.npz")}
        self.frozen = self.base / "frozen"
        self.frozen.mkdir()
        (self.frozen / "freeze.json").write_text(json.dumps({"scenes": want, "quality": {
            "psnr_mean_min": 40.0, "psnr_worst_min": 35.0}}))
        self.work = self.base / "work"
        self.work.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def run_check(self, behaviour: str = "", scenes=None, **kw) -> dict:
        stub = self.base / f"stub-{behaviour or 'plain'}.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(reference=str(CAMPAIGN / "reference"),
                                                              behaviour=behaviour))
        stub.chmod(0o755)
        self.calls = []
        report = renderqual.check(self.cand, self.build, self.frozen, scenes or self.scenes, device="cpu",
                                  confine=no_confinement(self.calls), python=str(stub), health=lambda: True,
                                  workdir=self.work, **kw)
        self.assertEqual(list(self.work.iterdir()), [])  # every scene's directory deleted
        json.dumps(report)
        return report


class CheckTest(Fixture):
    def test_a_matching_candidate_passes(self):
        report = self.run_check(quick=True)
        self.assertTrue(report["passed"], report.get("reason"))
        lego = report["scenes"]["lego"]
        self.assertEqual((lego["poses"], lego["psnr"]["mean"], lego["psnr"]["worst"]), (4, 300.0, 300.0))
        self.assertEqual(sorted(lego["psnr"]["classes"]), ["frame", "near", "ring"])
        self.assertEqual((lego["artifact"]["tets"], lego["artifact"]["aux_bytes"], lego["artifact"]["same_mesh"]),
                         (len(tetmesh.load(self.scenes[0][1]).tets), 0, True))
        self.assertIsNotNone(lego["prepare"]["prepare_seconds"])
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

    def test_the_quality_bar(self):
        slightly = self.run_check("slightly", quick=True)
        self.assertTrue(slightly["passed"], slightly.get("reason"))  # about 48 dB everywhere
        self.assertAlmostEqual(slightly["scenes"]["lego"]["psnr"]["mean"], -20 * math.log10(0.004), places=3)
        dark = self.run_check("dark", quick=True)
        self.assertFalse(dark["passed"])
        self.assertIn("psnr mean", dark["reason"])
        # Wrong on the frame class alone: the ring camera cannot be special-cased.
        frame = self.run_check("frame-only")
        self.assertFalse(frame["passed"])
        self.assertIn("(frame)", frame["reason"])
        self.assertEqual(frame["scenes"]["lego"]["psnr"]["classes"]["ring"]["worst"], 300.0)

    def test_wrong_candidates_fail(self):
        cases = {"float64": "dtype float64", "shape": "shape", "mutate": "changed its inputs",
                 "crash": "boom in prepare", "voxel": "artifact: aux holds"}
        for behaviour, want in cases.items():
            with self.subTest(behaviour=behaviour):
                report = self.run_check(behaviour, quick=True)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])
                self.assertNotIn("infrastructure", report)

    def test_a_slow_prepare(self):
        with mock.patch.object(childrun, "PREPARE_SECONDS", 1.0), \
                mock.patch.object(childrun.prepare, "__defaults__", (1.0,)):
            report = self.run_check("slow", scenes=self.scenes[:1], quick=True)
        self.assertFalse(report["passed"])
        self.assertIn("prepare over 1 s", report["reason"])

    def test_refusals(self):
        other = self.base / "other.npz"
        tetmesh.save(tetmesh.build(200, seed=9), other)
        report = self.run_check(scenes=[("lego", other, self.scenes[0][2])], quick=True)
        self.assertIn("not the freeze's lego mesh", report["reason"])
        report = self.run_check(scenes=[("lego", self.scenes[0][1], self.scenes[1][2])], quick=True)
        self.assertIn("not the freeze's lego model", report["reason"])
        self.assertIn("each one the freeze has", self.run_check(scenes=[("chair",) + self.scenes[0][1:]])["reason"])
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
        self.assertEqual(len(cand["poses"]), 2 * fixed + lego["poses"])
        self.assertEqual(cand["poses"][:fixed], cand["poses"][-fixed:])
        self.assertEqual(cand["poses"][fixed:-fixed], ref["poses"])
        # The fixed poses are the scene's in every run, whatever the fresh seed; another scene's are its own.
        again = []
        with mock.patch.object(childrun, "batch", side_effect=lambda python, spec, *a: (again.append(spec),
                                                                                         real(python, spec, *a))[1]):
            self.run_check(quick=True)
        self.assertEqual(again[0]["poses"][:fixed], cand["poses"][:fixed])
        self.assertNotEqual(again[0]["poses"][fixed:-fixed], cand["poses"][fixed:-fixed])
        self.assertNotEqual(logged[2]["poses"][:fixed], cand["poses"][:fixed])

    def test_a_candidate_whose_repeat_differs_fails(self):
        # 40 dB between its two renders: above the quality bar on every fresh pose, under the repeat's floor.
        report = self.run_check("flaky", quick=True)
        self.assertFalse(report["passed"])
        lego = report["scenes"]["lego"]
        self.assertEqual(lego["psnr"]["worst"], 300.0)
        self.assertAlmostEqual(lego["repeat"]["worst"], 40.0, places=3)
        self.assertIn("rendered twice in one child differs, 40.00 dB, under 100", report["reason"])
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
        with mock.patch("fitrun.subreaper") as sub, mock.patch.object(renderqual, "check", return_value={"passed": True}), \
                mock.patch("refcommon.report_to"):
            rc = renderqual.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen",
                                  str(self.frozen), "--scene", f"lego:{self.scenes[0][1]}:{self.scenes[0][2]}"])
        self.assertEqual((rc, sub.call_count), (0, 1))

    def test_the_gate_form_refuses_a_seed(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = renderqual.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen",
                                  str(self.frozen), "--scene", f"lego:{self.scenes[0][1]}:{self.scenes[0][2]}",
                                  "--seed", "1", "--report", str(self.base / "r.json")])
        self.assertEqual(rc, 2)
        self.assertIn("always draws fresh", err.getvalue())


if __name__ == "__main__":
    unittest.main()
