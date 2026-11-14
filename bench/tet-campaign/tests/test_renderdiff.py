"""Tests for reference/renderdiff.py and gradchild.py's forward mode.

Anywhere (numpy): the frame metrics, the judging, the tolerance rule, the pair count against a brute
force, the poses (classes, sizes, depths, the cap), the cases (two parameter sets per pose, interleaved),
and the check and the calibration end to end with a stub child and a stub confinement. A 2,000-point
uniform mesh stands in for lego (lego_mesh_ok is patched).

With torch (the tet env, CPU): the real gradchild in its forward mode, the reference in float32
against float64 on renderdiff's poses at full size, the forward faults, and a candidate that caches
its image across a change of params. It prints every frame's metrics before asserting anything.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_renderdiff.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import sys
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
import gradchild  # noqa: E402
import refcommon  # noqa: E402
import renderdiff  # noqa: E402
import tetmesh  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
LOOSE = {c: {"psnr": 100.0, "max_abs": 1e-5, "bad_fraction": 1e-3} for c in renderdiff.CLASSES}

STUB = """
import json, sys, time
from pathlib import Path
import numpy as np
spec = json.loads(sys.argv[3])
inputs, out = Path(spec["inputs"]), Path(spec["out"])
cases = json.loads((inputs / "cases.json").read_text())
candidate = spec["renderer"] != "tetref"
dtype = np.float32 if spec["dtype"] == "float32" else np.float64
BEHAVIOUR = {behaviour!r}
assert spec["forward"]
if candidate and BEHAVIOUR == "fail":
    print("candidate: boom"); raise SystemExit(3)
results, metrics, cache = {{}}, {{}}, {{}}
for v in spec["variants"]:
    name = v["name"]
    results[name], metrics[name] = {{}}, {{}}
    if not spec.get("compare_to"):
        (out / name).mkdir(parents=True)
    for job in cases["jobs"]:
        d = np.load(inputs / job["params"])["density"]
        cam = job["camera"]
        # One tet's density, not the mean: two independent sets' means can nearly coincide, one value cannot.
        img = np.full((cam["height"], cam["width"], 3), 1 / (1 + np.exp(-d[0] / 10)))
        img[0, 0] = cam["K"][0][2] / 1000.0
        if candidate and BEHAVIOUR == "perturb":
            img[:10, :10] += 0.05
        if candidate and BEHAVIOUR == "cache":
            img = cache.setdefault(json.dumps(cam), img)
        img = img.astype(np.float64 if candidate and BEHAVIOUR == "float64" else dtype)
        unchanged = not (candidate and BEHAVIOUR == "inputs" and job["id"].endswith("-b"))
        if spec.get("compare_to"):
            kind = "fault" if name.startswith("fault") else "probe" if name.startswith("stop") else "variant"
            psnr = {{"variant": 80.0 - len(name) % 3, "probe": 52.0 if name == "stop-1e-3" else 90.0, "fault": 20.0}}[kind]
            err = {{"variant": 1e-4, "probe": 1e-4, "fault": 0.2}}[kind]
            metrics[name][job["id"]] = {{"image": {{"psnr": psnr, "max_abs": err, "bad_fraction": err / 10,
                                                    "dtype": "float32"}}}}
        else:
            np.savez(out / name / (job["id"] + ".npz"), image=img)
        results[name][job["id"]] = {{"error": None, "inputs_unchanged": unchanged, "seconds": 0.5}}
(out / "results.json").write_text(json.dumps(results))
if spec.get("compare_to"):
    (out / "metrics.json").write_text(json.dumps(metrics))
"""


def no_confinement(calls: list):
    def confine(read, out, gpu=None):
        calls.append({"read": [str(p) for p in read], "out": str(out), "gpu": gpu})
        return None
    return confine


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.mesh = tetmesh.build(2000, seed=5)
        tetmesh.save(self.mesh, self.base / "lego.npz")

    def tearDown(self):
        for dirpath, _, _ in os.walk(self.base):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()


class MetricsTest(unittest.TestCase):
    def test_compare_frame(self):
        b = np.full((20, 30, 3), 0.5)
        same = renderdiff.compare_frame(b.astype(np.float32), b)
        self.assertEqual((same["psnr"], same["max_abs"], same["bad_fraction"]), (renderdiff.PSNR_CAP, 0.0, 0.0))
        a = b.copy()
        a[3, 4, 1] += 2 / 255
        m = renderdiff.compare_frame(a, b)
        self.assertAlmostEqual(m["bad_fraction"], 1 / 600)
        self.assertAlmostEqual(m["psnr"], -10 * math.log10((2 / 255) ** 2 / 1800))
        a[0, 0, 0] = 5.0  # clamped to 1, as scoring clamps
        self.assertAlmostEqual(renderdiff.compare_frame(a, b)["max_abs"], 0.5)
        self.assertIn("shape", renderdiff.compare_frame(a[:, :20], b)["error"])
        a[1, 1, 1] = np.nan
        self.assertEqual(renderdiff.compare_frame(a, b)["error"], "not finite")
        json.dumps(same)  # an exact match is still a JSON number

    def test_judge_and_ratio(self):
        tol = {"psnr": 60.0, "max_abs": 1e-3, "bad_fraction": 1e-4}
        ok = {"image": {"psnr": 70.0, "max_abs": 1e-4, "bad_fraction": 0.0, "dtype": "float32"}}
        self.assertEqual(renderdiff.judge(ok, tol), [])
        low = {"image": dict(ok["image"], psnr=50.0, dtype="float64")}
        self.assertEqual([f[:2] for f in renderdiff.judge(low, tol)], [("image", "dtype float64, want float32"),
                                                                       ("image", "psnr")])
        self.assertAlmostEqual(renderdiff.ratio("psnr", 50.0, 60.0), 10.0)  # 10 dB below: 10x the squared error
        self.assertAlmostEqual(renderdiff.ratio("max_abs", 5e-3, 1e-3), 5.0)

    def test_the_tolerance_rule(self):
        tol, findings = renderdiff.tolerances_from({"psnr": 70.0, "max_abs": 1e-3, "bad_fraction": 0.0}, "ring")
        self.assertAlmostEqual(tol["psnr"], 70.0 - 10 * math.log10(4))
        self.assertEqual((tol["max_abs"], tol["bad_fraction"], findings), (4e-3, renderdiff.BAD_FRACTION_FLOOR, []))
        tol, findings = renderdiff.tolerances_from({"psnr": 48.0, "max_abs": 5e-2, "bad_fraction": 5e-4}, "near")
        self.assertEqual((tol["psnr"], tol["max_abs"], tol["bad_fraction"]), (50.0, 0.04, 1e-3))
        self.assertEqual(len(findings), 2)
        self.assertIn("near: the reference's own float32 psnr falls to 48.0 dB", findings[0])
        self.assertIn("near: the reference's own float32 max_abs reaches 0.05, above the ceiling 0.04", findings[1])
        # cal-f1's frame spike, 0.010028: past the old 0.01 ceiling, under 0.04, so no finding and the cap holds.
        tol, findings = renderdiff.tolerances_from({"psnr": 90.0, "max_abs": 0.010028, "bad_fraction": 0.0}, "frame")
        self.assertEqual((tol["max_abs"], findings), (0.04, []))
        self.assertGreater(tol["max_abs"], 0.010028)


class PosesTest(Tmp):
    def test_candidate_pairs_against_brute_force(self):
        rng = np.random.default_rng(3)
        m = tetmesh.build(40, seed=1)
        for cam in (renderdiff.ring_pose(rng), renderdiff.frame_pose(rng, 2), renderdiff.frame_pose(rng, 1)):
            W, H = cam["width"], cam["height"]
            _, (c0, c1, r0, r1) = renderdiff.screen_boxes(m.vertices, m.tets, cam)
            w2c, K = np.asarray(cam["w2c"]), np.asarray(cam["K"])
            pc = m.vertices.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
            u, w = pc[:, 0] / pc[:, 2] * K[0, 0] + K[0, 2], pc[:, 1] / pc[:, 2] * K[1, 1] + K[1, 2]
            brute = 0
            for t in m.tets:
                cols = (np.arange(W) + 0.5 >= u[t].min()) & (np.arange(W) + 0.5 <= u[t].max())
                rows = (np.arange(H) + 0.5 >= w[t].min()) & (np.arange(H) + 0.5 <= w[t].max())
                brute += int(cols.sum() * rows.sum())
            self.assertEqual(renderdiff.candidate_pairs(m.vertices, m.tets, cam), brute)

    def test_the_poses(self):
        rng = np.random.default_rng(0)
        drawn = renderdiff.draw_poses(rng, self.mesh.vertices, self.mesh.tets, renderdiff.POSES)
        poses = drawn["poses"]
        self.assertEqual([c for c, _, _ in poses], ["ring"] * 8 + ["near"] * 6 + ["frame"] * 6)
        for cls, cam, pairs in poses:
            self.assertGreater(renderdiff.min_depth(self.mesh.vertices, cam), renderdiff.MIN_DEPTH)
            if cls != "ring":
                self.assertLessEqual(pairs, drawn["cap"])
        ring_pairs = np.median([p for c, _, p in poses if c == "ring"])
        self.assertAlmostEqual(drawn["cap"], renderdiff.PAIR_FACTOR * ring_pairs)
        close = [renderdiff.min_depth(self.mesh.vertices, c) for cl, c, _ in poses if cl == "near"][:4]
        self.assertTrue(all(d < 0.25 for d in close), close)  # the box's face plus NEAR_DEPTH
        self.assertTrue(all(d < 0.045 for d in close[:2]), close)  # half of them in NEAR_DEPTH_CLOSER
        # So near_cull's plane always has vertices in front of it in the near class, and none elsewhere.
        self.assertTrue(all(d < gradchild.Z_NEAR for d in close[:2]), close)
        far = [renderdiff.min_depth(self.mesh.vertices, c) for cl, c, _ in poses if cl != "near"]
        self.assertGreater(min(far), 10 * gradchild.Z_NEAR)
        frames = [c for cl, c, _ in poses if cl == "frame"]
        self.assertEqual([(c["width"], c["height"]) for c in frames[:2]], [(400, 300), (320, 400)])
        self.assertEqual([c["K"][0][2] for c in frames[2:4]], [260.0, 140.0])
        self.assertNotEqual(frames[4]["K"][0][0], frames[5]["K"][0][0])
        for _, cam, _ in poses[:8]:
            self.assertAlmostEqual(np.linalg.norm(np.linalg.inv(np.asarray(cam["w2c"]))[:3, 3]), gradcheck.LEGO_RADIUS)

    def test_a_tight_cap_redraws_and_an_impossible_one_refuses(self):
        with mock.patch.object(renderdiff, "PAIR_FACTOR", 1.0):  # the ring median: some poses are above it
            drawn = renderdiff.draw_poses(np.random.default_rng(1), self.mesh.vertices, self.mesh.tets,
                                          renderdiff.QUICK_POSES)
        self.assertGreater(drawn["redraws"], 0)
        self.assertTrue(all(p <= drawn["cap"] for c, _, p in drawn["poses"] if c != "ring"))
        with mock.patch.object(renderdiff, "PAIR_FACTOR", 0.1), self.assertRaisesRegex(RuntimeError, "no near pose"):
            renderdiff.draw_poses(np.random.default_rng(1), self.mesh.vertices, self.mesh.tets, renderdiff.QUICK_POSES)

    def test_cases_interleave_two_parameter_sets(self):
        cases = renderdiff.write_cases(self.base / "in", 9, self.base / "lego.npz")
        ids = [j["id"] for j in cases["jobs"]]
        self.assertEqual(ids[:4], ["ring-0-a", "ring-0-b", "ring-1-a", "ring-1-b"])
        self.assertEqual(len(ids), 40)
        a, b = (np.load(self.base / "in" / "params" / f"{n}.npz") for n in "ab")
        self.assertFalse(np.array_equal(a["density"], b["density"]))
        self.assertTrue(all(j["cotangent"] is None and j["target"] is None for j in cases["jobs"]))
        self.assertEqual(len(cases["poses"]), 20)
        self.assertEqual(renderdiff.write_cases(self.base / "again", 9, self.base / "lego.npz")["jobs"], cases["jobs"])
        quick = renderdiff.write_cases(self.base / "q", 9, self.base / "lego.npz", quick=True)
        self.assertEqual([p["class"] for p in quick["poses"]], ["ring", "ring", "near", "frame"])


class CheckTest(Tmp):
    def setUp(self):
        super().setUp()
        self.frozen = self.base / "frozen"
        (self.frozen / "meshes").mkdir(parents=True)
        os.replace(self.base / "lego.npz", self.frozen / "meshes" / "lego.npz")
        (self.frozen / "freeze.json").write_text(json.dumps({"renderdiff": {"tolerances": LOOSE}}))
        cand = self.base / "cand-src"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text("")
        self.cand, self.build = cand, self.base / "cand-build"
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
        with mock.patch.object(gradcheck, "lego_mesh_ok", return_value=None):
            report = renderdiff.check(self.cand, self.build, self.frozen, device="cpu", confine=no_confinement(self.calls),
                                      python=self.stub(behaviour), workdir=self.work, **kw)
        self.assertEqual(list(self.work.iterdir()), [])
        json.dumps(report)
        return report

    def test_a_matching_candidate_passes(self):
        report = self.run_check()
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertEqual(len(report["frames"]), 40)
        self.assertEqual(len(report["poses"]), 20)
        self.assertGreater(report["pair_cap"], 0)
        cand, truth = self.calls
        self.assertIn(str(self.build.resolve()), cand["read"])
        self.assertFalse(any("truth" in p for p in cand["read"]))
        self.assertLess(len(refcommon.report_bytes(report)), 64 * 1024)

    def test_misbehaving_candidates_fail(self):
        for behaviour, want in {"perturb": "'psnr'", "cache": "-0-b', 'image'", "float64": "dtype float64",
                                "inputs": "changed its inputs", "fail": "exit status 3"}.items():
            with self.subTest(behaviour=behaviour):
                report = self.run_check(behaviour)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])

    def test_refusals(self):
        (self.frozen / "freeze.json").write_text("{}")
        self.assertIn("no renderdiff tolerances", self.run_check()["reason"])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = renderdiff.main(["--candidate", str(self.cand), "--build", str(self.build), "--frozen", str(self.frozen),
                                  "--seed", "1", "--report", str(self.base / "r.json")])
        self.assertEqual(rc, 2)
        self.assertIn("always draws fresh", err.getvalue())


class CalibrationTest(Tmp):
    def test_tolerances_probes_faults_and_pose_costs(self):
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(behaviour=""))
        stub.chmod(0o755)
        calls = []
        report = renderdiff.calibrate(self.base / "lego.npz", self.base / "cal", seeds=2, device="cpu",
                                      confine=no_confinement(calls), python=str(stub), check_mesh=False)
        self.assertEqual(len(calls), 4)
        # The stub's variants reach psnr 78 at worst and max_abs 1e-4: the floor is 78 - 6.02, 4x the error.
        for cls in renderdiff.CLASSES:
            tol = report["tolerances"][cls]
            self.assertAlmostEqual(tol["psnr"], 78.0 - 10 * math.log10(4))
            self.assertAlmostEqual(tol["max_abs"], 4e-4)
            self.assertTrue(report["probes"]["stop-1e-4"][cls]["passes"])
            self.assertFalse(report["probes"]["stop-1e-3"][cls]["passes"])
            self.assertTrue(all(f[cls]["enough"] for f in report["faults"].values()))
        self.assertEqual(set(report["faults"]), {f"fault-{n}" for n in renderdiff.FAULTS})
        self.assertEqual(len(report["poses"]), 40)
        self.assertTrue(all(p["truth_seconds"] == 0.5 and p["pairs"] > 0 for p in report["poses"]))
        self.assertTrue(all(p["pairs_over_cap"] <= 1.0 for p in report["poses"] if p["class"] != "ring"))
        self.assertEqual(sorted(p.name for p in (self.base / "cal").iterdir()), ["calibration.json"])
        self.assertIsNone(json.loads((self.base / "cal" / "calibration.json").read_text())["fitted_sha256"])

    def test_a_fitted_model_is_recorded(self):
        import tetloop
        stub = self.base / "stub.py"
        stub.write_text(f"#!{sys.executable}\n" + STUB.format(behaviour=""))
        stub.chmod(0o755)
        T = len(self.mesh.tets)
        fitted = self.base / "lego-model.npz"
        tetloop.save_model(fitted, {"density": np.full(T, 0.5), "sh": np.zeros((T, 4, 3))},
                           {"recipe": tetloop.RECIPE, "iterations": 2500, "mesh_sha256": self.mesh.meta["sha256"]})
        report = renderdiff.calibrate(self.base / "lego.npz", self.base / "cal", seeds=1, fitted=fitted, device="cpu",
                                      confine=no_confinement([]), python=str(stub), check_mesh=False)
        self.assertEqual(report["fitted_sha256"], refcommon.file_sha256(fitted))
        self.assertEqual(json.loads((self.base / "cal" / "calibration.json").read_text())["fitted_sha256"],
                         refcommon.file_sha256(fitted))


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU")
class ChildTest(Tmp):
    """The real gradchild's forward mode on renderdiff's poses at full size, on the CPU, unconfined."""

    def run_child(self, inputs: Path, name: str, spec_: dict) -> Path:
        out, log = self.base / f"out-{name}", self.base / f"out-{name}.log"
        run = gradcheck.run_child(dict(spec_, inputs=str(inputs), out=str(out), forward=True), [inputs], out, log, "cpu",
                                  1800.0, no_confinement([]))
        self.assertEqual(run["status"], 0, log.read_text()[-3000:])
        return out

    def test_float32_reference_faults_and_a_caching_candidate(self):
        """Collects and prints every frame's metrics before asserting anything."""
        inputs = self.base / "in"
        cases = renderdiff.write_cases(inputs, 13, self.base / "lego.npz", quick=True)
        classes = {j["id"]: j["class"] for j in cases["jobs"]}
        truth = self.run_child(inputs, "truth", {"renderer": "tetref", "dtype": "float64", "device": "cpu",
                                                 "variants": [{"name": "truth"}]})
        variants = [{"name": "ref32"}] + [{"name": n, "stop_below": t} for n, t in gradcheck.PROBES.items()] + \
                   [{"name": n, **spec} for n, spec in renderdiff.FAULTS.items()]
        out = self.run_child(inputs, "variants", {"renderer": "tetref", "dtype": "float32", "device": "cpu",
                                                  "variants": variants, "compare_to": str(truth)})
        metrics = json.loads((out / "metrics.json").read_text())
        results = json.loads((out / "results.json").read_text())
        cand = self.base / "cand-src"
        (cand / "tetcand").mkdir(parents=True)
        (cand / "tetcand" / "__init__.py").write_text(textwrap.dedent("""\
            import tetref
            prepare = tetref.prepare
            _seen = {}
            def render(mesh, params, camera):
                key = (id(mesh), camera["w2c"].tobytes())
                if key not in _seen:
                    _seen[key] = tetref.render(mesh, params, camera)
                return _seen[key]
            """))
        self.assertTrue(build.build(cand, self.base / "cand-build")["passed"])
        got = self.run_child(inputs, "cand", {"renderer": str(self.base / "cand-build"), "dtype": "float32",
                                              "device": "cpu", "variants": [{"name": "candidate"}]})
        caching = {}
        for job in cases["jobs"]:
            with np.load(got / "candidate" / f"{job['id']}.npz") as a, np.load(truth / "truth" / f"{job['id']}.npz") as b:
                caching[job["id"]] = renderdiff.compare_frame(a["image"], b["image"])
        lines = [f"{'frame':12s} {'class':6s} {'psnr':>8s} {'max':>9s} {'bad':>9s}"]
        for name in metrics:
            for jid, m in metrics[name].items():
                im = m["image"]
                lines.append(f"{name:14s} {jid:12s} {classes[jid]:6s} {im['psnr']:8.2f} {im['max_abs']:9.2e} "
                             f"{im['bad_fraction']:9.2e}")
        for jid, m in caching.items():
            lines.append(f"{'caching':14s} {jid:12s} {classes[jid]:6s} {m['psnr']:8.2f} {m['max_abs']:9.2e}")
        lines += [f"pose {p['id']} pairs {p['pairs']} min_depth {p['min_depth']:.3f}" for p in cases["poses"]]
        print("\n".join(lines), file=sys.stderr)
        problems = [f"{v} {j}: {r}" for v, jobs in results.items() for j, r in jobs.items()
                    if r["error"] or not r["inputs_unchanged"]]
        ref = {jid: m["image"] for jid, m in metrics["ref32"].items()}
        worst_ref = min(m["psnr"] for m in ref.values())
        if worst_ref < renderdiff.PSNR_FLOOR_MIN:
            problems.append(f"the reference's float32 psnr falls to {worst_ref:.1f} dB")
        # A 10 dB drop for the gross faults; the culling one only has to be visible below the reference.
        for fault, drop in (("sh_degree0", 10.0), ("shift_cx", 10.0), ("drop_tau-1e-3", 1.0)):
            if min(m["image"]["psnr"] for m in metrics[fault].values()) > worst_ref - drop:
                problems.append(f"{fault} not seen")
        # near_cull: only the near class, and there the near pose(s) below Z_NEAR must lose their nearest tets.
        cull = {jid: m["image"]["psnr"] for jid, m in metrics["near_cull"].items()}
        if [j for j in cull if classes[j] != "near" and cull[j] != ref[j]["psnr"]]:
            problems.append(f"near_cull touched a far pose: {cull}")
        if min(v for j, v in cull.items() if classes[j] == "near") > worst_ref - 10:
            problems.append(f"near_cull not seen in the near class: {cull}")
        if [j for j, m in caching.items() if m["psnr"] < worst_ref - 10] != [j for j in classes if j.endswith("-b")]:
            problems.append(f"the caching candidate: {caching}")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
