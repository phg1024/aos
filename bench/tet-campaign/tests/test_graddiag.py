"""Tests for reference/graddiag.py and graddiagchild.py.

Anywhere (numpy, scipy, Pillow): the tables, the worst jobs, the bad-element rule (gradcheck.compare's),
the analysis of one job on hand-made records, the marks, the replay, and the diagnosis end to end with a
stub python standing in for both children (the float32 runs of the fitted set c given known bad elements).

With torch (the tet env, CPU): the real graddiagchild on a small mesh, its records against a render's own
segment count.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_graddiag.py'
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradcheck  # noqa: E402
import graddiag  # noqa: E402
import refcommon  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402
from test_gradcheck import Tmp, no_confinement, write_scene  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None

STUB = """
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, {reference!r})
script, spec = Path(sys.argv[2]).name, json.loads(sys.argv[3])
inputs, out = Path(spec["inputs"]), Path(spec["out"])
with open({log!r}, "a") as f:
    f.write(json.dumps({{"script": script, "dtype": spec.get("dtype"), "variants": [v["name"] for v in spec.get("variants", [])],
                        "jobs": [j["id"] for j in spec.get("jobs", [])]}}) + "\\n")
if script == "graddiagchild.py":
    import tetmesh
    mesh = tetmesh.load(inputs / spec["mesh"])
    T = len(mesh.tets)
    for job in spec["jobs"]:
        marks = np.load(inputs / job["marks"])
        n = job["camera"]["width"] * job["camera"]["height"]
        count = np.where(np.arange(T) < T - 2, 2.0, 0.0)  # the last two tets unseen
        tets = [t for t in marks["bad_tets"] if count[t]]
        r = {{}}
        for p in ("f64", "f32"):
            r.update({{p + "_count": count, p + "_sum_len": 0.2 * count, p + "_sum_tau": 0.05 * count,
                      p + "_flips": count * (marks["flips"][0] > 0), p + "_max_log_t": np.where(count > 0, -0.5, -np.inf),
                      p + "_min_len": np.where(count > 0, 0.1, np.inf)}})
            pix = np.array([(t * 7 + k) % n for t in tets for k in (0, 1)], np.int64)
            r.update({{p + "_seg_pix": pix, p + "_seg_tet": np.repeat(np.array(tets, np.int64), 2),
                      p + "_seg_log_t": np.full(len(pix), -0.5 - (1e-6 if p == "f32" else 0.0)),
                      p + "_seg_tau": np.full(len(pix), 0.025), p + "_seg_len": np.full(len(pix), 0.1)}})
        np.savez(out / (job["id"] + ".npz"), **r)
    raise SystemExit(0)
import gradcheck
cases = json.loads((inputs / "cases.json").read_text())
f32 = spec["dtype"] == "float32"
results, metrics = {{}}, {{}}
for v in spec["variants"]:
    name = v["name"]
    results[name], metrics[name] = {{}}, {{}}
    if not spec.get("compare_to"):
        (out / name).mkdir(parents=True)
    for job in cases["jobs"]:
        z = np.load(inputs / job["params"])
        d, sh = z["density"], z["sh"]
        cot = np.load(inputs / job["cotangent"])
        o = {{"image": np.full(cot.shape, 0.5) + 0.01 * np.tanh(d.mean()), "density": 2 * d, "sh": 3 * sh}}
        if job["target"]:
            o.update(density_train=d.copy(), sh_train=sh.copy())
            if f32 and job["id"].endswith("-c"):
                o["density_train"][:5] *= 1.5  # the fitted set's bad elements, in tets 0 to 4
        o = {{k: a.astype(np.float32 if f32 else np.float64) for k, a in o.items()}}
        if spec.get("compare_to"):
            want = dict(np.load(Path(spec["compare_to"]) / "truth" / (job["id"] + ".npz")))
            metrics[name][job["id"]] = gradcheck.compare_job(o, want)
        else:
            np.savez(out / name / (job["id"] + ".npz"), **o)
        results[name][job["id"]] = {{"error": None, "inputs_unchanged": True, "seconds": 0.0}}
(out / "results.json").write_text(json.dumps(results))
if spec.get("compare_to"):
    (out / "metrics.json").write_text(json.dumps(metrics))
"""


def metric(**qs) -> dict:
    return {q: {"rel_l2": v, "bad_fraction": v, **({"max_abs": v} if q == "image" else {})} for q, v in qs.items()}


class TablesTest(unittest.TestCase):
    def test_variants_are_the_calibrations_without_faults(self):
        names = [v["name"] for v in graddiag.diag_variants()]
        self.assertEqual(len(names), 8 * gradcheck.REPEATS + len(gradcheck.PROBES))
        self.assertFalse(any(n.startswith("fault") for n in names))
        self.assertEqual({graddiag.combo(n) for n in names if n not in gradcheck.PROBES},
                         {f"{s}-{c}-{r}" for s in ("key", "two") for c in ("float64", "float32") for r in (32, 64)})

    def test_tables_take_the_largest_per_set_and_combination(self):
        per_seed = [{"key-float32-64-r0": {"lego-0-a": metric(image=1e-6, density_train=1e-4),
                                           "lego-0-c": metric(image=2e-6, density_train=1e-2)},
                     "key-float32-64-r1": {"lego-1-c": metric(image=1e-6, density_train=3e-2)},
                     "stop-1e-4": {"lego-0-c": metric(density_train=0.5)}},
                    {"key-float32-64-r2": {"lego-0-c": metric(image=5e-6, density_train=2e-2)}}]
        table, probes = graddiag.tables(per_seed)
        self.assertEqual(sorted(table), ["fitted", "sampled-a"])
        self.assertEqual(table["fitted"]["key-float32-64"]["density_train"]["bad_fraction"], 3e-2)
        self.assertEqual(table["fitted"]["key-float32-64"]["image"]["max_abs"], 5e-6)
        self.assertEqual(table["sampled-a"]["key-float32-64"]["density_train"]["rel_l2"], 1e-4)
        self.assertEqual(probes, {"fitted": {"stop-1e-4": {"density_train": {"rel_l2": 0.5, "bad_fraction": 0.5}}}})

    def test_the_worst_run_and_each_sets_job_under_it(self):
        metrics = {"key-float32-64-r0": {"lego-0-a": metric(density_train=1e-3), "lego-0-c": metric(density_train=1e-2),
                                         "lego-1-c": metric(density_train=2e-2), "lego-2-c": metric(sh=1.0)},
                   "two-float64-32-r1": {"lego-0-c": metric(density_train=1.5e-2)},
                   "stop-1e-4": {"lego-0-c": metric(density_train=0.9)}}  # a probe is never the worst
        name, value, picks = graddiag.worst_jobs(metrics, "density_train.bad_fraction")
        self.assertEqual((name, value, picks), ("key-float32-64-r0", 2e-2, {"a": "lego-0-a", "c": "lego-1-c"}))
        with self.assertRaisesRegex(ValueError, "no lego job has"):
            graddiag.worst_jobs({"key-float32-64-r0": {"lego-2-c": metric(sh=1.0)}}, "density_train.bad_fraction")


class AnalysisTest(unittest.TestCase):
    def test_the_bad_rule_is_gradchecks(self):
        rng = np.random.default_rng(0)
        b = rng.normal(size=1000) * np.exp(rng.normal(size=1000) * 3)
        a = (b * (1 + rng.normal(size=1000) * 1e-3)).astype(np.float32)
        bad, rms, excess = graddiag.bad_mask(a, b)
        self.assertAlmostEqual(bad.mean(), gradcheck.compare(a, b, "density")["bad_fraction"])
        self.assertTrue(((excess > 1) == bad).all())
        self.assertAlmostEqual(rms, np.sqrt((b ** 2).mean()))

    def test_elements_map_to_their_tets(self):
        self.assertEqual(graddiag.element_tets("sh", 5 * 12, 5).tolist(), sum(([t] * 12 for t in range(5)), []))
        self.assertEqual(graddiag.element_tets("density", 5, 5).tolist(), list(range(5)))
        with self.assertRaises(ValueError):
            graddiag.element_tets("sh", 13, 5)

    def test_flips_are_where_the_l1_sign_differs(self):
        target = np.full((1, 2, 3), 0.5, np.float32)
        b = np.array([[[0.5 + 1e-9, 0.6, 0.4], [0.5 - 1e-9, 0.5, 0.5]]])
        a = np.array([[[0.5, 0.6, 0.4], [0.5, 0.5 + 1e-7, 0.5]]], np.float32)
        flip = graddiag.flipped(a, b, target)
        self.assertEqual(flip.tolist(), [[[True, False, False], [True, True, False]]])
        self.assertEqual(graddiag.per_pixel(flip).tolist(), [1, 2])

    def test_the_colour_before_its_clamp(self):
        rng = np.random.default_rng(1)
        sh = rng.normal(0, 2.0, (6, 4, 3))
        centroids, origin = rng.normal(size=(6, 3)), np.array([3.0, 1.0, 2.0])
        c = graddiag.colour_before_clamp(sh, centroids, origin)
        for t in range(6):
            d = (centroids[t] - origin) / np.linalg.norm(centroids[t] - origin)
            np.testing.assert_allclose(np.maximum(c[t], 0), spec.sh_color(sh[t], d), atol=1e-12)
        self.assertTrue((c < 0).any())  # before the clamp

    def records(self, n_tets: int, n_pix: int, tets: list) -> dict:
        count = np.where(np.arange(n_tets) < n_tets - 2, 3.0, 0.0)
        raw = {}
        for p in ("f64", "f32"):
            seg_tets = [t for t in tets if count[t]]
            pix = np.array([(t * 3 + k) % n_pix for t in seg_tets for k in range(3)], np.int64)
            raw.update({f"{p}_count": count, f"{p}_sum_len": 0.3 * count, f"{p}_sum_tau": 0.6 * count,
                        f"{p}_flips": count.copy(), f"{p}_max_log_t": np.where(count > 0, -12.0, -np.inf),
                        f"{p}_min_len": np.where(count > 0, 0.1, np.inf),
                        f"{p}_seg_pix": pix, f"{p}_seg_tet": np.repeat(np.array(seg_tets, np.int64), 3),
                        f"{p}_seg_log_t": np.full(len(pix), -12.0), f"{p}_seg_tau": np.full(len(pix), 0.2),
                        f"{p}_seg_len": np.full(len(pix), 0.1)})
        # float32: tet 1's last segment missing, the rest's log transmittance off by 1e-5
        keep = ~((raw["f32_seg_tet"] == 1) & (np.arange(len(raw["f32_seg_tet"])) % 3 == 2))
        for k in ("pix", "tet", "log_t", "tau", "len"):
            raw[f"f32_seg_{k}"] = raw[f"f32_seg_{k}"][keep]
        raw["f32_seg_log_t"] = raw["f32_seg_log_t"] + 1e-5
        raw["f32_count"] = count.copy()
        raw["f32_count"][1] -= 1
        return raw

    def test_one_jobs_analysis(self):
        mesh = tetmesh.build(40, seed=1)
        T = len(mesh.tets)
        camera = gradcheck.look_at([4.0, 0.0, 0.5], [0, 0, 0], 8, 8)
        rng = np.random.default_rng(2)
        params = {"density": rng.normal(size=T), "sh": rng.normal(0, 0.3, (T, 4, 3))}
        truth = {"image": rng.uniform(0.2, 0.8, (8, 8, 3)), "density": rng.normal(size=T),
                 "sh": rng.normal(size=(T, 4, 3)), "density_train": rng.normal(size=T),
                 "sh_train": rng.normal(size=(T, 4, 3))}
        got = {k: v.astype(np.float32) for k, v in truth.items()}
        got["density_train"][[1, 2, T - 1]] *= 1.5  # tet T - 1 is unseen in the records
        got["sh_train"][1] *= 1.5  # all 12 of tet 1's elements
        target = (truth["image"] + 0.05).astype(np.float32)  # no residual near 0: no flips
        marks = graddiag.marks(truth, got, target, T)
        self.assertEqual(marks["bad_tets"].tolist(), [1, 2, T - 1])
        raw = self.records(T, 64, marks["bad_tets"].tolist())
        out = graddiag.analyse_job(truth, got, target, params, mesh, camera, raw)
        json.dumps(out)
        self.assertEqual(out["rerun"]["density_train"]["bad_fraction"], 3 / T)
        self.assertNotIn("dtype", out["rerun"]["image"])
        d = out["density_train"]
        self.assertEqual((d["bad"], d["tets"]["bad"], d["tets"]["unseen_f64"], d["tets"]["tets_for_half"]), (3, 3, 1, 2))
        self.assertEqual(d["bad_tets"]["tets"], 2)  # the seen ones
        self.assertAlmostEqual(d["bad_tets"]["max_transmittance"]["max"], math.exp(-12.0))
        self.assertEqual(d["bad_tets"]["occluded_share"], 1.0)
        self.assertAlmostEqual(d["bad_tets"]["mean_segment_tau"]["p50"], 0.6)
        self.assertAlmostEqual(d["bad_tets"]["sigma"]["max"], float(spec.softplus(params["density"][[1, 2]]).max()))
        self.assertEqual(d["bad_tets"]["segment_count_change"]["min"], -1.0)
        self.assertEqual(d["bad_tets"]["crossing_a_flip_share"], 1.0)
        s = d["segments"]
        self.assertEqual((s["segments_f64"], s["segments_f32"], s["matched"], s["only_f64"], s["only_f32"]), (6, 5, 5, 1, 0))
        self.assertAlmostEqual(s["log_t_change"]["max"], 1e-5)
        self.assertEqual(s["pixels"], 6)
        self.assertEqual(sum(map(sum, s["pixel_grid"])), 6)
        self.assertIn("residual_at_pixels", s)
        self.assertEqual(len(d["worst"]), 3)
        self.assertEqual(d["worst"][-1]["tet"], T - 1)
        self.assertIsNone(d["worst"][-1]["mean_segment_tau"])  # unseen: no segment, no mean
        sh = out["sh_train"]
        self.assertEqual((sh["bad"], sh["tets"]["bad"], sh["tets"]["top10_share"]), (12, 1, 1.0))
        self.assertNotIn("flipped_channel_share", out["sh"]["bad_tets"])  # not a training quantity
        self.assertEqual(out["visible_tets"]["tets"], T - 2)
        self.assertEqual(out["image_residual"]["flipped_channels"], 0)
        self.assertEqual(out["image"]["bad"], 0)

    def test_a_replay_needs_the_same_fitted_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "m.npz").write_bytes(b"model")
            cal = {"fitted_sha256": refcommon.file_sha256(tmp / "m.npz"), "seeds": [{"seed": 5}, {"seed": 9}, {"seed": 1}]}
            (tmp / "c.json").write_text(json.dumps(cal))
            self.assertEqual(graddiag.replay_seeds(tmp / "c.json", tmp / "m.npz", 2), [5, 9])
            with self.assertRaisesRegex(ValueError, "has 3 seeds, not 4"):
                graddiag.replay_seeds(tmp / "c.json", tmp / "m.npz", 4)
            (tmp / "other.npz").write_bytes(b"another model")
            with self.assertRaisesRegex(ValueError, "would not replay"):
                graddiag.replay_seeds(tmp / "c.json", tmp / "other.npz", 1)


class DiagnoseTest(Tmp):
    def setUp(self):
        super().setUp()
        self.scene = write_scene(self.base / "lego")
        mesh = tetmesh.build(40, seed=1)
        self.mesh_path = self.base / "lego.npz"
        tetmesh.save(mesh, self.mesh_path)
        T = len(mesh.tets)
        self.fitted = self.base / "lego-model.npz"
        rng = np.random.default_rng(3)
        tetloop.save_model(self.fitted, {"density": rng.normal(size=T), "sh": rng.normal(0, 0.3, (T, 4, 3))},
                           {"mesh_sha256": mesh.meta["sha256"]})
        self.log = self.base / "calls.jsonl"
        self.stub = self.base / "stub.py"
        self.stub.write_text(f"#!{sys.executable}\n" + STUB.format(reference=str(CAMPAIGN / "reference"),
                                                                   log=str(self.log)))
        self.stub.chmod(0o755)

    def diagnose(self, out: str, **kw) -> dict:
        self.confined = []
        with mock.patch.object(gradcheck, "lego_mesh_ok", return_value=None):
            return graddiag.diagnose(self.mesh_path, self.scene, self.fitted, self.base / out, device="cpu",
                                     confine=no_confinement(self.confined), python=str(self.stub), **kw)

    def test_the_diagnosis_end_to_end(self):
        report = self.diagnose("d1", seeds=2)
        saved = json.loads((self.base / "d1" / "diagnosis.json").read_text())
        self.assertEqual(saved["seeds"], report["seeds"])
        self.assertEqual(sorted(p.name for p in (self.base / "d1").iterdir()), ["diagnosis.json"])  # work deleted
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([c["script"] for c in calls], ["gradchild.py"] * 3 + ["graddiagchild.py"]
                         + ["gradchild.py"] * 3 + ["graddiagchild.py"])
        truth, variants, rerun, diag = calls[:4]
        self.assertEqual((truth["dtype"], variants["dtype"], rerun["dtype"]), ("float64", "float32", "float32"))
        self.assertEqual(len(variants["variants"]), 8 * gradcheck.REPEATS + 2)
        # Only lego's jobs run: three views (two with a target) x three param sets.
        self.assertEqual(len(report["per_job"][0]["key-float32-64-r0"]), 9)
        # The stub's float32 runs give the fitted set five bad density_train elements and nothing else.
        self.assertEqual(rerun["variants"], [report["analyses"][0]["variant"]])
        sets = [a["set"] for a in report["analyses"]]
        self.assertEqual(sorted(sets), sorted(["sampled-a", "sampled-b", "fitted"] * 2))
        self.assertEqual(len(diag["jobs"]), 3)
        fitted = report["analyses"][report["worst"]]
        self.assertEqual(fitted["set"], "fitted")
        self.assertEqual(fitted["density_train"]["bad"], 5)
        self.assertEqual(fitted["density_train"]["tets"]["bad"], 5)
        self.assertEqual(fitted["by_value"], 5 / fitted["tets"])
        self.assertEqual(len(fitted["by_view"]), 6)  # the train views' jobs under that run
        self.assertTrue(all(a["density_train"]["bad"] == 0 for a in report["analyses"] if a["set"] != "fitted"))
        for combination, row in report["table"]["fitted"].items():
            self.assertGreater(row["density_train"]["bad_fraction"], 0, combination)
            self.assertEqual(report["table"]["sampled-a"][combination]["density_train"]["bad_fraction"], 0)
        self.assertEqual(sorted(report["probes"]["fitted"]), sorted(gradcheck.PROBES))
        # The diag child reads the inputs only (marks there), never the truth's or the rerun's arrays.
        diag_reads = [c["read"] for c in self.confined if c["out"].endswith("/diag")]
        self.assertEqual(len(diag_reads), 2)
        self.assertTrue(all(not any(p.endswith(("truth", "rerun")) for p in r) for r in diag_reads))
        self.assertIsNone(report["replay"])
        self.assertEqual(report["fitted_sha256"], refcommon.file_sha256(self.fitted))

    def test_a_replay_runs_the_calibrations_cases(self):
        first = self.diagnose("d1", seeds=1)
        cal = self.base / "calibration.json"
        cal.write_text(json.dumps({"fitted_sha256": refcommon.file_sha256(self.fitted),
                                   "seeds": [{"seed": first["seeds"][0]}, {"seed": 7}]}))
        again = self.diagnose("d2", seeds=1, replay=cal)
        self.assertEqual(again["seeds"], first["seeds"])
        self.assertEqual(again["per_job"], first["per_job"])  # the same cases, so the same (stub) metrics
        self.assertEqual(again["replay"]["calibration_sha256"], refcommon.file_sha256(cal))

    def test_refusals(self):
        (self.base / "used").mkdir()
        with self.assertRaisesRegex(ValueError, "exists"):
            self.diagnose("used")
        with self.assertRaisesRegex(ValueError, "quantity.metric"):
            self.diagnose("d3", by="density_train.max_abs")
        with mock.patch.object(gradcheck, "lego_mesh_ok", return_value="not the frozen lego mesh"):
            with self.assertRaisesRegex(ValueError, "not the frozen lego mesh"):
                graddiag.diagnose(self.mesh_path, self.scene, self.fitted, self.base / "d4", device="cpu",
                                  confine=no_confinement([]), python=str(self.stub))
        self.assertFalse((self.base / "d4").exists())

    def test_main_reports_a_failure(self):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(gradcheck, "lego_mesh_ok", return_value="bad mesh"):
            rc = graddiag.main(["--mesh", str(self.mesh_path), "--train", str(self.scene), "--fitted",
                                str(self.fitted), "--out", str(self.base / "d5"), "--device", "cpu"])
        self.assertEqual(rc, 1)
        self.assertIn("graddiag: bad mesh", err.getvalue())


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU")
class ChildTest(Tmp):
    """The real graddiagchild on a small mesh, on the CPU, unconfined."""

    def test_its_records_match_the_render(self):
        import torch
        from tetref import vectorized
        mesh = tetmesh.build(400, seed=4)
        inputs = self.base / "in"
        (inputs / "meshes").mkdir(parents=True)
        (inputs / "params").mkdir()
        (inputs / "marks").mkdir()
        tetmesh.save(mesh, inputs / "meshes" / "m.npz")
        rng = np.random.default_rng(5)
        params = gradcheck.sample_params(rng, mesh.vertices, mesh.tets)
        np.savez(inputs / "params" / "j.npz", **params)
        camera = gradcheck.look_at(gradcheck.sphere_pose(rng, 4.0), [0, 0, 0], 24, 24)
        marked = np.arange(0, len(mesh.tets), 7)
        np.savez(inputs / "marks" / "j.npz", bad_tets=marked, flips=np.ones(24 * 24, np.int8))
        variant = {"name": "two-float32-32-r0", "sort": "two", "scan": "float32", "chunk_rows": 8}
        out, log = self.base / "out-diag", self.base / "out-diag.log"
        run = gradcheck.run_child({"inputs": str(inputs), "out": str(out), "device": "cpu", "mesh": "meshes/m.npz",
                                   "truth_chunk_rows": 4, "variant": variant,
                                   "jobs": [{"id": "j", "params": "params/j.npz", "camera": camera,
                                             "marks": "marks/j.npz"}]},
                                  [inputs], out, log, "cpu", 600.0, no_confinement([]), script="graddiagchild.py")
        self.assertEqual(run["status"], 0, log.read_text()[-3000:])
        raw = dict(np.load(out / "j.npz"))
        prepared = vectorized.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long),
                                      dtype=torch.float64)
        cam = {"w2c": np.asarray(camera["w2c"]), "K": np.asarray(camera["K"]), "width": 24, "height": 24}
        profile = {}
        with torch.no_grad():
            vectorized.render(prepared, {k: torch.as_tensor(v) for k, v in params.items()}, cam, profile=profile)
        self.assertEqual(raw["f64_count"].sum(), profile["hit_segments"])
        np.testing.assert_array_equal(raw["f64_flips"], raw["f64_count"])  # every pixel flagged once
        self.assertTrue((raw["f64_max_log_t"][raw["f64_count"] > 0] <= 0).all())
        self.assertTrue((raw["f64_max_log_t"] == 0).any())  # a tet the ray enters first
        self.assertTrue(np.isin(raw["f64_seg_tet"], marked).all())
        np.testing.assert_array_equal(np.bincount(raw["f64_seg_tet"], minlength=len(mesh.tets))[marked],
                                      raw["f64_count"][marked])
        np.testing.assert_allclose(raw["f64_sum_tau"],
                                   spec.softplus(params["density"]) * raw["f64_sum_len"], rtol=1e-9, atol=1e-15)
        # float32 against float64: the same segments but for ties, close lengths.
        self.assertLess(np.abs(raw["f32_count"] - raw["f64_count"]).sum(), 0.01 * raw["f64_count"].sum())
        seen = raw["f64_count"] > 0
        # A segment's ends are float32 ray parameters at a distance of about 4, each rounded by about
        # eps32 x 4 = 5e-7 whatever the segment's length, so a short length needs an absolute floor (the
        # node, seed 5: 2.4e-7 on a 2.4e-4 sum, 1.007e-3 relative).
        np.testing.assert_allclose(raw["f32_sum_len"][seen], raw["f64_sum_len"][seen], rtol=1e-3, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
