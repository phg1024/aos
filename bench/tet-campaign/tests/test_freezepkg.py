"""Tests for reference/freezepkg.py: the freeze assembled from reviewed inputs only, and its check.

A scratch is built here: a synced code tree (as sync.sh lays it out, COMMIT included), a freeze set (lego and
ficus, ten fits each, lego's short fits and render runs, and the seed-0 model), two calibrations and a review
that accepts each by hash. The meshes' build (hull.py on the staged data) is replaced by a stub that writes a
small mesh whose hash the freeze set names. numpy only.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_freezepkg.py'
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import freezepkg  # noqa: E402
import refcommon  # noqa: E402
import gatefit  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

MESH = tetmesh.build(40, seed=7)


def stub_meshes(scratch, into, lego, ficus):
    for scene in ("lego", "ficus"):
        tetmesh.save(MESH, into / f"{scene}.npz")
    return {"lego": MESH.meta["sha256"], "ficus": MESH.meta["sha256"]}


class Scratch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.S = S = Path(self.tmp.name) / "scratch"
        code = S / "code"
        (code / "workflows").mkdir(parents=True)
        for d in ("phase0", "reference", "campaign", "node"):
            shutil.copytree(CAMPAIGN / d, code / d, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(refcommon.workflow_template(CAMPAIGN), code / "workflows")
        self.commit("a" * 40, False)
        fset = S / "phase1" / "freeze" / "f1"
        fset.mkdir(parents=True)
        for scene in ("lego", "ficus"):
            fits = [{"seed": s, "wall_seconds": 1000.0 + s, "psnr": 26.3 + 0.01 * s, "ssim": 0.914} for s in range(10)]
            rec = {"scene": scene, "mesh_sha256": MESH.meta["sha256"], "fits": fits, "quality": gatefit.thresholds(fits),
                   "short": [], "render": []}
            if scene == "lego":
                rec["short"] = [{"seed": s, "wall_seconds": 200.0 + s} for s in range(10)]
                rec["render"] = [{"median": 240.0 + s} for s in range(10)]
            (fset / f"{scene}.json").write_text(json.dumps(rec))
        T = len(MESH.tets)
        tetloop.save_model(fset / "lego-model.npz", {"density": np.zeros(T), "sh": np.zeros((T, 4, 3))},
                           {"recipe": tetloop.RECIPE, "iterations": 2500, "mesh_sha256": MESH.meta["sha256"]})
        self.cal = {}
        for name, block in (("gradcheck", {"gradcheck": {"tolerances": {"regular": {"image": {"rel_l2": 1e-4}}},
                                                        "judged": {}, "rtol": 1e-3, "atol": 1e-4}}),
                            ("renderdiff", {"renderdiff": {"tolerances": {"ring": {"psnr": 60.0}}, "bad_level": 1 / 255}})):
            path = S / "phase0" / "runs" / "cal" / name / "calibration.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"proposed": block, "findings": [], "review": [],
                                        "fitted_sha256": freezepkg.sha256(fset / "lego-model.npz")}))
            self.cal[name] = path
        self.write_review()

    def commit(self, sha: str, dirty: bool):
        (self.S / "code" / "COMMIT").write_text(json.dumps({"commit": sha, "dirty": dirty}))

    def write_review(self, **over):
        fset = self.S / "phase1" / "freeze" / "f1"
        review = {"format": freezepkg.REVIEW_FORMAT, "reviewer": "Book", "date": "2026-11-14",
                  "accept": {"gradcheck_calibration": freezepkg.sha256(self.cal["gradcheck"]),
                             "renderdiff_calibration": freezepkg.sha256(self.cal["renderdiff"]),
                             "freeze_lego": freezepkg.sha256(fset / "lego.json"),
                             "freeze_ficus": freezepkg.sha256(fset / "ficus.json"),
                             "model_lego": freezepkg.sha256(fset / "lego-model.npz")},
                  "paths": {k: str(p.relative_to(self.S)) for k, p in (("gradcheck_calibration", self.cal["gradcheck"]),
                                                                       ("renderdiff_calibration", self.cal["renderdiff"]))},
                  "notes": {}, "tolerance_overrides": {}}
        review.update(over)
        self.review = self.S / "review.json"
        self.review.write_text(json.dumps(review))

    def assemble(self):
        return freezepkg.assemble(self.S, "f1", self.review, build=stub_meshes)

    def tearDown(self):
        for dirpath, _, filenames in os.walk(self.tmp.name):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()


class AssembleTest(Scratch):
    def test_a_freeze_from_reviewed_inputs(self):
        freeze = self.assemble()
        frozen = self.S / "frozen"
        self.assertEqual(sorted(freezepkg.files_under(frozen)), ["freeze.json", "manifest.json", "meshes/ficus.npz",
                                                                  "meshes/lego.npz"])
        self.assertEqual(freezepkg.files_under(self.S / "frozen-models"), ["lego.npz"])
        saved = json.loads((frozen / "freeze.json").read_text())
        self.assertEqual(saved["gradcheck"], json.loads(self.cal["gradcheck"].read_text())["proposed"]["gradcheck"])
        self.assertEqual(saved["renderdiff"], json.loads(self.cal["renderdiff"].read_text())["proposed"]["renderdiff"])
        self.assertEqual(saved["reference"]["fit_lego_seconds"], 1004.5)
        self.assertEqual(saved["reference"]["short_fit_lego_seconds"], 204.5)
        # The noise floor: the fits 1000..1009 s vary by 0.3%, so the 2% floor holds, not 3 CVs.
        import statistics
        fits = [1000.0 + s for s in range(10)]
        self.assertAlmostEqual(saved["reference"]["fit_lego_cv"], statistics.stdev(fits) / statistics.mean(fits))
        self.assertEqual(saved["reference"]["min_improvement"], 0.02)
        self.assertEqual(saved["reference"]["render_ms"], 244.5)
        self.assertEqual((saved["aos_commit"], saved["review_sha256"]), ("a" * 40, freezepkg.sha256(self.review)))
        self.assertIn("reference/tetref/vectorized.py", saved["measured_code"])
        self.assertNotIn("reference/purity.py", saved["measured_code"])
        self.assertEqual(freezepkg.writable_anywhere(frozen) + freezepkg.writable_anywhere(self.S / "frozen-models"), [])
        self.assertEqual(freezepkg.check(self.S), [])
        self.assertEqual(freeze["inputs"]["model_lego"], json.loads(self.review.read_text())["accept"]["model_lego"])

    def test_refusals(self):
        def fset():  # each case gets a fresh scratch (setUp), so the path is looked up when used
            return self.S / "phase1" / "freeze" / "f1"

        def edit_record(scene, **fields):
            path = fset() / f"{scene}.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), **fields)))
            self.write_review()  # reviewed as changed: what is refused is the content itself

        def fitted(name, sha):
            path = self.cal[name]
            path.write_text(json.dumps(dict(json.loads(path.read_text()), fitted_sha256=sha)))
            self.write_review()  # reviewed as it is: the calibration itself is what is refused

        def unanswered():
            self.cal["gradcheck"].write_text(json.dumps({"proposed": {}, "review": [],
                                                         "findings": ["regular: sh.rel_l2 reaches 0.02"]}))
            self.write_review()

        cases = [
            ("hashes to", lambda: (fset() / "lego.json").write_text((fset() / "lego.json").read_text() + " ")),
            ("no decision in the review's notes", unanswered),
            ("tolerance_overrides must be {}", lambda: self.write_review(tolerance_overrides={"x": 1})),
            ("dirty tree", lambda: self.commit("a" * 40, True)),
            ("fits for seeds", lambda: edit_record("ficus", fits=[{"seed": 0, "wall_seconds": 1, "psnr": 1, "ssim": 1}])),
            ("do not recompute", lambda: edit_record("lego", quality={"psnr_min": 99.0})),
            ("no path inside the scratch", lambda: self.write_review(paths={"gradcheck_calibration": "/etc/x",
                                                                           "renderdiff_calibration": "x"})),
            ("gradcheck calibration was measured on no fitted model", lambda: fitted("gradcheck", None)),
            ("renderdiff calibration was measured on fitted model 0123456789ab, not the frozen lego model",
             lambda: fitted("renderdiff", "0123456789ab" + "0" * 52)),
        ]
        for want, setup in cases:
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                setup()
                with self.assertRaisesRegex(ValueError, want):
                    self.assemble()

    def test_a_model_not_of_the_frozen_recipe(self):
        fset = self.S / "phase1" / "freeze" / "f1"
        T = len(MESH.tets)
        tetloop.save_model(fset / "lego-model.npz", {"density": np.zeros(T), "sh": np.zeros((T, 4, 3))},
                           {"recipe": dict(tetloop.RECIPE, iterations=10), "mesh_sha256": MESH.meta["sha256"]})
        for path in self.cal.values():  # calibrated on this model too: what is refused is the model itself
            path.write_text(json.dumps(dict(json.loads(path.read_text()),
                                            fitted_sha256=freezepkg.sha256(fset / "lego-model.npz"))))
        self.write_review()
        with self.assertRaisesRegex(ValueError, "frozen recipe"):
            self.assemble()

    def test_a_freeze_is_made_once(self):
        self.assemble()
        with self.assertRaisesRegex(ValueError, "exists"):
            self.assemble()


class CheckTest(Scratch):
    def setUp(self):
        super().setUp()
        self.assemble()

    def edit(self, path: Path, data: bytes):
        os.chmod(path.parent, 0o755)
        os.chmod(path, 0o644)
        path.write_bytes(data)

    def test_what_the_check_catches(self):
        cases = {
            "campaign/ledger.py has changed": lambda: (self.S / "code" / "campaign" / "ledger.py").write_text("# x\n"),
            "reference/extra.py is not in the manifest": lambda: (self.S / "code" / "reference" / "extra.py").write_text(""),
            "meshes/lego.npz has changed": lambda: self.edit(self.S / "frozen" / "meshes" / "lego.npz", b"x"),
            "lego.npz has changed": lambda: self.edit(self.S / "frozen-models" / "lego.npz", b"x"),
            "is writable": lambda: os.chmod(self.S / "frozen" / "freeze.json", 0o644),
            "code/COMMIT is not the manifest's": lambda: self.commit("b" * 40, False),
            "the synced measured code": lambda: (self.S / "code" / "reference" / "tetloop.py").write_text("# x\n"),
        }
        for want, change in cases.items():
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                self.assertEqual(freezepkg.check(self.S), [])
                change()
                problems = freezepkg.check(self.S)
                self.assertTrue(any(want in p for p in problems), problems)

    def test_a_missing_field(self):
        path = self.S / "frozen" / "freeze.json"
        freeze = json.loads(path.read_text())
        del freeze["reference"]["render_ms"]
        self.edit(path, json.dumps(freeze).encode())
        problems = freezepkg.check(self.S)
        self.assertIn("freeze.json has no reference.render_ms", problems)

    def test_the_cli_exit_status(self):
        self.assertEqual(freezepkg.main(["--check", "--scratch", str(self.S)]), 0)
        (self.S / "code" / "node" / "health.sh").write_text("# changed\n")
        self.assertEqual(freezepkg.main(["--check", "--scratch", str(self.S)]), 5)


class CodeOnlyTest(Scratch):
    def setUp(self):
        super().setUp()
        self.assemble()

    def test_a_change_outside_the_measured_code(self):
        (self.S / "code" / "reference" / "purity.py").write_text((self.S / "code" / "reference" / "purity.py").read_text()
                                                                 + "\n# a rule\n")
        self.commit("c" * 40, False)
        self.write_review(code_update={"commit": "c" * 40, "reason": "purity: a new banned name"})
        out = freezepkg.code_only(self.S, self.review)
        nxt = self.S / "frozen.next"
        self.assertEqual(Path(out["into"]), nxt)
        for rel in ("freeze.json", "meshes/lego.npz", "meshes/ficus.npz"):
            self.assertEqual(freezepkg.sha256(nxt / rel), freezepkg.sha256(self.S / "frozen" / rel), rel)
        m = json.loads((nxt / "manifest.json").read_text())
        self.assertEqual((m["commit"], m["code_updates"][0]["reason"]), ("c" * 40, "purity: a new banned name"))
        # Swapped in by hand, it checks.
        os.chmod(self.S, 0o755)
        (self.S / "frozen").rename(self.S / "frozen.old")
        nxt.rename(self.S / "frozen")
        self.assertEqual(freezepkg.check(self.S), [])

    def test_a_change_in_the_measured_code_needs_a_new_freeze(self):
        (self.S / "code" / "reference" / "tetloop.py").write_text("# changed\n")
        self.commit("c" * 40, False)
        self.write_review(code_update={"commit": "c" * 40, "reason": "x"})
        with self.assertRaisesRegex(ValueError, "measured code changed"):
            freezepkg.code_only(self.S, self.review)


if __name__ == "__main__":
    unittest.main()
