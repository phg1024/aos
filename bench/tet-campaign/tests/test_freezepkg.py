"""Tests for reference/freezepkg.py: the freeze assembled from reviewed inputs only, and its check.

A scratch is built here: a synced code tree (as sync.sh lays it out, COMMIT included), a freeze set (lego and
ficus from set f2, ship and drums from r1: each scene's fits record and seed-0 model), the reference speed (bench
--reference-speed's record) and a review that accepts each by hash. The meshes' build (hull.py on the data) is
replaced by a stub that returns small meshes whose hashes the fits records name. numpy only.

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
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import freezepkg  # noqa: E402
import refcommon  # noqa: E402
import gatefit  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

MESHES = {scene: tetmesh.build(40, seed=7 + k) for k, scene in enumerate(freezepkg.SCENES)}


def photo_keys(obj, path="") -> list:
    """Every key under obj that names a test-photo score (PSNR, SSIM, LPIPS, the bar's minima, a fits block); the
    render bar against tetref's own images (freezepkg.QUALITY's keys, decision 12) is not one."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in freezepkg.QUALITY:
                continue
            if any(w in str(k).lower() for w in ("psnr", "ssim", "lpips")) or k == "fits":
                out.append(f"{path}/{k}")
            out += photo_keys(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += photo_keys(v, f"{path}[{i}]")
    return out


def stub_meshes(scratch, fits):
    return dict(MESHES)


class Scratch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.S = S = Path(self.tmp.name) / "scratch"
        code = S / "code"
        (code / "workflows").mkdir(parents=True)
        for d in ("phase0", "reference", "campaign", "node"):
            shutil.copytree(CAMPAIGN / d, code / d, ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("tet-round.json", "tet-round-research.json", "tet-round-overlap.json"):
            shutil.copy(refcommon.workflow_template(CAMPAIGN).with_name(name), code / "workflows")
        self.commit("a" * 40, False)
        self.paths = {}
        for scene, mesh in MESHES.items():
            fset = S / "phase1" / "freeze" / ("f2" if scene in ("lego", "ficus") else "r1")
            fset.mkdir(parents=True, exist_ok=True)
            fits = [{"seed": s, "wall_seconds": 1000.0 + s, "psnr": 26.3 + 0.01 * s, "ssim": 0.914} for s in range(3)]
            (fset / f"{scene}.json").write_text(json.dumps({"scene": scene, "mesh_sha256": mesh.meta["sha256"],
                                                            "fits": fits, "quality": gatefit.thresholds(fits)}))
            T = len(mesh.tets)
            tetloop.save_model(fset / f"{scene}-model.npz", {"density": np.zeros(T), "sh": np.zeros((T, 4, 3))},
                               {"recipe": tetloop.RECIPE, "iterations": 2500, "mesh_sha256": mesh.meta["sha256"]})
            self.paths[f"fits_{scene}"] = fset / f"{scene}.json"
            self.paths[f"model_{scene}"] = fset / f"{scene}-model.npz"
        self.write_speed()
        self.write_review()

    def write_speed(self, **over):
        runs = {s: [100.0 * (k + 1) + r for r in range(5)] for k, s in enumerate(freezepkg.SCENES)}
        speed = {"tool": "bench.py --reference-speed", "runs": 5, "status": "measured",
                 "start_sha256": refcommon.tree_hash(self.S / "code" / "reference" / "start"),
                 "inputs": {s: {"mesh_sha256": MESHES[s].meta["sha256"],
                                "model_sha256": freezepkg.sha256(self.paths[f"model_{s}"])} for s in freezepkg.SCENES},
                 "scenes": {s: {"runs": runs[s], "prepare_seconds": [0.5] * 5, "raw": []} for s in freezepkg.SCENES}}
        speed.update(over)
        path = self.S / "phase1" / "freeze" / "r1" / "reference-speed.json"
        path.write_text(json.dumps(speed))
        self.paths["reference_speed"] = path

    def commit(self, sha: str, dirty: bool):
        (self.S / "code" / "COMMIT").write_text(json.dumps({"commit": sha, "dirty": dirty}))

    def write_review(self, **over):
        review = {"format": freezepkg.REVIEW_FORMAT, "reviewer": "Book", "date": "2026-11-14",
                  "accept": {k: freezepkg.sha256(p) for k, p in self.paths.items()},
                  "paths": {k: str(p.relative_to(self.S)) for k, p in self.paths.items()},
                  "notes": {}, "tolerance_overrides": {}}
        review.update(over)
        self.review = self.S / "review.json"
        self.review.write_text(json.dumps(review))

    def assemble(self):
        return freezepkg.assemble(self.S, "r1", self.review, build=stub_meshes)

    def tearDown(self):
        for dirpath, _, filenames in os.walk(self.tmp.name):
            os.chmod(dirpath, 0o755)
        self.tmp.cleanup()


class AssembleTest(Scratch):
    def test_a_freeze_from_reviewed_inputs(self):
        freeze = self.assemble()
        frozen = self.S / "frozen"
        self.assertEqual(sorted(freezepkg.files_under(frozen)), ["freeze.json", "manifest.json", "meshes/lego.npz"])
        self.assertEqual(freezepkg.files_under(self.S / "frozen-models"), ["lego.npz"])  # the visible scene's
        self.assertEqual(freezepkg.files_under(self.S / "frozen-hidden"),
                         [f"{s}/{f}" for s in ("drums", "ficus", "ship") for f in ("mesh.npz", "model.npz")])
        saved = json.loads((frozen / "freeze.json").read_text())
        self.assertEqual(saved["scenes"]["ship"], {"mesh_sha256": MESHES["ship"].meta["sha256"],
                                                   "model_sha256": freezepkg.sha256(self.paths["model_ship"])})
        self.assertEqual(saved["reference"]["scenes"]["lego"]["ms"], 102.0)  # the median of the runs' medians
        self.assertEqual(saved["reference"]["scenes"]["drums"]["ms"], 402.0)
        # The noise floor: the runs' geometric means vary by about 1%, so the 2% floor holds, not 3 CVs.
        self.assertLess(saved["reference"]["geomean_cv"], 0.02 / 3 + 0.01)
        self.assertEqual(saved["reference"]["min_improvement"], max(0.02, 3 * saved["reference"]["geomean_cv"]))
        self.assertEqual((saved["quality"]["psnr_mean_min"], saved["quality"]["psnr_worst_min"]), (40.0, 35.0))
        self.assertIn("psnr_min", saved["quality"]["fits"]["ship"])  # the fits' test quality, for Part 2
        self.assertEqual(saved["prepare_seconds"], 60.0)
        self.assertEqual((saved["aos_commit"], saved["review_sha256"]), ("a" * 40, freezepkg.sha256(self.review)))
        for f in ("reference/renderchild.py", "reference/preparechild.py", "reference/artifact.py",
                  "reference/tetref/vectorized.py", "reference/start/tetcand/__init__.py"):
            self.assertIn(f, saved["measured_code"])
        for f in ("reference/purity.py", "reference/tetloop.py", "reference/gradchild.py"):
            self.assertNotIn(f, saved["measured_code"])
        for d in ("frozen", "frozen-models", "frozen-hidden"):
            self.assertEqual(freezepkg.writable_anywhere(self.S / d), [])
        self.assertEqual(freezepkg.check(self.S), [])
        self.assertEqual(freeze["inputs"]["model_lego"], json.loads(self.review.read_text())["accept"]["model_lego"])

    def test_refusals(self):
        def fits(scene, **fields):
            path = self.paths[f"fits_{scene}"]
            path.write_text(json.dumps(dict(json.loads(path.read_text()), **fields)))
            self.write_review()

        cases = [
            ("hashes to", lambda: self.paths["fits_lego"].write_text(self.paths["fits_lego"].read_text() + " ")),
            ("tolerance_overrides must be {}", lambda: self.write_review(tolerance_overrides={"x": 1})),
            ("dirty tree", lambda: self.commit("a" * 40, True)),
            ("no path inside the scratch", lambda: self.write_review(paths={"fits_lego": "/etc/x"})),
            ("not 5 measured runs", lambda: (self.write_speed(runs=3), self.write_review())),
            ("another start package", lambda: (self.write_speed(start_sha256="0" * 64), self.write_review())),
            ("these four scenes", lambda: (self.write_speed(inputs={}), self.write_review())),
        ]
        for want, setup in cases:
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                setup()
                with self.assertRaisesRegex(ValueError, want):
                    self.assemble()

    def test_the_meshes_are_held_to_the_size_freeze_and_the_fits(self):
        with mock.patch.object(freezepkg, "SCENES", ("lego",)):
            fits = {"lego": {"mesh_sha256": "0" * 64}}
            with mock.patch("hull.build", return_value=MESHES["lego"]):
                with self.assertRaisesRegex(ValueError, "not freeze-size.json's"):
                    freezepkg.build_meshes(self.S, fits)

    def test_a_model_not_of_the_frozen_recipe(self):
        T = len(MESHES["ship"].tets)
        tetloop.save_model(self.paths["model_ship"], {"density": np.zeros(T), "sh": np.zeros((T, 4, 3))},
                           {"recipe": dict(tetloop.RECIPE, iterations=10), "mesh_sha256": MESHES["ship"].meta["sha256"]})
        self.write_speed()
        self.write_review()
        with self.assertRaisesRegex(ValueError, "frozen recipe"):
            self.assemble()

    def test_a_freeze_is_made_once(self):
        self.assemble()
        with self.assertRaisesRegex(ValueError, "exists"):
            self.assemble()


class FittedTest(Scratch):
    """Decision 25: the reference is each scene's own fit on a refined mesh, which hull.py cannot rebuild. The
    meshes are inputs accepted by sha256, the models must be in the vertex layout, and an earlier freeze's
    reference block can be kept as history."""

    def setUp(self):
        super().setUp()
        S = self.S
        fset = S / "phase2" / "reference"
        fset.mkdir(parents=True)
        for scene, mesh in MESHES.items():
            tetmesh.save(mesh, fset / f"{scene}-mesh.npz")
            V = len(mesh.vertices)
            tetloop.save_model(fset / f"{scene}-model.npz",
                               {"vertex_log_density": np.zeros(V), "vertex_sh": np.zeros((V, 4, 3))},
                               {"recipe": {"own": scene}, "iterations": 40000, "mesh_sha256": mesh.meta["sha256"]})
            (fset / f"{scene}.json").write_text(json.dumps({"scene": scene, "mesh_sha256": mesh.meta["sha256"],
                                                            "quality": {"test": {"psnr": 30.0}}}))
            self.paths[f"mesh_{scene}"] = fset / f"{scene}-mesh.npz"
            self.paths[f"model_{scene}"] = fset / f"{scene}-model.npz"
            self.paths[f"fits_{scene}"] = fset / f"{scene}.json"
        old = {"format": freezepkg.FORMAT, "set": "r1", "reference": {"scenes": {"lego": {"ms": 900.0}}}}
        (fset / "old-freeze.json").write_text(json.dumps(old))
        self.paths["history"] = fset / "old-freeze.json"
        self.write_speed()
        self.write_review(meshes="fitted")

    def no_build(self, scratch, fits):
        raise AssertionError("fitted meshes are not rebuilt")

    def test_a_fitted_freeze(self):
        freeze = freezepkg.assemble(self.S, "hq1", self.review, build=self.no_build)
        saved = json.loads((self.S / "frozen" / "freeze.json").read_text())
        self.assertEqual(saved["meshes"], "fitted")
        self.assertEqual(saved["history"], {"reference": {"scenes": {"lego": {"ms": 900.0}}}, "set": "r1",
                                            "freeze_sha256": freezepkg.sha256(self.paths["history"])})
        self.assertEqual(saved["reference"]["scenes"]["lego"]["ms"], 102.0)  # measured on these models
        # No test-photo number in frozen/ (every agent reads freeze.json): the fits' quality is in frozen-fits/.
        self.assertEqual(photo_keys(saved), [])
        self.assertNotIn("fits", saved["quality"])
        fits_file = self.S / "frozen-fits" / "fits.json"
        self.assertEqual(saved["fits_sha256"], freezepkg.sha256(fits_file))
        self.assertEqual(json.loads(fits_file.read_text())["ship"], {"test": {"psnr": 30.0}})
        self.assertEqual(freezepkg.writable_anywhere(self.S / "frozen-fits"), [])
        for s in freezepkg.SCENES:
            self.assertIn(f"mesh_{s}", freeze["inputs"])
        self.assertEqual(freezepkg.sha256(self.S / "frozen-hidden" / "ship" / "model.npz"),
                         freezepkg.sha256(self.paths["model_ship"]))
        self.assertEqual(tetmesh.load(self.S / "frozen-hidden" / "ship" / "mesh.npz").meta["sha256"],
                         MESHES["ship"].meta["sha256"])
        self.assertEqual(freezepkg.check(self.S), [])

    def test_part2_on_a_fitted_freeze(self):
        """--part2 takes the fits' quality from frozen-fits/ (held to fits_sha256) into the gate's photo.json, and
        frozen.p2/freeze.json, which every agent reads, holds no test-photo number."""
        freezepkg.assemble(self.S, "hq1", self.review, build=self.no_build)
        self.old = json.loads((self.S / "frozen" / "freeze.json").read_text())
        staged = {"stages": {f"hidden/{s}-test": {"tree_sha256": s[0] * 64} for s in freezepkg.SCENES}}
        (self.S / "staged.json").write_text(json.dumps(staged))
        self.paths = {}
        Part2Test.write_photo(self)
        Part2Test.write_start(self)
        Part2Test.write_p2_review(self)
        freezepkg.part2(self.S, "p2", self.review)
        bar = json.loads((self.S / "frozen-gate.p2" / "photo.json").read_text())
        self.assertEqual(bar["fits"]["ship"], {"test": {"psnr": 30.0}})
        saved = json.loads((self.S / "frozen.p2" / "freeze.json").read_text())
        self.assertEqual(photo_keys(saved), [])
        self.assertEqual((saved["meshes"], saved["history"]["set"]), ("fitted", "r1"))
        # A fits record changed after the freeze: refused.
        for d in ("frozen.p2", "frozen-gate.p2"):
            for dirpath, _, _ in os.walk(self.S / d):
                os.chmod(dirpath, 0o755)
            shutil.rmtree(self.S / d)
        os.chmod(self.S / "frozen-fits", 0o755)
        os.chmod(self.S / "frozen-fits" / "fits.json", 0o644)
        (self.S / "frozen-fits" / "fits.json").write_text("{}")
        with self.assertRaisesRegex(freezepkg.Refused, "fits_sha256"):
            freezepkg.part2(self.S, "p2", self.review)

    def test_refusals(self):
        ship = MESHES["ship"]
        T = len(ship.tets)
        cases = {
            "not its fits record's": lambda: (self.paths["fits_ship"].write_text(json.dumps(
                {"scene": "ship", "mesh_sha256": "0" * 64})), None),
            "not in the vertex layout": lambda: (tetloop.save_model(self.paths["model_ship"], {
                "density": np.zeros(T), "sh": np.zeros((T, 4, 3))}, {"mesh_sha256": ship.meta["sha256"]}), None),
            "hull or fitted": lambda: (None, {"meshes": "voxels"}),
            "not a freeze.json": lambda: (self.paths["history"].write_text("{}"), None),
        }
        for want, make in cases.items():
            with self.subTest(want=want):
                self.setUp()
                _, over = make()
                self.write_speed()  # the inputs' hashes as they now are
                self.write_review(**{"meshes": "fitted", **(over or {})})
                with self.assertRaises(freezepkg.Refused) as e:
                    freezepkg.assemble(self.S, "hq1", self.review, build=self.no_build)
                self.assertIn(want, str(e.exception))
                self.assertFalse((self.S / "frozen").exists())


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
            "ship/model.npz has changed": lambda: self.edit(self.S / "frozen-hidden" / "ship" / "model.npz", b"x"),
            "is writable": lambda: os.chmod(self.S / "frozen" / "freeze.json", 0o644),
            "code/COMMIT is not the manifest's": lambda: self.commit("b" * 40, False),
            "the synced measured code": lambda: (self.S / "code" / "reference" / "renderchild.py").write_text("# x\n"),
            # tet-5's template, as tet-round.json is (a5d6efa's review: the manifest did not name it).
            "workflows/tet-round-research.json has changed":
                lambda: (self.S / "code" / "workflows" / "tet-round-research.json").write_text("{}\n"),
            "workflows/tet-round-research.json is missing":
                lambda: (self.S / "code" / "workflows" / "tet-round-research.json").unlink(),
            "workflows/tet-round-overlap.json has changed":
                lambda: (self.S / "code" / "workflows" / "tet-round-overlap.json").write_text("{}\n"),
        }
        for want, change in cases.items():
            with self.subTest(want=want):
                self.tearDown()
                self.setUp()
                self.assertEqual(freezepkg.check(self.S), [])
                change()
                problems = freezepkg.check(self.S)
                self.assertTrue(any(want in p for p in problems), problems)

    def test_the_manifest_names_both_templates(self):
        code = json.loads((self.S / "frozen" / "manifest.json").read_text())["code"]
        for name in ("tet-round.json", "tet-round-research.json", "tet-round-overlap.json"):
            self.assertEqual(code[f"workflows/{name}"], freezepkg.sha256(self.S / "code" / "workflows" / name), name)

    def test_a_checkout_reads_both_templates_at_its_root(self):
        # A checkout has no workflows/ beside the code: both come from the repository's root, two levels up. Built
        # here from the synced tree, since the tests themselves run from either layout (the node's is synced).
        repo = Path(self.tmp.name) / "repo"
        code = repo / "bench" / "tet-campaign"
        shutil.copytree(self.S / "code", code, ignore=shutil.ignore_patterns("workflows"))
        (repo / "workflows").mkdir()
        for name in ("tet-round.json", "tet-round-research.json", "tet-round-overlap.json"):
            (repo / "workflows" / name).write_bytes((self.S / "code" / "workflows" / name).read_bytes() + b"\n")
        hashes = freezepkg.code_hashes(code)
        for name in ("tet-round.json", "tet-round-research.json", "tet-round-overlap.json"):
            self.assertEqual(hashes[f"workflows/{name}"], freezepkg.sha256(repo / "workflows" / name))
            self.assertNotEqual(hashes[f"workflows/{name}"], freezepkg.sha256(self.S / "code" / "workflows" / name))

    def test_a_missing_field(self):
        path = self.S / "frozen" / "freeze.json"
        freeze = json.loads(path.read_text())
        del freeze["reference"]["min_improvement"]
        self.edit(path, json.dumps(freeze).encode())
        problems = freezepkg.check(self.S)
        self.assertIn("freeze.json has no reference.min_improvement", problems)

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
        for rel in ("freeze.json", "meshes/lego.npz"):
            self.assertEqual(freezepkg.sha256(nxt / rel), freezepkg.sha256(self.S / "frozen" / rel), rel)
        m = json.loads((nxt / "manifest.json").read_text())
        self.assertEqual((m["commit"], m["code_updates"][0]["reason"]), ("c" * 40, "purity: a new banned name"))
        # Swapped in by hand, it checks.
        os.chmod(self.S, 0o755)
        (self.S / "frozen").rename(self.S / "frozen.old")
        nxt.rename(self.S / "frozen")
        self.assertEqual(freezepkg.check(self.S), [])

    def test_a_template_change_is_a_code_update_and_then_checked(self):
        # tet-5's template is outside the measured code: a code update takes it, and --check holds it from then on.
        research = self.S / "code" / "workflows" / "tet-round-research.json"
        research.write_text(research.read_text().replace("tet-round-research", "tet-round-research-2"))
        self.commit("d" * 40, False)
        self.write_review(code_update={"commit": "d" * 40, "reason": "tet-5's template"})
        freezepkg.code_only(self.S, self.review)
        m = json.loads((self.S / "frozen.next" / "manifest.json").read_text())
        self.assertEqual(m["code"]["workflows/tet-round-research.json"], freezepkg.sha256(research))
        os.chmod(self.S, 0o755)
        (self.S / "frozen").rename(self.S / "frozen.old")
        (self.S / "frozen.next").rename(self.S / "frozen")
        self.assertEqual(freezepkg.check(self.S), [])
        research.write_text("{}\n")
        self.assertIn("code: workflows/tet-round-research.json has changed", freezepkg.check(self.S))
        research.unlink()
        self.assertTrue(any("workflows/tet-round-research.json is missing" in p for p in freezepkg.check(self.S)))

    def test_a_code_update_needs_both_templates(self):
        (self.S / "code" / "workflows" / "tet-round-research.json").unlink()
        self.commit("c" * 40, False)
        self.write_review(code_update={"commit": "c" * 40, "reason": "x"})
        with self.assertRaisesRegex(ValueError, "tet-round-research.json is missing"):
            freezepkg.code_only(self.S, self.review)
        self.assertFalse((self.S / "frozen.next").exists())

    def test_a_change_in_the_measured_code_needs_a_new_freeze(self):
        (self.S / "code" / "reference" / "renderchild.py").write_text("# changed\n")
        self.commit("c" * 40, False)
        self.write_review(code_update={"commit": "c" * 40, "reason": "x"})
        with self.assertRaisesRegex(ValueError, "measured code changed"):
            freezepkg.code_only(self.S, self.review)



class Part2Test(Scratch):
    """--part2: Part 1's freeze carried over, with the photo bar, the guard, the start and Part 2's budgets."""

    def setUp(self):
        super().setUp()
        self.assemble()
        S = self.S
        self.old = json.loads((S / "frozen" / "freeze.json").read_text())
        staged = {"stages": {f"hidden/{s}-test": {"tree_sha256": s[0] * 64} for s in freezepkg.SCENES}}
        (S / "staged.json").write_text(json.dumps(staged))
        p2 = S / "phase2"
        p2.mkdir()
        self.paths = {}
        self.write_photo()
        self.write_start()
        self.write_p2_review()

    def write_photo(self, **over):
        rows = {s: {"psnr": 25.0 + k, "ssim": 0.9, "views": 200, "psnr_min": 25.0 + k - 0.5, "ssim_min": 0.9 - 0.01,
                    "test_sha256": s[0] * 64, **self.old["scenes"][s]} for k, s in enumerate(freezepkg.SCENES)}
        photo = {"tool": "photobar.py", "bar": {"psnr_db": 0.5, "ssim": 0.01}, "scenes": rows, "passed": True}
        photo.update(over)
        path = self.S / "phase2" / "photobar.json"
        path.write_text(json.dumps(photo))
        self.paths["photo_bar"] = path

    def write_start(self, **over):
        ms = {s: self.old["reference"]["scenes"][s]["ms"] / 10.0 for s in freezepkg.SCENES}
        speed = {"tool": "bench.py --reference-speed", "runs": 5, "status": "measured",
                 "start_sha256": refcommon.tree_hash(self.S / "code" / "reference" / "start2"),
                 "inputs": self.old["scenes"],
                 "scenes": {s: {"runs": [ms[s]] * 5, "prepare_seconds": [0.5] * 5, "raw": []} for s in freezepkg.SCENES}}
        speed.update(over)
        path = self.S / "phase2" / "start-speed.json"
        path.write_text(json.dumps(speed))
        self.paths["start_speed"] = path

    def write_p2_review(self, **over):
        review = {"format": freezepkg.REVIEW_FORMAT, "reviewer": "Book", "date": "2026-11-19",
                  "accept": {k: freezepkg.sha256(p) for k, p in self.paths.items()},
                  "paths": {k: str(p.relative_to(self.S)) for k, p in self.paths.items()},
                  "guard": {"db": 1.0, "cap": 50.0}, "notes": {}, "tolerance_overrides": {}}
        review.update(over)
        self.review = self.S / "review-p2.json"
        self.review.write_text(json.dumps(review))

    def test_a_part2_freeze(self):
        freeze = freezepkg.part2(self.S, "p2", self.review)
        nxt, gate = self.S / "frozen.p2", self.S / "frozen-gate.p2"
        self.assertEqual(sorted(freezepkg.files_under(nxt)), ["freeze.json", "manifest.json", "meshes/lego.npz"])
        self.assertEqual(freezepkg.sha256(nxt / "meshes" / "lego.npz"),
                         freezepkg.sha256(self.S / "frozen" / "meshes" / "lego.npz"))
        saved = json.loads((nxt / "freeze.json").read_text())
        bar = json.loads((gate / "photo.json").read_text())
        self.assertEqual({**saved, "photo_bar": bar}, json.loads(json.dumps(freeze)))
        # No number measured against the test photos in freeze.json, which every agent reads: the bar and the fits'
        # test scores are in frozen-gate/, the verifier's and the gate's.
        self.assertNotIn("photo", saved)
        self.assertNotIn("quality", saved)
        self.assertEqual(photo_keys(saved), [])
        self.assertEqual(bar["scenes"]["ship"]["psnr_min"], 27.0 - 0.5)
        self.assertEqual(bar["scenes"]["ship"]["test_sha256"], "s" * 64)
        self.assertIn("psnr_min", bar["fits"]["ship"])
        self.assertEqual(freezepkg.writable_anywhere(gate), [])
        self.assertIn("photo.json", json.loads((nxt / "manifest.json").read_text())["gate"])
        self.assertEqual((saved["format"], saved["part"], saved["set"]), (freezepkg.FORMAT_P2, 2, "p2"))
        self.assertEqual((saved["scenes"], saved["reference"]), (self.old["scenes"], self.old["reference"]))
        self.assertEqual(saved["guard"], {"db": 1.0, "cap": 50.0})
        self.assertEqual(saved["start"]["sha256"], refcommon.tree_hash(self.S / "code" / "reference" / "start2"))
        self.assertAlmostEqual(saved["start"]["speedup"], 10.0)
        self.assertAlmostEqual(saved["start"]["scenes"]["drums"]["speedup"], 10.0)
        self.assertEqual((saved["prepare_seconds"], saved["agent_prepare_seconds"]), (3600.0, 180.0))
        import artifact
        lego = MESHES["lego"]
        self.assertEqual(saved["artifact"]["max_bytes"]["lego"], artifact.cap(len(lego.vertices), len(lego.tets)))
        for f in ("reference/prepare.py", "reference/quality.py", "reference/start2/tetcand/__init__.py",
                  "reference/artifact.py"):
            self.assertIn(f, saved["measured_code"])
        self.assertEqual(saved["part1"]["freeze_sha256"], freezepkg.sha256(self.S / "frozen" / "freeze.json"))
        self.assertEqual(freezepkg.writable_anywhere(nxt), [])
        for f in ("reference/bench.py", "reference/build.py", "reference/buildchild.py", "reference/renderqual.py",
                  "reference/photobar.py", "reference/refcommon.py"):
            self.assertIn(f, saved["measured_code"])  # timing, flags and judging: a new freeze, never a code update
        # Swapped in by hand, it checks; Part 1's is kept aside.
        os.chmod(self.S, 0o755)
        (self.S / "frozen").rename(self.S / "frozen-part1")
        nxt.rename(self.S / "frozen")
        self.assertIn("gate: photo.json is missing", freezepkg.check(self.S))  # frozen-gate not yet in place
        gate.rename(self.S / "frozen-gate")
        self.assertEqual(freezepkg.check(self.S), [])
        os.chmod(self.S / "frozen-gate", 0o755)
        os.chmod(self.S / "frozen-gate" / "photo.json", 0o644)
        (self.S / "frozen-gate" / "photo.json").write_text("{}")
        self.assertIn("gate: photo.json has changed", freezepkg.check(self.S))
        (self.S / "frozen-gate" / "photo.json").write_text(json.dumps(bar, indent=1, sort_keys=True) + "\n")
        freezepkg.read_only(self.S / "frozen-gate")
        self.assertEqual(freezepkg.check(self.S), [])
        # And a code update is taken on it as on Part 1's.
        (self.S / "code" / "reference" / "purity.py").write_text("# a rule\n")
        self.commit("c" * 40, False)
        self.write_review(code_update={"commit": "c" * 40, "reason": "purity"})
        self.assertIn("frozen.next", freezepkg.code_only(self.S, self.review)["into"])

    def test_verify_once_is_the_reviews_to_opt_in(self):
        self.assertNotIn("verify_once", freezepkg.part2(self.S, "p2", self.review))  # absent: as before
        for path in (self.S / "frozen.p2", self.S / "frozen-gate.p2"):
            for dirpath, _, _ in os.walk(path):
                os.chmod(dirpath, 0o755)
            shutil.rmtree(path)
        self.write_p2_review(verify_once=True)
        self.assertIs(freezepkg.part2(self.S, "p2", self.review)["verify_once"], True)

    def test_refusals(self):
        cases = [
            (lambda: self.write_p2_review(guard={}), "no guard"),
            (lambda: (self.write_photo(passed=False), self.write_p2_review()), "not a passed measurement"),
            (lambda: (self.write_photo(scenes={**json.loads(self.paths["photo_bar"].read_text())["scenes"],
                                               "ship": {**json.loads(self.paths["photo_bar"].read_text())["scenes"]["ship"],
                                                        "test_sha256": "x"}}),
                      self.write_p2_review()), "staged test split"),
            (lambda: (self.write_start(start_sha256="x"), self.write_p2_review()), "another package"),
            (lambda: (self.write_photo(scenes={**json.loads(self.paths["photo_bar"].read_text())["scenes"],
                                               "ship": {**json.loads(self.paths["photo_bar"].read_text())["scenes"]["ship"],
                                                        "psnr_min": 0.95 * 27.0}}),
                      self.write_p2_review()), "not decision 24's"),
            (lambda: (self.write_start(runs=2), self.write_p2_review()), "5 measured runs"),
            (lambda: self.paths["photo_bar"].write_text("{}"), "does the review accept"),
        ]
        for make, want in cases:
            with self.subTest(want=want):
                self.setUp()
                make()
                with self.assertRaises(freezepkg.Refused) as e:
                    freezepkg.part2(self.S, "p2", self.review)
                if want != "does the review accept":
                    self.assertIn(want, str(e.exception))
                self.assertFalse((self.S / "frozen.p2").exists())
        self.setUp()
        freezepkg.part2(self.S, "p2", self.review)
        with self.assertRaisesRegex(freezepkg.Refused, "exists"):
            freezepkg.part2(self.S, "p2", self.review)

    def test_the_check_wants_part2s_fields(self):
        freezepkg.part2(self.S, "p2", self.review)
        os.chmod(self.S, 0o755)
        (self.S / "frozen").rename(self.S / "frozen-part1")
        (self.S / "frozen.p2").rename(self.S / "frozen")
        (self.S / "frozen-gate.p2").rename(self.S / "frozen-gate")
        f = self.S / "frozen" / "freeze.json"
        os.chmod(self.S / "frozen", 0o755)
        os.chmod(f, 0o644)
        data = json.loads(f.read_text())
        del data["guard"]["cap"]
        f.write_text(json.dumps(data))
        self.assertIn("freeze.json has no guard.cap", freezepkg.check(self.S))

if __name__ == "__main__":
    unittest.main()
