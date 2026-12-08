"""Verify once (freeze.json "verify_once", Ch 15 intervention 1 (b)): each artifact's bytes judged by artifact.check
once a gate. prepare checks the child's files in full and holds the resaved copy to the checked arrays
(artifact.rewritten); prepared() holds an artifact to its hash and relies on its report's recorded pass, if that
report was made under the same freeze. Without the flag every check runs as before. With test_renderqual's and
test_bench's stub pythons: no torch, no card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_verifyonce.py'
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import artifact  # noqa: E402
import bench  # noqa: E402
import prepare  # noqa: E402
import refcommon  # noqa: E402
import test_bench  # noqa: E402
import test_renderqual  # noqa: E402


def stripped(report: dict) -> dict:
    """A report less what moves with timing (prepare_seconds, the child's seconds) and where it was written."""
    out = {k: v for k, v in report.items() if k not in ("prepare_seconds", "artifact_dir")}
    if isinstance(out.get("prepare"), dict):
        out["prepare"] = {k: v for k, v in out["prepare"].items() if k != "seconds"}
    return out


def counting():
    """artifact.check, counted: (the patch, the list of directories it was called on)."""
    seen = []
    real = artifact.check

    def check(out, max_bytes):
        seen.append(Path(out))
        return real(out, max_bytes)
    return mock.patch.object(artifact, "check", side_effect=check), seen


def set_verify_once(frozen: Path, on: bool) -> None:
    path = frozen / "freeze.json"
    freeze = json.loads(path.read_text())
    freeze.pop("verify_once", None)
    if on:
        freeze["verify_once"] = True
    path.write_text(json.dumps(freeze))


class RewrittenTest(test_renderqual.Fixture):
    def artifact_pair(self):
        src = self.base / "src"
        src.mkdir()
        mesh_path = self.scenes[0][1]
        import tetmesh
        mesh = tetmesh.load(mesh_path)
        T, V = len(mesh.tets), len(mesh.vertices)
        artifact.save({"vertices": mesh.vertices.astype(np.float32), "tets": mesh.tets,
                       "density": np.zeros(T, np.float32), "sh": np.zeros((T, 4, 3), np.float32)}, src)
        self.assertTrue(artifact.check(src, None)["passed"])
        out = self.base / "out"
        artifact.resave(src, out)
        return src, out

    def test_a_resaved_copy_is_the_checked_arrays(self):
        src, out = self.artifact_pair()
        self.assertIsNone(artifact.rewritten(src, out))

    def test_what_it_refuses(self):
        src, out = self.artifact_pair()
        with open(out / "mesh.npz", "ab") as f:
            f.write(b"\0")
        self.assertIn("mesh.npz is not exactly its arrays", artifact.rewritten(src, out))
        shutil.rmtree(out)
        artifact.resave(src, out)
        arrays = artifact.load(out)
        arrays["density"] = arrays["density"] + 1
        np.savez(out / "params.npz", density=arrays["density"], sh=arrays["sh"])
        self.assertEqual(artifact.rewritten(src, out), "density is not the checked array")
        (out / "extra").write_text("")
        self.assertIn("exactly mesh.npz and params.npz", artifact.rewritten(src, out))
        self.assertIn("exactly mesh.npz and params.npz", artifact.rewritten(src, self.base / "missing"))


class PrepareOnceTest(test_renderqual.Fixture):
    def prepare_all(self, tag: str, behaviour: str = "") -> dict:
        return {name: prepare.check(self.cand, self.build, self.frozen, (name, mesh, model), self.base / tag / name,
                                    "cpu", test_renderqual.no_confinement([]), str(self.stub(behaviour)),
                                    health=lambda: True)
                for name, mesh, model in self.scenes}

    def test_the_same_reports_with_one_check_a_scene(self):
        patch, seen = counting()
        with patch:
            serial = self.prepare_all("serial")
        self.assertEqual(len(seen), 2 * len(self.scenes))  # without the flag: before and after resave, as before
        set_verify_once(self.frozen, True)
        patch, seen = counting()
        with patch:
            once = self.prepare_all("once")
        self.assertEqual(len(seen), len(self.scenes))  # the child's files, once
        self.assertTrue(all(".prepare-" in str(p) for p in seen))
        for name in serial:
            self.assertTrue(serial[name]["passed"], serial[name]["reason"])
            # freeze_sha256 differs with the freeze's flag; everything else, the artifact's hash among it, is equal.
            a, b = stripped(serial[name]), stripped(once[name])
            self.assertNotEqual(a.pop("freeze_sha256"), b.pop("freeze_sha256"))
            self.assertEqual(a, b)

    def test_the_same_refusals(self):
        for behaviour in ("tamper", "bigger", "voxel", "crash"):
            with self.subTest(behaviour=behaviour):
                set_verify_once(self.frozen, False)
                serial = self.prepare_all(f"s-{behaviour}", behaviour)
                set_verify_once(self.frozen, True)
                once = self.prepare_all(f"o-{behaviour}", behaviour)
                for name in serial:
                    self.assertFalse(serial[name]["passed"])
                    a, b = stripped(serial[name]), stripped(once[name])
                    a.pop("freeze_sha256"), b.pop("freeze_sha256")
                    self.assertEqual(a, b)

    def test_a_resaved_copy_that_differs_is_refused(self):
        set_verify_once(self.frozen, True)
        real = artifact.resave

        def resave(src, out):
            real(src, out)
            with open(Path(out) / "params.npz", "ab") as f:
                f.write(b"\0")
        with mock.patch.object(artifact, "resave", side_effect=resave):
            report = self.prepare_all("bad")["lego"]
        self.assertFalse(report["passed"])
        self.assertIn("artifact: written afresh: params.npz is not exactly its arrays", report["reason"])


class PreparedOnceTest(test_renderqual.Fixture):
    def setUp(self):
        super().setUp()
        set_verify_once(self.frozen, True)
        self.values = prepare.freeze(self.frozen)
        self.reports = self.prepared()

    def test_a_bound_report_is_not_checked_again(self):
        patch, seen = counting()
        with patch:
            art, row = prepare.prepared("lego", self.reports["lego"], 10 ** 9, self.cand, self.build,
                                        checked_under=prepare.checked_under(self.values))
        self.assertEqual(seen, [])
        self.assertEqual(row["artifact_sha256"], refcommon.tree_hash(art))
        # The flag off (checked_under None): the full check, as before.
        patch, seen = counting()
        with patch:
            prepare.prepared("lego", self.reports["lego"], 10 ** 9, self.cand, self.build)
        self.assertEqual(seen, [art])

    def test_an_artifact_changed_after_its_check_is_refused_by_its_hash(self):
        report = json.loads(self.reports["lego"].read_text())
        art = Path(report["artifact_dir"])
        os.chmod(art, 0o755)
        os.chmod(art / "params.npz", 0o644)
        with open(art / "params.npz", "ab") as f:
            f.write(b"\0")
        with self.assertRaisesRegex(ValueError, "lego's artifact hashes to"):
            prepare.prepared("lego", self.reports["lego"], 10 ** 9, self.cand, self.build,
                             checked_under=prepare.checked_under(self.values))

    def test_an_unbound_report_is_checked_in_full(self):
        # A report made under another freeze, or with no freeze named, binds no check this freeze ran: the bytes
        # are checked. Here they fail it (the cap), which the skipped check would not have said.
        report = json.loads(self.reports["lego"].read_text())
        for tag, edit in (("other", {"freeze_sha256": "0" * 64}), ("none", {"freeze_sha256": None})):
            with self.subTest(report=tag):
                path = self.base / f"prepare-{tag}.json"
                path.write_text(json.dumps({**report, **edit}))
                patch, seen = counting()
                with patch, self.assertRaisesRegex(ValueError, "more than the reference model's"):
                    prepare.prepared("lego", path, 10, self.cand, self.build,
                                     checked_under=prepare.checked_under(self.values))
                self.assertEqual(len(seen), 1)

    def test_renderqual_at_the_gate(self):
        patch, seen = counting()
        with patch:
            once = self.run_check(quick=False, prepared=self.reports)
        self.assertTrue(once["passed"], once.get("reason"))
        self.assertEqual(seen, [])  # the prepare checks' passes, held to their hashes
        set_verify_once(self.frozen, False)
        patch, seen = counting()
        with patch:
            serial = self.run_check(quick=False, prepared=self.reports)
        self.assertEqual(len(seen), len(self.scenes))
        # The verdict and every row's verdict are the same (the reports' fresh poses and the freeze's hash differ).
        self.assertEqual((serial["passed"], serial["refused_by"]), (once["passed"], once["refused_by"]))
        self.assertEqual({n: (r["passed"], r["refused_by"]) for n, r in serial["scenes"].items()},
                         {n: (r["passed"], r["refused_by"]) for n, r in once["scenes"].items()})

    def test_an_agents_renderqual_prepares_with_one_check(self):
        patch, seen = counting()
        with patch:
            report = self.run_check(quick=True)
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertEqual(len(seen), len(self.scenes))


class SpeedOnceTest(test_bench.Tmp):
    def gate(self, prepared: dict, rq: Path, build_dir: Path) -> dict:
        scenes = [(s["name"], Path(s["mesh"]), Path(s["model"])) for s in self.scenes]
        work = self.base / "gate-work"
        work.mkdir(exist_ok=True)
        with mock.patch.object(bench, "DRIFT", 100.0):
            return bench.gate(self.candidate, build_dir, self.frozen, scenes, prepared, rq, str(self.stub),
                              test_bench.no_confinement, None, lambda: True, "cpu", workdir=work)

    def test_speed_checks_only_the_drift_artifact_once(self):
        import build
        b = self.base / "gate-build"
        self.assertTrue(build.build(self.candidate, b)["passed"])
        freeze = json.loads((self.frozen / "freeze.json").read_text())
        (self.frozen / "freeze.json").write_text(json.dumps({**freeze, "verify_once": True}))
        prepared = test_bench.BenchTest.prepared(self, b)
        rq = test_bench.BenchTest.renderqual_report(self, prepared)
        patch, seen = counting()
        with patch:
            once = self.gate(prepared, rq, b)
        self.assertTrue(once["passed"], once["reason"])
        self.assertEqual(len(seen), 1)  # the drift check's start artifact, before its resave
        # Off: each scene's artifact again, and the drift artifact twice.
        (self.frozen / "freeze.json").write_text(json.dumps(freeze))
        patch, seen = counting()
        with patch:
            serial = self.gate(prepared, rq, b)
        self.assertTrue(serial["passed"], serial["reason"])
        self.assertEqual(len(seen), len(self.scenes) + 2)
        keys = ("passed", "reason", "infrastructure", "spot_floors")
        self.assertEqual({k: serial[k] for k in keys}, {k: once[k] for k in keys})
        self.assertEqual(sorted(serial["scenes"]), sorted(once["scenes"]))


if __name__ == "__main__":
    unittest.main()
