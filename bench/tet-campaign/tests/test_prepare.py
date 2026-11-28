"""reference/prepare.py, Part 2's gate check prepare-<scene>, with test_renderqual's stub python for the prepare
child. No torch, no card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_prepare.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import unittest
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import artifact  # noqa: E402
import prepare  # noqa: E402
import refcommon  # noqa: E402
import tetmesh  # noqa: E402
import test_renderqual  # noqa: E402


class PrepareTest(test_renderqual.Fixture):
    def check(self, behaviour: str = "", scene=None, out=None, **kw) -> dict:
        self.calls = []
        report = prepare.check(self.cand, self.build, self.frozen, scene or self.scenes[0],
                               out or self.base / "gate" / "prepared" / "lego", "cpu",
                               test_renderqual.no_confinement(self.calls), str(self.stub(behaviour)),
                               health=lambda: True, **kw)
        json.dumps(report)
        return report

    def test_a_prepared_artifact(self):
        out = self.base / "gate" / "prepared" / "lego"
        report = self.check()
        self.assertTrue(report["passed"], report["reason"])
        mesh = tetmesh.load(self.scenes[0][1])
        self.assertEqual((report["check"], report["scene"], report["budget_seconds"], report["infrastructure"]),
                         ("prepare-lego", "lego", 3600.0, None))
        self.assertEqual((report["artifact"]["tets"], report["artifact"]["max_bytes"], report["artifact_dir"]),
                         (len(mesh.tets), artifact.size(len(mesh.vertices), len(mesh.tets)), str(out)))
        self.assertEqual(report["artifact_sha256"], refcommon.tree_hash(out))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["mesh.npz", "params.npz"])
        self.assertFalse(os.stat(out / "mesh.npz").st_mode & stat.S_IWUSR)  # read-only, as the archive's copy
        # The child's scratch is gone; it read the build, the mesh and the model, never a photo.
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["lego"])
        read = self.calls[0]["read"]
        self.assertTrue(any(p.endswith("lego-model.npz") for p in read))
        self.assertFalse(any("test" in p for p in read))
        # Bound to what made it: the candidate's tree hash and the build's build.json.
        self.assertEqual((report["candidate_sha256"], report["build_sha256"]),
                         (refcommon.tree_hash(self.cand), refcommon.file_sha256(self.build / "build.json")))
        # prepared() hands renderqual and bench the same artifact, held to its hash.
        path = self.base / "prepare-lego.json"
        path.write_text(json.dumps(report))
        art, row = prepare.prepared("lego", path, report["artifact"]["max_bytes"])
        self.assertEqual((art, row["artifact_sha256"], row["budget_seconds"]), (out, report["artifact_sha256"], 3600.0))
        with self.assertRaisesRegex(ValueError, "not a passed prepare of ficus"):
            prepare.prepared("ficus", path, 10 ** 9)
        with self.assertRaisesRegex(ValueError, "more than the reference model's"):
            prepare.prepared("lego", path, 10)
        prepare.prepared("lego", path, 10 ** 9, self.cand, self.build)
        other = self.base / "other"
        (other / "tetcand").mkdir(parents=True)
        (other / "tetcand" / "__init__.py").write_text("# another\n")
        with self.assertRaisesRegex(ValueError, "prepared from another candidate"):
            prepare.prepared("lego", path, 10 ** 9, other, self.build)
        path.write_text(json.dumps({**report, "build_sha256": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "prepared by another build"):
            prepare.prepared("lego", path, 10 ** 9, self.cand, self.build)
        path.write_text(json.dumps({**report, "build_sha256": None, "kept": True}))  # a re-gate's kept artifact
        self.assertTrue(prepare.prepared("lego", path, 10 ** 9, self.cand, self.build)[1]["kept"])

    def test_the_kept_artifact_is_written_afresh(self):
        # The child's files are checked, then their arrays written anew: a byte the child added after the trusted
        # save is refused, and none of the child's files is what the gate keeps.
        out = self.base / "gate" / "prepared" / "lego"
        report = self.check("tamper", out=out)
        self.assertFalse(report["passed"])
        self.assertIn("mesh.npz is not exactly its arrays", report["reason"])
        self.assertFalse(out.exists())
        import artifact as art
        with mock.patch.object(art, "resave", wraps=art.resave) as resave:
            report = self.check(out=self.base / "g2" / "lego")
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual(resave.call_count, 1)
        self.assertEqual(resave.call_args.args[1], self.base / "g2" / "lego")

    def test_the_budget_is_the_gates_and_its_child_is_told(self):
        logged = []
        import childrun
        real = childrun.prepare
        with mock.patch.object(childrun, "prepare", side_effect=lambda *a, **kw: (logged.append(a), real(*a, **kw))[1]):
            self.assertTrue(self.check()["passed"])
        self.assertEqual(logged[0][-1], 3600.0)
        test_renderqual.write_freeze(self.frozen, self.scenes, prepare_seconds=1.0)
        report = self.check("slow", out=self.base / "slow" / "lego")
        self.assertFalse(report["passed"])
        self.assertIn("prepare: prepare over 1 s", report["reason"])
        self.assertIsNone(report["infrastructure"])

    def test_refusals(self):
        for behaviour, want in (("crash", "prepare: "), ("voxel", "prepare: "),
                                ("bigger", "more than the reference model's")):
            with self.subTest(behaviour=behaviour):
                out = self.base / "gate" / behaviour / "lego"
                report = self.check(behaviour, out=out)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])
                self.assertFalse(out.exists())
                self.assertEqual(list(out.parent.iterdir()), [])  # the scratch removed too
        self.assertIn("boom in prepare", self.check("crash", out=self.base / "c2" / "lego")["reason"])
        self.assertIn("not the freeze's lego model",
                      self.check(scene=("lego", self.scenes[0][1], self.scenes[1][2]))["reason"])
        self.check()
        self.assertIn("exists", self.check()["reason"])
        (self.cand / "tetcand" / "x.py").write_text("")
        self.assertIn("cannot start", self.check(out=self.base / "c3" / "lego")["reason"])

    def test_the_cli(self):
        with mock.patch("fitrun.subreaper") as sub, mock.patch.object(prepare, "check", return_value={"passed": False}) \
                as check, mock.patch("refcommon.report_to"):
            rc = prepare.main(["--candidate", "/c", "--build", "/b", "--frozen", "/f", "--scene", "lego:/m:/o",
                               "--out", "/g/prepared/lego"])
        self.assertEqual((rc, sub.call_count), (1, 1))
        self.assertEqual(check.call_args.args[3:5], (("lego", Path("/m"), Path("/o")), Path("/g/prepared/lego")))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prepare.main(["--candidate", "/c"])


if __name__ == "__main__":
    unittest.main()
