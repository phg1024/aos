"""reference/artifact.py, the prepared artifact's format (decision 14), and, with torch, the start and honest
packages through preparechild.py and renderchild.py.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_artifact.py'
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import artifact  # noqa: E402
import tetmesh  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def model(mesh, rng) -> dict:
    T = len(mesh.tets)
    return {"vertices": mesh.vertices, "tets": mesh.tets.astype(np.int64), "neighbors": mesh.neighbors.astype(np.int64),
            "density": rng.normal(size=T).astype(np.float32), "sh": rng.normal(size=(T, 4, 3)).astype(np.float32)}


class FormatTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.mesh = tetmesh.build(40, seed=1)
        self.ref = self.mesh.meta["sha256"]
        self.n = 0

    def tearDown(self):
        self.tmp.cleanup()

    def saved(self, arrays: dict) -> Path:
        self.n += 1
        out = self.base / f"a{self.n}"
        out.mkdir()
        artifact.save(arrays, out)
        return out

    def check(self, arrays: dict, reference="ref") -> dict:
        return artifact.check(self.saved(arrays), self.ref if reference == "ref" else reference)

    def test_the_reference_model_passes(self):
        m = model(self.mesh, np.random.default_rng(0))
        report = self.check(m)
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual((report["tets"], report["per_tet_values"], report["aux_bytes"], report["same_mesh"]),
                         (len(self.mesh.tets), 13, 0, True))
        loaded = artifact.load(self.base / "a1")
        self.assertEqual(sorted(loaded), ["aux", "density", "neighbors", "sh", "tets", "vertices"])
        np.testing.assert_array_equal(loaded["sh"], m["sh"])
        # An acceleration structure within the cap, and a per-tet equivalent of the reference's parameters.
        cap = sum(m[k].nbytes for k in artifact.MESH_KEYS)
        ok = {**{k: m[k] for k in artifact.MESH_KEYS}, "sigma": np.ones(len(m["tets"]), np.float16),
              "rgb": np.zeros((len(m["tets"]), 3), np.float32), "aux": {"order": np.arange(cap // 16, dtype=np.int64)}}
        report = self.check(ok)
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual((report["per_tet_values"], report["aux_bytes"]), (4, (cap // 16) * 8))

    def test_refusals(self):
        m = model(self.mesh, np.random.default_rng(1))
        T = len(m["tets"])
        flipped = m["tets"].copy()
        flipped[0, [0, 1]] = flipped[0, [1, 0]]
        repeated = m["tets"].copy()
        repeated[0, 1] = repeated[0, 0]
        wrong_neighbors = m["neighbors"].copy()
        wrong_neighbors[0, 0] = -1 if wrong_neighbors[0, 0] >= 0 else 0
        moved = m["vertices"].copy()
        moved[0] += 1e-3
        cap = sum(m[k].nbytes for k in artifact.MESH_KEYS)
        cases = {
            "volume": dict(m, tets=flipped),
            "repeats a vertex": dict(m, tets=repeated),
            "conforming": dict(m, neighbors=wrong_neighbors),
            "not the reference's": dict(m, vertices=moved),
            "names a vertex": dict(m, tets=np.where(m["tets"] == 0, len(m["vertices"]), m["tets"])),
            "more than 16": dict(m, features=np.zeros((T, 8), np.float32)),
            "rows": dict(m, density=m["density"][:-1]),
            "finite floats": dict(m, sh=np.full_like(m["sh"], np.nan)),
            "no per-tet": {k: m[k] for k in artifact.MESH_KEYS},
            # decision 14: a scene baked into a dense voxel grid, more than the mesh arrays' own bytes
            "aux holds": dict(m, aux={"voxels": np.zeros(cap // 4 + 1, np.float32)}),
        }
        for want, arrays in cases.items():
            with self.subTest(want=want):
                report = self.check(arrays)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])
        # Part 2 takes any valid tet mesh: the moved vertex passes with no reference mesh.
        self.assertTrue(self.check(dict(m, vertices=moved), reference=None)["passed"])

    def test_nothing_else_in_the_artifact(self):
        m = model(self.mesh, np.random.default_rng(2))
        out = self.saved(m)
        (out / "image.png").write_bytes(b"baked")
        self.assertIn("all plain files", artifact.check(out, self.ref)["reason"])
        (out / "image.png").unlink()
        (out / "sub").mkdir()
        self.assertFalse(artifact.check(out, self.ref)["passed"])
        (out / "sub").rmdir()
        os.symlink(out / "mesh.npz", out / "aux.npz")
        self.assertIn("aux.npz", artifact.check(out, self.ref)["reason"])
        (out / "aux.npz").unlink()
        (out / "tets.npz").unlink()
        self.assertFalse(artifact.check(out, self.ref)["passed"])

    def test_save_refuses_what_is_no_artifact(self):
        m = model(self.mesh, np.random.default_rng(3))
        for bad, want in ((["a list"], "not a dict"), ({"vertices": m["vertices"]}, "has no"),
                          (dict(m, density=[1.0, 2.0]), "tensors or arrays"),
                          (dict(m, aux=[np.zeros(3)]), "aux"), (dict(m, **{"bad key": m["density"]}), "names")):
            with self.subTest(want=want), self.assertRaisesRegex(ValueError, want):
                artifact.save(bad, self.base)


@unittest.skipUnless(HAVE_TORCH, "needs torch (the tet env); CPU")
class ChildrenTest(unittest.TestCase):
    """The start and honest packages through preparechild and renderchild, unconfined, on the CPU (honest
    needs CUDA: it is skipped without it)."""

    def run_child(self, script: str, spec: dict, stdin: str = "") -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", str(CAMPAIGN / "reference" / script), json.dumps(spec)],
                              input=stdin, capture_output=True, text=True, timeout=600)

    def test_the_start_package_renders_as_tetref(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sys.path.insert(0, str(CAMPAIGN / "reference"))
            import build
            self.assertTrue(build.build(CAMPAIGN / "reference" / "start", tmp / "build")["passed"])
            mesh = tetmesh.build(400, seed=2)
            tetmesh.save(mesh, tmp / "mesh.npz")
            m = model(mesh, np.random.default_rng(4))
            np.savez(tmp / "params.npz", density=m["density"], sh=m["sh"])
            for d in ("prep", "art", "cand", "ref"):
                (tmp / d).mkdir()
            r = self.run_child("preparechild.py", {"build": str(tmp / "build"), "mesh": str(tmp / "mesh.npz"),
                                                   "params": str(tmp / "params.npz"), "device": "cpu",
                                                   "out": str(tmp / "prep"), "artifact": str(tmp / "art")}, "n0nce\n")
            self.assertEqual(r.returncode, 0, (tmp / "prep" / "error.txt").read_text() if r.returncode else "")
            self.assertEqual(r.stdout.split("\n")[:3], ["ready", "prepared n0nce", "saved"])
            report = artifact.check(tmp / "art", mesh.meta["sha256"])
            self.assertTrue(report["passed"], report["reason"])
            sys.path.insert(0, str(CAMPAIGN / "reference"))
            import gradcheck
            poses = [gradcheck.look_at(gradcheck.sphere_pose(np.random.default_rng(k), 4.0), [0, 0, 0], 24, 20)
                     for k in range(2)]
            r = self.run_child("renderchild.py", {"build": str(tmp / "build"), "artifact": str(tmp / "art"),
                                                  "device": "cpu", "out": str(tmp / "cand"), "poses": poses})
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            r = self.run_child("renderchild.py", {"renderer": "tetref", "mesh": str(tmp / "mesh.npz"),
                                                  "params": str(tmp / "params.npz"), "dtype": "float32",
                                                  "device": "cpu", "out": str(tmp / "ref"), "poses": poses})
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            for k in range(2):
                a, b = np.load(tmp / "cand" / f"pose-{k}.npy"), np.load(tmp / "ref" / f"pose-{k}.npy")
                self.assertEqual((a.shape, a.dtype), ((20, 24, 3), np.float32))
                np.testing.assert_array_equal(a, b)
            self.assertTrue(json.loads((tmp / "cand" / "results.json").read_text())["inputs_unchanged"])
            del torch


if __name__ == "__main__":
    unittest.main()
