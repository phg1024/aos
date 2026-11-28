"""reference/simplify.py: the guard calibration's honest simplified models, on small meshes.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_simplify.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import artifact  # noqa: E402
import simplify  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402


class SimplifyTest(unittest.TestCase):
    def setUp(self):
        self.mesh = tetmesh.build(400, seed=3)
        T = len(self.mesh.tets)
        rng = np.random.default_rng(3)
        self.density = rng.normal(size=T).astype(np.float32)
        self.sh = rng.normal(0, 0.3, (T, 4, 3)).astype(np.float32)

    def simplified(self, fraction):
        return simplify.simplify(self.mesh, self.density, self.sh, fraction)

    def test_a_conforming_mesh_of_the_same_region(self):
        total = tetmesh.signed_volumes(self.mesh.vertices, self.mesh.tets).sum()
        for fraction in (0.1, 0.25, 0.5):
            with self.subTest(fraction=fraction):
                mesh, density, sh, stats = self.simplified(fraction)
                T = len(self.mesh.tets)
                self.assertGreaterEqual(stats["removed"], int(fraction * T))
                self.assertLess(stats["removed"], int(fraction * T) + 20)  # it stops once there
                self.assertEqual(len(mesh.tets), T - stats["removed"])
                volumes = tetmesh.signed_volumes(mesh.vertices, mesh.tets)
                self.assertTrue((volumes > 0).all())
                # No overlap and no gap: the tets still fill the cube exactly.
                self.assertAlmostEqual(volumes.sum() / total, 1.0, places=6)
                np.testing.assert_array_equal(tetmesh.face_neighbors(mesh.tets), mesh.neighbors)
                self.assertEqual(mesh.meta["sha256"], tetmesh.arrays_sha256(mesh.vertices, mesh.tets, mesh.neighbors))
                self.assertEqual(int((mesh.neighbors < 0).sum()), int((self.mesh.neighbors < 0).sum()))  # the hull
                # Each kept tet keeps its own parameters.
                np.testing.assert_array_equal(density, self.density[stats["kept"]])
                np.testing.assert_array_equal(sh, self.sh[stats["kept"]])
                self.assertEqual(len(mesh.vertices), int(np.unique(mesh.tets).size))

    def test_hull_vertices_stay(self):
        mesh, _, _, _ = self.simplified(0.5)
        fixed = self.mesh.vertices[simplify.hull_vertices(self.mesh.tets, self.mesh.neighbors)]
        kept = {tuple(v) for v in mesh.vertices.tolist()}
        self.assertTrue(all(tuple(v) in kept for v in fixed.tolist()))

    def test_nothing_removed(self):
        mesh, density, _, stats = self.simplified(0.0)
        self.assertEqual((stats["removed"], stats["collapses"]), (0, 0))
        np.testing.assert_array_equal(mesh.tets, self.mesh.tets)
        np.testing.assert_array_equal(density, self.density)
        with self.assertRaises(ValueError):
            self.simplified(1.0)

    @staticmethod
    def collapse(rows, a, b, vertices):
        """collapse(a, b) on a small complex: (tets removed, the rows after, alive after)."""
        tets = np.array(rows, np.int64)
        incident = [set() for _ in vertices]
        for t, row in enumerate(tets.tolist()):
            for u in row:
                incident[u].add(t)
        alive = np.ones(len(tets), bool)
        n = simplify.collapse(a, b, tets, vertices, incident, alive)
        return n, tets, alive

    def test_the_two_refusals(self):
        # a=0, b=1, c=2, d=3, e=4, f=5, g=6. Tet [a, b, c, d] holds the edge; [b, c, e, g] moves to [a, c, e, g].
        v = np.random.default_rng(0).uniform(-1, 1, (7, 3)).astype(np.float32)
        abcd = [0, 1, 2, 3] if tetmesh.signed_volumes(v, np.array([[0, 1, 2, 3]]))[0] > 0 else [0, 1, 3, 2]
        after = [0, 2, 4, 6] if tetmesh.signed_volumes(v, np.array([[0, 2, 4, 6]]))[0] > 0 else [0, 2, 6, 4]
        good = [1 if u == 0 else u for u in after]          # [b, c, e, g] in the order whose move stays positive
        bad = [good[0], good[1], good[3], good[2]]           # the same tet, the order whose move inverts
        n, tets, alive = self.collapse([abcd, good], 0, 1, v)
        self.assertEqual((n, alive.tolist(), sorted(tets[1].tolist())), (1, [False, True], sorted(after)))
        # The moved tet would come out with a negative volume: a is outside b's star's kernel.
        n, tets, alive = self.collapse([abcd, bad], 0, 1, v)
        self.assertEqual((n, alive.tolist(), tets[1].tolist()), (0, [True, True], bad))
        # The link condition: a and b both see the edge c-e (through [a, c, e, f] and [b, c, e, g]), which is not
        # in lk(ab) = {c-d}; collapsing would fold two tets onto one another.
        acef = [0, 2, 4, 5] if tetmesh.signed_volumes(v, np.array([[0, 2, 4, 5]]))[0] > 0 else [0, 2, 5, 4]
        n, tets, alive = self.collapse([abcd, acef, good], 0, 1, v)
        self.assertEqual((n, alive.tolist(), tets[2].tolist()), (0, [True, True, True], good))
        # Not an edge: no tet holds both.
        self.assertEqual(self.collapse([abcd, good], 3, 4, v)[0], 0)

    def test_the_artifact_rule_passes_it(self):
        mesh, density, sh, _ = self.simplified(0.25)
        with tempfile.TemporaryDirectory() as tmp:
            artifact.save({"vertices": mesh.vertices, "tets": mesh.tets, "neighbors": mesh.neighbors,
                           "density": density, "sh": sh}, Path(tmp))
            report = artifact.check(Path(tmp), artifact.size(len(self.mesh.vertices), len(self.mesh.tets)))
        self.assertTrue(report["passed"], report["reason"])
        self.assertNotEqual(report["mesh_sha256"], self.mesh.meta["sha256"])
        self.assertLess(report["bytes"], report["max_bytes"])

    def test_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            tetmesh.save(self.mesh, base / "mesh.npz")
            tetloop.save_model(base / "model.npz", {"density": self.density, "sh": self.sh},
                               {"mesh_sha256": self.mesh.meta["sha256"]})
            argv = ["--mesh", str(base / "mesh.npz"), "--model", str(base / "model.npz"), "--fraction", "0.25",
                    "--out-mesh", str(base / "s.npz"), "--out-model", str(base / "s-model.npz")]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(simplify.main(argv), 0)
            stats = json.loads(out.getvalue())
            mesh = tetmesh.load(base / "s.npz")
            params, meta = tetloop.load_model(base / "s-model.npz")
            self.assertEqual((len(mesh.tets), len(params["density"])), (stats["tets"], stats["tets"]))
            self.assertEqual(meta["mesh_sha256"], mesh.meta["sha256"])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(simplify.main(argv), 2)  # outputs exist


class VertexLayoutTest(unittest.TestCase):
    """Decision 25's reference layout: a log density and SH per vertex, carried by the kept vertices."""

    def setUp(self):
        self.mesh = tetmesh.build(400, seed=5)
        V = len(self.mesh.vertices)
        rng = np.random.default_rng(5)
        self.params = {"vertex_log_density": rng.normal(-1, 2, V).astype(np.float32),
                       "vertex_sh": rng.normal(0, 0.3, (V, 4, 3)).astype(np.float32)}

    def test_the_kept_vertices_keep_their_parameters(self):
        for fraction in (0.0, 0.25, 0.5):
            with self.subTest(fraction=fraction):
                mesh, params, stats = simplify.simplify_model(self.mesh, self.params, fraction)
                self.assertEqual(stats["layout"], "vertex")
                self.assertEqual(sorted(params), ["vertex_log_density", "vertex_sh"])
                used = stats["used"]
                self.assertEqual((len(used), stats["vertices"]), (len(mesh.vertices), len(mesh.vertices)))
                np.testing.assert_array_equal(mesh.vertices, self.mesh.vertices[used])
                for k in params:
                    np.testing.assert_array_equal(params[k], self.params[k][used])
                    self.assertEqual(params[k].dtype, np.float32)
                # A half-edge collapse removes one vertex (b) and leaves a's position and values.
                self.assertEqual(stats["vertices_before"] - stats["vertices"], stats["collapses"])
                # The same mesh as the per-tet form makes: the parameters never steer a collapse.
                T = len(self.mesh.tets)
                same, _, _, _ = simplify.simplify(self.mesh, np.zeros(T, np.float32),
                                                  np.zeros((T, 4, 3), np.float32), fraction)
                self.assertEqual(mesh.meta["sha256"], same.meta["sha256"])

    def test_the_artifact_rule_passes_it(self):
        mesh, params, _ = simplify.simplify_model(self.mesh, self.params, 0.25)
        cap = artifact.cap(len(self.mesh.vertices), len(self.mesh.tets))
        with tempfile.TemporaryDirectory() as tmp:
            artifact.save({"vertices": mesh.vertices, "tets": mesh.tets, **params}, Path(tmp))
            report = artifact.check(Path(tmp), cap)
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual((report["layout"], report["bytes"]),
                         ("vertex", artifact.size(len(mesh.vertices), len(mesh.tets), "vertex")))

    def test_refusals(self):
        V, T = len(self.mesh.vertices), len(self.mesh.tets)
        with self.assertRaises(ValueError):  # a mix of layouts
            simplify.simplify_model(self.mesh, {**self.params, "density": np.zeros(T, np.float32)}, 0.1)
        with self.assertRaises(ValueError):  # per-tet density with per-vertex colour: no artifact layout
            simplify.simplify_model(self.mesh, {"density": np.zeros(T, np.float32),
                                                "vertex_sh": self.params["vertex_sh"]}, 0.1)
        with self.assertRaises(ValueError):  # another mesh's parameters
            simplify.simplify_model(self.mesh, {k: v[:V - 1] for k, v in self.params.items()}, 0.1)
        with self.assertRaises(ValueError):
            simplify.simplify_model(self.mesh, {"vertex_log_density": self.params["vertex_log_density"],
                                                "vertex_sh": self.params["vertex_sh"][:, :1]}, 0.1)
        with self.assertRaises(ValueError):
            simplify.simplify_model(self.mesh, self.params, 1.0)

    def test_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            tetmesh.save(self.mesh, base / "mesh.npz")
            tetloop.save_model(base / "model.npz", self.params, {"mesh_sha256": self.mesh.meta["sha256"]})
            argv = ["--mesh", str(base / "mesh.npz"), "--model", str(base / "model.npz"), "--fraction", "0.25",
                    "--out-mesh", str(base / "s.npz"), "--out-model", str(base / "s-model.npz")]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(simplify.main(argv), 0)
            stats = json.loads(out.getvalue())
            mesh = tetmesh.load(base / "s.npz")
            params, meta = tetloop.load_model(base / "s-model.npz")
            self.assertEqual((meta["density"], meta["color"], stats["layout"]), ("vertex", "vertex", "vertex"))
            self.assertEqual((len(params["vertex_log_density"]), len(params["vertex_sh"])),
                             (stats["vertices"], len(mesh.vertices)))
            self.assertEqual(meta["mesh_sha256"], mesh.meta["sha256"])
            # A model in no artifact layout (Part 1's sizing alternative): refused before anything is written.
            T = len(self.mesh.tets)
            tetloop.save_model(base / "mixed.npz", {"density": np.zeros(T, np.float32),
                                                    "vertex_sh": self.params["vertex_sh"]},
                               {"mesh_sha256": self.mesh.meta["sha256"]})
            argv = ["--mesh", str(base / "mesh.npz"), "--model", str(base / "mixed.npz"), "--fraction", "0.25",
                    "--out-mesh", str(base / "m.npz"), "--out-model", str(base / "m-model.npz")]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(simplify.main(argv), 2)
            self.assertFalse((base / "m.npz").exists())


if __name__ == "__main__":
    unittest.main()
