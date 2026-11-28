"""reference/artifact.py, the prepared artifact's format (decision 14, Part 2), and, with torch, the start and honest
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
from unittest import mock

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
        self.cap = artifact.size(len(self.mesh.vertices), len(self.mesh.tets))
        self.n = 0

    def tearDown(self):
        self.tmp.cleanup()

    def saved(self, arrays: dict) -> Path:
        self.n += 1
        out = self.base / f"a{self.n}"
        out.mkdir()
        artifact.save(arrays, out)
        return out

    def check(self, arrays: dict, cap="ref") -> dict:
        return artifact.check(self.saved(arrays), self.cap if cap == "ref" else cap)

    def test_the_reference_model_passes(self):
        # tet-2 r10's prepare, Part 2's start, returns the model as it is: the reference's mesh (int64 indices on
        # the card) and its density and SH.
        m = model(self.mesh, np.random.default_rng(0))
        report = self.check(m)
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual((report["tets"], report["vertices"], report["bytes"], report["max_bytes"]),
                         (len(self.mesh.tets), len(self.mesh.vertices), self.cap, self.cap))
        self.assertEqual(report["mesh_sha256"], self.mesh.meta["sha256"])
        loaded = artifact.load(self.base / "a1")
        self.assertEqual(sorted(loaded), ["density", "neighbors", "sh", "tets", "vertices"])
        np.testing.assert_array_equal(loaded["sh"], m["sh"])
        # A smaller tet mesh of the same region, its neighbors left to save, and int32 indices: no aux, any mesh.
        import simplify
        small, density, sh, _ = simplify.simplify(self.mesh, m["density"], m["sh"], 0.25)
        report = self.check({"vertices": small.vertices, "tets": small.tets, "density": density, "sh": sh})
        self.assertTrue(report["passed"], report["reason"])
        self.assertLess(report["bytes"], self.cap)
        np.testing.assert_array_equal(artifact.load(self.base / f"a{self.n}")["neighbors"],
                                      tetmesh.face_neighbors(small.tets.astype(np.int64)))

    def test_the_vertex_layout(self):
        """Decision 25's reference: a log density and SH per vertex. It passes at its own size (about 64 bytes a
        vertex and 32 a tet, under the per-tet cap); mixes, wrong shapes and values past the clamp are refused; a
        per-tet bake of the same mesh fits the cap, which is the per-tet size (the port plan's D1)."""
        rng = np.random.default_rng(7)
        m = model(self.mesh, rng)
        V, T = len(self.mesh.vertices), len(self.mesh.tets)
        vm = {k: m[k] for k in ("vertices", "tets", "neighbors")}
        vm.update(vertex_log_density=rng.normal(size=V).astype(np.float32),
                  vertex_sh=rng.normal(size=(V, 4, 3)).astype(np.float32))
        self.assertEqual(artifact.size(V, T, "vertex"), 12 * V + 32 * T + 52 * V)
        self.assertEqual(artifact.cap(V, T), artifact.size(V, T, "tet"))
        report = self.check(vm)
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual((report["layout"], report["bytes"]), ("vertex", artifact.size(V, T, "vertex")))
        self.assertEqual(sorted(artifact.load(self.base / f"a{self.n}")),
                         ["neighbors", "tets", "vertex_log_density", "vertex_sh", "vertices"])
        self.assertEqual(self.check(m)["layout"], "tet")
        at_clamp = dict(vm, vertex_log_density=np.full(V, 30.0, np.float32))
        self.assertTrue(self.check(at_clamp)["passed"])
        cases = {"leaves [-30, 30]": dict(vm, vertex_log_density=np.full(V, 30.5, np.float32)),
                 "vertex_log_density is float32 [": dict(vm, vertex_log_density=np.zeros(T, np.float32)),
                 "vertex_sh is float64": dict(vm, vertex_sh=vm["vertex_sh"].astype(np.float64)),
                 "finite": dict(vm, vertex_sh=np.full_like(vm["vertex_sh"], np.inf))}
        for want, arrays in cases.items():
            with self.subTest(want=want):
                report = self.check(arrays)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])
        with self.assertRaisesRegex(ValueError, "exactly one of"):
            self.saved(dict(vm, density=m["density"]))  # a mix
        with self.assertRaisesRegex(ValueError, "exactly one of"):
            self.saved({k: vm[k] for k in ("vertices", "tets", "vertex_sh")})  # half a layout
        # resave keeps the layout
        artifact.resave(self.base / "a1", self.base / "re")
        self.assertTrue(artifact.check(self.base / "re", self.cap)["passed"])

    def test_refusals(self):
        m = model(self.mesh, np.random.default_rng(1))
        T = len(m["tets"])
        flipped = m["tets"].copy()
        flipped[0, [0, 1]] = flipped[0, [1, 0]]
        repeated = m["tets"].copy()
        repeated[0, 1] = repeated[0, 0]
        wrong_neighbors = m["neighbors"].copy()
        wrong_neighbors[0, 0] = -1 if wrong_neighbors[0, 0] >= 0 else 0
        cases = {
            "volume": dict(m, tets=flipped),
            "repeats a vertex": dict(m, tets=repeated),
            "conforming": dict(m, neighbors=wrong_neighbors),
            "names a vertex": dict(m, tets=np.where(m["tets"] == 0, len(m["vertices"]), m["tets"])),
            "density is float32 [": dict(m, density=m["density"][:-1]),
            "sh is float16": dict(m, sh=m["sh"].astype(np.float16)),
            "sh is float32 [": dict(m, sh=np.zeros((T, 9, 3), np.float32)),  # a degree-2 colour: not the layout
            "finite": dict(m, sh=np.full_like(m["sh"], np.nan)),
            "vertices are float64": dict(m, vertices=m["vertices"].astype(np.float64)),
            "tets are int16": dict(m, tets=m["tets"].astype(np.int16)),
            # More tets than the reference's, at its own size: the parameters cannot carry a richer model.
            "more than the reference model's": dict(m, vertices=np.concatenate([m["vertices"],
                                                                                 m["vertices"][:1] + 9.0])),
        }
        for want, arrays in cases.items():
            with self.subTest(want=want):
                report = self.check(arrays)
                self.assertFalse(report["passed"])
                self.assertIn(want, report["reason"])
        # Two tets on one face with a third: not a conforming mesh, refused on save (neighbors from the faces)
        # and on the check (neighbors given).
        soup = dict(m, tets=np.concatenate([m["tets"], m["tets"][:1]]),
                    density=np.concatenate([m["density"], m["density"][:1]]), sh=np.concatenate([m["sh"], m["sh"][:1]]))
        with self.assertRaisesRegex(ValueError, "more than two"):
            self.saved({k: v for k, v in soup.items() if k != "neighbors"})
        soup["neighbors"] = np.concatenate([m["neighbors"], m["neighbors"][:1]])
        self.assertIn("not a conforming tet mesh", self.check(soup, cap=None)["reason"])

    def test_nothing_else_in_the_artifact(self):
        m = model(self.mesh, np.random.default_rng(2))
        out = self.saved(m)
        (out / "image.png").write_bytes(b"baked")
        self.assertIn("exactly mesh.npz and params.npz", artifact.check(out, self.cap)["reason"])
        (out / "image.png").unlink()
        np.savez(out / "aux.npz", grid=np.zeros(3))
        self.assertIn("exactly mesh.npz and params.npz", artifact.check(out, self.cap)["reason"])
        (out / "aux.npz").unlink()
        (out / "sub").mkdir()
        self.assertFalse(artifact.check(out, self.cap)["passed"])
        (out / "sub").rmdir()
        np.savez(out / "params.npz", density=m["density"], sh=m["sh"], rgb=np.zeros((len(m["tets"]), 3), np.float32))
        self.assertIn("params.npz: parameters ['density', 'rgb', 'sh']", artifact.check(out, self.cap)["reason"])
        np.savez(out / "params.npz", density=m["density"], vertex_sh=np.zeros((len(m["vertices"]), 4, 3), np.float32))
        self.assertIn("exactly one of", artifact.check(out, self.cap)["reason"])  # a mix of layouts
        (out / "params.npz").unlink()
        os.symlink(out / "mesh.npz", out / "params.npz")
        self.assertIn("not ['params.npz']", artifact.check(out, self.cap)["reason"])

    def test_each_npz_is_exactly_its_arrays(self):
        # Bytes the parsed arrays never show: after a .npy, as an extra member, as a zip comment, after the zip.
        import zipfile
        m = model(self.mesh, np.random.default_rng(4))
        clean = self.saved(m)
        self.assertIsNone(artifact.npz_exact(clean / "mesh.npz", artifact.MESH_KEYS))

        def tampered(how):
            out = self.saved(m)
            path = out / "mesh.npz"
            os.chmod(path, 0o644)
            if how == "after a .npy":
                arrays = artifact.read(path)
                path.unlink()
                with zipfile.ZipFile(path, "w") as z:
                    for k, a in arrays.items():
                        buf = __import__("io").BytesIO()
                        np.save(buf, a)
                        z.writestr(f"{k}.npy", buf.getvalue() + (b"carried" if k == "tets" else b""))
            elif how == "extra member":
                with zipfile.ZipFile(path, "a") as z:
                    z.writestr("notes", b"carried")
            elif how == "comment":
                with zipfile.ZipFile(path, "a") as z:
                    z.comment = b"x" * 65000
            else:
                with open(path, "ab") as f:
                    f.write(b"carried")
            return out
        for how in ("after a .npy", "extra member", "comment", "after the zip"):
            with self.subTest(how=how):
                out = tampered(how)
                self.assertLessEqual(set(artifact.MESH_KEYS), set(artifact.read(out / "mesh.npz")))  # it parses
                report = artifact.check(out, self.cap)
                self.assertFalse(report["passed"])
                self.assertIn("mesh.npz is not exactly its arrays", report["reason"])
                # Written afresh from the arrays, nothing of the extra bytes is kept, and it checks.
                again = self.base / f"again-{how.replace(' ', '-')}"
                artifact.resave(clean, again)
                self.assertTrue(artifact.check(again, self.cap)["passed"])
                self.assertNotIn(b"carried", (again / "mesh.npz").read_bytes())
                self.assertNotIn(b"xxxx", (again / "mesh.npz").read_bytes())

    def test_a_tet_soup_is_refused(self):
        m = model(self.mesh, np.random.default_rng(5))
        v, t = m["vertices"], m["tets"]
        p = v.astype(np.float64)[t]
        c = p.mean(axis=1, keepdims=True)
        shrunk = c + 0.9 * (p - c)
        soup = {"vertices": shrunk.reshape(-1, 3).astype(np.float32), "tets": np.arange(4 * len(t)).reshape(-1, 4),
                "density": m["density"], "sh": m["sh"]}
        # Tets on vertices of their own, shrunk where they were: pieces that neither touch nor overlap, a tet mesh
        # with holes, which the rules allow (Book, 2026-11-18). The shared faces are reported, not judged.
        report = self.check(soup, cap=None)
        self.assertTrue(report["passed"], report["reason"])
        self.assertEqual(report["face_neighbours_mean"], 0.0)
        self.assertIsNone(artifact.NEIGHBOUR_FLOOR)
        # The same pieces moved, so that they overlap: a splat soup, refused.
        moved = dict(soup, vertices=(shrunk + np.random.default_rng(6).uniform(-0.2, 0.2, (len(t), 1, 3)))
                     .reshape(-1, 3).astype(np.float32))
        report = self.check(moved, cap=None)
        self.assertFalse(report["passed"])
        self.assertIn("tets overlap", report["reason"])
        self.assertIn("a tet soup, not a mesh", report["reason"])
        # The reference with a copy of some of its tets laid over it, a little off: refused.
        k = 20
        offset = np.random.default_rng(9).uniform(0.005, 0.02, (k, 1, 3))  # one per copied tet: no shared position
        over = {"vertices": np.concatenate([v, (v[t[:k]] + offset).reshape(-1, 3)]).astype(np.float32),
                "tets": np.concatenate([t, len(v) + np.arange(4 * k).reshape(-1, 4)]),
                "density": np.concatenate([m["density"], m["density"][:k]]),
                "sh": np.concatenate([m["sh"], m["sh"][:k]])}
        self.assertIn("tets overlap", self.check(over, cap=None)["reason"])
        # Unshrunk, the pieces' vertices coincide: refused before the overlap test.
        same = dict(soup, vertices=p.reshape(-1, 3).astype(np.float32))
        self.assertIn("two vertices at one position", self.check(same, cap=None)["reason"])
        # A vertex no tet uses.
        extra = dict(m, vertices=np.concatenate([v, np.full((1, 3), 0.123, np.float32)]))
        extra.pop("neighbors")
        self.assertIn("1 vertices in no tet", self.check(extra, cap=None)["reason"])
        # Tets deleted (holes, thin pieces) stay allowed, however few faces they share.
        keep = np.random.default_rng(6).random(len(t)) > 0.6
        used, inv = np.unique(t[keep], return_inverse=True)
        holed = {"vertices": v[used], "tets": inv.reshape(-1, 4), "density": m["density"][keep], "sh": m["sh"][keep]}
        report = self.check(holed, cap=None)
        self.assertTrue(report["passed"], report["reason"])
        self.assertLess(report["face_neighbours_mean"], 2.5)
        # A floor, if one is set again, is judged.
        with mock.patch.object(artifact, "NEIGHBOUR_FLOOR", 3.99):
            self.assertIn("under 3.99", self.check(holed, cap=None)["reason"])

    def test_the_overlap_test(self):
        # Honest meshes: a Delaunay mesh, the same collapsed; and points on faces and edges are not inside.
        import simplify
        mesh = tetmesh.build(3000, seed=8)
        self.assertEqual(artifact.overlaps(mesh.vertices, mesh.tets), (0, None))
        T = len(mesh.tets)
        small, _, _, _ = simplify.simplify(mesh, np.zeros(T, np.float32), np.zeros((T, 4, 3), np.float32), 0.5)
        self.assertEqual(artifact.overlaps(small.vertices, small.tets)[0], 0)
        # A tet inside another (its centroid strictly inside), and two crossing without either's vertex inside the
        # other but with a centroid inside: both found.
        v = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [1, 1, 1], [1.5, 1, 1], [1, 1.5, 1], [1, 1, 1.5]],
                     np.float64)
        found, first = artifact.overlaps(v, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]))
        self.assertGreater(found, 0)
        self.assertEqual(first[1], 0)
        # Two tets sharing a face only: nothing inside.
        v2 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
        self.assertEqual(artifact.overlaps(v2, np.array([[0, 1, 2, 3], [0, 2, 1, 4]]))[0], 0)

    def test_an_unreadable_npy_header_is_a_refusal(self):
        # A header over numpy's limit raises in numpy; the check refuses it, so the agents' bench cannot turn it
        # into infrastructure.
        import zipfile
        m = model(self.mesh, np.random.default_rng(7))
        out = self.saved(m)
        path = out / "mesh.npz"
        arrays = artifact.read(path)
        path.unlink()
        with zipfile.ZipFile(path, "w") as z:
            for k, a in arrays.items():
                header = "{'descr': '<f4', 'fortran_order': False, 'shape': %r, 'pad': '%s'}" % (a.shape, "x" * 20000)
                body = b"\x93NUMPY\x02\x00" + len(header + "\n").to_bytes(4, "little") + (header + "\n").encode()
                z.writestr(f"{k}.npy", body + a.astype("<f4").tobytes())
        why = artifact.npz_exact(path, artifact.MESH_KEYS)
        self.assertIn(".npy header is not readable", why)
        report = artifact.check(out, self.cap)
        self.assertFalse(report["passed"])
        self.assertIn("not exactly its arrays", report["reason"])

    def test_save_refuses_what_is_no_artifact(self):
        m = model(self.mesh, np.random.default_rng(3))
        for bad, want in ((["a list"], "not a dict"), ({"vertices": m["vertices"]}, "has no"),
                          (dict(m, density=[1.0, 2.0]), "tensors or arrays"),
                          (dict(m, aux={"grid": np.zeros(3)}), "only"),
                          (dict(m, features=m["density"]), "only")):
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
        """Both layouts: Part 1's per-tet model and decision 25's per-vertex reference go through prepare unchanged,
        and the start's frames are tetref's, bit for bit."""
        import torch
        sys.path.insert(0, str(CAMPAIGN / "reference"))
        import build
        import gradcheck
        for layout in ("tet", "vertex"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                self.assertTrue(build.build(CAMPAIGN / "reference" / "start", tmp / "build")["passed"])
                mesh = tetmesh.build(400, seed=2)
                tetmesh.save(mesh, tmp / "mesh.npz")
                rng = np.random.default_rng(4)
                m = model(mesh, rng)
                if layout == "tet":
                    np.savez(tmp / "params.npz", density=m["density"], sh=m["sh"])
                else:
                    V = len(mesh.vertices)
                    np.savez(tmp / "params.npz", vertex_log_density=rng.normal(-1.0, 1.0, V).astype(np.float32),
                             vertex_sh=rng.normal(0.0, 0.3, (V, 4, 3)).astype(np.float32))
                for d in ("prep", "art", "cand", "ref"):
                    (tmp / d).mkdir()
                r = self.run_child("preparechild.py", {"build": str(tmp / "build"), "mesh": str(tmp / "mesh.npz"),
                                                       "params": str(tmp / "params.npz"), "device": "cpu",
                                                       "out": str(tmp / "prep"), "artifact": str(tmp / "art"),
                                                       "seconds": 60.0}, "n0nce\n")
                self.assertEqual(r.returncode, 0, (tmp / "prep" / "error.txt").read_text() if r.returncode else "")
                self.assertEqual(r.stdout.split("\n")[:3], ["ready", "prepared n0nce", "saved"])
                report = artifact.check(tmp / "art", artifact.cap(len(mesh.vertices), len(mesh.tets)))
                self.assertTrue(report["passed"], report["reason"])
                self.assertEqual(report["layout"], layout)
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
                    self.assertLess(float(a.min()), 0.99)  # something was drawn
                self.assertTrue(json.loads((tmp / "cand" / "results.json").read_text())["inputs_unchanged"])
        del torch

if __name__ == "__main__":
    unittest.main()
