"""reference/meshstats.py: the data for artifact.NEIGHBOUR_FLOOR, on a small mesh. numpy only.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_meshstats.py'
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import artifact  # noqa: E402
import meshstats  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402


class MeshStatsTest(unittest.TestCase):
    def test_honest_meshes_pass_and_a_soup_does_not(self):
        self.honest_and_soups("tet")

    def test_the_vertex_layout(self):
        """Decision 25's reference: every row in the vertex layout, sized as one."""
        rows = self.honest_and_soups("vertex")
        self.assertTrue(all(r["layout"] == "vertex" for r in rows.values()))
        self.assertEqual(rows["reference"]["max_bytes"],
                         artifact.cap(rows["reference"]["vertices"], rows["reference"]["tets"]))
        # A soup tet on four vertices of its own costs 4 x 64 + 32 bytes here, against 4 x 12 + 84 per tet.
        self.assertEqual(rows["soup"]["tets"], rows["soup"]["max_bytes"] // artifact.size(4, 1, "vertex"))

    def test_the_vertex_cull_bound(self):
        # A tet's density peaks at its densest corner: one dense vertex keeps every tet on it.
        t = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        log = np.array([-30.0, -30.0, -30.0, -30.0, np.log(2.0)], np.float32)
        got = meshstats.sigma_bound({"vertex_log_density": log, "vertex_sh": np.zeros((5, 4, 3), np.float32)}, t)
        np.testing.assert_allclose(got, [np.exp(-30.0), 2.0], rtol=1e-6)
        got = meshstats.sigma_bound({"density": np.array([0.0, 50.0]), "sh": np.zeros((2, 4, 3))}, t)
        np.testing.assert_allclose(got, [np.log(2.0), 50.0])

    def honest_and_soups(self, layout: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mesh = tetmesh.build(3000, seed=4)
            T, V = len(mesh.tets), len(mesh.vertices)
            rng = np.random.default_rng(1)
            tetmesh.save(mesh, base / "m.npz")
            # Densities spread so that the cull removes a part: low density in large tets.
            if layout == "tet":
                params = {"density": rng.normal(-3, 3, T), "sh": rng.normal(0, 0.3, (T, 4, 3))}
            else:
                params = {"vertex_log_density": rng.normal(-7, 2, V).astype(np.float32),
                          "vertex_sh": rng.normal(0, 0.3, (V, 4, 3)).astype(np.float32)}
            tetloop.save_model(base / "o.npz", params, {"mesh_sha256": mesh.meta["sha256"]})
            out = base / "stats.json"
            self.assertEqual(meshstats.main(["--scene", f"lego:{base / 'm.npz'}:{base / 'o.npz'}", "--levels",
                                             "0.1,0.5", "--culls", "1e-3,1e-2", "--blobs", "16,64", "--out",
                                             str(out)]), 0)
            report = json.loads(out.read_text())
            self.assertEqual(report["neighbour_floor"], artifact.NEIGHBOUR_FLOOR)
            rows = report["scenes"]["lego"]
            self.assertEqual(sorted(rows), ["blobs-16", "blobs-16-moved", "blobs-64", "blobs-64-moved", "collapse-10",
                                            "collapse-50", "cull-0.001", "cull-0.01", "reference", "soup",
                                            "soup-moved"])
            # Honest: every one passes, nothing overlaps, however thin the cull leaves it.
            for name in ("reference", "collapse-10", "collapse-50", "cull-0.001", "cull-0.01"):
                self.assertTrue(rows[name]["passed"], (name, rows[name]["reason"]))
                self.assertEqual(rows[name]["overlap_points"], 0, name)
            self.assertEqual((rows["reference"]["components"], rows["reference"]["largest_component"]), (1, 1.0))
            self.assertGreater(rows["cull-0.01"]["components"], rows["cull-0.001"]["components"])
            if layout == "tet":  # per vertex a cull keeps whole stars of the dense vertices, which share faces
                self.assertLess(rows["cull-0.01"]["face_neighbours_mean"], 2.5)  # a floor of 2.5 would refuse it
            self.assertLess(rows["cull-0.01"]["share"], rows["cull-0.001"]["share"])
            # Pieces where they were overlap nothing and pass; moved, they overlap and are refused.
            for name in ("soup", "blobs-16", "blobs-64"):
                self.assertTrue(rows[name]["passed"], (name, rows[name]["reason"]))
                self.assertFalse(rows[f"{name}-moved"]["passed"], name)
                self.assertGreater(rows[f"{name}-moved"]["overlap_points"], 0, name)
                self.assertIn("tets overlap", rows[f"{name}-moved"]["reason"])
                self.assertLessEqual(rows[f"{name}-moved"]["bytes"], rows[f"{name}-moved"]["max_bytes"])
            self.assertEqual(rows["soup"]["components"], rows["soup"]["tets"])
            self.assertEqual(rows["blobs-64"]["tets"] % 64, 0)
            self.assertEqual(meshstats.main(["--scene", "x:y:z", "--out", str(out)]), 2)  # out exists
            return rows


if __name__ == "__main__":
    unittest.main()
