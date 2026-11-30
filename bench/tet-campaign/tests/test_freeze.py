"""Tests for reference/freeze-size.json, the frozen size: it agrees with the code's defaults (the
recipe, the hull's points and placement, the renderer's constants) and with the sizing files it cites.
numpy only; the renderer's constants are read from its source, so PyTorch is not needed. On the node the
reports are not synced, and the evidence cases skip.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_freeze.py'
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import hull  # noqa: E402
import tetloop  # noqa: E402

FREEZE = json.loads((CAMPAIGN / "reference" / "freeze-size.json").read_text())
REPO = CAMPAIGN.parents[1]
HAVE_REPORTS = (REPO / "reports" / "tet-campaign" / "phase1-sizing").is_dir()


def module_constants(path: Path) -> dict:
    """The module's top-level NAME = literal assignments, without importing it."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


class FreezeTest(unittest.TestCase):
    def test_the_recipe_is_the_frozen_one(self):
        self.assertEqual(FREEZE["recipe"], tetloop.RECIPE)
        self.assertEqual((tetloop.RECIPE["iterations"], tetloop.RECIPE["color"]), (2500, "tet"))
        self.assertEqual(FREEZE["renderer"]["color"], tetloop.RECIPE["color"])
        self.assertEqual(FREEZE["renderer"]["alloc_conf"], tetloop.ALLOC_CONF)

    def test_the_mesh_defaults_are_the_frozen_ones(self):
        mesh = FREEZE["mesh"]
        self.assertEqual((mesh["builder"], mesh["points"], mesh["placement"]), ("hull", hull.POINTS, hull.PLACEMENT))
        self.assertEqual(hull.POINTS, 200_000)
        self.assertEqual(mesh["hull"], {"grid": hull.GRID, "alpha": hull.ALPHA, "dilation_px": hull.DILATION_PX,
                                        "margin_voxels": hull.MARGIN_VOXELS, "split": "train"})

    def test_the_renderer_constants_are_the_frozen_ones(self):
        c = module_constants(CAMPAIGN / "reference" / "tetref" / "vectorized.py")
        r = FREEZE["renderer"]
        self.assertEqual((c["CHUNK_ROWS"], c["SORT"], c["SCAN"]), (r["chunk_rows"], r["sort"], r["scan"]))

    def test_ficus_is_estimated_from_the_hit_ratio(self):
        lego, ficus = FREEZE["scenes"]["lego"], FREEZE["scenes"]["ficus"]
        ratio = ficus["hit_segments_mean"] / lego["hit_segments_mean"]
        want = 0.091 + (lego["measured"]["seconds_per_iteration"] - 0.091) * ratio
        self.assertAlmostEqual(ficus["estimated"]["seconds_per_iteration"], want, places=4)
        self.assertEqual(ficus["estimated"]["loop_seconds"],
                         round(ficus["estimated"]["seconds_per_iteration"] * tetloop.RECIPE["iterations"]))
        self.assertEqual(len(ficus["mesh_sha256"]), 64)

    @unittest.skipUnless(HAVE_REPORTS, "the sizing reports are in the repository, not on the node")
    def test_the_evidence_is_unchanged(self):
        for rel, digest in FREEZE["evidence"].items():
            self.assertEqual(hashlib.sha256((REPO / rel).read_bytes()).hexdigest(), digest, rel)

    @unittest.skipUnless(HAVE_REPORTS, "the sizing reports are in the repository, not on the node")
    def test_lego_is_h3ts_200k_mesh_at_the_frozen_iterations(self):
        h3t = json.loads((REPO / "reports/tet-campaign/phase1-sizing/h3t/sizing.json").read_text())
        name = "shell-0.9-200k-tet"
        mesh, lego = h3t["meshes"][name], FREEZE["scenes"]["lego"]
        self.assertEqual((mesh["sha256"], mesh["tets"], mesh["hull"]["sha256"]),
                         (lego["mesh_sha256"], lego["tets"], lego["hull_sha256"]))
        self.assertEqual((mesh["points"], mesh["placement"]), (hull.POINTS, hull.PLACEMENT))
        self.assertEqual(h3t["recipe"], dict(tetloop.RECIPE, iterations=3000))  # the plan set its own count
        cell = [c for c in h3t["cells"] if c["mesh"] == name and c["iterations"] == tetloop.RECIPE["iterations"]]
        self.assertEqual(len(cell), 1)
        self.assertFalse(cell[0]["fit_wall_derived"])  # the fit's own end, not a level read off a longer fit
        # Its test score stays in the sizing report, which freeze-size.json cites by hash (evidence): no
        # test-photo score is in the reference tree, which every agent reads.
        self.assertIn("psnr", cell[0]["test"])
        self.assertFalse(any(k.startswith("test_") for k in lego["measured"]))
        self.assertEqual(cell[0]["color"], FREEZE["renderer"]["color"])


if __name__ == "__main__":
    unittest.main()
