"""Tests for phase1/sizing.py's CPU side: the plans, the derived times and the refusals. The fits,
the profile and the sweeps need the card; the smoke plan is their first run."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "phase1"))

import sizing  # noqa: E402
import tetloop  # noqa: E402


class SizingTest(unittest.TestCase):
    def test_every_plan_is_checkpoint_aligned(self):
        for name, plan in sizing.PLANS.items():
            with self.subTest(plan=name):
                sizing.check_plan(plan, tetloop.RECIPE["checkpoint_every"])
                names = [m["name"] for m in sizing.mesh_specs(plan)]
                self.assertEqual(len(names), len(set(names)))
                profile = sizing.profile_mesh(plan)
                if profile is not None:
                    self.assertIn(profile, names)
                    self.assertIn(64, plan["chunk_rows"])  # the current reference's value is always measured

    def test_check_plan_refuses_misaligned_levels(self):
        with self.assertRaises(ValueError):
            sizing.check_plan({"iterations": 1000, "levels": [300, 1000]}, 500)
        with self.assertRaises(ValueError):
            sizing.check_plan({"iterations": 1000, "levels": [500]}, 500)
        with self.assertRaises(ValueError):
            sizing.check_plan({"iterations": 1000, "levels": [1000, 500]}, 500)

    def test_derived_wall(self):
        # A 3000-iteration fit: 1300 s whole, 1200 s of loop. 1000 iterations save 2/3 of the loop.
        self.assertAlmostEqual(sizing.derived_wall(1300.0, 1200.0, 3000, 1000), 500.0)
        self.assertAlmostEqual(sizing.derived_wall(1300.0, 1200.0, 3000, 3000), 1300.0)

    def test_the_smoke_plan_is_small(self):
        smoke = sizing.PLANS["smoke"]
        self.assertEqual((smoke["points"], smoke["iterations"]), ([20_000], 100))

    def test_the_grid_brackets_smoke(self):
        self.assertEqual(sorted(sizing.PLANS), ["color-a", "equal-corner", "equal-tet", "grid-1", "grid-2", "hull-a", "hull-b", "smoke"])
        self.assertEqual(sizing.PLANS["grid-1"]["points"] + sizing.PLANS["grid-2"]["points"],
                         [10_000, 20_000, 30_000, 40_000])
        for name in ("grid-1", "grid-2"):
            self.assertEqual((sizing.PLANS[name]["iterations"], sizing.PLANS[name]["train_views"]), (3000, 25))
        self.assertEqual(sizing.PLANS["grid-1"]["alloc_ab"], {"points": 20_000, "iterations": 100})
        self.assertEqual(sizing.ALLOC_CONF, "expandable_segments:True")

    def test_hull_plans(self):
        a, b = sizing.PLANS["hull-a"], sizing.PLANS["hull-b"]
        self.assertEqual([m["points"] for m in a["meshes"]], [50_000, 100_000, 200_000])
        self.assertTrue(all(m["builder"] == "hull" and m["placement"] == {"mode": "shell", "inside": 0.8}
                            for m in a["meshes"]))
        self.assertEqual([(m["placement"]["mode"], m["placement"]["inside"], m["points"]) for m in b["meshes"]],
                         [("shell", 0.8, 50_000), ("fill", 0.8, 50_000), ("shell", 0.9, 50_000)])
        for plan in (a, b):
            self.assertEqual((plan["iterations"], plan["levels"]), (1500, [500, 1000, 1500]))
        self.assertEqual(sizing.mesh_specs(sizing.PLANS["grid-1"]),
                         [{"name": "10000", "points": 10_000, "builder": "uniform"},
                          {"name": "20000", "points": 20_000, "builder": "uniform"}])

    def test_a_mesh_may_carry_its_own_schedule(self):
        plan = {"iterations": 1500, "levels": [500, 1000, 1500],
                "meshes": [{"name": "a", "points": 1, "builder": "hull"},
                           {"name": "b", "points": 1, "builder": "hull", "iterations": 2000, "levels": [1000, 2000]}]}
        self.assertEqual([sizing.schedule(plan, m) for m in plan["meshes"]], [(1500, [500, 1000, 1500]), (2000, [1000, 2000])])
        sizing.check_plan(plan, 500)
        with self.assertRaises(ValueError):
            sizing.check_plan(dict(plan, meshes=[{"name": "c", "points": 1, "builder": "hull", "iterations": 1000,
                                                  "levels": [300, 1000]}]), 500)

    def test_color_plan(self):
        plan = sizing.PLANS["color-a"]
        self.assertEqual([m["color"] for m in plan["meshes"]], ["corner", "vertex"])  # the control is h1's
        self.assertEqual({(m["points"], m["builder"], m["placement"]["mode"], m["placement"]["inside"]) for m in plan["meshes"]},
                         {(50_000, "hull", "shell", 0.9)})
        self.assertEqual(sizing.schedule(plan, plan["meshes"][0]), (1500, [500, 1000, 1500]))
        self.assertEqual(sizing.profile_mesh(plan), "shell-0.9-50k-vertex")

    def test_equal_time_plans(self):
        tet, corner = sizing.PLANS["equal-tet"], sizing.PLANS["equal-corner"]
        self.assertEqual([(m["points"], m["color"], sizing.schedule(tet, m)[0]) for m in tet["meshes"]],
                         [(200_000, "tet", 2500), (400_000, "tet", 2000)])
        self.assertEqual([(m["points"], m["color"], sizing.schedule(corner, m)[0]) for m in corner["meshes"]],
                         [(80_000, "corner", 2000), (100_000, "corner", 2000)])
        for plan in (tet, corner):
            for m in plan["meshes"]:
                self.assertEqual(m["placement"], {"mode": "shell", "inside": 0.9})
                levels = sizing.schedule(plan, m)[1]
                self.assertEqual(levels, list(range(500, levels[-1] + 1, 500)))  # every 500

    def test_child_env_sets_or_clears_the_allocator(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "x", "KEEP": "1"}):
            self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", sizing.child_env(None))
            self.assertEqual(sizing.child_env(sizing.ALLOC_CONF)["PYTORCH_CUDA_ALLOC_CONF"], sizing.ALLOC_CONF)
            self.assertEqual(sizing.child_env(None)["KEEP"], "1")

    def test_the_figure_view_is_fixed(self):
        self.assertEqual(sizing.FIGURE_VIEW, "r_0")
        import visuals
        self.assertEqual(visuals.view_index([f"test/r_{i}.png" for i in range(200)], sizing.FIGURE_VIEW), 0)

    def test_refuses_an_existing_out(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(sizing.main(["--scene-dir", d, "--out", d, "--plan", "smoke"]), 2)

    def test_variants_cover_both_choices(self):
        self.assertEqual(sorted(sizing.VARIANTS),
                         [("key", "float32"), ("key", "float64"), ("two", "float32"), ("two", "float64")])


if __name__ == "__main__":
    unittest.main()
