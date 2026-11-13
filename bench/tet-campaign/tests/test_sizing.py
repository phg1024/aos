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
                self.assertIn(plan["profile_points"], plan["points"])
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
        self.assertEqual(sorted(sizing.PLANS), ["grid-1", "grid-2", "smoke"])
        self.assertEqual(sizing.PLANS["grid-1"]["points"] + sizing.PLANS["grid-2"]["points"],
                         [10_000, 20_000, 30_000, 40_000])
        for name in ("grid-1", "grid-2"):
            self.assertEqual((sizing.PLANS[name]["iterations"], sizing.PLANS[name]["train_views"]), (3000, 25))
        self.assertEqual(sizing.PLANS["grid-1"]["alloc_ab"], {"points": 20_000, "iterations": 100})
        self.assertEqual(sizing.ALLOC_CONF, "expandable_segments:True")

    def test_child_env_sets_or_clears_the_allocator(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "x", "KEEP": "1"}):
            self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", sizing.child_env(None))
            self.assertEqual(sizing.child_env(sizing.ALLOC_CONF)["PYTORCH_CUDA_ALLOC_CONF"], sizing.ALLOC_CONF)
            self.assertEqual(sizing.child_env(None)["KEEP"], "1")

    def test_refuses_an_existing_out(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(sizing.main(["--scene-dir", d, "--out", d, "--plan", "smoke"]), 2)

    def test_variants_cover_both_choices(self):
        self.assertEqual(sorted(sizing.VARIANTS),
                         [("key", "float32"), ("key", "float64"), ("two", "float32"), ("two", "float64")])


if __name__ == "__main__":
    unittest.main()
