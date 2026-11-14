"""reference/start, the round-1 candidate: it is exactly what campaign/startpkg.py writes from the current
tetref, it passes purity, and it differs from tetref only where startpkg says. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_startpkg.py'
"""

from __future__ import annotations

import difflib
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "campaign"))

import build  # noqa: E402
import purity  # noqa: E402
import startpkg  # noqa: E402

START = CAMPAIGN / "reference" / "start"


class StartTest(unittest.TestCase):
    def test_the_committed_start_is_what_startpkg_writes(self):
        self.assertEqual(startpkg.differences(START, startpkg.package()), [],
                         "reference/start is stale: rerun campaign/startpkg.py --out into a fresh directory")

    def test_it_passes_purity_and_has_no_extensions(self):
        report = purity.check(START)
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual(build.layout(START), {})

    def test_it_differs_from_tetref_only_in_tick(self):
        self.assertEqual((START / "tetcand" / "spec.py").read_text(), (startpkg.TETREF / "spec.py").read_text())
        ours = (START / "tetcand" / "vectorized.py").read_text().splitlines()
        theirs = (startpkg.TETREF / "vectorized.py").read_text().splitlines()
        changed = [line[1:] for line in difflib.unified_diff(theirs, ours, lineterm="", n=0)
                   if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        self.assertTrue(changed)
        tick = startpkg.TETREF.joinpath("vectorized.py").read_text()
        body = tick[tick.index(startpkg.TICK_START):tick.index(startpkg.TICK_END)]
        allowed = set(body.splitlines()) | set(startpkg.NO_TICK.splitlines())
        self.assertEqual([c for c in changed if c not in allowed], [])

    def test_check_and_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "start"
            self.assertEqual(startpkg.main(["--out", str(out)]), 0)
            self.assertEqual(startpkg.main(["--check", str(out)]), 0)
            (out / "tetcand" / "spec.py").write_text("x = 1\n")
            (out / "extra.md").write_text("")
            self.assertEqual(startpkg.main(["--check", str(out)]), 1)
            with self.assertRaises(FileExistsError):
                startpkg.main(["--out", str(out)])


if __name__ == "__main__":
    unittest.main()
