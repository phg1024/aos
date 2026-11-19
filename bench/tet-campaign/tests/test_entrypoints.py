"""Every Python entrypoint under isolated mode, as the jobs run it (`python3 -I <script>`), on a copy
laid out as sync.sh lays out <scratch>/code. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'

Under -I, sys.path holds neither the script's directory nor the current one, so a script finds a
module beside it only if it puts that directory on sys.path itself. The unit tests import these
modules with their directories already on sys.path and cannot see that; this does, two ways:
- every script is loaded under -I as a script would be, but not as __main__ (runpy.run_path, which
  adds nothing to sys.path), so all its module-level imports run and its main() does not;
- the scripts the jobs start with arguments also run as `python3 -I <script> --help`, which parses
  the arguments and exits before any work.
The scripts that import torch or gsplat do so inside main(), after the arguments, so this runs on
the Mac.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import refcommon  # noqa: E402

# What sync.sh copies to <scratch>/code.
SYNCED = ("phase0", "phase1", "node", "reference", "campaign")
# The scripts with an argparse --help.
WITH_HELP = ("phase0/gsplat/train_blender.py", "phase0/gsplat/render_gaussians.py", "phase0/env/toolchain_check.py",
             "phase0/data/fetch_dataset.py", "phase0/data/unpack.py", "node/windows.py", "campaign/analyze.py",
             "campaign/identity.py", "campaign/outcome.py", "campaign/render.py", "reference/archive.py",
             "reference/purity.py", "reference/recordcheck.py", "reference/tetmesh.py",
             "reference/coverage.py", "reference/tetloop.py", "phase1/sizing.py",
             "phase1/capacity.py", "phase1/hits.py", "reference/hull.py", "reference/build.py",
             "reference/gradcheck.py",
             "reference/renderdiff.py", "phase1/nearpairs.py",
             "reference/gatefit.py", "reference/bench.py", "reference/freezepkg.py", "campaign/preflight.py",
             "campaign/startpkg.py", "campaign/scripted_model.py", "campaign/preflight_rounds.py",
             "reference/simplify.py", "reference/guardcal.py", "reference/prepare.py", "reference/photobar.py",
             "reference/meshstats.py")
# Packages the envs install; a Python without one (a bare container) skips the scripts that need it.
THIRD_PARTY = {"numpy", "scipy", "PIL", "torch", "gsplat", "lpips"}
LOAD = "import runpy, sys; runpy.run_path(sys.argv[1], run_name='entrypoint_check')"


def entrypoints(root: Path) -> list:
    """Every script under the synced directories that runs as __main__."""
    return sorted(p.relative_to(root) for d in SYNCED for p in (root / d).rglob("*.py")
                  if "__pycache__" not in p.parts and 'if __name__ == "__main__":' in p.read_text())


class EntrypointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.code = Path(cls.tmp.name) / "code"
        for d in SYNCED:
            shutil.copytree(CAMPAIGN / d, cls.code / d, ignore=shutil.ignore_patterns("__pycache__"))
        (cls.code / "workflows").mkdir()
        # In the repository workflows/ is two levels up; on the node, sync.sh puts it in code/.
        workflows = refcommon.workflow_template(CAMPAIGN).parent
        shutil.copy(workflows / "tet-round.json", cls.code / "workflows")
        cls.cwd = Path(cls.tmp.name) / "elsewhere"
        cls.cwd.mkdir()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_known_entrypoints_are_found(self):
        found = {str(p) for p in entrypoints(self.code)}
        for script in ("phase0/gsplat/train_blender.py", "phase0/gsplat/render_gaussians.py",
                       "phase0/gsplat/summarize.py", "phase0/env/toolchain_check.py", "phase0/data/fetch_dataset.py",
                       "phase0/data/unpack.py", "node/windows.py", "campaign/ledger.py", "campaign/outcome.py",
                       "reference/archive.py", "reference/purity.py"):
            self.assertIn(script, found)

    def isolated(self, *args):
        r = subprocess.run([sys.executable, "-I", *args], cwd=self.cwd, capture_output=True, text=True, timeout=60)
        missing = re.search(r"No module named '([A-Za-z_]+)", r.stderr)
        if r.returncode and missing and missing[1] in THIRD_PARTY and importlib.util.find_spec(missing[1]) is None:
            self.skipTest(f"this Python has no {missing[1]}")
        return r

    def test_each_loads_under_isolated_mode(self):
        for script in entrypoints(self.code):
            with self.subTest(script=str(script)):
                r = self.isolated("-c", LOAD, str(self.code / script))
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])

    def test_the_job_scripts_answer_help_under_isolated_mode(self):
        for script in WITH_HELP:
            with self.subTest(script=script):
                r = self.isolated(str(self.code / script), "--help")
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                self.assertIn("usage", r.stdout.lower(), r.stdout[:500])

    def test_the_check_sees_a_missing_neighbour(self):
        # A script that imports a module beside it without putting its directory on sys.path fails here,
        # as train_blender.py did with visuals.py in v1.
        (self.code / "phase0" / "gsplat" / "lonely.py").write_text("import summarize\n")
        try:
            r = self.isolated("-c", LOAD, str(self.code / "phase0" / "gsplat" / "lonely.py"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("ModuleNotFoundError", r.stderr)
        finally:
            (self.code / "phase0" / "gsplat" / "lonely.py").unlink()


if __name__ == "__main__":
    unittest.main()
