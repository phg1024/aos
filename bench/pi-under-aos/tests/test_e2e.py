"""The whole AOS arm and the alone arm on this Mac: pi's darwin build against the stub model, aos run killed after
the 2nd call, reap, recover, pi resumed, the gate's check (nodecheck.py). About ten seconds. Skipped where the
pinned darwin tarball is not in the cache (PI_HARBOR_CACHE) or there is no Go to build aos."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
REPO = BENCH.parent.parent
sys.path.insert(0, str(BENCH))

import common  # noqa: E402


def tarball():
    path = common.CACHE_DIR / "download" / "pi-darwin-arm64.tar.gz"
    return path if path.is_file() else None


@unittest.skipUnless(sys.platform == "darwin" and tarball() and shutil.which("go"),
                     "needs macOS, the cached pi darwin tarball and go")
class EndToEndTest(unittest.TestCase):
    def test_kill_reap_recover_resumes_pi_and_passes(self):
        with tempfile.TemporaryDirectory(prefix="piaos-e2e-") as d:
            d = Path(d)
            aos = d / "aos"
            subprocess.run(["go", "build", "-o", str(aos), "./cmd/aos"], cwd=REPO, check=True,
                           env={**os.environ, "CGO_ENABLED": "0"})
            out = d / "check"
            r = subprocess.run([sys.executable, "-I", "-B", str(BENCH / "nodecheck.py"), "--aos", str(aos),
                                "--out", str(out)], capture_output=True, text=True, timeout=900,
                               env={"PATH": os.environ["PATH"], "PI_HARBOR_CACHE": str(common.CACHE_DIR)})
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            report = json.loads((out / "nodecheck.json").read_text())
            a = report["arms"]["aos"]
            self.assertEqual([t["event"] for t in a["timeline"]], ["start", "kill", "reap", "recover"])
            self.assertIn("killed run command group", a["timeline"][2]["output"])
            self.assertEqual(a["timeline"][3]["exit"], 0)
            # The resumed pi sent its whole session: the call after the kill carries the history.
            self.assertEqual(a["resumed_with_history"][:2], [2, 4])
            self.assertGreater(a["resumed_with_history"][2], 4)
            self.assertEqual(a["adapter_exit"]["segment"], 2)
            self.assertTrue(a["adapter_exit"]["resumed"])
            self.assertEqual(a["pi_processes"]["max_pi_processes"], 1)
            self.assertEqual(a["hidden_check"]["status"], "ok")
            alone = report["arms"]["alone"]
            self.assertEqual([t["event"] for t in alone["timeline"]], ["start", "kill", "restart", "pi_ended"])
            self.assertEqual(alone["hidden_check"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
