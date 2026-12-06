"""The aos binary for the tests that run a real aos: $AOS_BIN when it is set, else built from this tree with go.

The node has no Go toolchain and its synced tree no cmd/ or go.mod: there Eval sets AOS_BIN to the aos the
campaign uses, and these tests run under its Landlock sandbox. A set AOS_BIN that is not an executable file is
an error, never a skip.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import unittest

CH14 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(CH14))


def aos(dest_dir: str) -> str:
    """The path of an aos to run: $AOS_BIN, or one built into dest_dir. unittest.SkipTest when neither can be had."""
    given = os.environ.get("AOS_BIN", "")
    if given:
        if not (os.path.isfile(given) and os.access(given, os.X_OK)):
            raise AssertionError(f"AOS_BIN={given} is not an executable file")
        return os.path.realpath(given)
    if not shutil.which("go") or not os.path.exists(os.path.join(REPO, "go.mod")):
        raise unittest.SkipTest("needs an aos binary: AOS_BIN is unset, and there is no go and go.mod to build one")
    out = os.path.join(dest_dir, "aos")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
    subprocess.run(["go", "build", "-buildvcs=false", "-o", out, "./cmd/aos"], cwd=REPO, check=True, env=env)
    return out
