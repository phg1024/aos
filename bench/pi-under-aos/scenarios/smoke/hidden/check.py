"""The smoke scenario's hidden check: out.txt holds the line hello. Prints {"status": ...} and exits 0 on a pass."""

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--workspace", required=True)
a = ap.parse_args()
try:
    ok = (Path(a.workspace) / "out.txt").read_text() == "hello\n"
except OSError:
    ok = False
print(json.dumps({"status": "ok" if ok else "failed", "passed": int(ok), "failed": int(not ok)}))
sys.exit(0 if ok else 1)
