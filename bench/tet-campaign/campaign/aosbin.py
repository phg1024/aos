"""The aos binary a campaign or a preflight round runs, for its record: its path and sha256, and from
phase0/ship-aos.sh's <binary>.json beside it, the commit it was built from and the Go version, with whether
that file's sha256 is the binary's. Standard library.

    python3 -I aosbin.py PATH      prints the record (JSON)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def record(path) -> dict:
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out = {"path": str(path), "sha256": h.hexdigest(), "commit": None, "go_version": None, "shipped": False}
    try:
        meta = json.loads(path.with_name(path.name + ".json").read_text())
    except (OSError, ValueError):
        return out
    out.update(commit=meta.get("commit"), go_version=meta.get("go_version"), shipped=meta.get("sha256") == out["sha256"])
    return out


def main(argv: list) -> int:
    if len(argv) != 1:
        print("usage: aosbin.py PATH", file=sys.stderr)
        return 2
    print(json.dumps(record(argv[0]), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
