"""Prints the tree hash of a candidate directory (refcommon.tree_hash), the hash the bench, the
archive check and the ledger record. Usage: python3 -I treehash.py DIR. Exit status: 0 printed,
1 not a directory or it holds a symbolic link."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import refcommon  # noqa: E402


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: treehash.py DIR", file=sys.stderr)
        return 2
    try:
        print(refcommon.tree_hash(argv[0]))
    except (OSError, ValueError) as e:
        print(f"treehash: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
