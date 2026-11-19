"""Candidate trees for the driver: their hash, the size cap, and keeping one.

    python3 -I treehash.py DIR             prints DIR's tree hash (refcommon.tree_hash), after the size cap
    python3 -I treehash.py --keep SRC DIR  copies SRC to DIR/<its tree hash>, read-only, unless one is there
                                           already, and prints the hash
    python3 -I treehash.py --keep-artifact SRC DIR   the same for a prepared artifact (refcommon's artifact caps)

The cap (refcommon.MAX_CANDIDATE_BYTES, MAX_CANDIDATE_FILES) and the refusal of
links and special files are the archive check's. --keep hashes the copy, not the
source, and keeps it only when the copy is whole. Exit status: 0 printed, 1
refused or failed, 2 usage.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import refcommon  # noqa: E402


def keep(src: Path, into: Path, copy=refcommon.copy_candidate) -> str:
    into.mkdir(parents=True, exist_ok=True)
    partial = into / f".partial-{os.getpid()}"
    try:
        digest = copy(src, partial)
        if (into / digest).exists():
            return digest
        os.rename(partial, into / digest)
        return digest
    finally:
        if partial.exists():
            for dirpath, _, _ in os.walk(partial):
                os.chmod(dirpath, 0o755)
            shutil.rmtree(partial)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if len(argv) == 1:
            refcommon.candidate_files(argv[0])
            print(refcommon.tree_hash(argv[0]))
        elif len(argv) == 3 and argv[0] == "--keep":
            print(keep(Path(argv[1]), Path(argv[2])))
        elif len(argv) == 3 and argv[0] == "--keep-artifact":
            print(keep(Path(argv[1]), Path(argv[2]), refcommon.copy_artifact))
        else:
            print(__doc__.split("\n\n")[1], file=sys.stderr)
            return 2
    except (OSError, ValueError) as e:
        print(f"treehash: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
