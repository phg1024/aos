"""A flat copy of the DINOv2 snapshot: one directory of real files, no symbolic links. Standard library.

    python -I -B dino_flat.py --record <scratch>/hf/dino.json --out <scratch>/hf/dinov2-base

The Hugging Face cache keeps a snapshot's files as symbolic links into ../../blobs/<hash>. Landlock (AOS's
sandbox, landlock.confine) checks the path a link resolves to, so a confinement that grants the snapshot
directory alone cannot read its files (preflight p2: PermissionError on config.json). Every place that loads
DINO (the agents' mounts, trainrun's runs inside them, the gate's predict.py, the hidden evaluator) reads
this copy instead, as paths.dino.

It copies each file the record lists (dino.json's "files", what build_env.sh dino fetched and hashed) from
the snapshot, following the link. Each copy must hash to the record's sha256. The copy goes to OUT.tmp,
then is renamed to OUT and made read-only. The record gains "flat": OUT and "flat_files". OUT must not
exist. Exit status: 0 written, 1 a check failed, 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def flatten(record_path: str, out: str) -> dict:
    with open(record_path) as f:
        rec = json.load(f)
    snap, files = rec["snapshot"], rec["files"]
    if os.path.exists(out):
        raise FileExistsError(out)
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    flat = {}
    for name, want in sorted(files.items()):
        if "/" in name or name.startswith("."):
            raise ValueError(f"{name}: not a plain file name")
        dst = os.path.join(tmp, name)
        shutil.copyfile(os.path.realpath(os.path.join(snap, name)), dst)  # the blob's bytes, never a link
        got = sha256(dst)
        if got != want:
            raise ValueError(f"{name}: the copy hashes to {got}, the record says {want}")
        os.chmod(dst, 0o444)
        flat[name] = got
    for entry in os.scandir(tmp):
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            raise ValueError(f"{entry.name} is not a regular file")
    os.chmod(tmp, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    os.replace(tmp, out)
    rec.update(flat=os.path.abspath(out), flat_files=flat)
    with open(record_path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    os.replace(record_path + ".tmp", record_path)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        rec = flatten(a.record, a.out)
    except (OSError, ValueError, KeyError) as e:
        print(f"dino_flat: {e}", file=sys.stderr)
        return 1 if not isinstance(e, KeyError) else 2
    print(json.dumps({"flat": rec["flat"], "files": rec["flat_files"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
