"""Splits the unpacked scenes into what each role may read, once per node, before the freeze.

    python3 -I stage.py SCRATCH
    python3 -I stage.py --add SCRATCH       # Part 2: the stages a node staged before lacks
    python3 -I stage.py --verify SCRATCH

From SCRATCH/data/nerf_synthetic/<scene> (unpack.py's output, checked against
its manifest first) it copies, read-only:

    SCRATCH/visible/lego         lego's train split: every agent with run, and the bench
    SCRATCH/hidden/lego-test     lego's test split: the verifier and the gate's checks
    SCRATCH/hidden/ficus         ficus's train split: likewise
    SCRATCH/hidden/ficus-test    ficus's test split: likewise
    SCRATCH/hidden/ship-test     ship's test split (Part 2: the photo bar and the guard): likewise
    SCRATCH/hidden/drums-test    drums's test split: likewise

Each directory holds transforms_<split>.json and the images its frames name,
nothing else; the val split is not copied. ship's and drums's train splits
stay in data/, which no round mounts. None of them may exist yet. SCRATCH/staged.json
records each directory's tree hash (unpack.tree_hash), so the driver can check
them before every round. --add stages the directories staged.json does not yet
hold (Part 2's ship-test and drums-test on a node staged for Part 1), none of
which may exist, and adds them to it; --verify also fails while one is not
staged. Exit status: 0 staged, 1 refused or failed, 2 usage.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase0" / "data"))

import unpack  # noqa: E402

STAGES = (  # (directory, scene, split)
    ("visible/lego", "lego", "train"),
    ("hidden/lego-test", "lego", "test"),
    ("hidden/ficus", "ficus", "train"),
    ("hidden/ficus-test", "ficus", "test"),
    ("hidden/ship-test", "ship", "test"),
    ("hidden/drums-test", "drums", "test"),
)


class Refused(Exception):
    pass


def split_files(scene_dir: Path, split: str) -> list:
    """The transforms file and every image its frames name, relative to the scene."""
    meta = json.loads((scene_dir / f"transforms_{split}.json").read_text())
    files = [f"transforms_{split}.json"]
    for frame in meta["frames"]:
        rel = PurePosixPath(frame["file_path"].removeprefix("./") + ".png")
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != split:
            raise Refused(f"{scene_dir.name} {split}: a frame names {frame['file_path']!r}, outside {split}/")
        files.append(rel.as_posix())
    return files


def read_only(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), stat.S_IRUSR | stat.S_IRGRP)
    for dirpath, _, _ in sorted(os.walk(root), key=lambda w: -len(w[0])):
        os.chmod(dirpath, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)


def stage(scratch: Path, add: bool = False) -> dict:
    data = scratch / "data" / "nerf_synthetic"
    manifest = json.loads((data / "manifest.json").read_text())
    if add:
        record = json.loads((scratch / "staged.json").read_text())
        if record.get("source_zip_sha256") != manifest.get("zip_sha256"):
            raise Refused("staged.json was staged from another download; nothing was staged")
    else:
        record = {"source_zip_sha256": manifest.get("zip_sha256"), "stages": {}}
    stages = [st for st in STAGES if st[0] not in record["stages"]]
    for scene in sorted({s for _, s, _ in stages}):
        want = manifest["scenes"].get(scene, {}).get("tree_sha256")
        got, _, _ = unpack.tree_hash(data / scene)
        if got != want:
            raise Refused(f"{scene}: tree hash {got[:12]} does not match the manifest's {str(want)[:12]}")
    for rel, _, _ in stages:
        if (scratch / rel).exists():
            raise Refused(f"{scratch / rel} exists; nothing was staged")
    for rel, scene, split in stages:
        dest = scratch / rel
        files = split_files(data / scene, split)
        for f in files:
            src = data / scene / f
            if src.is_symlink() or not src.is_file():
                raise Refused(f"{src} is missing or not a regular file")
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest / f)
        digest, count, size = unpack.tree_hash(dest)
        read_only(dest)
        record["stages"][rel] = {"scene": scene, "split": split, "tree_sha256": digest, "files": count, "bytes": size}
    (scratch / "staged.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def verify(scratch: Path) -> list:
    """What no longer matches staged.json; empty when everything does."""
    record = json.loads((scratch / "staged.json").read_text())
    problems = [f"{rel}: not staged (stage.py --add)" for rel, _, _ in STAGES if rel not in record["stages"]]
    for rel, want in record["stages"].items():
        got, _, _ = unpack.tree_hash(scratch / rel)
        if got != want["tree_sha256"]:
            problems.append(f"{rel}: tree hash {got[:12]}, staged {want['tree_sha256'][:12]}")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (1, 2) or (len(argv) == 2 and argv[0] not in ("--verify", "--add")):
        print("usage: stage.py [--verify | --add] SCRATCH", file=sys.stderr)
        return 2
    scratch = Path(argv[-1])
    if not scratch.is_absolute():
        print("stage: SCRATCH must be absolute", file=sys.stderr)
        return 2
    try:
        if argv[0] == "--verify":
            problems = verify(scratch)
            for p in problems:
                print(f"stage: {p}", file=sys.stderr)
            return 1 if problems else 0
        print(json.dumps(stage(scratch, add=argv[0] == "--add"), indent=2))
    except (Refused, OSError, KeyError, ValueError) as e:
        print(f"stage: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
