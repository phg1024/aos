"""Unpacks the four scenes the plan uses from nerf_synthetic.zip to scratch.

    python3 -I unpack.py ZIP OUT_DIR [--scenes lego ficus ship drums]

The zip's sha256 must match the record fetch_dataset.py wrote beside it
(nerf_synthetic.json). Only members under nerf_synthetic/<scene>/ for the
chosen scenes are extracted; an absolute path, a `..`, a backslash or a
symlink anywhere in those refuses the whole zip, and so do members that
would unpack to more than 2 GiB in all (four scenes are about 0.6 GB), or
whose CRC does not match. Scenes land in
OUT_DIR/nerf_synthetic/<scene>, which must not exist, and each must have
100 train and 200 test frames whose images exist. OUT_DIR/nerf_synthetic/
manifest.json records the zip's hash and each scene's tree hash.
Exit status: 0 unpacked, 1 refused or failed, 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

SCENES = ("lego", "ficus", "ship", "drums")
ROOT = "nerf_synthetic"
FRAMES = {"train": 100, "test": 200}
MAX_UNPACKED_BYTES = 2 << 30
CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def tree_hash(root: Path) -> tuple[str, int, int]:
    """sha256 over each file's relative path and sha256, in sorted order; the file count; the bytes."""
    h = hashlib.sha256()
    count = size = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        h.update(f"{rel}\0{file_sha256(path)}\n".encode())
        count += 1
        size += path.stat().st_size
    return h.hexdigest(), count, size


def members_to_extract(zf: zipfile.ZipFile, scenes: tuple[str, ...],
                       max_bytes: int = MAX_UNPACKED_BYTES) -> list[zipfile.ZipInfo]:
    """The members of the chosen scenes; raises ValueError on anything unsafe among them."""
    wanted = []
    for info in zf.infolist():
        name = info.filename
        parts = PurePosixPath(name).parts
        if len(parts) < 2 or parts[0] != ROOT or parts[1] not in scenes:
            continue
        if name.startswith("/") or "\\" in name or ".." in parts:
            raise ValueError(f"unsafe member name: {name!r}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"symlink member: {name!r}")
        wanted.append(info)
    names = [i.filename for i in wanted]
    if len(names) != len(set(names)):
        raise ValueError("duplicate member names")
    total = sum(i.file_size for i in wanted)
    if total > max_bytes:
        raise ValueError(f"the scenes would unpack to {total} bytes, more than {max_bytes}")
    missing = [s for s in scenes if not any(PurePosixPath(n).parts[1] == s for n in names)]
    if missing:
        raise ValueError(f"scenes not in the zip: {missing}")
    return wanted


def check_scene(scene_dir: Path) -> dict:
    """Frame counts per split; raises ValueError when a split or an image is missing."""
    counts = {}
    for split, want in FRAMES.items():
        meta = json.loads((scene_dir / f"transforms_{split}.json").read_text())
        frames = meta["frames"]
        if len(frames) != want:
            raise ValueError(f"{scene_dir.name} {split}: {len(frames)} frames, want {want}")
        for frame in frames:
            image = scene_dir / (frame["file_path"].removeprefix("./") + ".png")
            if not image.is_file():
                raise ValueError(f"{scene_dir.name} {split}: missing {image.name}")
        counts[split] = len(frames)
    return counts


def unpack(zip_path: Path, out_dir: Path, scenes: tuple[str, ...], max_bytes: int = MAX_UNPACKED_BYTES) -> dict:
    record = json.loads(zip_path.with_suffix(".json").read_text())
    zip_sha = file_sha256(zip_path)
    if zip_sha != record["sha256"]:
        raise ValueError(f"the zip's sha256 is {zip_sha}, its record says {record['sha256']}")
    dest = out_dir / ROOT
    taken = [s for s in scenes if (dest / s).exists()]
    if taken:
        raise ValueError(f"already unpacked: {taken}")
    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".unpack-", dir=dest))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            # extract checks each member's CRC as it goes and raises BadZipFile on a mismatch.
            for info in members_to_extract(zf, scenes, max_bytes):
                zf.extract(info, tmp)
        manifest = {"zip": zip_path.name, "zip_sha256": zip_sha, "scenes": {}}
        for scene in scenes:
            src = tmp / ROOT / scene
            frames = check_scene(src)
            digest, count, size = tree_hash(src)
            manifest["scenes"][scene] = {"tree_sha256": digest, "files": count, "bytes": size, "frames": frames}
        for scene in scenes:
            (tmp / ROOT / scene).rename(dest / scene)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    manifest_path = dest / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("zip_sha256") == zip_sha:
            manifest["scenes"] = {**old["scenes"], **manifest["scenes"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("zip")
    ap.add_argument("out_dir")
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), choices=SCENES)
    args = ap.parse_args(argv)
    try:
        manifest = unpack(Path(args.zip).resolve(), Path(args.out_dir), tuple(args.scenes))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        print(f"unpack: {e}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
