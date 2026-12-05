"""S2 placement on the node: what agents may read, and what only the evaluator may. Trusted, one-time.

    python3 -I place.py --scratch S --data-300w PREP --data-300vw RAW300VW --vw-readme README
        [--vw-extra DIR | --vw-exclude EXCLUDE.json] [--val-fraction 0.1] [--val-videos 5] [--seed 0] [--final]

--vw-extra is extra.zip unpacked (vw_exclude.py reads and checks it); --vw-exclude is its JSON.

It splits by identity (flowkpt.splits, with the ReadMe check and the exclusions), then lays out:

    S/data/train/300W/...                hard links to the train and validation 300-W images and .pts
    S/data/train/300VW/<id>/...          hard links to the train and validation videos (vid.avi, annot/)
    S/data/manifests/train.json, val.json, summary.json
    S/data/MANIFEST.json                 every linked file and its sha256
    S/hidden/manifests/test.json, gate.json, final.json
    S/hidden/gate/inputs, S/hidden/gate/labels     testsets.py inputs for gate.json
    S/hidden/final/inputs, .../labels    the same for final.json, only with --final (every 300-VW test frame:
                                         large; Book's final grade)
    S/hidden/scores/                     where score.py writes
    S/hidden/PLACE.json                  what was placed, with the manifests' sha256

**What agents get:** DATA_300W=S/data/train/300W, DATA_300VW=S/data/train/300VW and
AOS_CH14_MANIFESTS=S/data/manifests. The manifests keep their paths relative to the roots, so they read
the linked tree unchanged.

**Hard links, not symlinks.** Landlock checks the path that is opened, so a link under S/data/train is
readable while the raw tree is not. Links need one filesystem; a cross-device link is refused unless
--copy.

Before it links anything, it refuses:
- manifests that share a file, a video or a key (check_disjoint);
- a test video directory among the training videos;
- an existing S/data/train or S/hidden.

Linked files and the hidden tree are made read-only (chmod a-w). Isolation itself is Landlock's, in the
workflows (S4): no agent grant covers S/hidden or the raw data.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
for p in (HERE, START):
    if p not in sys.path:
        sys.path.insert(0, p)

import testsets  # noqa: E402
import vw_exclude  # noqa: E402
from flowkpt import splits  # noqa: E402


def link(src: str, dst: str, copy: bool) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError as e:
        if not copy:
            raise OSError(f"cannot hard-link {src} to {dst} ({e}); same filesystem needed, or --copy") from e
        shutil.copy2(src, dst)


def read_only(root: str) -> None:
    for dirpath, dirs, names in os.walk(root):
        for n in names:
            p = os.path.join(dirpath, n)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def place(scratch: str, data_300w: str, data_300vw: str, vw_readme: str = "", vw_exclude: dict | None = None,
          val_fraction: float = 0.1, val_videos: int = 5, seed: int = 0, final: bool = False, copy: bool = False,
          allow_missing_videos: bool = False, image_size: int = 224) -> dict:
    train_root, hidden = os.path.join(scratch, "data", "train"), os.path.join(scratch, "hidden")
    for p in (train_root, hidden, os.path.join(scratch, "data", "manifests")):
        if os.path.exists(p):
            raise FileExistsError(p)
    tr, va, te, summary = splits.build(data_300w, data_300vw, val_fraction, val_videos, seed, allow_missing_videos,
                                       vw_readme, vw_exclude)
    splits.check_disjoint(tr, va, te)
    test_videos = {it["video"] for it in te["items"] if "video" in it}
    roots = {"300w": data_300w, "300vw": data_300vw}
    dst_roots = {"300w": os.path.join(train_root, "300W"), "300vw": os.path.join(train_root, "300VW")}
    files, videos = {}, set()
    for it in tr["items"] + va["items"]:
        if it["kind"] == "video_frame":
            if it["video"] in test_videos:
                raise splits.SplitError(f"test video {it['video']} among the training items")
            videos.add(it["video"])
            files[(it["root"], it["path"])] = it["sha256"]
            files[(it["root"], it["pts"])] = None
        else:
            files[(it["root"], it["path"])] = it["sha256"]
            files[(it["root"], it["pts"])] = None
    for (root, rel) in sorted(files):
        link(os.path.join(roots[root], rel), os.path.join(dst_roots[root], rel), copy)
    mdir = os.path.join(scratch, "data", "manifests")
    os.makedirs(mdir)
    shas = {"train": splits.write_json(os.path.join(mdir, "train.json"), tr),
            "val": splits.write_json(os.path.join(mdir, "val.json"), va)}
    splits.write_json(os.path.join(mdir, "summary.json"), dict(summary, sha256=shas))
    listing = []
    for (root, rel), digest in sorted(files.items()):
        p = os.path.join(dst_roots[root], rel)
        listing.append({"root": root, "path": rel, "sha256": digest or splits.sha256(p)})
    splits.write_json(os.path.join(scratch, "data", "MANIFEST.json"), {"files": listing})
    hm = os.path.join(hidden, "manifests")
    os.makedirs(hm)
    shas["test"] = splits.write_json(os.path.join(hm, "test.json"), te)
    gate, fin = testsets.select(splits.load(os.path.join(hm, "test.json")))
    shas["gate"] = splits.write_json(os.path.join(hm, "gate.json"), gate)
    shas["final"] = splits.write_json(os.path.join(hm, "final.json"), fin)
    counts = {}
    for name, enabled in (("gate", True), ("final", final)):
        if not enabled:
            continue
        m = splits.load(os.path.join(hm, name + ".json"))
        counts[name] = testsets.build_inputs(m, data_300w, data_300vw, os.path.join(hidden, name, "inputs"),
                                             os.path.join(hidden, name, "labels"), image_size=image_size)
    os.makedirs(os.path.join(hidden, "scores"))
    rec = {"sha256": shas, "items": {"train": len(tr["items"]), "val": len(va["items"]), "test": len(te["items"]),
                                      "gate": len(gate["items"]), "final": len(fin["items"])},
           "300vw_excluded_frames": summary.get("300vw_excluded_frames"),
           "linked_files": len(files), "train_videos": sorted(videos), "inputs": counts,
           "agents": {"DATA_300W": dst_roots["300w"], "DATA_300VW": dst_roots["300vw"], "AOS_CH14_MANIFESTS": mdir}}
    splits.write_json(os.path.join(hidden, "PLACE.json"), rec)
    read_only(train_root)
    read_only(hidden)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--data-300w", required=True, help="prep_300w.py's tree")
    ap.add_argument("--data-300vw", required=True)
    ap.add_argument("--vw-readme", required=True)
    ap.add_argument("--vw-exclude", default="")
    ap.add_argument("--vw-extra", default="", help="extra.zip unpacked: the excluded test frames, per video")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--val-videos", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--copy", action="store_true")
    a = ap.parse_args(argv)
    if a.vw_exclude and a.vw_extra:
        ap.error("give --vw-extra or --vw-exclude, not both")
    exclude = None
    try:
        if a.vw_extra:
            exclude = vw_exclude.read_extra(a.vw_extra, a.data_300vw)["videos"]
        elif a.vw_exclude:
            with open(a.vw_exclude) as f:
                exclude = json.load(f)
            exclude = exclude.get("videos", exclude)
        rec = place(a.scratch, a.data_300w, a.data_300vw, a.vw_readme, exclude, a.val_fraction, a.val_videos, a.seed,
                    a.final, a.copy)
    except (splits.SplitError, FileExistsError, OSError, ValueError) as e:
        print(f"place: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"items": rec["items"], "sha256": rec["sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
