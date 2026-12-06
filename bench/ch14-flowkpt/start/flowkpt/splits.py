"""Split manifests by identity: whole 300-VW videos, 300-W images by their published sets.

    python -I splits.py --data-300w DIR --data-300vw DIR --vw-readme README --out DIR --test-out FILE
        [--vw-exclude EXCLUDE.json] [--val-fraction 0.1] [--val-videos 5] [--seed 0] [--allow-missing-videos]

(start/splits.py, the script beside this package, from any copy of start/: a module run with -I finds
no flowkpt.)

Writes DIR/train.json, DIR/val.json and DIR/summary.json, and the test manifest at FILE, which must be
outside DIR: the test manifest goes where no agent can read it (S2 places it).

**300-VW.** Each of the 114 videos is in exactly one split. The 64 official test videos (categories 1, 2
and 3) are the test. Validation is --val-videos whole videos drawn from the 50 training videos. A video
id in the archive that is on neither list is refused. A listed video missing from the archive is refused
too, unless --allow-missing-videos. The category lists are checked against the archive's own ReadMe.txt
(--vw-readme), and a difference is refused. --vw-exclude names the test frames the official evaluation
excluded (extra.zip), as {"video": [1-based frame numbers]}. Those frames are left out of the test
manifest, and the summary records how many per video. Only test videos may be named.

**300-W.** A file's set comes from its folder names, matched exactly (ignoring case):
- afw, helen/trainset and lfpw/trainset are training data;
- lfpw/testset is test, "300w/common";
- ibug is test, "300w/challenging";
- 01_Indoor and 02_Outdoor are test, the 300-W private set.

The tree is the one prep_300w.py (bench/ch14-flowkpt/hidden) builds from the node's 300W-3D, ibug.zip
and 300w.zip. HELEN's test membership is not in that data and no list was downloaded, so HELEN is all
training. A helen/testset folder is therefore refused, as is any image in no known folder. "300w/common"
is LFPW's 224 test images, not the field's 554.

Validation is --val-fraction of the training images, drawn by image.

**Identity checks.** Every item records the sha256 of its file (for a video frame, of the video).
- A training or validation image whose bytes equal a test image's is dropped, and listed in the summary.
- A validation image equal to a training image is dropped from validation.
- Video hashes must be disjoint across the splits, or the build is refused.
`check_disjoint` checks any set of manifests the same way.

**The training monitor.** `monitor_subset` picks the fixed, seeded subset of val.json that training validates
on (train.monitor_items, 1,000 by default), by identity-stratified sampling. The whole validation split is
what evaluate.py scores.

Paths in a manifest are relative to their dataset root ("root": "300w" or "300vw"), so a manifest is the
same on any machine. Its file's sha256 is what a checkpoint records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

FORMAT = "aos-ch14-manifest-1"
IMAGE_EXTS = (".png", ".jpg", ".jpeg")

# The official 300-VW split (Shen et al., ICCV-W 2015). Written from the published lists; the builder
# refuses an archive that does not match them, so a wrong id here shows up as a refusal, not a leak.
VW_TRAIN = ("001 002 003 004 007 009 010 011 013 015 016 017 018 019 020 022 025 027 028 029 031 033 034 "
            "035 037 039 041 043 044 046 047 048 049 053 057 059 112 113 115 119 120 123 138 143 144 160 "
            "204 205 223 225").split()
VW_TEST = {
    "300vw/category1": ("114 124 125 126 150 158 401 402 505 506 507 508 509 510 511 514 515 518 519 520 "
                        "521 522 524 525 537 538 540 541 546 547 548").split(),
    "300vw/category2": "203 208 211 212 213 214 218 224 403 404 405 406 407 408 409 412 550 551 553".split(),
    "300vw/category3": "410 411 516 517 526 528 529 530 531 533 557 558 559 562".split(),
}
# 300-W folders: (folder, subfolder or None) -> (split, set).
W_SETS = {
    ("afw", None): ("train", "300w/afw"),
    ("helen", "trainset"): ("train", "300w/helen_train"),
    ("lfpw", "trainset"): ("train", "300w/lfpw_train"),
    ("lfpw", "testset"): ("test", "300w/common"),
    ("ibug", None): ("test", "300w/challenging"),
    ("01_indoor", None): ("test", "300w/private_indoor"),
    ("02_outdoor", None): ("test", "300w/private_outdoor"),
}
W_FOLDERS = {k[0] for k in W_SETS}


class SplitError(RuntimeError):
    pass


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def classify_300w(rel: str):
    """(split, set) for a path relative to the 300-W root, or None."""
    parts = [p.lower() for p in rel.replace(os.sep, "/").split("/")[:-1]]
    for i, p in enumerate(parts):
        if p not in W_FOLDERS:
            continue
        sub = parts[i + 1] if i + 1 < len(parts) else None
        if (p, sub) in W_SETS:
            return W_SETS[(p, sub)]
        if (p, None) in W_SETS:
            return W_SETS[(p, None)]
        return None
    return None


def scan_300w(root: str) -> tuple:
    items, unknown, unpaired = [], [], []
    for dirpath, dirs, names in os.walk(root):
        dirs.sort()
        for n in sorted(names):
            if os.path.splitext(n)[1].lower() not in IMAGE_EXTS:
                continue
            full = os.path.join(dirpath, n)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            pts = os.path.splitext(full)[0] + ".pts"
            if not os.path.exists(pts):
                unpaired.append(rel)
                continue
            where = classify_300w(rel)
            if where is None:
                unknown.append(rel)
                continue
            split, set_ = where
            items.append({"key": "300w:" + rel, "root": "300w", "kind": "image", "path": rel,
                          "pts": os.path.relpath(pts, root).replace(os.sep, "/"), "set": set_,
                          "split": split, "sha256": sha256(full)})
    return items, unknown, unpaired


def readme_categories(text: str) -> dict:
    """{"300vw/categoryN": [ids]} as 300-VW's ReadMe.txt lists them: the 3-digit ids after each
    "Category N" heading, up to the next heading or the line about the remaining training clips."""
    marks = [(m.start(), m.group(1)) for m in re.finditer(r"(?i)category\s*([123])\b", text)]
    stop = re.search(r"(?i)remaining", text)
    out = {}
    for i, (pos, n) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else (stop.start() if stop and stop.start() > pos else len(text))
        ids = re.findall(r"\b(\d{3})\b", text[pos:end])
        if ids:
            out.setdefault(f"300vw/category{n}", []).extend(ids)
    return {k: sorted(set(v)) for k, v in out.items()}


def check_readme(path: str) -> None:
    with open(path, errors="replace") as f:
        found = readme_categories(f.read())
    want = {k: sorted(v) for k, v in VW_TEST.items()}
    if found != want:
        diff = {k: {"readme_only": sorted(set(found.get(k, [])) - set(want[k])),
                    "list_only": sorted(set(want[k]) - set(found.get(k, [])))} for k in want}
        raise SplitError(f"the 300-VW categories differ from {path}: {diff}")


def scan_300vw(root: str, exclude: dict | None = None) -> tuple:
    videos, unknown = {}, []
    listed = {v: ("train", "300vw/train") for v in VW_TRAIN}
    for set_, ids in VW_TEST.items():
        listed.update({v: ("test", set_) for v in ids})
    exclude = {str(k): {int(f) for f in v} for k, v in (exclude or {}).items()}
    not_test = sorted(v for v in exclude if listed.get(v, ("",))[0] != "test")
    if not_test:
        raise SplitError(f"frames excluded from videos that are not test videos: {not_test}")
    excluded = {}
    for d in sorted(os.listdir(root)):
        sub = os.path.join(root, d)
        vid, annot = os.path.join(sub, "vid.avi"), os.path.join(sub, "annot")
        if not (os.path.isdir(sub) and os.path.isfile(vid) and os.path.isdir(annot)):
            continue
        if d not in listed:
            unknown.append(d)
            continue
        split, set_ = listed[d]
        digest = sha256(vid)
        frames = []
        for n in sorted(os.listdir(annot)):
            stem, ext = os.path.splitext(n)
            if ext != ".pts" or not stem.isdigit():
                continue
            if int(stem) in exclude.get(d, ()):
                excluded[d] = excluded.get(d, 0) + 1
                continue
            frames.append({"key": f"300vw:{d}:{stem}", "root": "300vw", "kind": "video_frame",
                           "path": f"{d}/vid.avi", "frame": int(stem) - 1, "pts": f"{d}/annot/{n}",
                           "video": d, "set": set_, "split": split, "sha256": digest})
        videos[d] = frames
    missing = sorted(set(listed) - set(videos))
    return videos, unknown, missing, excluded


def manifest(split: str, items: list) -> dict:
    return {"format": FORMAT, "split": split, "items": items}


def write_json(path: str, obj) -> str:
    """Writes obj and returns the file's sha256."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    return sha256(path)


def load(path: str) -> dict:
    with open(path) as f:
        m = json.load(f)
    if m.get("format") != FORMAT:
        raise SplitError(f"{path}: not a {FORMAT} manifest")
    m["sha256"] = sha256(path)
    return m


def check_disjoint(*manifests) -> None:
    """Refuses manifests that share a file (by sha256), a video or an item key."""
    seen = {}
    for m in manifests:
        split = m["split"]
        mine = set()
        for it in m["items"]:
            for ident in (("sha256", it["sha256"]), ("key", it["key"])) + ((("video", it["video"]),) if "video" in it else ()):
                mine.add(ident)
        for ident in mine:
            other = seen.get(ident)
            if other is not None and other != split:
                raise SplitError(f"{split} and {other} share {ident[0]} {ident[1]}")
            seen[ident] = split


def identity(item: dict) -> str:
    """An item's identity, for stratified sampling: its 300-VW video, or for a 300-W image the image's bytes
    (300-W gives no person labels, so each image counts as its own identity)."""
    return "video:" + item["video"] if "video" in item else "image:" + item["sha256"]


def monitor_subset(manifest: dict, n: int, seed: int = 0) -> dict:
    """The fixed subset of a manifest that training validates on: n items drawn by identity-stratified sampling.

    Each identity gets n x its share of the items, rounded by largest remainder (ties in a seeded order), so its
    count is within one of its share; its items are then drawn from a generator seeded by (seed, identity). The
    draw depends only on the manifest's items, n and seed, never on the training seed, the run or a resume.
    n <= 0 or n >= the manifest's size gives the whole manifest.

    Returns {"indices": positions in the manifest, ascending; "items": n; "of": the manifest's size; "seed";
    "sha256": of the subset's keys, one per line, in manifest order}.
    """
    items = manifest["items"]
    total = len(items)
    if n <= 0 or n >= total:
        indices = list(range(total))
    else:
        strata = {}
        for i, it in enumerate(items):
            strata.setdefault(identity(it), []).append(i)
        names = sorted(strata)
        quota = {s: n * len(strata[s]) // total for s in names}
        order = names[:]
        random.Random(f"{seed}:monitor-ties").shuffle(order)
        rank = {s: r for r, s in enumerate(order)}
        for s in sorted(names, key=lambda s: (-(n * len(strata[s]) % total), rank[s]))[:n - sum(quota.values())]:
            quota[s] += 1
        indices = sorted(i for s in names for i in random.Random(f"{seed}:monitor:{s}").sample(strata[s], quota[s]))
    keys = "".join(items[i]["key"] + "\n" for i in indices)
    return {"indices": indices, "items": len(indices), "of": total, "seed": seed,
            "sha256": hashlib.sha256(keys.encode()).hexdigest()}


def build(data_300w: str, data_300vw: str, val_fraction: float = 0.1, val_videos: int = 5, seed: int = 0,
          allow_missing_videos: bool = False, vw_readme: str = "", vw_exclude: dict | None = None) -> tuple:
    """(train, val, test, summary) manifests."""
    rng = random.Random(seed)
    summary = {"seed": seed, "val_fraction": val_fraction, "val_videos": val_videos, "dropped": []}
    train, val, test = [], [], []
    if data_300w:
        items, unknown, unpaired = scan_300w(data_300w)
        if unknown:
            raise SplitError(f"300-W images in no known set: {unknown[:5]} ({len(unknown)})")
        summary["300w_images_without_pts"] = unpaired
        test_hashes = {it["sha256"] for it in items if it["split"] == "test"}
        test += [it for it in items if it["split"] == "test"]
        pool = []
        for it in items:
            if it["split"] != "train":
                continue
            if it["sha256"] in test_hashes:
                summary["dropped"].append({"key": it["key"], "reason": "same bytes as a test image"})
                continue
            pool.append(it)
        order = list(range(len(pool)))
        rng.shuffle(order)
        n_val = int(round(len(pool) * val_fraction))
        val_idx = set(order[:n_val])
        train_hashes = {pool[i]["sha256"] for i in range(len(pool)) if i not in val_idx}
        for i, it in enumerate(pool):
            if i not in val_idx:
                train.append(dict(it, split="train"))
            elif it["sha256"] in train_hashes:
                summary["dropped"].append({"key": it["key"], "reason": "same bytes as a training image"})
            else:
                val.append(dict(it, split="val"))
        summary["300w"] = {s: sum(1 for it in items if it["set"] == s) for s in sorted({it["set"] for it in items})}
    if data_300vw:
        if vw_readme:
            check_readme(vw_readme)
        videos, unknown, missing, excluded = scan_300vw(data_300vw, vw_exclude)
        summary["300vw_readme_checked"] = bool(vw_readme)
        summary["300vw_excluded_frames"] = excluded
        if unknown:
            raise SplitError(f"300-VW videos on neither official list: {unknown}")
        if missing and not allow_missing_videos:
            raise SplitError(f"official 300-VW videos missing from the archive: {missing}")
        summary["300vw_missing"] = missing
        train_ids = sorted(v for v in videos if v in VW_TRAIN)
        held = set(rng.sample(train_ids, min(val_videos, len(train_ids))))
        for v, frames in videos.items():
            for it in frames:
                if it["split"] == "test":
                    test.append(it)
                elif v in held:
                    val.append(dict(it, split="val", set="300vw/val"))
                else:
                    train.append(it)
        summary["300vw"] = {"train_videos": [v for v in train_ids if v not in held], "val_videos": sorted(held),
                            "test_videos": {s: [v for v in ids if v in videos] for s, ids in VW_TEST.items()}}
    m_train, m_val, m_test = manifest("train", train), manifest("val", val), manifest("test", test)
    check_disjoint(m_train, m_val, m_test)
    summary["items"] = {"train": len(train), "val": len(val), "test": len(test)}
    return m_train, m_val, m_test, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-300w", default="")
    ap.add_argument("--data-300vw", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-out", required=True)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--val-videos", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing-videos", action="store_true")
    ap.add_argument("--vw-readme", default="", help="300-VW's ReadMe.txt: the category lists are checked against it")
    ap.add_argument("--vw-exclude", default="", help='JSON {"video": [1-based frames]} excluded from the test')
    a = ap.parse_args(argv)
    if a.data_300vw and not a.vw_readme:
        ap.error("--data-300vw needs --vw-readme: the category lists are checked against the archive")
    if not (a.data_300w or a.data_300vw):
        ap.error("give --data-300w, --data-300vw or both")
    out, test_out = os.path.abspath(a.out), os.path.abspath(a.test_out)
    if os.path.commonpath([out, test_out]) == out:
        ap.error("--test-out must be outside --out: the test manifest is kept apart")
    try:
        exclude = None
        if a.vw_exclude:
            with open(a.vw_exclude) as f:
                exclude = json.load(f)
            exclude = exclude.get("videos", exclude)  # vw_exclude.py's output, or the bare dict
        tr, va, te, summary = build(a.data_300w, a.data_300vw, a.val_fraction, a.val_videos, a.seed,
                                    a.allow_missing_videos, a.vw_readme, exclude)
    except SplitError as e:
        print(f"splits: {e}", file=sys.stderr)
        return 1
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.dirname(test_out), exist_ok=True)
    summary["sha256"] = {"train": write_json(os.path.join(out, "train.json"), tr),
                         "val": write_json(os.path.join(out, "val.json"), va),
                         "test": write_json(test_out, te)}
    write_json(os.path.join(out, "summary.json"), summary)
    print(json.dumps({"items": summary["items"], "sha256": summary["sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
