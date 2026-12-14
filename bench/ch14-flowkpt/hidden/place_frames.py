"""Places the pre-extracted 300-VW frames beside place.py's trees, and the gate's inputs cut from them. Trusted, one-time.

    python3 -I -B place_frames.py --scratch S --frames FRAMES --data-300w PREP --data-300vw RAW300VW [--extract]
    python3 -I -B place_frames.py --scratch S --final --data-300w PREP --data-300vw RAW300VW

--extract first runs frames.extract (jpg, quality 95) over every annotated frame of the three placed manifests
into FRAMES, which must not exist yet; the frames job (node/job.sh frames) does this.

FRAMES is frames.py's output over every annotated 300-VW frame (train, val and test), with its FRAMES.json.
After place.py, this:
1. checks every video's frame set against FRAMES.json (frames.frame_set_sha256) before linking anything;
2. hard-links the frames of the train and validation videos, read-only, into S/data/train/300VW-frames/<id>/.
   That is the agents' paths.frames (AOS_CH14_FRAMES);
3. hard-links the frames of the test videos into S/hidden/300VW-frames/<id>/, where no agent's grant reaches;
4. cuts the gate's inputs again from those frames into S/hidden/gate-frames/{inputs,labels}
   (testsets.build_inputs). The crops are then the same jpg pixels the agents train and validate on. The
   labels are the same as gate/labels. Which inputs the gate uses is the workflows' choice (S4).

It refuses:
- a video of S/data/manifests' train or val in S/hidden/manifests/test.json, or the reverse;
- a frame set that differs from FRAMES.json;
- an annotated frame that was not extracted;
- an existing target.

S/hidden/PLACE-FRAMES.json records what was linked and the hashes.

**--final** (after the above; node/job.sh place --final) cuts Book's final grade, every item of
S/hidden/manifests/final.json, exactly as the gate's inputs were cut: the same function
(testsets.build_inputs), the same jpg frames (S/hidden/300VW-frames), the same 300-W tree, and the seed, crop
size and margin that S/hidden/gate-frames/labels/inputs.json records. It writes S/hidden/final-frames/{inputs,labels}
(through final-frames.tmp, renamed when checked) and S/hidden/PLACE-FINAL.json (counts, the comparison, every
file's sha256). It refuses, before cutting anything:
- final.json's per-set counts other than FINAL_COUNTS;
- a gate.json item that is not in final.json as it is;
and after cutting, any gate item whose crop, seed, ground truth or box in the final cut is not byte-identical to
gate-frames' (the final cut is then removed).

Exit status: 0 placed, 1 refused.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
for p in (HERE, START):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import place  # noqa: E402
import testsets  # noqa: E402
from flowkpt import data  # noqa: E402
from flowkpt import frames as frames_mod  # noqa: E402
from flowkpt import splits  # noqa: E402


def place_frames(scratch: str, frames_root: str, data_300w: str, data_300vw: str, image_size: int = 224) -> dict:
    train_dst = os.path.join(scratch, "data", "train", "300VW-frames")
    hidden_dst = os.path.join(scratch, "hidden", "300VW-frames")
    gate_dir = os.path.join(scratch, "hidden", "gate-frames")
    for p in (train_dst, hidden_dst, gate_dir):
        if os.path.exists(p):
            raise FileExistsError(p)
    tr = splits.load(os.path.join(scratch, "data", "manifests", "train.json"))
    va = splits.load(os.path.join(scratch, "data", "manifests", "val.json"))
    te = splits.load(os.path.join(scratch, "hidden", "manifests", "test.json"))
    splits.check_disjoint(tr, va, te)
    with open(os.path.join(frames_root, "FRAMES.json")) as f:
        recorded = json.load(f)
    wanted = {}
    for m, where in ((tr, "train"), (va, "train"), (te, "hidden")):
        for it in m["items"]:
            if it["kind"] == "video_frame":
                wanted.setdefault(it["video"], (where, set()))[1].add(it["frame"])
    problems = []
    for video, (_, frames) in sorted(wanted.items()):
        rec = recorded["videos"].get(video)
        d = os.path.join(frames_root, video)
        if rec is None or not os.path.isdir(d):
            problems.append(f"{video}: not extracted")
            continue
        if frames_mod.frame_set_sha256(d) != rec["frame_set_sha256"]:
            problems.append(f"{video}: the frames differ from FRAMES.json")
        missing = [k for k in frames if data.frame_file(frames_root, {"video": video, "frame": k}) is None]
        if missing:
            problems.append(f"{video}: {len(missing)} annotated frames not extracted")
    if problems:
        raise splits.SplitError("; ".join(problems[:10]))
    linked = {"train": 0, "hidden": 0}
    for video, (where, frames) in sorted(wanted.items()):
        dst = train_dst if where == "train" else hidden_dst
        for k in sorted(frames):
            src = data.frame_file(frames_root, {"video": video, "frame": k})
            place.link(src, os.path.join(dst, video, os.path.basename(src)), copy=False)
            linked[where] += 1
    gate = splits.load(os.path.join(scratch, "hidden", "manifests", "gate.json"))
    counts = testsets.build_inputs(gate, data_300w, data_300vw, os.path.join(gate_dir, "inputs"),
                                   os.path.join(gate_dir, "labels"), frames=hidden_dst, image_size=image_size)
    rec = {"frames_root": os.path.abspath(frames_root), "format": recorded.get("format"),
           "quality": recorded.get("quality"), "linked_frames": linked,
           "videos": {"train": sorted(v for v, (w, _) in wanted.items() if w == "train"),
                      "hidden": sorted(v for v, (w, _) in wanted.items() if w == "hidden")},
           "frame_set_sha256": {v: recorded["videos"][v]["frame_set_sha256"] for v in sorted(wanted)},
           "gate_frames_inputs": counts, "agents": {"AOS_CH14_FRAMES": train_dst}}
    place.read_only(train_dst)
    place.read_only(hidden_dst)
    place.read_only(gate_dir)
    splits.write_json(os.path.join(scratch, "hidden", "PLACE-FRAMES.json"), rec)
    return rec


# hidden/manifests/final.json's items per set on the node (Book, 2026-12-14): 959 300-W and 121,278 300-VW, 122,237.
FINAL_COUNTS = {"300vw/category1": 62135, "300vw/category2": 32805, "300vw/category3": 26338,
                "300w/common": 224, "300w/challenging": 135, "300w/private_indoor": 300, "300w/private_outdoor": 300}
CHUNK = 256  # rows compared at a time


def set_counts(manifest: dict) -> dict:
    return dict(sorted(collections.Counter(it["set"] for it in manifest["items"]).items()))


def check_final_manifest(final: dict, gate: dict, expected: dict) -> None:
    """Refuses final.json unless its counts are expected's and every gate item is in it unchanged."""
    counts = set_counts(final)
    if counts != dict(sorted(expected.items())):
        raise splits.SplitError(f"final.json's items per set are {counts}, not {dict(sorted(expected.items()))}")
    by_key = {it["key"]: it for it in final["items"]}
    if len(by_key) != len(final["items"]):
        raise splits.SplitError("final.json repeats a key")
    differ = [it["key"] for it in gate["items"] if by_key.get(it["key"]) != it]
    if differ:
        raise splits.SplitError(f"{len(differ)} gate items are not in final.json as they are, e.g. {differ[0]}")


def compare_with_gate(final_dir: str, gate_dir: str) -> dict:
    """{set: gate items checked}. Every gate item's crop (inputs/<set>.npy row), seed (keys.json), ground truth and
    box (labels/<set>.npz) in final_dir must be byte-identical to gate_dir's; SplitError names the first that is not."""
    with open(os.path.join(gate_dir, "labels", "inputs.json")) as f:
        gate_info = json.load(f)
    with open(os.path.join(final_dir, "labels", "inputs.json")) as f:
        final_info = json.load(f)
    for k in ("seed", "image_size", "margin"):
        if gate_info[k] != final_info[k]:
            raise splits.SplitError(f"the final cut's {k} is {final_info[k]}, the gate's {gate_info[k]}")
    checked = {}
    for name in sorted(gate_info["sets"]):
        f = testsets.set_file(name)
        if name not in final_info["sets"]:
            raise splits.SplitError(f"{name}: in the gate's inputs, not in the final cut")
        with open(os.path.join(gate_dir, "inputs", f + ".keys.json")) as fh:
            gkeys = json.load(fh)
        with open(os.path.join(final_dir, "inputs", f + ".keys.json")) as fh:
            fkeys = json.load(fh)
        row = {k["key"]: i for i, k in enumerate(fkeys)}
        idx = []
        for g in gkeys:
            i = row.get(g["key"])
            if i is None:
                raise splits.SplitError(f"{name}: gate item {g['key']} is not in the final cut")
            if fkeys[i] != g:
                raise splits.SplitError(f"{name}: {g['key']}'s seed differs from the gate's")
            idx.append(i)
        idx = np.asarray(idx, dtype=np.int64)
        gi = np.load(os.path.join(gate_dir, "inputs", f + ".npy"), mmap_mode="r")
        fi = np.load(os.path.join(final_dir, "inputs", f + ".npy"), mmap_mode="r")
        if gi.dtype != fi.dtype or gi.shape[1:] != fi.shape[1:]:
            raise splits.SplitError(f"{name}: crops {fi.dtype} {fi.shape[1:]}, the gate's {gi.dtype} {gi.shape[1:]}")
        for s in range(0, len(idx), CHUNK):
            a, b = np.asarray(gi[s:s + CHUNK]), np.asarray(fi[idx[s:s + CHUNK]])
            if a.tobytes() != b.tobytes():
                bad = next(j for j in range(len(a)) if a[j].tobytes() != b[j].tobytes())
                raise splits.SplitError(f"{name}: {gkeys[s + bad]['key']}'s crop differs from the gate's")
        gl, fl = np.load(os.path.join(gate_dir, "labels", f + ".npz")), np.load(os.path.join(final_dir, "labels", f + ".npz"))
        if gl["image_size"].tobytes() != fl["image_size"].tobytes():
            raise splits.SplitError(f"{name}: the crop size differs from the gate's")
        for k in ("keys", "orig", "box"):
            if gl[k].dtype != fl[k].dtype or gl[k].tobytes() != fl[k][idx].tobytes():
                raise splits.SplitError(f"{name}: the labels' {k} differ from the gate's")
        checked[name] = int(len(idx))
    return checked


def file_hashes(root: str) -> dict:
    out = {}
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            out[os.path.relpath(p, root)] = splits.sha256(p)
    return dict(sorted(out.items()))


def place_final(scratch: str, data_300w: str, data_300vw: str, expected: dict = FINAL_COUNTS) -> dict:
    hidden = os.path.join(scratch, "hidden")
    out, tmp = os.path.join(hidden, "final-frames"), os.path.join(hidden, "final-frames.tmp")
    record = os.path.join(hidden, "PLACE-FINAL.json")
    for p in (out, tmp, record):
        if os.path.exists(p):
            raise FileExistsError(p)
    frames, gate_dir = os.path.join(hidden, "300VW-frames"), os.path.join(hidden, "gate-frames")
    if not os.path.isdir(frames) or not os.path.isfile(os.path.join(gate_dir, "labels", "inputs.json")):
        raise splits.SplitError("no S/hidden/300VW-frames or gate-frames: the frames job comes first")
    final = splits.load(os.path.join(hidden, "manifests", "final.json"))
    gate = splits.load(os.path.join(hidden, "manifests", "gate.json"))
    check_final_manifest(final, gate, expected)
    with open(os.path.join(gate_dir, "labels", "inputs.json")) as f:
        gi = json.load(f)
    params = {"seed": int(gi["seed"]), "image_size": int(gi["image_size"]), "margin": float(gi["margin"])}
    try:
        counts = testsets.build_inputs(final, data_300w, data_300vw, os.path.join(tmp, "inputs"),
                                       os.path.join(tmp, "labels"), frames=frames, **params)
        if counts != dict(sorted(expected.items())):
            raise splits.SplitError(f"the final cut holds {counts}, not {expected}")
        checked = compare_with_gate(tmp, gate_dir)
        if sum(checked.values()) != len(gate["items"]):
            raise splits.SplitError(f"{sum(checked.values())} gate items compared, gate.json has {len(gate['items'])}")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    os.replace(tmp, out)
    place.read_only(out)
    rec = {"from": {"final_json_sha256": final["sha256"], "gate_json_sha256": gate["sha256"],
                    "frames": "hidden/300VW-frames", "data_300w": os.path.abspath(data_300w), "gate_params": params},
           "sets": counts, "items": sum(counts.values()),
           "gate_items_identical": checked, "files": file_hashes(out)}
    splits.write_json(record, rec)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--data-300w", required=True)
    ap.add_argument("--data-300vw", required=True)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--final", action="store_true", help="cut final.json's inputs from the placed frames, as the gate's")
    a = ap.parse_args(argv)
    if a.final and (a.extract or a.frames):
        ap.error("--final takes neither --frames nor --extract: it reads the frames already placed")
    if not a.final and not a.frames:
        ap.error("--frames is required")
    try:
        if a.final:
            rec = place_final(a.scratch, a.data_300w, a.data_300vw)
            print(json.dumps({"final": rec["items"], "sets": rec["sets"],
                              "gate_items_identical": sum(rec["gate_items_identical"].values())}))
            return 0
        if a.extract:
            if os.path.exists(a.frames):
                raise FileExistsError(a.frames)
            ms = [splits.load(os.path.join(a.scratch, "data", "manifests", n)) for n in ("train.json", "val.json")]
            ms.append(splits.load(os.path.join(a.scratch, "hidden", "manifests", "test.json")))
            s = frames_mod.extract(ms, a.data_300vw, a.frames, fmt="jpg", quality=95)
            missing = {v: r["missing"] for v, r in s["videos"].items() if r["missing"]}
            if missing:
                raise splits.SplitError(f"annotated frames past the end of their video: {missing}")
        rec = place_frames(a.scratch, a.frames, a.data_300w, a.data_300vw)
    except (splits.SplitError, FileExistsError, OSError, ValueError, KeyError) as e:
        print(f"place_frames: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"linked_frames": rec["linked_frames"], "gate_frames_inputs": sum(rec["gate_frames_inputs"].values())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
