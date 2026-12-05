"""Places the pre-extracted 300-VW frames beside place.py's trees, and the gate's inputs cut from them. Trusted, one-time.

    python3 -I -B place_frames.py --scratch S --frames FRAMES --data-300w PREP --data-300vw RAW300VW [--extract]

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

S/hidden/PLACE-FRAMES.json records what was linked and the hashes. Exit status: 0 placed, 1 refused.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
for p in (HERE, START):
    if p not in sys.path:
        sys.path.insert(0, p)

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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--data-300w", required=True)
    ap.add_argument("--data-300vw", required=True)
    ap.add_argument("--extract", action="store_true")
    a = ap.parse_args(argv)
    try:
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
