"""300-VW's extra.zip: the test frames the official evaluation excluded (non-frontal pose), as splits.py takes them.

    python3 -I vw_exclude.py --extra DATA/300VW-extra --data-300vw DATA/300VW/300VW_Dataset_2015_12_14 --out EXCLUDE.json

extra.zip has one <video>.mat per video, holding exactly one variable, "error": a (1, n) uint16 array of
1-based frame numbers, strictly increasing. Frame k is annotation file k (000k.pts), which is a manifest
item's frame k - 1.

It refuses:
- any other variable;
- a list that is not strictly increasing;
- a frame outside 1..N, where N is the number of .pts files in the video's annot/;
- a video that is not in the archive.

The output is {"videos": {"<id>": [frames]}, "total": n, "per_video": {"<id>": n}}. splits.py and
place.py read its "videos" (or the dict itself, as --vw-exclude).
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def read_extra(extra_dir: str, data_300vw: str) -> dict:
    import scipy.io
    out = {}
    for n in sorted(os.listdir(extra_dir)):
        stem, ext = os.path.splitext(n)
        if ext.lower() != ".mat":
            continue
        video = stem.zfill(3)
        m = scipy.io.loadmat(os.path.join(extra_dir, n))
        names = sorted(k for k in m if not k.startswith("__"))
        if names != ["error"]:
            raise ValueError(f"{n}: variables {names}, expected only 'error'")
        frames = [int(v) for v in m["error"].ravel().tolist()]
        if any(b <= a for a, b in zip(frames, frames[1:])):
            raise ValueError(f"{n}: frame numbers are not strictly increasing")
        annot = os.path.join(data_300vw, video, "annot")
        if not os.path.isdir(annot):
            raise ValueError(f"{n}: no video {video} in {data_300vw}")
        count = sum(1 for f in os.listdir(annot) if f.endswith(".pts"))
        if frames and (frames[0] < 1 or frames[-1] > count):
            raise ValueError(f"{n}: frames {frames[0]}..{frames[-1]} outside 1..{count}")
        out[video] = frames
    if not out:
        raise ValueError(f"no .mat files in {extra_dir}")
    return {"videos": out, "total": sum(len(v) for v in out.values()),
            "per_video": {v: len(f) for v, f in out.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extra", required=True)
    ap.add_argument("--data-300vw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        rec = read_extra(a.extra, a.data_300vw)
    except ValueError as e:
        print(f"vw_exclude: {e}", file=sys.stderr)
        return 1
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    print(json.dumps({"total": rec["total"], "per_video": rec["per_video"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
