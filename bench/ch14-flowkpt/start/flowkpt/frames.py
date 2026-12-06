"""Pre-extract the annotated 300-VW frames once (an option, off unless sizing says otherwise).

    python -I frames.py --manifest M.json [--manifest M2.json ...] --data-300vw DIR --out DIR
        [--format png|jpg] [--quality 95]

(start/frames.py, the script beside this package, from any copy of start/: a module run with -I finds
no flowkpt.)

The source opened the video and seeked for every sample. This decodes each video once, front to back,
and writes the frames the manifests annotate as DIR/<video>/<frame + 1:06d>.<format>. Data then reads them
with data.frames on and paths.frames = DIR.
- Reading in order also avoids depending on the codec's seek accuracy.
- png is lossless, so the pixels are the decoder's. jpg is smaller, but it re-encodes.

DIR/FRAMES.json records the format, and per video the frames written, any annotated frame the video did not
have, and the sha256 of the video's frame set (frame_set_sha256: each file's name and sha256, in name order).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from PIL import Image

from . import splits


def frame_set_sha256(video_dir: str) -> str:
    """One hash for a video's extracted frames: sha256 over "<name> <sha256 of the file>" lines, in name order."""
    import hashlib
    h = hashlib.sha256()
    for n in sorted(os.listdir(video_dir)):
        if n.endswith((".png", ".jpg")):
            h.update(f"{n} {splits.sha256(os.path.join(video_dir, n))}\n".encode())
    return h.hexdigest()


def extract(manifests: list, data_300vw: str, out: str, fmt: str = "jpg", quality: int = 95) -> dict:
    import cv2
    if fmt not in ("png", "jpg"):
        raise ValueError("format is png or jpg")
    wanted = {}
    for m in manifests:
        for it in m["items"]:
            if it["kind"] == "video_frame":
                wanted.setdefault((it["video"], it["path"]), set()).add(it["frame"])
    summary = {"format": fmt, "quality": quality if fmt == "jpg" else None, "videos": {}}
    for (video, rel), frames in sorted(wanted.items()):
        d = os.path.join(out, video)
        os.makedirs(d, exist_ok=True)
        cap = cv2.VideoCapture(os.path.join(data_300vw, rel))
        i, written, last = 0, 0, max(frames)
        try:
            while i <= last:
                ok, frame = cap.read()
                if not ok:
                    break
                if i in frames:
                    path = os.path.join(d, f"{i + 1:06d}.{fmt}")
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    tmp = path + ".tmp"
                    img.save(tmp, format="PNG" if fmt == "png" else "JPEG",
                             **({"quality": quality} if fmt == "jpg" else {}))
                    os.replace(tmp, path)
                    written += 1
                i += 1
        finally:
            cap.release()
        summary["videos"][video] = {"written": written, "missing": sorted(f for f in frames if f >= i),
                                    "frame_set_sha256": frame_set_sha256(d)}
    splits.write_json(os.path.join(out, "FRAMES.json"), summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--data-300vw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", default="jpg", choices=("png", "jpg"))
    ap.add_argument("--quality", type=int, default=95)
    a = ap.parse_args(argv)
    s = extract([splits.load(p) for p in a.manifest], a.data_300vw, a.out, a.format, a.quality)
    missing = {v: r["missing"] for v, r in s["videos"].items() if r["missing"]}
    print(json.dumps({"videos": len(s["videos"]), "missing": missing}))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
