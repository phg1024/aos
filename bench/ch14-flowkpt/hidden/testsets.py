"""The hidden test sets and the inputs a candidate predictor is given. Trusted code: the evaluator's, not the agents'.

    python3 -I testsets.py select --test TEST.json --out DIR
    python3 -I testsets.py inputs --manifest DIR/gate.json --data-300w D --data-300vw D --out INPUTS --labels LABELS
        [--frames F] [--seed 0] [--image-size 224] [--margin 0.2]

**select** turns the full test manifest (flowkpt.splits --test-out) into two:
- **gate.json** is what every round is judged on:
  - 300-W common (LFPW test, 224) and challenging (IBUG, 135): "300w/test", 359 images;
  - every 10th annotated frame of each 300-VW test video (the frames whose 0-based position in the
    video's sorted annotation list is a multiple of 10).
- **final.json** is Book's final grade: every test item, including the 300-W private set (indoor/outdoor)
  and every 300-VW frame.

**inputs** crops a manifest's items the one shared way (the ground-truth box, squared, with a fixed
margin of 0.2, resized to 224; flowkpt.geometry). It writes:
- INPUTS/<set>.npy: uint8, (N, 3, S, S);
- INPUTS/<set>.keys.json: [{"key", "seed"}]. The seed is the item's sampling-noise seed,
  flowkpt.evaluate.item_seed(seed, key);
- LABELS/<set>.npz: keys, the original-pixel landmarks "orig" (N, 68, 2), and the crop "box" (N, 3).

The file name of a set is its name with "/" as "__". A candidate's predict.py reads INPUTS only; LABELS is
for score.py alone. Both directories go where S2 places them, outside every agent's grant.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
if START not in sys.path:
    sys.path.insert(0, START)

from flowkpt import data, geometry, splits  # noqa: E402
from flowkpt.evaluate import item_seed  # noqa: E402

GATE_SETS = ("300w/common", "300w/challenging", "300vw/category1", "300vw/category2", "300vw/category3")
VW_STRIDE = 10


def set_file(name: str) -> str:
    return name.replace("/", "__")


def select(test: dict) -> tuple:
    """(gate, final) manifests from the full test manifest."""
    items = test["items"]
    by_video = {}
    for it in items:
        if it["kind"] == "video_frame":
            by_video.setdefault(it["video"], []).append(it)
    keep = set()
    for frames in by_video.values():
        frames.sort(key=lambda it: it["frame"])
        keep.update(it["key"] for i, it in enumerate(frames) if i % VW_STRIDE == 0)
    gate = [it for it in items if it["set"] in GATE_SETS and (it["kind"] != "video_frame" or it["key"] in keep)]
    missing = [s for s in GATE_SETS if not any(it["set"] == s for it in gate)]
    if missing:
        raise ValueError(f"the test manifest has no items for gate sets {missing}")
    return ({"format": splits.FORMAT, "split": "test", "selection": f"gate: 300-W common+challenging, 300-VW every {VW_STRIDE}th annotated frame",
             "items": gate},
            {"format": splits.FORMAT, "split": "test", "selection": "final: every test item", "items": list(items)})


class _Cfg:
    """The few config fields KeypointData-style loading needs, without a full Config."""

    def __init__(self, data_300w, data_300vw, frames):
        self.paths = type("P", (), {"data_300w": data_300w, "data_300vw": data_300vw, "frames": frames})()


def build_inputs(manifest: dict, data_300w: str, data_300vw: str, out: str, labels: str, frames: str = "",
                 seed: int = 0, image_size: int = 224, margin: float = 0.2) -> dict:
    """Writes the crops, keys and labels per set; returns {set: n}."""
    roots = data.roots(_Cfg(data_300w, data_300vw, frames))
    by_set = {}
    for it in manifest["items"]:
        by_set.setdefault(it["set"], []).append(it)
    os.makedirs(out, exist_ok=True)
    os.makedirs(labels, exist_ok=True)
    counts = {}
    for name, items in sorted(by_set.items()):
        f = set_file(name)
        n = len(items)
        imgs = np.lib.format.open_memmap(os.path.join(out, f + ".npy.tmp"), "w+", np.uint8, (n, 3, image_size, image_size))
        orig = np.zeros((n, 68, 2), np.float64)
        boxes = np.zeros((n, 3), np.float64)
        for i, it in enumerate(items):
            kp = data.load_keypoints(it, roots)
            if kp.shape != (68, 2):
                raise ValueError(f"{it['key']}: {kp.shape[0]} points")
            box = geometry.crop_box(kp, geometry.fixed_margins(margin))
            crop = geometry.crop_image(data.load_image(it, roots, frames), box, image_size)
            imgs[i] = np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1)
            orig[i], boxes[i] = kp, box
        imgs.flush()
        del imgs
        os.replace(os.path.join(out, f + ".npy.tmp"), os.path.join(out, f + ".npy"))
        keys = [it["key"] for it in items]
        splits.write_json(os.path.join(out, f + ".keys.json"),
                          [{"key": k, "seed": item_seed(seed, k)} for k in keys])
        np.savez(os.path.join(labels, f + ".npz"), keys=np.array(keys), orig=orig, box=boxes,
                 image_size=np.array(image_size))
        counts[name] = n
    splits.write_json(os.path.join(labels, "inputs.json"),
                      {"manifest_sha256": manifest.get("sha256"), "seed": seed, "image_size": image_size,
                       "margin": margin, "sets": counts})
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--test", required=True)
    s.add_argument("--out", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--manifest", required=True)
    i.add_argument("--data-300w", default="")
    i.add_argument("--data-300vw", default="")
    i.add_argument("--frames", default="")
    i.add_argument("--out", required=True)
    i.add_argument("--labels", required=True)
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--image-size", type=int, default=224)
    i.add_argument("--margin", type=float, default=0.2)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        gate, final = select(splits.load(a.test))
        os.makedirs(a.out, exist_ok=True)
        shas = {"gate": splits.write_json(os.path.join(a.out, "gate.json"), gate),
                "final": splits.write_json(os.path.join(a.out, "final.json"), final)}
        print(json.dumps({"gate": len(gate["items"]), "final": len(final["items"]), "sha256": shas}))
        return 0
    if os.path.abspath(a.labels) == os.path.abspath(a.out) or \
            os.path.commonpath([os.path.abspath(a.out), os.path.abspath(a.labels)]) == os.path.abspath(a.out):
        ap.error("--labels must be outside --out: the predictor reads the inputs, never the labels")
    counts = build_inputs(splits.load(a.manifest), a.data_300w, a.data_300vw, a.out, a.labels, a.frames,
                          a.seed, a.image_size, a.margin)
    print(json.dumps({"sets": counts}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
