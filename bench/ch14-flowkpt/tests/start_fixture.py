"""A tiny 300-W and 300-VW in the real folder layouts, for the start/ tests, and a config over it."""

from __future__ import annotations

import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.join(os.path.dirname(HERE), "start")
sys.path.insert(0, HERE)
sys.path.insert(0, START)

import fakes  # noqa: E402

fakes.install()

from flowkpt.config import Config  # noqa: E402

# 300-W under the dlib bundle's folder name, which must not be mistaken for ibug.
W_LAYOUT = {"afw": 3, "helen/trainset": 2, "lfpw/trainset": 2, "lfpw/testset": 1,
            "ibug": 1, "300W/01_Indoor": 1, "300W/02_Outdoor": 1}
W_PARENT = "ibug_300W_large_face_landmark_dataset"
VIDEOS = {"001": 4, "002": 4, "003": 4, "114": 3, "203": 3, "410": 3}


def face(rng, w, h):
    """68 points inside the image, with the eye corners (36, 45) well apart."""
    pts = np.stack([rng.uniform(w * 0.3, w * 0.7, 68), rng.uniform(h * 0.3, h * 0.7, 68)], axis=1)
    pts[36] = (w * 0.3, h * 0.4)
    pts[45] = (w * 0.7, h * 0.4)
    return pts


def write_video(path: str, frames: np.ndarray) -> None:
    """BGR frames as an MJPG .avi, which OpenCV writes and reads without ffmpeg: a real video where the real cv2
    is installed (the node), fakes' numpy stand-in where it is not (the Mac's test env)."""
    import cv2
    h, w = frames.shape[1:3]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"cv2 cannot write {path}")
    for f in frames:
        out.write(np.ascontiguousarray(f))
    out.release()


def make(root: str, size=(64, 48)) -> tuple:
    """(data_300w, data_300vw). One afw image's bytes are copied into ibug, as a cross-set duplicate."""
    from PIL import Image
    rng = np.random.default_rng(0)
    w, h = size
    d300w = os.path.join(root, "300W")
    first_afw = None
    for folder, n in W_LAYOUT.items():
        d = os.path.join(d300w, W_PARENT, folder)
        os.makedirs(d, exist_ok=True)
        for i in range(n):
            stem = os.path.join(d, f"{folder.replace('/', '_')}_{i}")
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(stem + ".png")
            with open(stem + ".pts", "w") as f:
                f.write(fakes.pts(face(rng, w, h)))
            if folder == "afw" and first_afw is None:
                first_afw = stem
    dup = os.path.join(d300w, W_PARENT, "ibug", "dup_of_afw")
    shutil.copy(first_afw + ".png", dup + ".png")
    shutil.copy(first_afw + ".pts", dup + ".pts")
    d300vw = os.path.join(root, "300VW")
    for v, frames in VIDEOS.items():
        vd = os.path.join(d300vw, v)
        os.makedirs(os.path.join(vd, "annot"))
        write_video(os.path.join(vd, "vid.avi"), rng.integers(0, 255, (frames, h, w, 3), dtype=np.uint8))
        for k in range(frames):
            with open(os.path.join(vd, "annot", f"{k + 1:06d}.pts"), "w") as f:
                f.write(fakes.pts(face(rng, w, h)))
    return d300w, d300vw


def config(root: str, d300w: str, d300vw: str, **over) -> Config:
    d = {"paths": {"data_300w": d300w, "data_300vw": d300vw, "manifests": os.path.join(root, "manifests"),
                   "dino": "stub", "feature_cache": os.path.join(root, "cache"), "frames": ""},
         "data": {"image_size": 56, "workers": 0, "frames": False},
         # fp32 on the Mac's CPU, where fp16 autocast is slow; the fp16 path has its own tests.
         "train": {"batch_size": 4, "max_steps": 6, "eval_interval_steps": 3, "checkpoint_interval_steps": 3,
                   "precision": "fp32"},
         "eval": {"batch_size": 4, "precision": "fp32"},
         "device": "cpu", "run_dir": os.path.join(root, "run")}
    for k, v in over.items():
        if isinstance(v, dict):
            d.setdefault(k, {}).update(v)
        else:
            d[k] = v
    return Config.from_dict(d, env={})


def build_manifests(root: str, d300w: str, d300vw: str, **kw):
    from flowkpt import splits
    tr, va, te, summary = splits.build(d300w, d300vw, val_fraction=kw.get("val_fraction", 0.2),
                                       val_videos=kw.get("val_videos", 1), seed=0, allow_missing_videos=True)
    out = os.path.join(root, "manifests")
    os.makedirs(out, exist_ok=True)
    splits.write_json(os.path.join(out, "train.json"), tr)
    splits.write_json(os.path.join(out, "val.json"), va)
    os.makedirs(os.path.join(root, "hidden"), exist_ok=True)
    splits.write_json(os.path.join(root, "hidden", "test.json"), te)
    return tr, va, te, summary


def readme(root: str) -> str:
    """300-VW's ReadMe.txt as the archive has it (Book read it on the node): CRLF, one line per category."""
    from flowkpt import splits
    lines = ["This folder contains the video data and annotations prepared for the 300VW challenge.", "",
             "the composition of this dataset is as follows:", ""]
    for n, ids in enumerate(splits.VW_TEST.values(), 1):
        lines += [f"Category {n} test clips: " + ", ".join(ids), ""]
    lines += ["", "The remaining 50 clips form the training set, which is not further divided into categories."]
    path = os.path.join(root, "ReadMe.txt")
    with open(path, "wb") as f:
        f.write(("\r\n".join(lines) + "\r\n").encode())
    return path
