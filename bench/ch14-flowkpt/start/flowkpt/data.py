"""Datasets over a split manifest: crops, landmarks and what is needed to map predictions back.

An item gives:
- "image": (3, S, S) float in [0, 1];
- "keypoints": (68, 2), normalized to [-1, 1] in the crop;
- "box": [x0, y0, side], the crop in image pixels;
- "orig": (68, 2), the ground truth in image pixels, for the metric;
- "index": the item's position in the manifest.

Training crops draw their margins from (seed, epoch, index), so a crop does not depend on the worker that
loads it or on where a resumed run starts. Eval crops use the fixed margin.

300-VW frames are decoded from the video (open, seek, read, as the source did), or read from
pre-extracted files when data.frames is on (frames.py). Frame k is annotation file k + 1 (the files count
from 000001).
"""

from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import geometry

FRAME_EXT = ("png", "jpg")


def roots(cfg) -> dict:
    return {"300w": cfg.paths.data_300w, "300vw": cfg.paths.data_300vw}


def frame_file(frames_root: str, item: dict) -> str | None:
    for ext in FRAME_EXT:
        p = os.path.join(frames_root, item["video"], f"{item['frame'] + 1:06d}.{ext}")
        if os.path.exists(p):
            return p
    return None


def load_image(item: dict, roots_: dict, frames_root: str = "") -> Image.Image:
    root = roots_.get(item["root"])
    if not root:
        raise FileNotFoundError(f"no root configured for {item['root']}")
    if item["kind"] == "image":
        return Image.open(os.path.join(root, item["path"])).convert("RGB")
    if frames_root:
        p = frame_file(frames_root, item)
        if p is None:
            raise FileNotFoundError(f"frame {item['key']} not extracted under {frames_root}")
        return Image.open(p).convert("RGB")
    import cv2
    cap = cv2.VideoCapture(os.path.join(root, item["path"]))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame"])
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise IOError(f"could not read frame {item['frame']} of {item['path']}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def load_keypoints(item: dict, roots_: dict) -> np.ndarray:
    return geometry.read_pts(os.path.join(roots_[item["root"]], item["pts"]))


class KeypointData(Dataset):
    def __init__(self, manifest: dict, cfg, train: bool):
        self.items = manifest["items"]
        self.cfg = cfg
        self.train = train
        self.epoch = 0
        self.roots = roots(cfg)
        self.frames = cfg.paths.frames if cfg.data.frames else ""
        if cfg.data.frames and not cfg.paths.frames:
            raise ValueError("data.frames is on but paths.frames is not set")

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def margins(self, index: int, epoch: int | None = None) -> np.ndarray:
        d = self.cfg.data
        if not self.train:
            return geometry.fixed_margins(d.eval_margin)
        rng = np.random.default_rng([self.cfg.seed, self.epoch if epoch is None else epoch, index])
        return geometry.random_margins(rng, d.train_margin_min, d.train_margin_max)

    def crop(self, index: int, epoch: int | None = None) -> dict:
        item = self.items[index]
        size = self.cfg.data.image_size
        kp = load_keypoints(item, self.roots)
        if kp.shape[0] != self.cfg.data.num_keypoints:
            raise ValueError(f"{item['key']}: {kp.shape[0]} points, expected {self.cfg.data.num_keypoints}")
        box = geometry.crop_box(kp, self.margins(index, epoch))
        image = geometry.crop_image(load_image(item, self.roots, self.frames), box, size)
        crop_kp = geometry.to_crop(kp, box, size)
        # uint8 here, in the worker: float in the main process (image_to_float), so a batch crossing the
        # worker's pipe is a quarter of the bytes (flowkpt.loader).
        return {"image": np.ascontiguousarray(np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)),
                "keypoints": torch.from_numpy(geometry.normalize(crop_kp, size).astype(np.float32)),
                "box": torch.from_numpy(box), "orig": torch.from_numpy(kp.astype(np.float64)), "index": index}

    def __getitem__(self, index: int) -> dict:
        return self.crop(index)


class Subset(Dataset):
    """Some items of a dataset (KeypointData or CachedFeatures), by position: item j is the base's item
    indices[j], with "index" j, so evaluate.run reads its key from this subset's items."""

    def __init__(self, base, indices):
        self.base, self.indices = base, list(indices)
        self.items = [base.items[i] for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def __getitem__(self, j: int) -> dict:
        return dict(self.base[self.indices[j]], index=j)


def image_to_float(image: np.ndarray) -> np.ndarray:
    """A uint8 crop (3, H, W), or a batch of them, as float32 in [0, 1]: numpy's division, the values the items
    held when they were float. flowkpt.loader applies it to each batch in the main process."""
    return np.asarray(image, dtype=np.float32) / 255.0


def batches(n: int, batch_size: int, seed: int, epoch: int, shuffle: bool) -> list:
    """The epoch's batches of indices: a permutation from (seed, epoch) when shuffling. The last short batch
    is kept, as the source's DataLoader kept it."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100003 + epoch)).tolist() if shuffle \
        else list(range(n))
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]
