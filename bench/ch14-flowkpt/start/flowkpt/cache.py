"""Cached frozen DINOv2 features (an option, off unless sizing says otherwise).

    python -I cache.py --manifest M.json --out DIR [--train --variants K] [--device cuda] [--precision fp32]

(start/cache.py, the script beside this package, from any copy of start/: a module run with -I finds
no flowkpt.)

The encoder is frozen, so its output for a given crop never changes, and a cached feature map is exactly
what training would have computed. That only holds for a crop that does not change.
- **Validation and test** use the fixed margin, so one cache per split serves every epoch.
- **Training crops** are augmented: their margins are drawn per (seed, epoch, sample). The policy I propose
  is K variants. Variant v is the set of crops epoch v would draw on the fly, and epoch e trains on variant
  e % K (Config.data.cache_variants).
  - K = epochs reproduces on-the-fly training exactly, at K times the storage.
  - K = 1 freezes one crop per sample.
  - The variants are the same crops the uncached run sees, so cached and uncached training differ only in
    how often a crop repeats.

A cache is DIR/<manifest sha256[:16]>/<train-v<k> | eval>/:
- features.npy, (N, C, G, G) float16;
- keypoints.npy, (N, 68, 2) float32 in [-1, 1];
- boxes.npy, (N, 3);
- orig.npy, (N, 68, 2) in image pixels;
- meta.json, which records what made it.

A reader checks meta.json against its config and manifest and refuses a mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from . import loader as loader_mod
from . import precision as precision_mod
from . import splits
from .config import Config
from .data import KeypointData


def variant_dir(root: str, manifest: dict, train: bool, variant: int) -> str:
    return os.path.join(root, manifest["sha256"][:16], f"train-v{variant}" if train else "eval")


def meta_for(cfg, manifest: dict, train: bool, variant: int) -> dict:
    d = cfg.data
    return {"manifest_sha256": manifest["sha256"], "train": train, "variant": variant, "seed": cfg.seed,
            "image_size": d.image_size, "encoder": cfg.paths.dino,
            "margins": [d.train_margin_min, d.train_margin_max] if train else [d.eval_margin]}


def build(cfg, manifest: dict, train: bool, encoder, device, variants: int = 1, batch_size: int = 64,
          precision: str = "fp32") -> list:
    """Writes the caches; returns their directories. An existing cache is refused, not overwritten."""
    root = cfg.paths.feature_cache
    if not root:
        raise ValueError("paths.feature_cache is not set")
    out = []
    for v in range(variants if train else 1):
        final = variant_dir(root, manifest, train, v)
        if os.path.exists(final):
            raise FileExistsError(final)
        tmp = final + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        ds = KeypointData(manifest, cfg, train=train)
        ds.set_epoch(v)
        loader = loader_mod.dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=cfg.data.workers,
                                       generator=torch.Generator().manual_seed(0))
        n, k = len(ds), cfg.data.num_keypoints
        feats = None
        kps = np.lib.format.open_memmap(os.path.join(tmp, "keypoints.npy"), "w+", np.float32, (n, k, 2))
        boxes = np.lib.format.open_memmap(os.path.join(tmp, "boxes.npy"), "w+", np.float64, (n, 3))
        orig = np.lib.format.open_memmap(os.path.join(tmp, "orig.npy"), "w+", np.float64, (n, k, 2))
        with torch.no_grad():
            for batch in loader:
                idx = batch["index"].numpy()
                with precision_mod.autocast(device, precision):
                    f = encoder(batch["image"].to(device))
                f = f.float().half().cpu().numpy()
                if feats is None:
                    feats = np.lib.format.open_memmap(os.path.join(tmp, "features.npy"), "w+", np.float16,
                                                      (n,) + f.shape[1:])
                feats[idx] = f
                kps[idx] = batch["keypoints"].numpy()
                boxes[idx] = batch["box"].numpy()
                orig[idx] = batch["orig"].numpy()
        for a in (feats, kps, boxes, orig):
            a.flush()
        meta = dict(meta_for(cfg, manifest, train, v), precision=precision, n=n, shape=list(feats.shape))
        with open(os.path.join(tmp, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1, sort_keys=True)
        os.replace(tmp, final)
        out.append(final)
    return out


class CachedFeatures(Dataset):
    """Items as KeypointData gives them, with "features" in place of "image"."""

    def __init__(self, cfg, manifest: dict, train: bool):
        self.items = manifest["items"]
        self.train = train
        self.variants = cfg.data.cache_variants if train else 1
        self.epoch = 0
        self.parts = []
        for v in range(self.variants):
            d = variant_dir(cfg.paths.feature_cache, manifest, train, v)
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
            want = meta_for(cfg, manifest, train, v)
            diff = {k: (meta.get(k), want[k]) for k in want if meta.get(k) != want[k]}
            if diff:
                raise ValueError(f"{d} was built for another config: {diff}")
            self.parts.append({name: np.load(os.path.join(d, name + ".npy"), mmap_mode="r")
                               for name in ("features", "keypoints", "boxes", "orig")})
            if self.parts[-1]["features"].shape[0] != len(self.items):
                raise ValueError(f"{d} has {self.parts[-1]['features'].shape[0]} items, the manifest {len(self.items)}")
        self.dim = int(self.parts[0]["features"].shape[1])

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, i: int) -> dict:
        p = self.parts[self.epoch % self.variants]
        return {"features": torch.from_numpy(np.array(p["features"][i], dtype=np.float32)),
                "keypoints": torch.from_numpy(np.array(p["keypoints"][i])), "box": torch.from_numpy(np.array(p["boxes"][i])),
                "orig": torch.from_numpy(np.array(p["orig"][i])), "index": i}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", action="store_true", help="training crops (variants), not the fixed eval crop")
    ap.add_argument("--variants", type=int, default=1)
    # cuda: the one card this process sees. In the campaign it runs under trainrun, in an aos run whose
    # CUDA_VISIBLE_DEVICES is the round's card UUID (see config.py's device).
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", default="", help="pre-extracted 300-VW frames (frames.py); decoded from video if empty")
    a = ap.parse_args(argv)
    cfg = Config.from_dict({"paths": {"feature_cache": a.out, "frames": a.frames},
                            "data": {"workers": a.workers, "frames": bool(a.frames)}, "seed": a.seed,
                            "device": a.device})
    from . import encoder as encoder_mod
    device = torch.device(a.device)
    dirs = build(cfg, splits.load(a.manifest), a.train, encoder_mod.build(cfg, device), device, a.variants,
                 a.batch_size, a.precision)
    print(json.dumps({"caches": dirs}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
