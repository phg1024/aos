"""Evaluation on a whole split: seeded sampling, NME in the original image's pixels, per set.

    python -I evaluate.py --checkpoint CKPT --manifest TEST.json --out SCORES.json
        [--data-300w DIR] [--data-300vw DIR] [--frames DIR] [--per-item FILE] [--device cuda] [--precision fp32]

Run start/evaluate.py, the script beside this package, from any copy of start/: a module run with -I finds
no flowkpt. The test manifest is an argument: it and its images live where no agent can read them, and the hidden
evaluator passes their paths here. Every item in the manifest is scored; the source stopped after its
first 1000.

The sampler's starting noise is drawn per item, from (eval.seed, the item's key), so a prediction does not
depend on the batch size or the item's position. Stochastic DDIM (eta > 0) draws its per-step noise from
one generator per batch, seeded from the batch's first key.
Predictions go from the model's [-1, 1] to crop pixels, then through the inverse crop to image pixels,
where NME is computed against the ground truth (metrics.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np
import torch

from . import checkpoint, geometry, metrics, precision, processes, splits
from . import loader as loader_mod
from .config import Config
from .data import KeypointData


def item_seed(seed: int, key: str) -> int:
    return (seed * 1_000_003 + zlib.crc32(key.encode())) % (2 ** 63)


def item_noise(seed: int, keys, num_keypoints: int) -> torch.Tensor:
    return torch.stack([torch.randn((num_keypoints, 2), generator=torch.Generator().manual_seed(item_seed(seed, k)))
                        for k in keys])


def run(cfg, process, model, encoder, dataset, device, keys=None) -> dict:
    """{"sets": metrics.by_set(...), "n": N, "items": [(key, set, nme)]} over the whole dataset."""
    model.eval()
    items = dataset.items
    loader = loader_mod.dataloader(dataset, batch_size=cfg.eval.batch_size, shuffle=False,
                                   num_workers=cfg.data.workers, generator=torch.Generator().manual_seed(0))
    size = cfg.data.image_size
    values, sets, out_keys = [], [], []
    with torch.no_grad():
        for batch in loader:
            idx = batch["index"].tolist()
            bkeys = [items[i]["key"] for i in idx]
            with precision.autocast(device, cfg.eval.precision):
                if "features" in batch:
                    feats = batch["features"].to(device)
                else:
                    feats = encoder(batch["image"].to(device))
                shape = (len(idx), cfg.data.num_keypoints, 2)
                gen = None
                if cfg.model.name == "diffusion" and cfg.model.ddim_eta > 0:
                    gen = torch.Generator().manual_seed(item_seed(cfg.eval.seed, bkeys[0]))
                pred = processes.predict(cfg, process, feats, shape, item_noise(cfg.eval.seed, bkeys, shape[1]).to(device), gen)
            pred = pred.float().cpu().numpy().astype(np.float64)
            for j, i in enumerate(idx):
                box = batch["box"][j].numpy()
                img_pred = geometry.from_crop(geometry.denormalize(pred[j], size), box, size)
                values.append(float(metrics.nme(img_pred[None], batch["orig"][j].numpy()[None])[0]))
                sets.append(items[i]["set"])
                out_keys.append(bkeys[j])
    return {"n": len(values), "sets": metrics.by_set(values, sets, cfg.eval.failure_threshold),
            "items": list(zip(out_keys, sets, values))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-300w", default="")
    ap.add_argument("--data-300vw", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--per-item", default="")
    # cuda: the one card this process sees. In the campaign it runs under trainrun, in an aos run whose
    # CUDA_VISIBLE_DEVICES is the round's card UUID (see config.py's device).
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--workers", type=int, default=-1)
    a = ap.parse_args(argv)
    ck = checkpoint.load(a.checkpoint)
    d = ck["config"]
    d["device"] = a.device
    d["paths"] = dict(d["paths"], data_300w=a.data_300w or os.environ.get("DATA_300W", ""),
                      data_300vw=a.data_300vw or os.environ.get("DATA_300VW", ""), frames=a.frames)
    d["data"] = dict(d["data"], frames=bool(a.frames), feature_cache=False)
    d["eval"] = dict(d["eval"], precision=a.precision)
    if a.batch_size:
        d["eval"]["batch_size"] = a.batch_size
    if a.workers >= 0:
        d["data"]["workers"] = a.workers
    cfg = Config.from_dict(d, env={})
    if a.device == "cuda" and not torch.cuda.is_available():
        print("evaluate: no CUDA device", file=sys.stderr)
        return 2
    device = torch.device(a.device)
    manifest = splits.load(a.manifest)
    from . import encoder as encoder_mod
    enc = encoder_mod.build(cfg, device)
    model, process = processes.build(cfg, cfg.data.num_keypoints, enc.dim, device)
    model.load_state_dict(ck["model"])
    res = run(cfg, process, model, enc, KeypointData(manifest, cfg, train=False), device)
    out = {"format": "aos-ch14-scores-1", "checkpoint_sha256": splits.sha256(a.checkpoint),
           "manifest_sha256": manifest["sha256"], "step": ck["step"], "precision": a.precision,
           "seed": cfg.eval.seed, "n": res["n"], "sets": res["sets"]}
    splits.write_json(a.out, out)
    if a.per_item:
        splits.write_json(a.per_item, [{"key": k, "set": s, "nme": v} for k, s, v in res["items"]])
    print(json.dumps({"out": a.out, "n": res["n"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
