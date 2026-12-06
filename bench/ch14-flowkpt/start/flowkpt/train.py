"""Training, from upstream/src/train.py, with seeds, full checkpoints and an exact resume.

The recipe is the source's:
- Adam;
- cosine decay after a linear warmup of min(100, 5% of the steps);
- flow matching on DiT, or diffusion on the decoder transformer;
- the frozen DINOv2 features computed under the training precision.

Changed:
- data comes from split manifests (splits.py), not a random split by sample;
- precision is a config option;
- train-time validation is a monitor: NME (evaluate.py) on a fixed 1,000-item subset of the validation split,
  drawn once by identity-stratified sampling (splits.monitor_subset), every 500 steps; the source summed MSE on
  the first 1000. The whole split is what evaluate.py scores;
- the batch order is a permutation from (seed, epoch);
- every RNG is in the checkpoint, so a resume repeats the uninterrupted run step for step.

Each step appends {"step", "epoch", "loss", "lr", "finite"} to <run_dir>/metrics.jsonl, and each validation
appends {"step", "val": {set: {...}}}. Each run, a resume included, first appends {"step", "monitor": {"items",
"of", "seed", "sha256", "val_sha256"}}: the subset it validates on, by the sha256 of its keys. Checkpoints go to
<run_dir>/checkpoints/step_<N>.pt.
"""

from __future__ import annotations

import json
import math
import os
import random

import numpy as np
import torch

from . import checkpoint, data, evaluate, precision, processes, splits
from . import loader as loader_mod


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_with_warmup(optimizer, warmup: int, total: int, cycles: float = 0.5):
    """The source's schedule (get_cosine_schedule_with_warmup), unchanged."""
    def f(step):
        if step < warmup:
            return float(step) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, total - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(cycles) * 2.0 * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


class Log:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path

    def write(self, rec: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


def datasets(cfg, train_m, val_m):
    if cfg.data.feature_cache:
        from . import cache
        return cache.CachedFeatures(cfg, train_m, train=True), cache.CachedFeatures(cfg, val_m, train=False)
    return data.KeypointData(train_m, cfg, train=True), data.KeypointData(val_m, cfg, train=False)


def run(cfg, encoder=None, stop_after_steps: int = 0) -> dict:
    """Trains per cfg; returns {"step", "epoch", "checkpoint", "stopped"}.

    stop_after_steps > 0 saves a checkpoint and returns after that step (an interruption, for tests).
    """
    device = torch.device(cfg.device)
    seed_all(cfg.seed)
    train_m = splits.load(os.path.join(cfg.paths.manifests, "train.json"))
    val_m = splits.load(os.path.join(cfg.paths.manifests, "val.json"))
    splits.check_disjoint(train_m, val_m)
    manifests = {"train": train_m["sha256"], "val": val_m["sha256"]}
    train_ds, val_ds = datasets(cfg, train_m, val_m)
    monitor = splits.monitor_subset(val_m, cfg.train.monitor_items, cfg.train.monitor_seed)
    val_ds = data.Subset(val_ds, monitor.pop("indices"))
    monitor["val_sha256"] = val_m["sha256"]
    if cfg.data.feature_cache:
        encoder, feat_dim = None, train_ds.dim
    else:
        if encoder is None:
            from . import encoder as encoder_mod
            encoder = encoder_mod.build(cfg, device)
        feat_dim = encoder.dim
    model, process = processes.build(cfg, cfg.data.num_keypoints, feat_dim, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    bs = cfg.train.batch_size
    per_epoch = math.ceil(len(train_ds) / bs)
    total = cfg.train.max_steps or cfg.train.epochs * per_epoch
    sched = cosine_with_warmup(opt, min(cfg.train.max_warmup_steps, int(total * cfg.train.num_warmup_steps_ratio)), total)
    scaler = precision.scaler(device, cfg.train.precision)
    step = epoch = pos = 0
    if cfg.train.resume:
        # On CPU: the model's and the optimizer's load_state_dict move their tensors to the device, and the RNG
        # states must stay CPU ByteTensors. Mapped to cuda, torch.set_rng_state refused them (p6, p7).
        ck = checkpoint.load(cfg.train.resume, map_location="cpu")
        if ck["manifests"] != manifests:
            raise ValueError(f"the checkpoint's manifests {ck['manifests']} are not this run's {manifests}")
        if ck["config"]["model"]["name"] != cfg.model.name:
            raise ValueError("the checkpoint is for another model")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if scaler is not None and ck["scaler"] is not None:
            scaler.load_state_dict(ck["scaler"])
        step, epoch, pos = ck["step"], ck["epoch"], ck["batch_in_epoch"]
        checkpoint.set_rng_state(ck["rng"])
    log = Log(os.path.join(cfg.run_dir, "metrics.jsonl"))
    log.write({"step": step, "monitor": monitor})
    ckdir = os.path.join(cfg.run_dir, "checkpoints")

    def save():
        return checkpoint.save(os.path.join(ckdir, f"step_{step:08d}.pt"), model=model, optimizer=opt,
                               scheduler=sched, scaler=scaler, step=step, epoch=epoch, batch_in_epoch=pos,
                               config=cfg.to_dict(), manifests=manifests)

    last = None
    while step < total:
        train_ds.set_epoch(epoch)
        todo = data.batches(len(train_ds), bs, cfg.seed, epoch, shuffle=True)[pos:]
        # The loader's own seed comes from this generator, never from the global RNG, so creating it
        # mid-epoch on a resume draws nothing the uninterrupted run did not.
        # flowkpt.loader: the workers send numpy, since AOS's sandbox has no socket for torch's tensor sharing.
        loader = loader_mod.dataloader(train_ds, batch_sampler=todo, num_workers=cfg.data.workers,
                                       generator=torch.Generator().manual_seed(cfg.seed * 7919 + epoch))
        model.train()
        for batch in loader:
            kp = batch["keypoints"].to(device)
            with torch.no_grad(), precision.autocast(device, cfg.train.precision):
                feats = batch["features"].to(device) if "features" in batch else encoder(batch["image"].to(device))
            with precision.autocast(device, cfg.train.precision):
                loss = processes.training_loss(cfg, process, kp, feats, device)
            opt.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            step += 1
            pos += 1
            value = float(loss.detach())
            log.write({"step": step, "epoch": epoch, "loss": value, "lr": sched.get_last_lr()[0],
                       "finite": math.isfinite(value)})
            if step % cfg.train.eval_interval_steps == 0 or step == total:
                res = evaluate.run(cfg, process, model, encoder, val_ds, device)
                log.write({"step": step, "val": res["sets"]})
                model.train()
            if step % cfg.train.checkpoint_interval_steps == 0 or step == total:
                last = save()
            if stop_after_steps and step == stop_after_steps:
                return {"step": step, "epoch": epoch, "checkpoint": save(), "stopped": True}
            if step >= total:
                break
        else:
            epoch += 1
            pos = 0
    return {"step": step, "epoch": epoch, "checkpoint": last, "stopped": False}
