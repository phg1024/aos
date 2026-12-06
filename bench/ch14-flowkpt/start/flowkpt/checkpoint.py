"""Full checkpoints, for an exact resume.

A checkpoint holds:
- the model's, the optimizer's, the scheduler's and the GradScaler's state;
- the step, the epoch and the batches already done in that epoch;
- every RNG (Python, numpy, torch CPU and CUDA);
- the config;
- the sha256 of the train and validation manifests;
- the upstream commit.

There is no EMA (the source has none). Saving is atomic: write, then rename. A resume refuses manifests
whose sha256 differs, so a resumed run cannot change its data underneath.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from . import UPSTREAM_COMMIT

FORMAT = "aos-ch14-checkpoint-1"


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def _cpu_bytes(t) -> torch.Tensor:
    """torch's RNG setters take CPU ByteTensors only, the CUDA ones included; a state loaded onto a device is not."""
    return torch.as_tensor(t).detach().to("cpu", torch.uint8)


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(_cpu_bytes(s["torch"]))
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_cpu_bytes(t) for t in s["cuda"]])


def save(path: str, *, model, optimizer, scheduler, scaler, step: int, epoch: int, batch_in_epoch: int,
         config: dict, manifests: dict) -> str:
    state = {"format": FORMAT, "upstream_commit": UPSTREAM_COMMIT, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "scaler": scaler.state_dict() if scaler is not None else None, "step": step, "epoch": epoch,
             "batch_in_epoch": batch_in_epoch, "rng": rng_state(), "config": config, "manifests": manifests}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def load(path: str, map_location="cpu") -> dict:
    """The checkpoint, on CPU by default. A resume loads it there and lets load_state_dict move the model's and
    the optimizer's tensors to the device: the RNG states must stay CPU tensors (set_rng_state)."""
    # The checkpoint holds RNG states and the config, not only tensors.
    state = torch.load(path, map_location=map_location, weights_only=False)
    if state.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    return state
