"""One configuration for a run: paths, data, model, training and evaluation.

Hydra (conf/) builds it for the command line; tests build it directly. Every path comes from the config or
the environment, never from the code:

    DATA_300W                the 300-W root (any tree of images with .pts beside them)
    DATA_300VW               the 300-VW root (one directory per video: vid.avi, annot/)
    AOS_CH14_MANIFESTS       the directory holding train.json and val.json (splits.py writes them)
    AOS_CH14_FRAMES          pre-extracted 300-VW frames (frames.py), used when data.frames is on
    AOS_CH14_FEATURE_CACHE   cached DINOv2 features (cache.py), used when data.feature_cache is on
    AOS_CH14_DINO            what the encoder loads: a hub name (offline cache) or a snapshot directory

A config value wins over the environment. Unknown keys are refused, so a typo is an error, not a default.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field

PRECISIONS = ("fp32", "fp16", "bf16")
MODELS = ("flow_matching", "diffusion")
ENV = {"data_300w": "DATA_300W", "data_300vw": "DATA_300VW", "manifests": "AOS_CH14_MANIFESTS",
       "frames": "AOS_CH14_FRAMES", "feature_cache": "AOS_CH14_FEATURE_CACHE", "dino": "AOS_CH14_DINO"}


@dataclass
class Paths:
    data_300w: str = ""
    data_300vw: str = ""
    manifests: str = ""
    frames: str = ""
    feature_cache: str = ""
    dino: str = ""


@dataclass
class Data:
    image_size: int = 224
    num_keypoints: int = 68
    # Training crops: a random margin per side, a fraction of the landmark box, drawn per sample and epoch.
    train_margin_min: float = 0.1
    train_margin_max: float = 0.3
    # Validation and test crops: one fixed margin per side, the shared convention for every arm.
    eval_margin: float = 0.2
    workers: int = 8
    # Read 300-VW frames from paths.frames (pre-extracted jpg, frames.py) instead of decoding the video per sample.
    # On by default since sizing s1b: a seek-and-decode is 87 ms a frame, a jpg 1.7 ms.
    frames: bool = True
    feature_cache: bool = False   # train and validate on cached DINOv2 features (cache.py)
    cache_variants: int = 1       # cached training crops: epoch e uses variant e % cache_variants


@dataclass
class Model:
    name: str = "flow_matching"
    inference_steps: int = 25     # flow matching: Euler steps
    timesteps: int = 1000         # diffusion
    ddim_steps: int = 50          # diffusion: evaluation uses DDIM
    ddim_eta: float = 0.0


@dataclass
class Train:
    batch_size: int = 32
    lr: float = 1e-4
    epochs: int = 10
    # Train-time validation: every eval_interval_steps, NME on monitor_items items of val.json, a fixed subset
    # drawn by identity-stratified sampling from monitor_seed (splits.monitor_subset); 0 items: the whole split.
    # Defaults from the arm-A live smoke (Book, 2026-12-05): validating on the whole split spent most of a
    # run's GPU time. The whole split is what evaluate.py scores.
    eval_interval_steps: int = 500
    monitor_items: int = 1000
    monitor_seed: int = 0
    checkpoint_interval_steps: int = 250
    num_warmup_steps_ratio: float = 0.05
    max_warmup_steps: int = 100
    # fp32, fp16 (autocast with a GradScaler) or bf16 (autocast, no scaler). The source hard-coded bf16. fp16 is
    # the default from sizing s1b on the campaign GPU, where bf16 is emulated: a full step takes 75 ms in fp16 and
    # 292 ms in bf16.
    precision: str = "fp16"
    max_steps: int = 0            # 0: epochs decide
    resume: str = ""              # a checkpoint to resume from, exactly


@dataclass
class Eval:
    batch_size: int = 64
    precision: str = "fp16"  # the sampler: 202 ms a batch in fp16, 563 in bf16 (sizing s1b)
    failure_threshold: float = 0.08
    seed: int = 0                 # the sampler's noise is drawn per item from (seed, item key)


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    data: Data = field(default_factory=Data)
    model: Model = field(default_factory=Model)
    train: Train = field(default_factory=Train)
    eval: Eval = field(default_factory=Eval)
    seed: int = 0
    # "cuda" is the one card this process sees. In the campaign, training runs only under trainrun, in an aos run
    # whose CUDA_VISIBLE_DEVICES is the round's card UUID, so that is the card. Run by hand where several cards are
    # visible, set CUDA_VISIBLE_DEVICES to one card's UUID first, or CUDA takes device 0.
    device: str = "cuda"
    run_dir: str = "."

    @classmethod
    def from_dict(cls, d: dict | None = None, env: dict | None = None) -> "Config":
        d = dict(d or {})
        env = os.environ if env is None else env
        sections = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - sections
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        kw = {}
        for name, value in d.items():
            sub = SECTIONS.get(name)
            if sub is None:
                kw[name] = value
                continue
            value = dict(value or {})
            bad = set(value) - {g.name for g in dataclasses.fields(sub)}
            if bad:
                raise ValueError(f"unknown keys in {name}: {sorted(bad)}")
            kw[name] = sub(**value)
        cfg = cls(**kw)
        for key, var in ENV.items():
            if not getattr(cfg.paths, key) and env.get(var):
                setattr(cfg.paths, key, env[var])
        if not cfg.paths.dino:
            cfg.paths.dino = "facebook/dinov2-base"
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.train.precision not in PRECISIONS or self.eval.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if self.model.name not in MODELS:
            raise ValueError(f"model.name must be one of {MODELS}")
        if not 0 <= self.data.train_margin_min <= self.data.train_margin_max:
            raise ValueError("train margins must satisfy 0 <= min <= max")
        if self.data.eval_margin < 0:
            raise ValueError("eval_margin must be >= 0")
        if self.data.cache_variants < 1:
            raise ValueError("cache_variants must be >= 1")
        if self.train.monitor_items < 0:
            raise ValueError("train.monitor_items must be >= 0 (0: the whole validation split)")
        if self.model.ddim_eta < 0:
            raise ValueError("ddim_eta must be >= 0")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


SECTIONS = {"paths": Paths, "data": Data, "model": Model, "train": Train, "eval": Eval}
