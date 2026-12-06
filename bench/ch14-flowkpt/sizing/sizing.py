"""Chapter 14 sizing: what the agents' starting source (start/) costs on the node's card, to size a round.

    python -I sizing.py --out report.json [--data-300w DIR] [--data-300vw DIR] [options]

It runs start/'s own code (flowkpt: splits, data, encoder, models, processes, precision, cache, frames).
It measures, and writes one JSON report, rewritten after every section, so a kill leaves what was
measured. Each section records "seconds" and either its numbers or "error". The sections, in order:

    env        PyTorch, CUDA, the card, and whether bf16 is native (Turing has no bf16 tensor cores)
    inventory  what the data directories hold (300-W by folder, every 300-VW video), then the identity
               split (flowkpt.splits) into <out dir>/manifests, with the test manifest beside it
    decode     a sample's load+crop cost:
               - 300-W;
               - 300-VW random (open, seek, read: start's default, as in the source);
               - 300-VW sequential;
               - pre-extracted frames as png and as jpg: write cost, bytes, read+crop cost
    loader     the training DataLoader (--workers), in samples per second, with no card
    encoder    DINOv2 on a batch, per precision: ms per batch and peak memory
    step       one training step per precision, on a synthetic batch:
               - full: DINO under no_grad, then the loss, backward, Adam;
               - cached: the model alone, on stored features
    sample     the sampler on a batch, per precision (what evaluation costs)
    cache      flowkpt.cache on --cache-samples validation items (fp16 features), then training read from it
               cold (pages dropped with fadvise) and warm, per precision
    epoch      start's own training path (real loader, DINO, step) for up to --epoch-seconds: steps per
               second, and how much of the time went to waiting for data
    projection what those give for a full epoch, a full cache and 300-VW frame strides

The precisions are flowkpt.precision's: fp32; fp16 (autocast, with a GradScaler); bf16 (autocast, no
scaler). No loss, error or other quality number is recorded, only whether every loss was finite.

--device cuda (the default) runs only on one card named by UUID in CUDA_VISIBLE_DEVICES, as job.sh sets it;
anything else exits 2 before CUDA is used (one_card).

The parent (cardrun.py) holds the NVML memory cap. --vram-limit-mib also caps PyTorch's allocator, so an
over-large section fails here as "oom" instead of being killed. --deadline (seconds from start) stops
starting sections early enough for the report to be written before the parent's timeout.

For tests: --device cpu, --encoder stub (a patch conv, no download), --tiny (a small DiT) and
--image-size 56.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
if START not in sys.path:
    sys.path.insert(0, START)

from flowkpt import cache as fcache  # noqa: E402
from flowkpt import loader as floader  # noqa: E402
from flowkpt import data, encoder, frames, geometry, models, precision, processes, splits  # noqa: E402
from flowkpt.config import PRECISIONS, Config  # noqa: E402

FORMAT = "aos-ch14-sizing-2"
SECTIONS = ("env", "inventory", "decode", "loader", "encoder", "step", "sample", "cache", "epoch", "projection")


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def reset_peak(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak(device: str) -> dict:
    if device != "cuda":
        return {}
    return {"peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}


def stats(ms: list) -> dict:
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "mean_ms": round(float(a.mean()), 3), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3)}


def timed(device: str, fn, steps: int, warmup: int) -> dict:
    """fn() run warmup times untimed, then steps times; per-call ms from the synchronized wall clock."""
    for _ in range(warmup):
        fn()
    sync(device)
    ms = []
    for _ in range(steps):
        t = time.perf_counter()
        fn()
        sync(device)
        ms.append((time.perf_counter() - t) * 1000)
    out = stats(ms)
    out["per_second"] = round(1000 / out["mean_ms"], 3) if out["mean_ms"] > 0 else None
    return out


def drop_cache(path: str) -> str:
    """Drop the file's clean pages from the page cache (no root needed), so the next read is cold."""
    if not hasattr(os, "posix_fadvise"):
        return "unsupported"
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return "fadvise"


class Sizing:
    def __init__(self, args):
        self.a = args
        self.device = args.device
        self.dir = os.path.dirname(os.path.abspath(args.out))
        self.report = {"format": FORMAT, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "args": dict(vars(args)), "sections": {}}
        self.t0 = time.monotonic()
        self.cfg = Config.from_dict({
            "paths": {"data_300w": args.data_300w or "", "data_300vw": args.data_300vw or "",
                      "dino": "stub" if args.encoder == "stub" else args.dino,
                      "feature_cache": os.path.join(args.cache_dir, "features")},
            "data": {"image_size": args.image_size, "workers": args.workers, "frames": False},
            "train": {"batch_size": args.batch}, "eval": {"batch_size": args.batch},
            "device": args.device, "seed": 0}, env={})
        self.manifests = None
        self.enc = None

    # -- plumbing ---------------------------------------------------------------------------------
    def write(self) -> None:
        tmp = self.a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.report, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, self.a.out)

    def left(self) -> float:
        return self.a.deadline - (time.monotonic() - self.t0) if self.a.deadline else math.inf

    def run(self) -> dict:
        wanted = self.a.sections.split(",") if self.a.sections else SECTIONS
        for name in SECTIONS:
            if name not in wanted:
                continue
            if self.left() < self.a.reserve:
                self.report["sections"][name] = {"skipped": "deadline"}
                continue
            t = time.monotonic()
            try:
                out = getattr(self, name)()
            except torch.cuda.OutOfMemoryError as e:
                out = {"error": "oom", "detail": str(e)[:400]}
            except Exception as e:  # one section's failure must not lose the others
                out = {"error": type(e).__name__, "detail": str(e)[:400]}
            if self.device == "cuda":
                torch.cuda.empty_cache()
            out["seconds"] = round(time.monotonic() - t, 2)
            self.report["sections"][name] = out
            self.write()
        self.report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.write()
        return self.report

    def precisions(self) -> list:
        return [p for p in self.a.precisions.split(",") if p]

    def splits(self) -> dict:
        """The identity split, built once (by inventory, or here when inventory was not run)."""
        if self.manifests is None:
            if not any(d and os.path.isdir(d) for d in (self.a.data_300w, self.a.data_300vw)):
                raise FileNotFoundError("neither --data-300w nor --data-300vw is a directory")
            tr, va, te, summary = splits.build(self.a.data_300w or "", self.a.data_300vw or "",
                                               allow_missing_videos=True)
            mdir = os.path.join(self.dir, "manifests")
            os.makedirs(mdir, exist_ok=True)
            os.makedirs(os.path.join(self.dir, "test-manifest"), exist_ok=True)
            summary["sha256"] = {"train": splits.write_json(os.path.join(mdir, "train.json"), tr),
                                 "val": splits.write_json(os.path.join(mdir, "val.json"), va),
                                 "test": splits.write_json(os.path.join(self.dir, "test-manifest", "test.json"), te)}
            self.manifests = {"train": tr, "val": va, "test": te, "summary": summary}
        return self.manifests

    def get_encoder(self):
        if self.enc is None:
            self.enc = encoder.build(self.cfg, self.device)
        return self.enc

    def feature_dim(self) -> int:
        return self.get_encoder().dim if self.a.encoder == "dino" else encoder.StubEncoder().dim

    def grid(self) -> int:
        return self.a.image_size // 14

    def model(self, feature_dim: int):
        if self.a.tiny:
            dit = models.DiT(num_keypoints=68, feature_dim=feature_dim, hidden_dim=32, num_layers=1,
                             num_heads=2).to(self.device)
            return dit, processes.FlowMatchingProcess(dit, device=self.device)
        return processes.build(self.cfg, 68, feature_dim, self.device)

    def images(self, b: int):
        return torch.rand(b, 3, self.a.image_size, self.a.image_size, generator=torch.Generator().manual_seed(1)).to(self.device)

    def keypoints(self, b: int):
        return (torch.rand(b, 68, 2, generator=torch.Generator().manual_seed(2)) * 2 - 1).to(self.device)

    def step_once(self, process, opt, scaler, feats, kp, p):
        with precision.autocast(self.device, p):
            loss = processes.training_loss(self.cfg, process, kp, feats, self.device)
        opt.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return loss.detach()

    # -- sections ---------------------------------------------------------------------------------
    def env(self) -> dict:
        out = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
               "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
               "cpus": os.cpu_count(), "device": self.device, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        try:
            out["host_ram_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError):
            pass
        if self.device == "cuda":
            p = torch.cuda.get_device_properties(0)
            out.update(name=p.name, capability=f"{p.major}.{p.minor}", total_mib=round(p.total_memory / 2**20),
                       bf16_supported=torch.cuda.is_bf16_supported(), arch_list=torch.cuda.get_arch_list())
            try:
                out["bf16_supported_native"] = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                pass
            if self.a.vram_limit_mib:
                frac = min(1.0, self.a.vram_limit_mib * 2**20 / p.total_memory)
                torch.cuda.set_per_process_memory_fraction(frac)
                out["allocator_fraction"] = round(frac, 4)
        return out

    def inventory(self) -> dict:
        out = {}
        root = self.a.data_300w
        if root and os.path.isdir(root):
            folders, missing_pts = {}, 0
            for dirpath, _, names in os.walk(root):
                for n in names:
                    if os.path.splitext(n)[1].lower() not in splits.IMAGE_EXTS:
                        continue
                    rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
                    folders[rel] = folders.get(rel, 0) + 1
                    if not os.path.exists(os.path.join(dirpath, os.path.splitext(n)[0] + ".pts")):
                        missing_pts += 1
            out["300w"] = {"images": sum(folders.values()), "by_folder": dict(sorted(folders.items())),
                           "images_without_pts": missing_pts}
        root = self.a.data_300vw
        if root and os.path.isdir(root):
            import cv2
            videos = []
            for d in sorted(os.listdir(root)):
                sub = os.path.join(root, d)
                if not os.path.isdir(sub):
                    continue
                vid, annot = os.path.join(sub, "vid.avi"), os.path.join(sub, "annot")
                row = {"id": d, "vid": os.path.exists(vid), "annot": os.path.isdir(annot)}
                if row["annot"]:
                    row["pts"] = len([n for n in os.listdir(annot) if n.endswith(".pts")])
                if row["vid"]:
                    cap = cv2.VideoCapture(vid)
                    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
                    row.update(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=round(cap.get(cv2.CAP_PROP_FPS), 3),
                               width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                               fourcc="".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)), bytes=os.path.getsize(vid))
                    cap.release()
                videos.append(row)
            usable = [v for v in videos if v["vid"] and v["annot"]]
            out["300vw"] = {"dirs": len(videos), "videos": len(usable),
                            "annotated_frames": sum(v.get("pts", 0) for v in usable),
                            "video_frames": sum(v.get("frames", 0) for v in usable), "per_video": videos}
        if not out:
            raise FileNotFoundError("neither --data-300w nor --data-300vw is a directory")
        try:
            m = self.splits()
            s = m["summary"]
            by_set = {}
            for split in ("train", "val", "test"):
                for it in m[split]["items"]:
                    k = f"{split}:{it['set']}"
                    by_set[k] = by_set.get(k, 0) + 1
            out["split"] = {"items": s["items"], "by_set": dict(sorted(by_set.items())), "dropped": s["dropped"],
                            "300vw_missing": s.get("300vw_missing"), "sha256": s["sha256"]}
        except splits.SplitError as e:
            out["split"] = {"error": str(e)}
        return out

    def decode(self) -> dict:
        m = self.splits()
        rng = random.Random(3)
        roots = data.roots(self.cfg)
        size = self.a.image_size
        items = m["train"]["items"] + m["val"]["items"]
        out = {}

        def cost(kind, frames_root=""):
            pool = [it for it in items if it["kind"] == kind]
            if not pool:
                return None
            ms = []
            for it in (rng.choice(pool) for _ in range(self.a.decode_samples)):
                t = time.perf_counter()
                kp = data.load_keypoints(it, roots)
                img = data.load_image(it, roots, frames_root)
                geometry.crop_image(img, geometry.crop_box(kp, geometry.fixed_margins(0.2)), size)
                ms.append((time.perf_counter() - t) * 1000)
            return stats(ms)
        for key, kind in (("300w", "image"), ("300vw_random", "video_frame")):
            r = cost(kind)
            if r:
                out[key] = r
        vids = sorted({it["video"] for it in items if it["kind"] == "video_frame"})[:2]
        if vids:
            import cv2
            ms = []
            for v in vids:
                cap = cv2.VideoCapture(os.path.join(self.a.data_300vw, v, "vid.avi"))
                for _ in range(self.a.decode_samples):
                    t = time.perf_counter()
                    ok, _f = cap.read()
                    if not ok:
                        break
                    ms.append((time.perf_counter() - t) * 1000)
                cap.release()
            out["300vw_sequential"] = dict(stats(ms), videos=len(vids))
            sub = {"items": [it for it in items if it.get("video") in vids]}
            for fmt in ("png", "jpg"):
                root = os.path.join(self.a.cache_dir, "frames-" + fmt)
                t = time.perf_counter()
                s = frames.extract([sub], self.a.data_300vw, root, fmt=fmt)
                dt = time.perf_counter() - t
                n = sum(v["written"] for v in s["videos"].values())
                size_b = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(root) for f in fs
                             if f.endswith("." + fmt))
                pool = sub["items"]
                ms = []
                for it in (rng.choice(pool) for _ in range(self.a.decode_samples)):
                    t1 = time.perf_counter()
                    kp = data.load_keypoints(it, roots)
                    img = data.load_image(it, roots, root)
                    geometry.crop_image(img, geometry.crop_box(kp, geometry.fixed_margins(0.2)), size)
                    ms.append((time.perf_counter() - t1) * 1000)
                out["frames_" + fmt] = dict(stats(ms), extract_ms_per_frame=round(dt * 1000 / max(n, 1), 3),
                                            bytes_per_frame=round(size_b / max(n, 1)), frames=n)
        if not out:
            raise FileNotFoundError("no data to decode")
        return out

    def loader(self) -> dict:
        m = self.splits()
        ds = data.KeypointData(m["train"], self.cfg, train=True)
        dl = floader.dataloader(ds, batch_sampler=data.batches(len(ds), self.a.batch, 0, 0, True),
                                num_workers=self.a.workers, generator=torch.Generator().manual_seed(0))
        it = iter(dl)
        t = time.perf_counter()
        next(it)
        first = time.perf_counter() - t
        t, n = time.perf_counter(), 0
        for _ in range(self.a.loader_batches):
            try:
                n += next(it)["image"].shape[0]
            except StopIteration:
                break
        dt = time.perf_counter() - t
        del it
        return {"workers": self.a.workers, "batch": self.a.batch, "first_batch_s": round(first, 3), "samples": n,
                "samples_per_s": round(n / dt, 2) if dt > 0 else None,
                "batches_per_s": round(n / self.a.batch / dt, 3) if dt > 0 else None}

    def encoder(self) -> dict:
        enc = self.get_encoder()
        x = self.images(self.a.batch)
        out = {"batch": self.a.batch}
        for p in self.precisions():
            reset_peak(self.device)

            def f():
                with torch.no_grad(), precision.autocast(self.device, p):
                    enc(x)
            out[p] = dict(timed(self.device, f, self.a.steps, self.a.warmup), **peak(self.device))
        return out

    def train_rate(self, p: str, cached: bool, feats) -> dict:
        torch.manual_seed(5)
        enc = None if cached else self.get_encoder()
        dit, process = self.model(self.feature_dim())
        dit.train()
        opt = torch.optim.Adam(dit.parameters(), lr=1e-4)
        scaler = precision.scaler(self.device, p)
        x, kp = self.images(self.a.batch), self.keypoints(self.a.batch)
        finite = []

        def f():
            if cached:
                fe = feats.float()
            else:
                with torch.no_grad(), precision.autocast(self.device, p):
                    fe = enc(x)
            finite.append(self.step_once(process, opt, scaler, fe, kp, p))
        reset_peak(self.device)
        out = timed(self.device, f, self.a.steps, self.a.warmup)
        out.update(peak(self.device))
        out["all_losses_finite"] = bool(torch.isfinite(torch.stack(finite)).all())
        out["params_m"] = round(sum(q.numel() for q in dit.parameters()) / 1e6, 3)
        return out

    def step(self) -> dict:
        out = {"batch": self.a.batch, "full": {}, "cached": {}}
        feats = torch.randn(self.a.batch, self.feature_dim(), self.grid(), self.grid(), device=self.device).half()
        for p in self.precisions():
            for kind in ("full", "cached"):
                try:
                    out[kind][p] = self.train_rate(p, kind == "cached", feats)
                except torch.cuda.OutOfMemoryError as e:
                    out[kind][p] = {"error": "oom", "detail": str(e)[:300]}
                    torch.cuda.empty_cache()
        return out

    def sample(self) -> dict:
        dit, process = self.model(self.feature_dim())
        dit.eval()
        feats = torch.randn(self.a.batch, self.feature_dim(), self.grid(), self.grid(), device=self.device)
        shape = (self.a.batch, 68, 2)
        out = {"batch": self.a.batch, "steps": self.cfg.model.inference_steps}
        noise = torch.randn(shape)
        for p in self.precisions():
            def f():
                with torch.no_grad(), precision.autocast(self.device, p):
                    processes.predict(self.cfg, process, feats, shape, noise.to(self.device))
            reset_peak(self.device)
            out[p] = dict(timed(self.device, f, max(3, self.a.steps // 5), 1), **peak(self.device))
        return out

    def cache(self) -> dict:
        m = self.splits()
        pool = m["val"]["items"] or m["train"]["items"]
        n = min(self.a.cache_samples, len(pool))
        if n < self.a.batch:
            raise ValueError(f"only {n} items to cache")
        sub = {"items": pool[:n], "sha256": f"sizing{n:010d}"}
        enc = self.get_encoder()
        t = time.perf_counter()
        (d,) = fcache.build(self.cfg, sub, False, enc, self.device, batch_size=self.a.batch,
                            precision=self.a.cache_precision)
        build = time.perf_counter() - t
        fpath = os.path.join(d, "features.npy")
        feats = np.load(fpath, mmap_mode="r")
        per_sample = int(np.prod(feats.shape[1:])) * 2 + 68 * 2 * 4 + 3 * 8 + 68 * 2 * 8
        out = {"samples": n, "precision": self.a.cache_precision, "build_s": round(build, 2),
               "build_samples_per_s": round(n / build, 2), "bytes_per_sample": per_sample,
               "file_mib": round(os.path.getsize(fpath) / 2**20, 1), "train": {}}
        for p in self.precisions():
            for state in ("cold", "warm"):
                if state == "cold":
                    out["cold_drop"] = drop_cache(fpath)
                out["train"].setdefault(p, {})[state] = self.train_from_cache(d, p)
        return out

    def train_from_cache(self, d: str, p: str) -> dict:
        feats = np.load(os.path.join(d, "features.npy"), mmap_mode="r")
        kps = np.load(os.path.join(d, "keypoints.npy"), mmap_mode="r")
        n = feats.shape[0]
        dit, process = self.model(feats.shape[1])
        opt = torch.optim.Adam(dit.parameters(), lr=1e-4)
        scaler = precision.scaler(self.device, p)
        rng = np.random.default_rng(7)
        read_ms, finite = [], []

        def f():
            idx = np.sort(rng.choice(n, size=self.a.batch, replace=False))
            t = time.perf_counter()
            fe = torch.from_numpy(np.ascontiguousarray(feats[idx]))
            kp = torch.from_numpy(np.ascontiguousarray(kps[idx]))
            read_ms.append((time.perf_counter() - t) * 1000)
            finite.append(self.step_once(process, opt, scaler, fe.to(self.device).float(), kp.to(self.device), p))
        out = timed(self.device, f, self.a.steps, 0)
        out["read"] = stats(read_ms)
        out["all_losses_finite"] = bool(torch.isfinite(torch.stack(finite)).all())
        return out

    def epoch(self) -> dict:
        if self.a.epoch_seconds <= 0:
            return {"skipped": "--epoch-seconds 0"}
        m = self.splits()
        ds = data.KeypointData(m["train"], self.cfg, train=True)
        enc = self.get_encoder()
        dit, process = self.model(self.feature_dim())
        opt = torch.optim.Adam(dit.parameters(), lr=1e-4)
        p = self.a.epoch_precision
        scaler = precision.scaler(self.device, p)
        torch.manual_seed(8)
        order = data.batches(len(ds), self.a.batch, 0, 0, True)
        dl = floader.dataloader(ds, batch_sampler=order, num_workers=self.a.workers,
                                generator=torch.Generator().manual_seed(0))
        limit = min(self.a.epoch_seconds, max(0.0, self.left() - self.a.reserve))
        steps, samples, wait, finite = 0, 0, 0.0, True
        t0 = time.perf_counter()
        it = iter(dl)
        while True:
            t = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            wait += time.perf_counter() - t
            images, kp = batch["image"].to(self.device), batch["keypoints"].to(self.device)
            with torch.no_grad(), precision.autocast(self.device, p):
                fe = enc(images)
            loss = self.step_once(process, opt, scaler, fe, kp, p)
            if steps % 50 == 0:
                finite &= bool(torch.isfinite(loss))
            steps += 1
            samples += images.shape[0]
            if time.perf_counter() - t0 >= limit:
                break
        sync(self.device)
        dt = time.perf_counter() - t0
        del it
        rate = steps / dt if dt > 0 else None
        return {"precision": p, "workers": self.a.workers, "steps": steps, "samples": samples, "s": round(dt, 2),
                "steps_per_s": round(rate, 3) if rate else None, "complete": steps >= len(order),
                "epoch_steps": len(order), "data_wait_fraction": round(wait / dt, 3) if dt > 0 else None,
                "projected_epoch_s": round(len(order) / rate, 1) if rate else None,
                "sampled_losses_finite": finite}

    def projection(self) -> dict:
        m = self.splits()
        s = self.report["sections"]
        train = m["train"]["items"]
        n_w = sum(1 for it in train if it["kind"] == "image")
        n_vw = sum(1 for it in train if it["kind"] == "video_frame")
        out = {"train": len(train), "train_300w": n_w, "train_300vw": n_vw, "val": len(m["val"]["items"]),
               "test": len(m["test"]["items"]), "train_steps_per_epoch": math.ceil(len(train) / self.a.batch)}
        cache = s.get("cache", {})
        step = s.get("step", {})
        best_cached = min((v["mean_ms"] for v in step.get("cached", {}).values() if "mean_ms" in v), default=None)
        best_full = min((v["mean_ms"] for v in step.get("full", {}).values() if "mean_ms" in v), default=None)
        ep = s.get("epoch", {})
        if ep.get("projected_epoch_s"):
            out["epoch_s_start_path"] = ep["projected_epoch_s"]
        elif best_full:
            out["epoch_s_start_path_gpu_only"] = round(out["train_steps_per_epoch"] * best_full / 1000, 1)
        cold = [v["cold"]["mean_ms"] for v in cache.get("train", {}).values() if "mean_ms" in v.get("cold", {})]
        step_ms = min(cold) if cold else best_cached
        bps, rate = cache.get("bytes_per_sample"), cache.get("build_samples_per_s")
        fr = s.get("decode", {}).get("frames_jpg", {})
        rows = []
        for k in (1, 2, 5, 10):
            n = n_w + math.ceil(n_vw / k)
            row = {"300vw_stride": k, "train_items": n}
            if bps:
                row["cache_gib"] = round(n * bps / 2**30, 2)
            if rate:
                row["cache_build_s"] = round(n / rate, 1)
            if step_ms:
                row["cached_epoch_s"] = round(math.ceil(n / self.a.batch) * step_ms / 1000, 1)
            if fr.get("bytes_per_frame"):
                row["frames_jpg_gib"] = round(math.ceil(n_vw / k) * fr["bytes_per_frame"] / 2**30, 2)
            rows.append(row)
        out["strides"] = rows
        return out


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-300w")
    ap.add_argument("--data-300vw")
    ap.add_argument("--dino", default="facebook/dinov2-base",
                    help="what the encoder loads: the hub name (offline cache) or a snapshot directory")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--encoder", default="dino", choices=("dino", "stub"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--sections", default="", help="comma-separated subset of " + ",".join(SECTIONS))
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=50, help="timed calls per measurement")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--loader-batches", type=int, default=100)
    ap.add_argument("--decode-samples", type=int, default=200)
    ap.add_argument("--cache-samples", type=int, default=4096)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--cache-precision", default="fp16", choices=PRECISIONS)
    ap.add_argument("--epoch-seconds", type=float, default=1800)
    ap.add_argument("--epoch-precision", default="bf16", choices=PRECISIONS)
    ap.add_argument("--vram-limit-mib", type=float, default=0)
    ap.add_argument("--deadline", type=float, default=0, help="seconds from start; 0 for none")
    ap.add_argument("--reserve", type=float, default=120, help="seconds kept back from the deadline")
    a = ap.parse_args(argv)
    for p in a.precisions.split(","):
        if p and p not in PRECISIONS:
            ap.error(f"unknown precision {p}")
    for s in filter(None, a.sections.split(",")):
        if s not in SECTIONS:
            ap.error(f"unknown section {s}")
    if a.image_size % 14:
        ap.error("--image-size must be a multiple of 14 (the encoder's patch)")
    if not a.cache_dir:
        a.cache_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "cache")
    return a


def one_card() -> str:
    """Why --device cuda may not run here, or "" when it may. The card is the one job.sh resolved: the process
    must see exactly one CUDA device, named by UUID in CUDA_VISIBLE_DEVICES, and CUDA must report that UUID for
    it. Never device 0 of several: on the node that is another card, which is not ours."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not re.fullmatch(r"GPU-[0-9A-Fa-f-]+", visible.strip()):
        return f"CUDA_VISIBLE_DEVICES={visible!r} does not name exactly one card by UUID"
    if not torch.cuda.is_available():
        return "no CUDA device"
    if torch.cuda.device_count() != 1:
        return f"CUDA sees {torch.cuda.device_count()} devices, not the one card {visible}"
    seen = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if seen is None or ("GPU-" + str(seen)).lower() != visible.strip().lower():
        return f"CUDA's device is GPU-{seen}, not {visible}"
    return ""


def main(argv=None) -> int:
    a = parse(argv)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    if a.device == "cuda":
        why = one_card()
        if why:
            print(f"sizing: {why}", file=sys.stderr)
            return 2
    rep = Sizing(a).run()
    failed = [k for k, v in rep["sections"].items() if "error" in v]
    print(json.dumps({"out": a.out, "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
