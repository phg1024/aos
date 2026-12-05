"""Chapter 14 sizing: what the pinned source costs on the node's card, to size a round.

    python -I sizing.py --out report.json [--data-300w DIR] [--data-300vw DIR] [options]

It runs the source as published (upstream/src: its datasets, collate, DiT, flow matching and DINOv2
encoder), measures, and writes one JSON report, rewritten after every section so a kill leaves what
was measured. Sections, in order; each records "seconds" and either its numbers or "error":

    env        PyTorch, CUDA, the card, whether PyTorch calls bf16 supported (Turing has no bf16 tensor cores)
    inventory  what the data directories hold: 300-W images and .pts by folder, 300-VW videos and frames
    decode     a sample's load+crop cost: 300-W random, 300-VW random (open, seek, read, as the source
               does per sample) and 300-VW sequential
    loader     the source's DataLoader (shuffle, collate, --workers): samples per second, no card
    encoder    DINOv2 on a batch, per precision: ms per batch and peak memory
    step       one training step per precision, synthetic batch: the source's step (DINO in no_grad,
               then the DiT's flow-matching loss, backward, Adam) and the cached step (the DiT alone on
               stored features)
    sample     the 25-step Euler sampler on a batch, per precision (what evaluation costs)
    cache      DINO features for --cache-samples real samples written to a memmap (fp16), then training
               read from it cold (the file's pages dropped with fadvise) and warm, per precision
    epoch      the source's own path (real loader, DINO, step) for up to --epoch-seconds: steps per
               second and how much of the time went to waiting on data
    projection what those give for a full epoch, a full cache and 300-VW frame strides

Precisions: fp32; fp16 (autocast, with a GradScaler for training, which the source lacks); bf16
(autocast, no scaler: the source's own choice). No loss, error or other quality number is recorded:
only whether every loss was finite.

The parent (cardrun.py) holds the NVML memory cap; --vram-limit-mib also caps PyTorch's allocator, so
an over-large section fails here with "oom" instead of being killed. --deadline (seconds from start)
stops new sections early enough for the report to be written before the parent's timeout.

For tests: --device cpu, --encoder stub (a patch-embedding conv, no download) and --tiny (a small DiT).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM_SRC = os.path.normpath(os.path.join(HERE, "..", "upstream", "src"))
FORMAT = "aos-ch14-sizing-1"
PRECISIONS = ("fp32", "fp16", "bf16")
GRID = 16          # DINOv2-base at 224 x 224 with patch 14
FEATURE_DIM = 768  # DINOv2-base
IMAGE = 224
SECTIONS = ("env", "inventory", "decode", "loader", "encoder", "step", "sample", "cache", "epoch", "projection")


def upstream():
    """The source's modules, imported from upstream/src as published."""
    if UPSTREAM_SRC not in sys.path:
        sys.path.insert(0, UPSTREAM_SRC)
    import dataset
    import diffusion
    import flow_matching
    import train
    return dataset, diffusion, flow_matching, train


class StubEncoder(torch.nn.Module):
    """A stand-in for DINOv2 in tests: the same (B, C, 16, 16) output from a 14-pixel patch conv."""

    def __init__(self, dim: int = 32, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.conv = torch.nn.Conv2d(3, dim, kernel_size=14, stride=14).to(device)

    def forward_images(self, x):
        with torch.no_grad():
            return self.conv(x)


def autocast(device: str, precision: str):
    if precision == "fp32":
        return torch.autocast(device_type=device, enabled=False)
    return torch.autocast(device_type=device, dtype=torch.float16 if precision == "fp16" else torch.bfloat16)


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


class Sizing:
    def __init__(self, args):
        self.a = args
        self.device = args.device
        self.report = {"format": FORMAT, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "args": {k: v for k, v in vars(args).items()}, "sections": {}}
        self.t0 = time.monotonic()
        self.ds = None
        self.encoder_ = None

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

    def datasets(self):
        """The source's train and validation split, built the source's way from DATA_300W and DATA_300VW."""
        if self.ds is None:
            dataset, _, _, _ = upstream()
            os.environ["DATA_300W"] = self.a.data_300w or os.path.join(self.a.scratch_missing, "300W")
            os.environ["DATA_300VW"] = self.a.data_300vw or os.path.join(self.a.scratch_missing, "300VW")
            self.ds = dataset.FacialKeypointDataset(val_split=0.1)
        return self.ds

    def get_encoder(self):
        if self.encoder_ is None:
            if self.a.encoder == "stub":
                self.encoder_ = StubEncoder(device=self.device)
            else:
                upstream()
                from feature_extractor import DinoFeatureExtractor
                self.encoder_ = DinoFeatureExtractor(model_name=self.a.dino, device=self.device)
        return self.encoder_

    def feature_dim(self) -> int:
        return 32 if self.a.encoder == "stub" else FEATURE_DIM

    def model(self, feature_dim: int):
        _, diffusion, flow_matching, _ = upstream()
        kw = dict(hidden_dim=32, num_layers=1, num_heads=2) if self.a.tiny else {}
        dit = diffusion.DiT(num_keypoints=self.a.keypoints, feature_dim=feature_dim, **kw).to(self.device)
        return dit, flow_matching.FlowMatchingProcess(model=dit, device=self.device)

    def images(self, b: int):
        g = torch.Generator().manual_seed(1)
        return torch.rand(b, 3, IMAGE, IMAGE, generator=g).to(self.device)

    def keypoints(self, b: int):
        g = torch.Generator().manual_seed(2)
        return (torch.rand(b, self.a.keypoints, 2, generator=g) * 2 - 1).to(self.device)

    # -- sections ---------------------------------------------------------------------------------
    def env(self) -> dict:
        out = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
               "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
               "cpus": os.cpu_count(), "device": self.device,
               "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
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
        dataset, _, _, _ = upstream()
        base = dataset.BaseKeypointDataset()
        out = {}
        root = self.a.data_300w
        if root and os.path.isdir(root):
            folders, missing_pts, npts = {}, 0, {}
            for dirpath, _, names in os.walk(root):
                for n in names:
                    if os.path.splitext(n)[1].lower() not in (".png", ".jpg", ".jpeg"):
                        continue
                    rel = os.path.relpath(dirpath, root).split(os.sep)
                    key = "/".join(rel[:2]) if rel != ["."] else "."
                    folders[key] = folders.get(key, 0) + 1
                    pts = os.path.splitext(os.path.join(dirpath, n))[0] + ".pts"
                    if not os.path.exists(pts):
                        missing_pts += 1
                    else:
                        k = str(len(base._read_pts(pts)))
                        npts[k] = npts.get(k, 0) + 1
            out["300w"] = {"images": sum(folders.values()), "by_folder": dict(sorted(folders.items())),
                           "images_without_pts": missing_pts, "points_per_pts": npts,
                           "upstream_glob_note": "the source globs *.png, *.jpg, *.jpeg case-sensitively"}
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
                               fourcc="".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)),
                               bytes=os.path.getsize(vid))
                    cap.release()
                videos.append(row)
            usable = [v for v in videos if v["vid"] and v["annot"]]
            out["300vw"] = {"dirs": len(videos), "videos": len(usable),
                            "annotated_frames": sum(v.get("pts", 0) for v in usable),
                            "video_frames": sum(v.get("frames", 0) for v in usable), "per_video": videos}
        if not out:
            raise FileNotFoundError("neither --data-300w nor --data-300vw is a directory")
        train, val = self.datasets()
        out["source_split"] = {"train": len(train), "val": len(val)}
        return out

    def decode(self) -> dict:
        dataset, _, _, _ = upstream()
        rng = random.Random(3)
        np.random.seed(3)
        out = {}
        n = self.a.decode_samples
        for key, cls, root in (("300w", dataset.Keypoint300W, self.a.data_300w),
                               ("300vw_random", dataset.Keypoint300VW, self.a.data_300vw)):
            if not (root and os.path.isdir(root)):
                continue
            ds = cls(root)
            if len(ds) == 0:
                continue
            ms = []
            for i in (rng.randrange(len(ds)) for _ in range(n)):
                t = time.perf_counter()
                ds[i]
                ms.append((time.perf_counter() - t) * 1000)
            out[key] = stats(ms)
        if self.a.data_300vw and os.path.isdir(self.a.data_300vw):
            import cv2
            ds = dataset.Keypoint300VW(self.a.data_300vw)
            vids = sorted({s[0] for s in ds.samples})[:3]
            ms, frames = [], 0
            for v in vids:
                cap = cv2.VideoCapture(v)
                for _ in range(self.a.decode_samples):
                    t = time.perf_counter()
                    ok, _frame = cap.read()
                    if not ok:
                        break
                    ms.append((time.perf_counter() - t) * 1000)
                    frames += 1
                cap.release()
            if ms:
                out["300vw_sequential"] = dict(stats(ms), videos=len(vids))
        if not out:
            raise FileNotFoundError("no data to decode")
        return out

    def loader(self) -> dict:
        _, _, _, train = upstream()
        tr, _ = self.datasets()
        torch.manual_seed(4)
        dl = torch.utils.data.DataLoader(tr, batch_size=self.a.batch, shuffle=True, collate_fn=train.collate_fn,
                                         num_workers=self.a.workers, persistent_workers=False)
        it = iter(dl)
        t = time.perf_counter()
        next(it)  # the workers' start-up and first batch
        first = time.perf_counter() - t
        t, n = time.perf_counter(), 0
        for _ in range(self.a.loader_batches):
            try:
                images, _kp = next(it)
            except StopIteration:
                break
            n += images.shape[0]
        dt = time.perf_counter() - t
        del it
        return {"workers": self.a.workers, "batch": self.a.batch, "first_batch_s": round(first, 3), "samples": n,
                "samples_per_s": round(n / dt, 2) if dt > 0 else None,
                "batches_per_s": round(n / self.a.batch / dt, 3) if dt > 0 else None}

    def encoder(self) -> dict:
        enc = self.get_encoder()
        x = self.images(self.a.batch)
        out = {}
        for p in self.precisions():
            reset_peak(self.device)

            def f():
                with torch.no_grad(), autocast(self.device, p):
                    enc.forward_images(x)
            out[p] = dict(timed(self.device, f, self.a.steps, self.a.warmup), **peak(self.device))
        out["batch"] = self.a.batch
        return out

    def step_once(self, process, opt, scaler, feats, kp, p):
        t = torch.rand((kp.shape[0],), device=self.device)
        with autocast(self.device, p):
            loss = process.loss(kp, t, feats)
        opt.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return loss.detach()

    def train_rate(self, p: str, cached: bool, feats=None) -> dict:
        torch.manual_seed(5)
        enc = None if cached else self.get_encoder()
        dit, process = self.model(self.feature_dim())
        dit.train()
        opt = torch.optim.Adam(dit.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(self.device) if p == "fp16" else None
        x, kp = self.images(self.a.batch), self.keypoints(self.a.batch)
        losses = []

        def f():
            if cached:
                fe = feats.float()
            else:
                with torch.no_grad(), autocast(self.device, p):
                    fe = enc.forward_images(x)
            losses.append(self.step_once(process, opt, scaler, fe, kp, p))
        reset_peak(self.device)
        out = timed(self.device, f, self.a.steps, self.a.warmup)
        out.update(peak(self.device))
        out["all_losses_finite"] = bool(torch.isfinite(torch.stack(losses)).all())
        out["params_m"] = round(sum(q.numel() for q in dit.parameters()) / 1e6, 3)
        del dit, process, opt
        return out

    def step(self) -> dict:
        out = {"batch": self.a.batch, "full": {}, "cached": {}}
        feats = torch.randn(self.a.batch, self.feature_dim(), GRID, GRID, device=self.device).half()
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
        feats = torch.randn(self.a.batch, self.feature_dim(), GRID, GRID, device=self.device)
        shape = (self.a.batch, self.a.keypoints, 2)
        out = {"batch": self.a.batch, "steps": self.a.euler_steps}
        for p in self.precisions():
            def f():
                with torch.no_grad(), autocast(self.device, p):
                    process.sample(feats, shape, steps=self.a.euler_steps)
            reset_peak(self.device)
            out[p] = dict(timed(self.device, f, max(3, self.a.steps // 5), 1), **peak(self.device))
        return out

    def cache(self) -> dict:
        _, _, _, train = upstream()
        tr, _ = self.datasets()
        enc = self.get_encoder()
        n = min(self.a.cache_samples, len(tr))
        if n < self.a.batch:
            raise ValueError(f"only {n} samples to cache")
        os.makedirs(self.a.cache_dir, exist_ok=True)
        fpath = os.path.join(self.a.cache_dir, "features.f16")
        kpath = os.path.join(self.a.cache_dir, "keypoints.f32")
        d = self.feature_dim()
        feats = np.lib.format.open_memmap(fpath + ".npy", mode="w+", dtype=np.float16, shape=(n, d, GRID, GRID))
        kps = np.lib.format.open_memmap(kpath + ".npy", mode="w+", dtype=np.float32, shape=(n, self.a.keypoints, 2))
        torch.manual_seed(6)
        np.random.seed(6)
        sub = torch.utils.data.Subset(tr, list(range(n)))
        dl = torch.utils.data.DataLoader(sub, batch_size=self.a.batch, shuffle=False, collate_fn=train.collate_fn,
                                         num_workers=self.a.workers)
        prec = self.a.cache_precision
        t, i = time.perf_counter(), 0
        for images, kp in dl:
            with torch.no_grad(), autocast(self.device, prec):
                fe = enc.forward_images(images.to(self.device))
            b = images.shape[0]
            feats[i:i + b] = fe.half().cpu().numpy()
            kps[i:i + b] = kp.numpy()
            i += b
        feats.flush()
        kps.flush()
        build = time.perf_counter() - t
        del feats, kps
        per_sample = d * GRID * GRID * 2 + self.a.keypoints * 2 * 4
        out = {"samples": n, "precision": prec, "build_s": round(build, 2),
               "build_samples_per_s": round(n / build, 2), "bytes_per_sample": per_sample,
               "file_mib": round(os.path.getsize(fpath + ".npy") / 2**20, 1), "train": {}}
        for p in self.precisions():
            for state in ("cold", "warm"):
                if state == "cold":
                    out["cold_drop"] = drop_cache(fpath + ".npy")
                out["train"].setdefault(p, {})[state] = self.train_from_cache(fpath + ".npy", kpath + ".npy", p)
        if not self.a.keep_cache:
            os.remove(fpath + ".npy")
            os.remove(kpath + ".npy")
        return out

    def train_from_cache(self, fpath: str, kpath: str, p: str) -> dict:
        feats = np.load(fpath, mmap_mode="r")
        kps = np.load(kpath, mmap_mode="r")
        n = feats.shape[0]
        dit, process = self.model(feats.shape[1])
        opt = torch.optim.Adam(dit.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(self.device) if p == "fp16" else None
        rng = np.random.default_rng(7)
        read_ms, losses = [], []

        def f():
            idx = np.sort(rng.choice(n, size=self.a.batch, replace=False))
            t = time.perf_counter()
            fe = torch.from_numpy(np.ascontiguousarray(feats[idx]))
            kp = torch.from_numpy(np.ascontiguousarray(kps[idx]))
            read_ms.append((time.perf_counter() - t) * 1000)
            losses.append(self.step_once(process, opt, scaler, fe.to(self.device).float(), kp.to(self.device), p))
        out = timed(self.device, f, self.a.steps, 0)
        out["read"] = stats(read_ms)
        out["all_losses_finite"] = bool(torch.isfinite(torch.stack(losses)).all())
        return out

    def epoch(self) -> dict:
        if self.a.epoch_seconds <= 0:
            return {"skipped": "--epoch-seconds 0"}
        _, _, _, train = upstream()
        tr, _ = self.datasets()
        enc = self.get_encoder()
        dit, process = self.model(self.feature_dim())
        opt = torch.optim.Adam(dit.parameters(), lr=1e-4)
        p = self.a.epoch_precision
        scaler = torch.amp.GradScaler(self.device) if p == "fp16" else None
        torch.manual_seed(8)
        dl = torch.utils.data.DataLoader(tr, batch_size=self.a.batch, shuffle=True, collate_fn=train.collate_fn,
                                         num_workers=self.a.workers)
        limit = min(self.a.epoch_seconds, max(0.0, self.left() - self.a.reserve))
        steps, samples, wait, losses_finite = 0, 0, 0.0, True
        t0 = time.perf_counter()
        it = iter(dl)
        while True:
            t = time.perf_counter()
            try:
                images, kp = next(it)
            except StopIteration:
                break
            wait += time.perf_counter() - t
            images, kp = images.to(self.device), kp.to(self.device)
            with torch.no_grad(), autocast(self.device, p):
                fe = enc.forward_images(images)
            loss = self.step_once(process, opt, scaler, fe, kp, p)
            if steps % 50 == 0:
                losses_finite &= bool(torch.isfinite(loss))
            steps += 1
            samples += images.shape[0]
            if time.perf_counter() - t0 >= limit:
                break
        sync(self.device)
        dt = time.perf_counter() - t0
        del it
        total_steps = len(dl)
        rate = steps / dt if dt > 0 else None
        return {"precision": p, "workers": self.a.workers, "steps": steps, "samples": samples, "s": round(dt, 2),
                "steps_per_s": round(rate, 3) if rate else None, "complete": steps >= total_steps,
                "epoch_steps": total_steps, "data_wait_fraction": round(wait / dt, 3) if dt > 0 else None,
                "projected_epoch_s": round(total_steps / rate, 1) if rate else None,
                "sampled_losses_finite": losses_finite}

    def projection(self) -> dict:
        s = self.report["sections"]
        inv = s.get("inventory", {})
        n300w = inv.get("300w", {}).get("images", 0) - inv.get("300w", {}).get("images_without_pts", 0)
        n300vw = inv.get("300vw", {}).get("annotated_frames", 0)
        total = n300w + n300vw
        if not total:
            raise ValueError("no inventory to project from")
        steps_per_epoch = math.ceil(total * 0.9 / self.a.batch)
        out = {"samples": total, "300w": n300w, "300vw": n300vw, "train_steps_per_epoch": steps_per_epoch}
        cache = s.get("cache", {})
        step = s.get("step", {})
        best_cached = min((v["mean_ms"] for v in step.get("cached", {}).values() if "mean_ms" in v), default=None)
        best_full = min((v["mean_ms"] for v in step.get("full", {}).values() if "mean_ms" in v), default=None)
        ep = s.get("epoch", {})
        if ep.get("projected_epoch_s"):
            out["epoch_s_source_path"] = ep["projected_epoch_s"]
        elif best_full:
            out["epoch_s_source_path_gpu_only"] = round(steps_per_epoch * best_full / 1000, 1)
        cold = [v["cold"]["mean_ms"] for v in cache.get("train", {}).values() if "mean_ms" in v.get("cold", {})]
        step_ms = min(cold) if cold else best_cached
        bps = cache.get("bytes_per_sample")
        rate = cache.get("build_samples_per_s")
        strides = []
        for k in (1, 2, 5, 10):
            m = n300w + math.ceil(n300vw / k)
            row = {"300vw_stride": k, "samples": m}
            if bps:
                row["cache_gib"] = round(m * bps / 2**30, 2)
            if rate:
                row["cache_build_s"] = round(m / rate, 1)
            if step_ms:
                row["cached_epoch_s"] = round(math.ceil(m * 0.9 / self.a.batch) * step_ms / 1000, 1)
            strides.append(row)
        out["strides"] = strides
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



def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-300w")
    ap.add_argument("--data-300vw")
    ap.add_argument("--dino", default="facebook/dinov2-base",
                    help="what DinoFeatureExtractor loads: the hub name (offline cache) or a snapshot directory")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--encoder", default="dino", choices=("dino", "stub"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--sections", default="", help="comma-separated subset of " + ",".join(SECTIONS))
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--keypoints", type=int, default=68)
    ap.add_argument("--steps", type=int, default=50, help="timed calls per measurement")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--loader-batches", type=int, default=100)
    ap.add_argument("--decode-samples", type=int, default=200)
    ap.add_argument("--euler-steps", type=int, default=25)
    ap.add_argument("--cache-samples", type=int, default=4096)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--cache-precision", default="fp16", choices=PRECISIONS)
    ap.add_argument("--keep-cache", action="store_true")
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
    if not a.cache_dir:
        a.cache_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "cache")
    # The source falls back to data/300W and data/300VW under the working directory; a missing one
    # stays missing here, so the defaults never pick up a stray copy.
    a.scratch_missing = os.path.join(os.path.dirname(os.path.abspath(a.out)), ".no-data")
    return a


def main(argv=None) -> int:
    a = parse(argv)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    if a.device == "cuda" and not torch.cuda.is_available():
        print("sizing: no CUDA device", file=sys.stderr)
        return 2
    rep = Sizing(a).run()
    failed = [k for k, v in rep["sections"].items() if "error" in v]
    print(json.dumps({"out": a.out, "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
