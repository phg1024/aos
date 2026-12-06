"""Stand-ins for the modules the source imports that the Mac's test env lacks, and a tiny dataset.

install() puts a module in sys.modules only where the real one cannot be imported, so on the node's env
the real ones are used. The fake cv2's VideoWriter writes a "vid.avi" that is really a numpy array of BGR
frames, and its VideoCapture reads one back; with the real cv2 the same calls make and read a real video.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import sys
import types

import numpy as np


def _cv2():
    m = types.ModuleType("cv2")
    m.CAP_PROP_POS_FRAMES, m.CAP_PROP_FPS, m.CAP_PROP_FRAME_WIDTH = 1, 5, 3
    m.CAP_PROP_FRAME_HEIGHT, m.CAP_PROP_FOURCC, m.CAP_PROP_FRAME_COUNT = 4, 6, 7
    m.COLOR_BGR2RGB = 4

    class VideoCapture:
        def __init__(self, path):
            self.frames = np.load(path) if os.path.exists(path) else np.zeros((0, 1, 1, 3), np.uint8)
            self.pos = 0

        def set(self, prop, value):
            if prop == m.CAP_PROP_POS_FRAMES:
                self.pos = int(value)

        def get(self, prop):
            n, h, w = self.frames.shape[:3]
            return {m.CAP_PROP_FRAME_COUNT: n, m.CAP_PROP_FPS: 30.0, m.CAP_PROP_FRAME_WIDTH: w,
                    m.CAP_PROP_FRAME_HEIGHT: h,
                    m.CAP_PROP_FOURCC: sum(ord(c) << 8 * i for i, c in enumerate("MJPG"))}.get(prop, 0)

        def read(self):
            if self.pos >= len(self.frames):
                return False, None
            f = self.frames[self.pos].copy()
            self.pos += 1
            return True, f

        def release(self):
            pass

    class VideoWriter:
        def __init__(self, path, fourcc, fps, size):
            self.path, self.size, self.frames = path, size, []

        def isOpened(self):
            return True

        def write(self, frame):
            assert frame.shape[1::-1] == self.size, (frame.shape, self.size)
            self.frames.append(np.array(frame, np.uint8))

        def release(self):
            with open(self.path, "wb") as f:
                np.save(f, np.stack(self.frames))

    m.VideoCapture = VideoCapture
    m.VideoWriter = VideoWriter
    m.VideoWriter_fourcc = lambda *c: sum(ord(x) << 8 * i for i, x in enumerate(c))
    m.cvtColor = lambda f, code: np.ascontiguousarray(f[..., ::-1])
    m.circle = lambda *a, **k: None
    return m


def _hydra():
    m = types.ModuleType("hydra")
    m.main = lambda **kw: (lambda f: f)
    return m


def _omegaconf():
    m = types.ModuleType("omegaconf")
    m.DictConfig = dict
    m.OmegaConf = types.SimpleNamespace(to_yaml=str)
    return m


def _loguru():
    m = types.ModuleType("loguru")
    m.logger = types.SimpleNamespace(info=lambda *a, **k: None)
    return m


def _tqdm():
    m = types.ModuleType("tqdm")
    m.tqdm = lambda it, **kw: it
    return m


def _tensorboard():
    m = types.ModuleType("torch.utils.tensorboard")
    m.SummaryWriter = lambda *a, **k: types.SimpleNamespace(add_scalar=lambda *a, **k: None,
                                                           add_images=lambda *a, **k: None)
    return m


def _transformers():
    # Only for importing the source's feature_extractor (train.py imports it); tests use the stub encoder.
    m = types.ModuleType("transformers")

    class Unavailable:
        @staticmethod
        def from_pretrained(*a, **k):
            raise RuntimeError("no transformers in the test env")
    m.AutoModel = m.AutoImageProcessor = Unavailable
    return m


FAKES = {"cv2": _cv2, "transformers": _transformers, "hydra": _hydra, "omegaconf": _omegaconf, "loguru": _loguru, "tqdm": _tqdm,
         "torch.utils.tensorboard": _tensorboard}


def install() -> list:
    faked = []
    for name, make in FAKES.items():
        try:
            importlib.import_module(name)
        except ImportError:
            m = make()
            m.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = m
            faked.append(name)
    return faked


def pts(points) -> str:
    body = "\n".join(f"{x:.3f} {y:.3f}" for x, y in points)
    return f"version: 1\nn_points: {len(points)}\n{{\n{body}\n}}\n"


def face(rng, w, h, n=68):
    cx, cy = w / 2, h / 2
    return [(cx + rng.uniform(-w / 4, w / 4), cy + rng.uniform(-h / 4, h / 4)) for _ in range(n)]


def make_data(root: str, images: int = 3, videos: int = 2, frames: int = 6, size=(64, 48)) -> tuple:
    """root/300W/<folder>/img_*.png with .pts, root/300VW/<id>/vid.avi + annot/*.pts."""
    from PIL import Image
    rng = np.random.default_rng(0)
    w, h = size
    d300w = os.path.join(root, "300W")
    for i in range(images):
        folder = os.path.join(d300w, "01_Indoor" if i % 2 == 0 else "02_Outdoor")
        os.makedirs(folder, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(os.path.join(folder, f"img_{i}.png"))
        with open(os.path.join(folder, f"img_{i}.pts"), "w") as f:
            f.write(pts(face(rng, w, h)))
    d300vw = os.path.join(root, "300VW")
    for v in range(videos):
        vd = os.path.join(d300vw, f"{v + 1:03d}")
        os.makedirs(os.path.join(vd, "annot"))
        with open(os.path.join(vd, "vid.avi"), "wb") as f:
            np.save(f, rng.integers(0, 255, (frames, h, w, 3), dtype=np.uint8))
        for k in range(frames):
            with open(os.path.join(vd, "annot", f"{k + 1:06d}.pts"), "w") as f:
                f.write(pts(face(rng, w, h)))
    os.makedirs(os.path.join(d300vw, "notes"))  # a directory without a video, which the source skips
    return d300w, d300vw
