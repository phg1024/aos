"""The study's training renderer (MOVING.md, stage 1): tetref's image on a fixed mesh, with a hand-written backward to
the densities and the colours, in CUDA (cuda/tettrain.cu) or, the same algorithm, in plain PyTorch ("torch").

    mesh = prepare(vertices, tets, device=...)          # tetref.prepare's mesh
    image = render(mesh, params, camera, backend=...)   # [H, W, 3]: differentiable in params

params as tetref's: {"density": [T], "sh": [T, 4, 3]} or {"density", "corner_sh": [T, 4, 4, 3]}. The rays, the
screen boxes, softplus and the SH colours are tetref's own functions under autograd; only the compositing of the
segments is this module's (Composite), band by band of BAND_ROWS pixel rows:
1. hits: every (pixel, tet) pair of the band whose pixel centre is in the tet's screen box, kept where the ray meets
   the tet (tetref.segments' plane test, float32): pixel, tet, entry t_in and length;
2. order: one sort of tetref's "key" (pixel * 2^31 + the entry quantized to the band's largest), so each pixel's
   segments are contiguous, front to back; starts[p] is pixel p's first segment;
3. forward, per pixel: tau = sigma l, T_k = exp(-sum of tau before k); the tet layout adds T_k (1 - exp(-tau)) c_t,
   the corner layout T_k [c_in (A - B) + c_out B] (spec.linear_segment), c_in and c_out the corners' colours at the
   entry's and the exit's barycentric coordinates (tetref.plane_barycentrics); then the background times T_end;
4. backward, per pixel, walking front to back again with g = dL/dC_p and S_k = C_p - (the contributions up to and
   including k), which is everything behind k, the background included, all of it scaled by exp(-tau_k):
   dL/dtau_k = g . (T_k d(own_k)/dtau - S_k), own_k = (1 - exp(-tau)) c_t, or c_in (A - B) + c_out B;
   dL/dsigma_t += dL/dtau_k l_k; dL/dc_t += g T_k (1 - exp(-tau_k)), or dL/dcorner_tj += g T_k [(A - B) lam_in_j
   + B lam_out_j]. Walking forward needs no division by a transmittance, so an opaque pixel loses no precision.
The CUDA path keeps per hit only the tet, the entry and the length (12 bytes; tetref's autograd keeps about 130)
and recomputes the rest. Its forward is judged against tetref's image as renderdiff judges (PSNR, the share of
channels off by more than 2/255) and its gradients against tetref's float64 autograd (calibrate.py); the "torch"
path is the same arithmetic, for the CPU tests. The backward's atomic adds make a CUDA fit not bit-reproducible
run to run (the order of the additions varies); every score is tetref's, so the measurement is not affected.
build() compiles the module in a child with reference/build.py's environment (the env's nvcc, every cache under the
build directory) and records it; load_extension() imports it after checking its sources.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))

from tetref import spec  # noqa: E402
from tetref import vectorized as tv  # noqa: E402

BAND_ROWS = 100
EXTENSION = "hqref_tettrain"
SOURCES = ("cuda/tettrain.cpp", "cuda/tettrain.cu")
CUDA_FLAGS = ["-O3", "-std=c++17", "-lineinfo"]
CXX_FLAGS = ["-O3", "-std=c++17"]
BUILD_SECONDS = 900.0
BUILD_FORMAT = "aos-ch13-hqref-build-1"
_ext = None


def sources_sha256() -> dict:
    import hashlib
    return {s: hashlib.sha256((HERE / s).read_bytes()).hexdigest() for s in SOURCES}


def build_env(prefix: str, work: Path) -> dict:
    """The build child's whole environment: reference/build.py's child_env (a candidate's): the env's toolchain
    first on PATH, CUDA_HOME the env, TORCH_CUDA_ARCH_LIST 7.5, MAX_JOBS 3, and HOME, TMPDIR and every cache under
    work, so nothing is built with /usr/local/cuda and nothing lands under $HOME."""
    import build
    return build.child_env(prefix, work)


def build(build_dir: str | os.PathLike, prefix: str | None = None, limit: float = BUILD_SECONDS) -> dict:
    """Compiles the module into build_dir (which must not hold one) in a child of its own session, with
    build_env(), killed past limit; refuses unless the env's own nvcc is the one that child's PATH finds.
    Writes and returns build_dir/build.json: the environment, the toolchain (build.toolchain), the sources'
    sha256, the seconds, and the log's file. RuntimeError when the build fails."""
    import shutil
    import build as refbuild
    build_dir = Path(build_dir).resolve()
    prefix = prefix or sys.prefix
    if (build_dir / "build.json").exists():
        raise RuntimeError(f"{build_dir} holds a build")
    work = build_dir / "work"
    env = build_env(prefix, work)
    nvcc = shutil.which("nvcc", path=env["PATH"])
    if nvcc is None or Path(nvcc).resolve() != Path(prefix, "bin", "nvcc").resolve():
        raise RuntimeError(f"the build would use nvcc {nvcc!r}, not the env's {prefix}/bin/nvcc")
    for d in (env["HOME"], env["TMPDIR"], env["TORCH_EXTENSIONS_DIR"], env["CUDA_CACHE_PATH"],
              env["TRITON_CACHE_DIR"], build_dir / "ext"):
        Path(d).mkdir(parents=True, exist_ok=True)
    record = {"format": BUILD_FORMAT, "env": {k: v for k, v in env.items() if k != "CUDA_VISIBLE_DEVICES"},
              "toolchain": refbuild.toolchain(prefix), "sources": sources_sha256(), "flags": {
                  "cxx": CXX_FLAGS, "cuda": CUDA_FLAGS}, "log": "build.log"}
    status, seconds = refbuild.run_child([sys.executable, "-I", str(Path(__file__).resolve()), "--build",
                                          str(build_dir / "ext")], env, None, build_dir / "build.log", limit)
    record.update(status=status, seconds=seconds)
    if status != 0:
        tail = (build_dir / "build.log").read_text(errors="replace")[-3000:]
        record["log_tail"] = tail
        (build_dir / "build.failed.json").write_text(json.dumps(record, indent=1))
        raise RuntimeError(f"the build {'timed out' if status is None else f'exited {status}'}: {tail[-500:]}")
    (build_dir / "build.json").write_text(json.dumps(record, indent=1))
    return record


def load_extension(build_dir: str | os.PathLike):
    """Imports the module build() wrote into build_dir, after checking that it was built from these sources."""
    global _ext
    if _ext is None:
        import importlib
        build_dir = Path(build_dir).resolve()
        record = json.loads((build_dir / "build.json").read_text())
        if record.get("format") != BUILD_FORMAT or record.get("sources") != sources_sha256():
            raise RuntimeError(f"{build_dir} was built from other sources")
        sys.path.insert(0, str(build_dir / "ext"))
        _ext = importlib.import_module(EXTENSION)
    return _ext


def build_child(ext_dir: str) -> int:
    """The build's child (build() runs it): cpp_extension.load with the fixed flags into ext_dir, which also
    imports the module, so a module that does not link fails here."""
    from torch.utils import cpp_extension
    cpp_extension.load(name=EXTENSION, sources=[str(HERE / s) for s in SOURCES], extra_cflags=CXX_FLAGS,
                       extra_cuda_cflags=CUDA_FLAGS, build_directory=ext_dir, with_cuda=True, verbose=True)
    print(f"trainer: built {EXTENSION}", flush=True)
    return 0


def prepare(vertices, tets, device=None, dtype=torch.float32) -> dict:
    return tv.prepare(vertices, tets, dtype=dtype, device=device)


# --- the bands' geometry: shared by both backends -------------------------------------------------------------

def band_boxes(c0, c1, r0, r1, row0: int, row1: int):
    """Per tet, its box clipped to the band: (first column, width, first row, candidate count [T] int64)."""
    rr0, rr1 = r0.clamp(min=row0), r1.clamp(max=row1 - 1)
    width = (c1 - c0 + 1).clamp(min=0)
    rows = (rr1 - rr0 + 1).clamp(min=0)
    return c0, width, rr0, width * rows


def order_key(pix, t_in):
    """tetref.order's "key" permutation: pixel-major, front to back."""
    return tv.order(pix, t_in, "key")


def starts_of(pix_sorted, n_pixels: int):
    """[n_pixels + 1] int64: pixel p's segments are [starts[p], starts[p + 1])."""
    counts = torch.bincount(pix_sorted, minlength=n_pixels)
    return torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])


# --- the "torch" backend: the same arithmetic, vectorized ----------------------------------------------------

def torch_hits(mesh, origin, dirs, c0, c1, r0, r1, row0: int, row1: int, W: int):
    pix, tet = tv.band_pairs(c0, c1, r0, r1, row0, row1, W)
    t_in, length, hit = tv.segments(mesh, origin, dirs, pix, tet)
    return pix[hit] - row0 * W, tet[hit], t_in[hit], length[hit]


def _per_segment(mesh, origin, dirs, pix_global, tet, t_in, length, sigma, rgb):
    """tau, T_k (from the exclusive in-pixel sum), own_k (the segment's colour factor: alpha c or the linear form),
    d own/d tau, and the corner weights (A - B, B, lam_in, lam_out) or None."""
    tau = sigma[tet] * length
    if rgb.dim() == 2:
        alpha = -torch.expm1(-tau)
        c = rgb[tet]
        return tau, alpha[:, None] * c, torch.exp(-tau)[:, None] * c, alpha, None
    n = mesh["normals"][tet]
    nd = (n * dirs[pix_global][:, None, :]).sum(-1)
    room = mesh["offsets"][tet] - (n * origin).sum(-1)
    lam_in, lam_out = tv.plane_barycentrics(mesh, tet, t_in, length, nd, room)
    A, B = tv.linear_segment(tau)
    dA = torch.exp(-tau)
    dB = linear_segment_dB(tau)
    corners = rgb[tet]  # [M, 4, 3]
    c_in = (lam_in[:, :, None] * corners).sum(1)
    c_out = (lam_out[:, :, None] * corners).sum(1)
    own = c_in * (A - B)[:, None] + c_out * B[:, None]
    d_own = c_in * (dA - dB)[:, None] + c_out * dB[:, None]
    return tau, own, d_own, None, (A - B, B, lam_in, lam_out)


def linear_segment_dB(tau):
    """dB/dtau of spec.linear_segment's B = A / x - exp(-x): (x exp(-x) - A) / x^2 + exp(-x), and below
    spec.SERIES_BELOW the series' derivative 1/2 - 2x/3 + 3x^2/8 - 2x^3/15 + 5x^4/144."""
    small = tau < spec.SERIES_BELOW
    x = torch.where(small, torch.ones_like(tau), tau)
    A = -torch.expm1(-x)
    exact = (x * torch.exp(-x) - A) / (x * x) + torch.exp(-x)
    series = 0.5 - 2 * tau / 3 + 3 * tau ** 2 / 8 - 2 * tau ** 3 / 15 + 5 * tau ** 4 / 144
    return torch.where(small, series, exact)


def _scan(tau, starts, n_pixels):
    """Exclusive in-pixel sum of tau (float64, as tetref's scan) and each segment's pixel."""
    counts = starts[1:] - starts[:-1]
    pix = torch.repeat_interleave(torch.arange(n_pixels, device=tau.device), counts)
    t64 = tau.to(torch.float64)
    cum = torch.cumsum(t64, 0)
    before = torch.cat([cum.new_zeros(1), cum])[starts[:-1]]
    excl = cum - t64 - before[pix]
    total = torch.cat([cum.new_zeros(1), cum])[starts[1:]] - before
    return pix, excl, total


def torch_forward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, background):
    n_pixels = len(starts) - 1
    pix, excl, total = _scan(sigma[tet] * length, starts, n_pixels)
    tau, own, _, _, _ = _per_segment(mesh, origin, dirs, pix + row0 * W, tet, t_in, length, sigma, rgb)
    T = torch.exp(-excl).to(rgb.dtype)
    image = torch.zeros(n_pixels, 3, dtype=rgb.dtype, device=rgb.device).index_add(0, pix, T[:, None] * own)
    return image + background * torch.exp(-total).to(rgb.dtype)[:, None]


def torch_backward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, image, grad_image):
    n_pixels = len(starts) - 1
    pix, excl, _ = _scan(sigma[tet] * length, starts, n_pixels)
    tau, own, d_own, alpha, lin = _per_segment(mesh, origin, dirs, pix + row0 * W, tet, t_in, length, sigma, rgb)
    T = torch.exp(-excl).to(rgb.dtype)
    contrib = T[:, None] * own
    # Inclusive in-pixel prefix of the contributions: a global cumulative sum less the one before the pixel's run.
    cum = torch.cumsum(contrib.to(torch.float64), 0)
    before = torch.cat([cum.new_zeros(1, 3), cum])[starts[:-1]]
    prefix = (cum - before[pix]).to(rgb.dtype)
    behind = image[pix] - prefix
    g = grad_image[pix]
    d_tau = (g * (T[:, None] * d_own - behind)).sum(-1)
    grad_sigma = torch.zeros_like(sigma).index_add(0, tet, d_tau * length)
    if lin is None:
        grad_rgb = torch.zeros_like(rgb).index_add(0, tet, g * (T * alpha)[:, None])
    else:
        a_b, b, lam_in, lam_out = lin
        w = (T * a_b)[:, None] * lam_in + (T * b)[:, None] * lam_out  # [M, 4]
        grad_rgb = torch.zeros_like(rgb).index_add(0, tet, w[:, :, None] * g[:, None, :])
    return grad_sigma, grad_rgb


# --- the compositing Function -------------------------------------------------------------------------------

class Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sigma, rgb, mesh, origin, dirs, boxes, W, H, background, backend):
        bands = []
        out = []
        for row0 in range(0, H, BAND_ROWS):
            row1 = min(row0 + BAND_ROWS, H)
            n_pixels = (row1 - row0) * W
            if backend == "cuda":
                x0, width, y0, count = band_boxes(*boxes, row0, row1)
                offsets = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
                pix, tet, t_in, length = _ext.find_hits(mesh["normals"], mesh["offsets"], origin, dirs, x0, width,
                                                        y0, offsets, row0, W)
                pix, tet = pix.long(), tet.long()
            else:
                pix, tet, t_in, length = torch_hits(mesh, origin, dirs, *boxes, row0, row1, W)
            o = order_key(pix, t_in) if len(pix) else pix
            pix, tet, t_in, length = pix[o], tet[o], t_in[o], length[o]
            starts = starts_of(pix, n_pixels)
            if backend == "cuda":
                img = _ext.composite_forward(starts, tet.int(), t_in, length, sigma, rgb, mesh["normals"],
                                             mesh["offsets"], mesh["heights"], origin, dirs, row0 * W, background)
            else:
                img = torch_forward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, background)
            bands.append((row0, starts, tet.int() if backend == "cuda" else tet, t_in, length, img))
            out.append(img)
        ctx.save_for_backward(sigma, rgb)
        ctx.extra = (mesh, origin, dirs, W, bands, backend)
        image = torch.cat(out).reshape(H, W, 3)
        return image

    @staticmethod
    def backward(ctx, grad_image):
        sigma, rgb = ctx.saved_tensors
        mesh, origin, dirs, W, bands, backend = ctx.extra
        grad = grad_image.reshape(-1, 3).contiguous()
        grad_sigma, grad_rgb = torch.zeros_like(sigma), torch.zeros_like(rgb)
        for row0, starts, tet, t_in, length, img in bands:
            g = grad[row0 * W: row0 * W + len(starts) - 1]
            if backend == "cuda":
                _ext.composite_backward(starts, tet, t_in, length, sigma, rgb, mesh["normals"], mesh["offsets"],
                                        mesh["heights"], origin, dirs, row0 * W, img, g, grad_sigma, grad_rgb)
            else:
                gs, gr = torch_backward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, img, g)
                grad_sigma += gs
                grad_rgb += gr
        return grad_sigma, grad_rgb, None, None, None, None, None, None, None, None


def render(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND, backend: str = "cuda"):
    """[H, W, 3] as tetref.render, differentiable in params (the density and the colour layout's SH)."""
    if backend not in ("cuda", "torch"):
        raise ValueError(f"backend is cuda or torch, not {backend!r}")
    if backend == "cuda" and _ext is None:
        raise RuntimeError("build() and load_extension() first")
    density = params["density"]
    kind = spec.color_kind(params)
    if kind == "vertex":
        raise ValueError("the trainer renders the tet and corner layouts")
    dtype, device = density.dtype, density.device
    if backend == "cuda" and dtype != torch.float32:
        raise ValueError("the CUDA path is float32")
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, dtype, device)
    boxes = tv.screen_boxes(mesh, w2c, K, W, H)
    sigma = torch.nn.functional.softplus(density)
    rgb = tv.colors(mesh, params["sh"], origin) if kind == "tet" else tv.corner_colors(mesh, params, kind, origin)
    return Composite.apply(sigma.contiguous(), rgb.contiguous(), mesh, origin.contiguous(), dirs.contiguous(), boxes,
                           W, H, float(background), backend)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        sys.exit(build_child(sys.argv[2]))
    print("trainer: run as build()'s child only: trainer.py --build EXT_DIR", file=sys.stderr)
    sys.exit(2)
