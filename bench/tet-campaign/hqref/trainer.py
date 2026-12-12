"""The study's training renderer (MOVING.md, stage 1): tetref's image on a fixed mesh, with a hand-written backward to
the densities and the colours, in CUDA (cuda/tettrain.cu) or, the same algorithm, in plain PyTorch ("torch").

    mesh = prepare(vertices, tets, device=...)          # tetref.prepare's mesh
    image = render(mesh, params, camera, backend=...)   # [H, W, 3]: differentiable in params

params as tetref's: {"density": [T], "sh": [T, 4, 3]}, {"density", "corner_sh": [T, 4, 4, 3]} or {"density",
"vertex_sh": [V, 4, 3]} (each corner's colour from its vertex's SH, gathered under autograd into the corner layout's
[T, 4, 3], so the vertex layout is the corner path with shared colours). The rays, the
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
render_vertex: a per-vertex density model (vdensity.py, decision 21) through the same kernels, unchanged: per band,
each hit's tau from the vertex field is handed over as a per-hit "sigma" over unit lengths (tet k = hit k, colours
gathered per hit), so the kernel's dL/dsigma is dL/dtau per hit; VertexComposite carries it to the vertices. Beyond
Composite's 12 bytes a hit, the band's transients are the barycentrics (2 x [M, 4]), tau, the per-hit colours and
their gradients, recomputed in the backward rather than kept.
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
# Per-vertex colour's per-hit torch work (barycentrics, end values, effective colours and, in the backward, their
# autograd graph) runs over at most HIT_CHUNK hits at a time within a band; the band's kernel call is unchanged.
# Each hit's values are elementwise in that hit, so the image is bit for bit the unchunked one, and the gradients
# differ only in the order float32 sums reach the vertex logs and corner colours. The peak then follows the chunk,
# not the band: ship's stage 0 (campaign GPU, 36d1a89) went over the 8000 MiB guard with its hits piled into two of the
# four bands (MEMO-edges, "Ship vcol-10k's stage 0").
HIT_CHUNK = 4_000_000
EXTENSION = "hqref_tettrain"
SOURCES = ("cuda/tettrain.cpp", "cuda/tettrain.cu")
CUDA_FLAGS = ["-O3", "-std=c++17", "-lineinfo"]
CXX_FLAGS = ["-O3", "-std=c++17"]
BUILD_SECONDS = 900.0
# How the CUDA backward forms "behind" = C - (contributions up to k) (tettrain.cu's prefix_mode): "float" (stage 1),
# "kahan" (a compensated prefix) or "double" (C recomputed and the prefix kept in double). calib-1's fitted case
# missed gradcheck's bad_fraction (3.2e-3 against 1e-3) in "float"; calib-2 measures all three against tetref's own
# float32 error, and the default follows Book's rule on its result.
PREFIX_MODES = {"float": 0, "kahan": 1, "double": 2}
PREFIX = "float"
BUILD_FORMAT = "aos-ch13-hqref-build-1"
_ext = None


def sources_sha256() -> dict:
    import hashlib
    return {s: hashlib.sha256((HERE / s).read_bytes()).hexdigest() for s in SOURCES}


def build_env(prefix: str, work: Path, arch: str | None = None) -> dict:
    """The build child's whole environment: reference/build.py's child_env (a candidate's): the env's toolchain
    first on PATH, CUDA_HOME the env, TORCH_CUDA_ARCH_LIST 7.5, MAX_JOBS 3, and HOME, TMPDIR and every cache under
    work, so nothing is built with /usr/local/cuda and nothing lands under $HOME. With arch (such as "7.5;8.6",
    ARCH_PATTERN) the list is that instead: one module with code for each card, so a build made on the node runs on
    a borrowed card without nvcc (load_extension imports it; nothing compiles on import)."""
    import re
    import build
    env = build.child_env(prefix, work)
    if arch is not None:
        if not re.fullmatch(ARCH_PATTERN, arch):
            raise ValueError(f"arch {arch!r} is not a TORCH_CUDA_ARCH_LIST such as 7.5;8.6")
        env["TORCH_CUDA_ARCH_LIST"] = arch
    return env


ARCH_PATTERN = r"\d+\.\d+(;\d+\.\d+)*(\+PTX)?"


def build(build_dir: str | os.PathLike, prefix: str | None = None, limit: float = BUILD_SECONDS,
          arch: str | None = None) -> dict:
    """Compiles the module into build_dir (which must not hold one) in a child of its own session, with
    build_env(), killed past limit; refuses unless the env's own nvcc is the one that child's PATH finds.
    Writes and returns build_dir/build.json: the environment (its TORCH_CUDA_ARCH_LIST, arch when given), the
    toolchain (build.toolchain), the sources' sha256, the seconds, and the log's file. RuntimeError when the build
    fails. "trainer.py --prebuild DIR [--arch LIST]" runs it from the shell."""
    import shutil
    import build as refbuild
    build_dir = Path(build_dir).resolve()
    prefix = prefix or sys.prefix
    if (build_dir / "build.json").exists():
        raise RuntimeError(f"{build_dir} holds a build")
    work = build_dir / "work"
    env = build_env(prefix, work, arch)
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


def entry_exit(normals, offsets, origin, d, tet):
    """The entry face, the exit face and whether the entry was clamped to 0, of rays d through tets tet: tetref's
    plane test (geomref.faces), first index on a tie as torch's max and min give it."""
    n = normals[tet]
    nd = (n * d[:, None, :]).sum(-1)
    room = offsets[tet] - (n * origin).sum(-1)
    ratio = room / torch.where(nd == 0, torch.ones_like(nd), nd)
    inf = torch.full_like(ratio, float("inf"))
    t_in, entry = torch.where(nd < 0, ratio, -inf).max(1)
    _, exit_ = torch.where(nd > 0, ratio, inf).min(1)
    return entry, exit_, t_in <= 0, nd


def torch_backward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, image, grad_image,
                   geom: bool = False):
    """(grad_sigma, grad_rgb) and, with geom, the gradients to the planes: (grad_normals [T, 4, 3],
    grad_offsets [T, 4], grad_heights [T, 4]). A hit's entry and exit are t = (b - n . o) / (n . d) of its entry
    and exit faces, so dt/db = 1 / (n . d) and dt/dn = -x / (n . d), x = o + t d the point on the ray; the length
    is t_exit - t_entry, and tau = sigma length, so dL/dlength = dL/dtau sigma. In the corner layout each face's
    barycentric coordinate at t is (b - n . o - t n . d) / h: dlam/dt = -(n . d) / h, dlam/db = 1 / h,
    dlam/dn = -x / h, dlam/dh = -lam / h, and dL/dlam_f = T (A - B) g . C_f at the entry, T B g . C_f at the exit.
    A clamped entry (the camera inside the tet) is 0, with no gradient."""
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
    if not geom:
        return grad_sigma, grad_rgb
    normals, offsets, heights = mesh["normals"], mesh["offsets"], mesh["heights"]
    Tn = len(sigma)
    d = dirs[pix + row0 * W]
    entry, exit_, clamped, nd = entry_exit(normals, offsets, origin, d, tet)
    x_in = origin + t_in[:, None] * d
    x_out = origin + (t_in + length)[:, None] * d
    d_len = d_tau * sigma[tet]
    dt_in, dt_out = -d_len, d_len.clone()
    g_n = torch.zeros(Tn * 4, 3, dtype=rgb.dtype, device=rgb.device)
    g_b = torch.zeros(Tn * 4, dtype=rgb.dtype, device=rgb.device)
    g_h = torch.zeros(Tn * 4, dtype=rgb.dtype, device=rgb.device)
    if lin is not None:
        a_b, b, lam_in, lam_out = lin
        h = heights[tet]
        gc = (g[:, None, :] * rgb[tet]).sum(-1)  # [M, 4]: g . C_f
        dli = (T * a_b)[:, None] * gc
        dlo = (T * b)[:, None] * gc
        dt_in = dt_in + (dli * (-nd / h)).sum(1)
        dt_out = dt_out + (dlo * (-nd / h)).sum(1)
        flat = (tet[:, None] * 4 + torch.arange(4, device=tet.device)).reshape(-1)
        g_b.index_add_(0, flat, ((dli + dlo) / h).reshape(-1))
        g_n.index_add_(0, flat, (-(dli[..., None] * x_in[:, None, :] + dlo[..., None] * x_out[:, None, :])
                                 / h[..., None]).reshape(-1, 3))
        g_h.index_add_(0, flat, (-(dli * lam_in + dlo * lam_out) / h).reshape(-1))
    nd_e = nd.gather(1, entry[:, None])[:, 0]
    nd_x = nd.gather(1, exit_[:, None])[:, 0]
    gb_e = torch.where(clamped, torch.zeros_like(dt_in), dt_in / nd_e)
    gb_x = dt_out / nd_x
    g_b.index_add_(0, tet * 4 + entry, gb_e)
    g_n.index_add_(0, tet * 4 + entry, -gb_e[:, None] * x_in)
    g_b.index_add_(0, tet * 4 + exit_, gb_x)
    g_n.index_add_(0, tet * 4 + exit_, -gb_x[:, None] * x_out)
    return grad_sigma, grad_rgb, (g_n.reshape(Tn, 4, 3), g_b.reshape(Tn, 4), g_h.reshape(Tn, 4))


# --- the compositing Function -------------------------------------------------------------------------------

# The last render's hits (pixel-tet segments, summed over the bands): every band's are kept until the backward, 12
# bytes each (tet, entry, length), so this is the image's hit memory (fit.py logs it per stage; Book, 2026-11-21).
STATS = {"hits": 0}
HIT_BYTES = 12


class Composite(torch.autograd.Function):
    """The image from sigma [T], the colours ([T, 3] or [T, 4, 3]) and the planes (normals [T, 4, 3], offsets
    [T, 4], heights [T, 4]); differentiable in all five (the planes' gradients only when one of them needs one)."""

    @staticmethod
    def forward(ctx, sigma, rgb, normals, offsets, heights, origin, dirs, boxes, W, H, background, backend):
        mesh = {"normals": normals, "offsets": offsets, "heights": heights}
        bands = []
        out = []
        for row0 in range(0, H, BAND_ROWS):
            row1 = min(row0 + BAND_ROWS, H)
            n_pixels = (row1 - row0) * W
            if backend == "cuda":
                x0, width, y0, count = band_boxes(*boxes, row0, row1)
                cand = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
                pix, tet, t_in, length = _ext.find_hits(normals, offsets, origin, dirs, x0, width, y0, cand, row0, W)
                pix, tet = pix.long(), tet.long()
            else:
                pix, tet, t_in, length = torch_hits(mesh, origin, dirs, *boxes, row0, row1, W)
            o = order_key(pix, t_in) if len(pix) else pix
            pix, tet, t_in, length = pix[o], tet[o], t_in[o], length[o]
            starts = starts_of(pix, n_pixels)
            if backend == "cuda":
                img = _ext.composite_forward(starts, tet.int(), t_in, length, sigma, rgb, normals, offsets, heights,
                                             origin, dirs, row0 * W, background)
            else:
                img = torch_forward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, background)
            bands.append((row0, starts, tet.int() if backend == "cuda" else tet, t_in, length, img))
            out.append(img)
        ctx.save_for_backward(sigma, rgb, normals, offsets, heights)
        ctx.extra = (origin, dirs, W, bands, backend, background)
        STATS["hits"] = int(sum(len(b[2]) for b in bands))
        return torch.cat(out).reshape(H, W, 3)

    @staticmethod
    def backward(ctx, grad_image):
        sigma, rgb, normals, offsets, heights = ctx.saved_tensors
        origin, dirs, W, bands, backend, background = ctx.extra
        geom = any(ctx.needs_input_grad[2:5])
        mesh = {"normals": normals, "offsets": offsets, "heights": heights}
        grad = grad_image.reshape(-1, 3).contiguous()
        grad_sigma, grad_rgb = torch.zeros_like(sigma), torch.zeros_like(rgb)
        grad_geo = [torch.zeros_like(normals), torch.zeros_like(offsets), torch.zeros_like(heights)] if geom else None
        for row0, starts, tet, t_in, length, img in bands:
            g = grad[row0 * W: row0 * W + len(starts) - 1]
            if backend == "cuda":
                empty = sigma.new_empty(0)
                _ext.composite_backward(starts, tet, t_in, length, sigma, rgb, normals, offsets, heights, origin, dirs,
                                        row0 * W, img, g, grad_sigma, grad_rgb,
                                        *(grad_geo if geom else (empty, empty, empty)), geom, background,
                                        PREFIX_MODES[PREFIX])
            else:
                r = torch_backward(mesh, origin, dirs, row0, W, starts, tet, t_in, length, sigma, rgb, img, g, geom)
                grad_sigma += r[0]
                grad_rgb += r[1]
                if geom:
                    for acc, part in zip(grad_geo, r[2]):
                        acc += part
        gn, gb, gh = grad_geo if geom else (None, None, None)
        return grad_sigma, grad_rgb, gn, gb, gh, None, None, None, None, None, None, None


def _check(params: dict, backend: str):
    if backend not in ("cuda", "torch"):
        raise ValueError(f"backend is cuda or torch, not {backend!r}")
    if backend == "cuda" and _ext is None:
        raise RuntimeError("build() and load_extension() first")
    kind = spec.color_kind(params)
    if backend == "cuda" and params["density"].dtype != torch.float32:
        raise ValueError("the CUDA path is float32")
    return kind


def jittered_rays(camera: dict, offsets, dtype, device):
    """tetref.camera_rays with each pixel's ray through (column + 0.5 + dx, row + 0.5 + dy) instead of its centre,
    offsets [H, W, 2] (dx, dy) in [-0.5, 0.5]: training only (BAR.md lever 1). Every score renders the centres."""
    w2c = torch.as_tensor(camera["w2c"], dtype=torch.float64, device=device)
    K = torch.as_tensor(camera["K"], dtype=torch.float64, device=device)
    W, H = int(camera["width"]), int(camera["height"])
    off = torch.as_tensor(offsets, dtype=torch.float64, device=device)
    if off.shape != (H, W, 2) or float(off.abs().max()) > 0.5:
        raise ValueError(f"jitter is [{H}, {W}, 2] in [-0.5, 0.5]")
    c2w = torch.linalg.inv(w2c)
    ii, jj = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=device) + 0.5,
                            torch.arange(W, dtype=torch.float64, device=device) + 0.5, indexing="ij")
    jj, ii = jj + off[..., 0], ii + off[..., 1]
    cam = torch.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], torch.ones_like(jj)], -1).reshape(-1, 3)
    d = cam @ c2w[:3, :3].T
    d = d / d.norm(dim=-1, keepdim=True)
    return c2w[:3, 3].to(dtype), d.to(dtype), w2c, K


def widened(boxes, W: int, H: int):
    """Screen boxes one pixel wider on every side: a ray up to half a pixel off its centre can reach a tet whose
    box holds the neighbouring centre only. The extra candidates fail the plane test, so the image is exact."""
    c0, c1, r0, r1 = boxes
    return (c0 - 1).clamp(min=0), (c1 + 1).clamp(max=W - 1), (r0 - 1).clamp(min=0), (r1 + 1).clamp(max=H - 1)


def _composite(mesh: dict, fixed: dict, params: dict, kind: str, camera: dict, background: float, backend: str):
    """With camera["jitter"] ([H, W, 2] offsets, see jittered_rays) each pixel's ray goes through its offset point."""
    density = params["density"]
    dtype, device = density.dtype, density.device
    W, H = int(camera["width"]), int(camera["height"])
    jitter = camera.get("jitter")
    if jitter is None:
        origin, dirs, w2c, K = tv.camera_rays(camera, dtype, device)
        boxes = tv.screen_boxes(fixed, w2c, K, W, H)
    else:
        origin, dirs, w2c, K = jittered_rays(camera, jitter, dtype, device)
        boxes = widened(tv.screen_boxes(fixed, w2c, K, W, H), W, H)
    sigma = torch.nn.functional.softplus(density)
    rgb = tv.colors(mesh, params["sh"], origin) if kind == "tet" else tv.corner_colors(mesh, params, kind, origin)
    return Composite.apply(sigma.contiguous(), rgb.contiguous(), mesh["normals"].contiguous(),
                           mesh["offsets"].contiguous(), mesh["heights"].contiguous(), origin.contiguous(),
                           dirs.contiguous(), boxes, W, H, float(background), backend)


def render(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND, backend: str = "cuda"):
    """[H, W, 3] as tetref.render on a prepared (fixed) mesh, differentiable in params."""
    kind = _check(params, backend)
    return _composite(mesh, mesh, params, kind, camera, background, backend)


def _face_signs() -> list:
    """For a positively oriented tet (tetmesh.signed_volumes > 0), the sign that turns geomref.planes' raw face
    normal cross(b - a, c - a) (face i opposite vertex i, a, b, c the others in index order) outward: fixed per i."""
    p = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    signs = []
    for i in range(4):
        a, b, c = (p[j] for j in range(4) if j != i)
        n = torch.linalg.cross(b - a, c - a)
        signs.append(-1.0 if float(((p[i] - a) * n).sum()) > 0 else 1.0)
    return signs


FACE_SIGNS = _face_signs()


def oriented_planes(vertices, tets) -> dict:
    """geomref.planes with each face's orientation from its index (the tets positively oriented, as every mesh here
    stores them), not from the sign of the opposite vertex's offset: identical for any tet float32 resolves, and
    right for a flat one (moving.py "orient": "index"; MOVING.md)."""
    t = torch.as_tensor(tets, dtype=torch.long, device=vertices.device)
    p = vertices[t]
    normals, offsets = [], []
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        n = torch.linalg.cross(b - a, c - a) * FACE_SIGNS[i]
        n = n / n.norm(dim=-1, keepdim=True)
        normals.append(n)
        offsets.append((n * a).sum(-1))
    normals, offsets = torch.stack(normals, 1), torch.stack(offsets, 1)
    heights = offsets - (normals * p).sum(-1)
    return {"vertices": vertices, "tets": t, "normals": normals, "offsets": offsets, "centroids": p.mean(1),
            "heights": heights}


def render_geom(vertices, tets, params: dict, camera: dict, background: float = spec.BACKGROUND,
                backend: str = "cuda", orient: str = "sign"):
    """[H, W, 3] as geomref.render: differentiable in params and in vertices [V, 3] (the planes, heights and
    centroids are computed from them under autograd; the hits, entries and exits are chosen without gradient)."""
    import geomref
    kind = _check(params, backend)
    if orient not in ("sign", "index"):
        raise ValueError("orient is sign or index")
    planes = geomref.planes if orient == "sign" else oriented_planes
    mesh = planes(vertices.to(params["density"].dtype), tets)
    fixed = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in mesh.items()}
    return _composite(mesh, fixed, params, kind, camera, background, backend)



# --- per-vertex density (decision 21; vdensity.py): the same kernels, fed per-hit optical depths ----------------

def _vertex_band(normals, offsets, heights, tets, vlog, origin, dirs, pix_global, tet, t_in, length):
    """Each hit's barycentrics at entry and exit (tetref.plane_barycentrics from the planes), the corner vertices'
    indices, the clamped end log densities and tau (float64): (lam_in, lam_out, corners, a, b, tau)."""
    import vdensity
    n = normals[tet]
    nd = (n * dirs[pix_global][:, None, :]).sum(-1)
    room = offsets[tet] - (n * origin).sum(-1)
    lam_in, lam_out = tv.plane_barycentrics({"heights": heights}, tet, t_in, length, nd, room)
    corners = tets[tet]
    v = vlog.clamp(-vdensity.LOG_MAX, vdensity.LOG_MAX)[corners].double()
    a = (lam_in.double() * v).sum(1)
    b = (lam_out.double() * v).sum(1)
    return lam_in, lam_out, corners, a, b, vdensity.segment_tau(length, a, b)


def _dtau(length, a, b):
    """(dtau/da, dtau/db) of tau = L exp(a) phi(b - a): L e^a (phi - phi') and L e^a phi', phi' = (e^x (x - 1) + 1)
    / x^2 (1/2 + x/3 + x^2/8 under vdensity.PHI_SERIES)."""
    import vdensity
    x = b - a
    small = x.abs() < vdensity.PHI_SERIES
    safe = torch.where(small, torch.ones_like(x), x)
    dphi = torch.where(small, 0.5 + x / 3 + x * x / 8, (torch.exp(safe) * (safe - 1) + 1) / (safe * safe))
    scale = length.double() * torch.exp(a)
    return scale * (vdensity.phi(x) - dphi), scale * dphi


class VertexComposite(torch.autograd.Function):
    """The image from the vertex log densities [V] and the tet colours [T, 3] on fixed planes: Composite's bands, hits
    and order, with each hit's tau from the vertex field (vdensity's definition) handed to the same kernels (CUDA or
    torch) as a per-hit "sigma" over unit lengths and per-hit colours, so the kernel's dL/dsigma is dL/dtau per hit
    and its colour gradient is per hit. The backward recomputes the barycentrics and tau (nothing per hit is kept
    beyond Composite's tet, entry and length), and carries dL/dtau to the vertices through dtau/dl_in, dtau/dl_out and
    the barycentrics; a vertex past the clamp has no gradient. With corner colours [T, 4, 3] (per-vertex colour,
    decision 23) each hit's colour is its segment's effective colour (_effective_colour) under colour_term
    (vdensity.COLOUR_TERMS), and the backward goes through _vertex_colour_backward."""

    @staticmethod
    def forward(ctx, vlog, rgb, normals, offsets, heights, tets, origin, dirs, boxes, W, H, background, backend,
                colour_term="exact"):
        mesh = {"normals": normals, "offsets": offsets, "heights": heights}
        bands, out = [], []
        for row0 in range(0, H, BAND_ROWS):
            row1 = min(row0 + BAND_ROWS, H)
            n_pixels = (row1 - row0) * W
            if backend == "cuda":
                x0, width, y0, count = band_boxes(*boxes, row0, row1)
                cand = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
                pix, tet, t_in, length = _ext.find_hits(normals, offsets, origin, dirs, x0, width, y0, cand, row0, W)
                pix, tet = pix.long(), tet.long()
            else:
                pix, tet, t_in, length = torch_hits(mesh, origin, dirs, *boxes, row0, row1, W)
            o = order_key(pix, t_in) if len(pix) else pix
            pix, tet, t_in, length = pix[o], tet[o], t_in[o], length[o]
            starts = starts_of(pix, n_pixels)
            if rgb.dim() == 2:
                lam_in, lam_out, _, a, b, tau = _vertex_band(normals, offsets, heights, tets, vlog, origin, dirs,
                                                             pix + row0 * W, tet, t_in, length)
                rgb_hit = rgb[tet]
            else:
                tau, rgb_hit = _colour_hits(rgb, normals, offsets, heights, tets, vlog, origin, dirs, pix + row0 * W,
                                            tet, t_in, length, colour_term)
            img = _vertex_forward(backend, mesh, origin, dirs, row0, W, starts, t_in, tau.to(rgb.dtype),
                                  rgb_hit.contiguous(), background)
            bands.append((row0, starts, tet, t_in, length, img))
            out.append(img)
        ctx.save_for_backward(vlog, rgb, normals, offsets, heights, tets)
        ctx.extra = (origin, dirs, W, bands, backend, background, colour_term)
        STATS["hits"] = int(sum(len(b[2]) for b in bands))
        return torch.cat(out).reshape(H, W, 3)

    @staticmethod
    def backward(ctx, grad_image):
        import vdensity
        vlog, rgb, normals, offsets, heights, tets = ctx.saved_tensors
        origin, dirs, W, bands, backend, background, _ = ctx.extra
        mesh = {"normals": normals, "offsets": offsets, "heights": heights}
        grad = grad_image.reshape(-1, 3).contiguous()
        if rgb.dim() == 3:
            return _vertex_colour_backward(ctx, vlog, rgb, normals, offsets, heights, tets, grad_image)
        grad_v = torch.zeros(len(vlog), dtype=torch.float64, device=vlog.device)
        grad_rgb = torch.zeros_like(rgb)
        for row0, starts, tet, t_in, length, img in bands:
            g = grad[row0 * W: row0 * W + len(starts) - 1].contiguous()
            lam_in, lam_out, corners, a, b, tau = _vertex_band(normals, offsets, heights, tets, vlog, origin, dirs,
                                                               _pixels(starts) + row0 * W, tet, t_in, length)
            g_tau, g_rgb = _vertex_backward(backend, mesh, origin, dirs, row0, W, starts, t_in, tau.to(rgb.dtype),
                                            rgb[tet].contiguous(), img, g, background)
            grad_rgb.index_add_(0, tet, g_rgb)
            da, db = _dtau(length, a, b)
            # segment_tau clamps the end values again (a no-op but for rounding at a clamped vertex): as autograd does,
            # no gradient through an end value outside the range
            ga = torch.where(a.abs() <= vdensity.LOG_MAX, g_tau.double() * da, torch.zeros_like(da))
            gb = torch.where(b.abs() <= vdensity.LOG_MAX, g_tau.double() * db, torch.zeros_like(db))
            w = lam_in.double() * ga[:, None] + lam_out.double() * gb[:, None]  # [M, 4]
            grad_v.index_add_(0, corners.reshape(-1), w.reshape(-1))
        inside = vlog.abs() <= vdensity.LOG_MAX
        grad_v = torch.where(inside, grad_v, torch.zeros_like(grad_v)).to(vlog.dtype)
        return grad_v, grad_rgb, None, None, None, None, None, None, None, None, None, None, None, None


def _effective_colour(corner_rgb, tet, lam_in, lam_out, length, a, b, colour_term="exact"):
    """(tau float64, the colour each hit hands the kernels [M, 3]) for per-vertex colour (decision 23): the segment's
    contribution T [c_in (A - B) + c_out B] is T A c_eff with c_eff = c_in + (c_out - c_in) B / A, so the
    tet-colour kernels composite it unchanged (vdensity.segment_colour_b's B under colour_term; tau is its X,
    segment_tau's arithmetic). "mid" is B / A = 1/2 outright."""
    import vdensity
    if colour_term == "mid":
        X = vdensity.segment_tau(length, a, b)
        ratio = torch.full_like(X, 0.5).to(corner_rgb.dtype)
    else:
        X, B = vdensity.segment_colour_b(length, a, b, colour_term)
        ratio = vdensity.colour_ratio(X, B).to(corner_rgb.dtype)
    corners = corner_rgb[tet]  # [M, 4, 3]
    c_in = (unit_sum(lam_in).to(corner_rgb.dtype)[:, :, None] * corners).sum(1)
    c_out = (unit_sum(lam_out).to(corner_rgb.dtype)[:, :, None] * corners).sum(1)
    return X, c_in + (c_out - c_in) * ratio[:, None]


def hit_chunks(M: int) -> list:
    """[(h0, h1)] covering M hits in HIT_CHUNK pieces; one empty piece for none."""
    return [(h, min(h + HIT_CHUNK, M)) for h in range(0, M, HIT_CHUNK)] or [(0, 0)]


def _colour_hits(corner_rgb, normals, offsets, heights, tets, vlog, origin, dirs, pix_global, tet, t_in, length,
                 colour_term):
    """(tau float64 [M], c_eff [M, 3]) of a band's hits, as _vertex_band then _effective_colour on the whole band,
    HIT_CHUNK hits at a time (each hit's values are its own: bit for bit the whole band's)."""
    taus, colours = [], []
    for h0, h1 in hit_chunks(len(tet)):
        lam_in, lam_out, _, a, b, _ = _vertex_band(normals, offsets, heights, tets, vlog, origin, dirs,
                                                   pix_global[h0:h1], tet[h0:h1], t_in[h0:h1], length[h0:h1])
        X, c = _effective_colour(corner_rgb, tet[h0:h1], lam_in, lam_out, length[h0:h1], a, b, colour_term)
        taus.append(X)
        colours.append(c)
    if len(taus) == 1:
        return taus[0], colours[0]
    return torch.cat(taus), torch.cat(colours)


def unit_sum(lam):
    """Barycentrics [M, 4] scaled to sum to 1: float32 plane barycentrics of thin tets miss it by about 1e-4 on the
    6M meshes (calib_vcolour's constant check, 2026-11-26), which a colour sum c . lam turns into a colour error. The
    vertex field's end logs keep the plain barycentrics (vden's arithmetic, as vdensity's). vdensity.colour_weights:
    lam / sum(lam) bit for bit, but on a row that is not a barycentric (a sliver's, whose sum can be 0)."""
    import vdensity
    return vdensity.colour_weights(lam)


def _vertex_colour_backward(ctx, vlog, corner_rgb, normals, offsets, heights, tets, grad_image):
    """VertexComposite's backward for corner colours [T, 4, 3]: per band, the kernels' dL/dtau and dL/dc_eff per hit,
    carried to the vertex logs and the corner colours by autograd through the band's small per-hit graph (the
    barycentrics, the end values, segment_b and c_eff; vdensity's Functions keep it lean). A band over HIT_CHUNK
    hits takes the kernels' inputs from _colour_hits (no graph) and then builds and back-propagates the graph a chunk
    at a time; a band within it builds its graph once, as before chunking."""
    import vdensity
    origin, dirs, W, bands, backend, background, colour_term = ctx.extra
    mesh = {"normals": normals, "offsets": offsets, "heights": heights}
    grad = grad_image.reshape(-1, 3).contiguous()
    vl = vlog.detach().requires_grad_(True)
    cr = corner_rgb.detach().requires_grad_(True)

    def graph(pix_global, tet, t_in, length):
        with torch.no_grad():
            lam_in, lam_out, corners, *_ = _vertex_band(normals, offsets, heights, tets, vlog, origin, dirs,
                                                        pix_global, tet, t_in, length)
        with torch.enable_grad():
            v = vl.clamp(-vdensity.LOG_MAX, vdensity.LOG_MAX)[corners].double()
            a = (lam_in.double() * v).sum(1)
            b = (lam_out.double() * v).sum(1)
            return _effective_colour(cr, tet, lam_in, lam_out, length, a, b, colour_term)

    for row0, starts, tet, t_in, length, img in bands:
        g = grad[row0 * W: row0 * W + len(starts) - 1].contiguous()
        pix_global = _pixels(starts) + row0 * W
        chunks = hit_chunks(len(tet))
        if len(chunks) == 1:
            tau, c_eff = graph(pix_global, tet, t_in, length)
            g_tau, g_c = _vertex_backward(backend, mesh, origin, dirs, row0, W, starts, t_in,
                                          tau.detach().to(corner_rgb.dtype), c_eff.detach().contiguous(), img, g,
                                          background)
            torch.autograd.backward([tau, c_eff], [g_tau.double(), g_c])
            continue
        with torch.no_grad():
            tau, c_eff = _colour_hits(corner_rgb, normals, offsets, heights, tets, vlog, origin, dirs, pix_global, tet,
                                      t_in, length, colour_term)
        g_tau, g_c = _vertex_backward(backend, mesh, origin, dirs, row0, W, starts, t_in, tau.to(corner_rgb.dtype),
                                      c_eff.contiguous(), img, g, background)
        del tau, c_eff
        for h0, h1 in chunks:
            tau, c_eff = graph(pix_global[h0:h1], tet[h0:h1], t_in[h0:h1], length[h0:h1])
            torch.autograd.backward([tau, c_eff], [g_tau[h0:h1].double(), g_c[h0:h1]])
            del tau, c_eff
    grad_v = vl.grad if vl.grad is not None else torch.zeros_like(vlog)
    grad_c = cr.grad if cr.grad is not None else torch.zeros_like(corner_rgb)
    return grad_v, grad_c, None, None, None, None, None, None, None, None, None, None, None, None


def _pixels(starts):
    counts = starts[1:] - starts[:-1]
    return torch.repeat_interleave(torch.arange(len(counts), device=starts.device), counts)


def _vertex_forward(backend, mesh, origin, dirs, row0, W, starts, t_in, tau, rgb_hit, background):
    """A band's image from per-hit tau and colours: the kernels with tet k = hit k, sigma = tau and unit lengths."""
    M = len(tau)
    idx = torch.arange(M, device=tau.device)
    ones = torch.ones_like(tau)
    if backend == "cuda":
        return _ext.composite_forward(starts, idx.int(), t_in, ones, tau.contiguous(), rgb_hit, mesh["normals"],
                                      mesh["offsets"], mesh["heights"], origin, dirs, row0 * W, background)
    return torch_forward(mesh, origin, dirs, row0, W, starts, idx, t_in, ones, tau, rgb_hit, background)


def _vertex_backward(backend, mesh, origin, dirs, row0, W, starts, t_in, tau, rgb_hit, img, g, background):
    """(dL/dtau [M], dL/dcolour [M, 3]) per hit, from the same kernels."""
    M = len(tau)
    idx = torch.arange(M, device=tau.device)
    ones = torch.ones_like(tau)
    if backend == "cuda":
        g_tau, g_rgb = torch.zeros_like(tau), torch.zeros_like(rgb_hit)
        empty = tau.new_empty(0)
        _ext.composite_backward(starts, idx.int(), t_in, ones, tau.contiguous(), rgb_hit, mesh["normals"],
                                mesh["offsets"], mesh["heights"], origin, dirs, row0 * W, img, g, g_tau, g_rgb,
                                empty, empty, empty, False, background, PREFIX_MODES[PREFIX])
        return g_tau, g_rgb
    g_tau, g_rgb = torch_backward(mesh, origin, dirs, row0, W, starts, idx, t_in, ones, tau, rgb_hit, img, g, False)
    return g_tau, g_rgb


def render_vertex(mesh: dict, params: dict, camera: dict, background: float = spec.BACKGROUND,
                  backend: str = "cuda", colour_term: str = "exact"):
    """[H, W, 3] of a per-vertex density model (vdensity.KEY [V] and "sh" [T, 4, 3], or per-vertex colour
    "vertex_sh" [V, 4, 3]) on a prepared mesh, differentiable in both; camera["jitter"] as render()'s. colour_term
    is per-vertex colour's (vdensity.render's argument)."""
    import vdensity
    if backend not in ("cuda", "torch"):
        raise ValueError(f"backend is cuda or torch, not {backend!r}")
    if backend == "cuda" and _ext is None:
        raise RuntimeError("build() and load_extension() first")
    kind = spec.color_kind(params)
    if vdensity.layout(params) != "vertex" or kind not in vdensity.COLORS:
        raise ValueError(f"render_vertex takes {vdensity.KEY} and the colour layout sh or vertex_sh")
    if colour_term not in vdensity.COLOUR_TERMS:
        raise ValueError(f"colour_term is one of {vdensity.COLOUR_TERMS}, not {colour_term!r}")
    if colour_term != "exact" and kind != "vertex":
        raise ValueError("a cheap colour term is per-vertex colour's")
    vlog, sh = params[vdensity.KEY], params[spec.COLOR_KEYS[kind]]
    if backend == "cuda" and (vlog.dtype != torch.float32 or sh.dtype != torch.float32):
        raise ValueError("the CUDA path is float32")
    dtype, device = sh.dtype, sh.device
    W, H = int(camera["width"]), int(camera["height"])
    jitter = camera.get("jitter")
    if jitter is None:
        origin, dirs, w2c, K = tv.camera_rays(camera, dtype, device)
        boxes = tv.screen_boxes(mesh, w2c, K, W, H)
    else:
        origin, dirs, w2c, K = jittered_rays(camera, jitter, dtype, device)
        boxes = widened(tv.screen_boxes(mesh, w2c, K, W, H), W, H)
    rgb = tv.colors(mesh, sh, origin) if kind == "tet" else tv.corner_colors(mesh, params, "vertex", origin)
    return VertexComposite.apply(vlog, rgb.contiguous(), mesh["normals"].contiguous(), mesh["offsets"].contiguous(),
                                 mesh["heights"].contiguous(), mesh["tets"], origin.contiguous(), dirs.contiguous(),
                                 boxes, W, H, float(background), backend, colour_term)

def prebuild_main(argv) -> int:
    """trainer.py --prebuild BUILD_DIR [--arch LIST]: build() into BUILD_DIR, for fits elsewhere (study.py
    --build-dir, fit.py --build-dir) that load it without compiling."""
    import argparse
    ap = argparse.ArgumentParser(prog="trainer.py --prebuild")
    ap.add_argument("build_dir")
    ap.add_argument("--arch")
    args = ap.parse_args(argv)
    try:
        record = build(args.build_dir, arch=args.arch)
    except (RuntimeError, ValueError) as e:
        print(f"trainer: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"arch": record["env"]["TORCH_CUDA_ARCH_LIST"], "seconds": record["seconds"],
                      "sources": record["sources"]}))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        sys.exit(build_child(sys.argv[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "--prebuild":
        sys.exit(prebuild_main(sys.argv[2:]))
    print("trainer: trainer.py --prebuild BUILD_DIR [--arch LIST], or as build()'s child: trainer.py --build EXT_DIR",
          file=sys.stderr)
    sys.exit(2)
