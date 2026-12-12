"""Proves an env on the card: PyTorch sees one sm_75 GPU, its CUDA is 12.8, the build tools are
the env's own (ninja on PATH; conda-forge's CUDA headers in CUDA_INC_PATH and libraries beside
them), TORCH_CUDA_ARCH_LIST is 7.5, and conda's nvcc builds and runs an extension for it. With
--gsplat, gsplat's prebuilt extension rasterizes a Gaussian with the baseline trainer's own options
(train_blender.raster_options) and its backward gives a finite, non-zero gradient on the mean; and
LPIPS-VGG loads from TORCH_HOME with the network shut (any connection or download is an error) and
scores two small images. Last, the memory: PyTorch's peak, and NVML's view of the card before and
after, the card's whole used figure beside what NVML lists against this process. memcap's limit
counts only the latter: an idle card already shows memory in use.

    <env>/bin/python -I toolchain_check.py --gpu-name NAME [--gsplat] [--build-dir DIR]

NAME is part of the card's name with its spaces as underscores (Campaign_GPU).
Prints one JSON report. CUDA_VISIBLE_DEVICES is Ray's and is never changed here.
Exit status: 0 every check passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import socket
import sys
import tempfile
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "reference"))
sys.path.insert(0, str(CODE / "phase0" / "gsplat"))

WANT_CAPABILITY = (7, 5)
WANT_CUDA = "12.8"
WANT_ARCH_LIST = "7.5"
VGG16_FILE = "vgg16-397923af.pth"
MIB = 1 << 20

KERNEL = r"""
#include <torch/extension.h>
__global__ void square(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * x[i];
}
torch::Tensor squared(torch::Tensor x) {
    auto y = torch::empty_like(x);
    int n = x.numel();
    square<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""


def trace_text(limit: int = 16_000) -> str:
    """The current exception's traceback; when long, its start and its end, never only one."""
    text = traceback.format_exc()
    return text if len(text) <= limit else text[:limit // 2] + "\n[...]\n" + text[-limit // 2:]


def check(report: dict, name: str, fn) -> None:
    try:
        detail = fn()
        report["checks"].append({"name": name, "passed": True, "detail": detail})
    except Exception as e:  # noqa: BLE001 - every failure is recorded, none stops the others
        report["checks"].append({"name": name, "passed": False,
                                 "detail": f"{type(e).__name__}: {e}", "trace": trace_text()})


@contextlib.contextmanager
def network_shut(attempts: list):
    """Any connection, name lookup or torch.hub download inside raises, and is listed in attempts."""
    import torch.hub

    def refuse(what):
        def refused(*args, **kwargs):
            attempts.append(f"{what} {args[1:2] if what == 'connect' else args[:1]}")
            raise OSError(f"network access attempted ({what}) with the network shut")
        return refused

    saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo,
             torch.hub.download_url_to_file)
    socket.socket.connect, socket.socket.connect_ex = refuse("connect"), refuse("connect")
    socket.create_connection, socket.getaddrinfo = refuse("create_connection"), refuse("getaddrinfo")
    torch.hub.download_url_to_file = refuse("download")
    try:
        yield
    finally:
        (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo,
         torch.hub.download_url_to_file) = saved


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def card_view(nvml, card) -> dict:
    """NVML's view of the card: its whole used figure, and what it lists against this process."""
    used, total = nvml.memory(card)
    procs = nvml.processes(card)
    mine = [b for pid, b in procs if pid == os.getpid()]
    return {"card_used_mib": used / MIB, "card_total_mib": total / MIB,
            "this_process_mib": None if not mine or mine[0] is None else mine[0] / MIB,
            "this_process_listed": bool(mine), "other_pids": sorted(pid for pid, _ in procs if pid != os.getpid())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gpu-name", required=True)
    ap.add_argument("--gsplat", action="store_true")
    ap.add_argument("--build-dir")
    args = ap.parse_args(argv)
    import torch

    report = {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "checks": []}

    def device():
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"{torch.cuda.device_count()} devices visible, want 1")
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        if args.gpu_name not in name.replace(" ", "_"):
            raise RuntimeError(f"device is {name}, want {args.gpu_name}")
        if tuple(cap) != WANT_CAPABILITY:
            raise RuntimeError(f"capability {cap}, want {WANT_CAPABILITY}")
        return {"name": name, "capability": list(cap)}

    def wheel():
        arches = torch.cuda.get_arch_list()
        if "sm_75" not in arches:
            raise RuntimeError(f"the wheel lacks sm_75: {arches}")
        if not (torch.version.cuda or "").startswith(WANT_CUDA):
            raise RuntimeError(f"torch CUDA {torch.version.cuda}, want {WANT_CUDA}")
        return {"arch_list": arches}

    def matmul():
        g = torch.Generator().manual_seed(0)
        a, b = torch.rand(256, 256, generator=g), torch.rand(256, 256, generator=g)
        err = (torch.matmul(a.cuda(), b.cuda()).cpu() - a @ b).abs().max().item()
        if err > 1e-3:
            raise RuntimeError(f"GPU matmul differs from CPU by {err}")
        return {"max_abs_error": err}

    def build_tools():
        import glob
        import shutil
        import subprocess

        from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available
        if not is_ninja_available():
            raise RuntimeError("no ninja on PATH: extensions would build one file at a time")
        arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
        if arch_list != WANT_ARCH_LIST:
            raise RuntimeError(f"TORCH_CUDA_ARCH_LIST is {arch_list!r}, want {WANT_ARCH_LIST!r}")
        inc = os.environ.get("CUDA_INC_PATH", "")
        if not os.path.isfile(os.path.join(inc, "cuda_runtime.h")):
            raise RuntimeError(f"no cuda_runtime.h in CUDA_INC_PATH {inc!r}")
        lib = os.path.join(CUDA_HOME or "", "targets", "x86_64-linux", "lib")
        cudart = glob.glob(os.path.join(lib, "libcudart.so*"))
        if not cudart:
            raise RuntimeError(f"no libcudart.so in {lib}")
        cxx = shutil.which("c++") or ""
        cxx_version = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.split("\n")[0] if cxx else ""
        return {"ninja": shutil.which("ninja"), "torch_cuda_arch_list": arch_list, "cuda_home": CUDA_HOME, "cuda_include": inc, "cudart": sorted(cudart),
                "cxx": cxx, "cxx_version": cxx_version}

    def extension():
        from torch.utils.cpp_extension import CUDA_HOME, load_inline
        build = args.build_dir or tempfile.mkdtemp(prefix="toolchain-ext-")
        os.makedirs(build, exist_ok=True)
        mod = load_inline("toolchain_square", cpp_sources="torch::Tensor squared(torch::Tensor x);",
                          cuda_sources=KERNEL, functions=["squared"], build_directory=build,
                          extra_cuda_cflags=["-O2", "-gencode=arch=compute_75,code=sm_75"], verbose=False)
        x = torch.arange(1000, dtype=torch.float32, device="cuda")
        y = mod.squared(x)
        torch.cuda.synchronize()
        if not torch.equal(y.cpu(), x.cpu() ** 2):
            raise RuntimeError("the extension computed wrong squares")
        return {"cuda_home": CUDA_HOME, "build_dir": build}

    def gsplat_raster():
        import gsplat
        from gsplat import csrc  # the prebuilt extension, not the JIT fallback
        from gsplat import rasterization

        import train_blender
        dev = "cuda"
        # A little off the axis, so that no symmetry zeroes the gradient's x and y.
        means = torch.tensor([[0.05, -0.03, 3.0]], device=dev, requires_grad=True)
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)
        scales = torch.full((1, 3), 0.2, device=dev)
        opacities = torch.tensor([0.9], device=dev)
        colors = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
        viewmats = torch.eye(4, device=dev)[None]
        ks = torch.tensor([[[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]], device=dev)
        options = train_blender.raster_options(cameras=1)
        options["backgrounds"] = torch.as_tensor(options["backgrounds"], device=dev)
        img, alpha, _ = rasterization(means, quats, scales, opacities, colors, viewmats, ks, 64, 64, **options)
        torch.cuda.synchronize()
        center = alpha[0, 32, 32, 0].item()
        if not 0.5 < center <= 1.0:
            raise RuntimeError(f"alpha at the center is {center}")
        corner = img[0, 0, 0].tolist()
        if max(abs(v - 1.0) for v in corner) > 1e-4:
            raise RuntimeError(f"the corner is {corner}, not the white background")
        img.sum().backward()
        torch.cuda.synchronize()
        grad = means.grad
        if grad is None or not torch.isfinite(grad).all() or not grad.abs().max().item() > 0:
            raise RuntimeError(f"the gradient on means is {grad}, want finite and non-zero")
        return {"gsplat": gsplat.__version__, "csrc": getattr(csrc, "__file__", ""),
                "options": {k: v for k, v in options.items() if k != "backgrounds"},
                "backgrounds_shape": list(options["backgrounds"].shape), "alpha_center": center,
                "corner": corner, "means_grad": grad[0].tolist()}

    def lpips_offline():
        torch_home = os.environ.get("TORCH_HOME")
        if not torch_home:
            raise RuntimeError("TORCH_HOME is not set")
        weights = Path(torch_home) / "hub" / "checkpoints" / VGG16_FILE
        if not weights.is_file():
            raise RuntimeError(f"no LPIPS backbone at {weights}")
        sha = file_sha256(weights)
        # torchvision names the file after the first 8 hex digits of its sha256.
        if not sha.startswith(VGG16_FILE.split("-")[1].split(".")[0]):
            raise RuntimeError(f"{weights} has sha256 {sha}, not the one its name records")
        attempts = []
        with network_shut(attempts):
            import lpips
            net = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
            g = torch.Generator().manual_seed(0)
            a = torch.rand(1, 3, 64, 64, generator=g)
            b = (a + 0.2 * torch.rand(1, 3, 64, 64, generator=g)).clamp(0.0, 1.0)
            with torch.no_grad():
                same = net(a.cuda(), a.cuda(), normalize=True).item()
                differ = net(a.cuda(), b.cuda(), normalize=True).item()
        if attempts:
            raise RuntimeError(f"network access attempted: {attempts[:5]}")
        if not (abs(same) <= 1e-6 and 1e-3 < differ < 10.0):
            raise RuntimeError(f"LPIPS scores {same} for an image with itself and {differ} for two")
        return {"lpips": getattr(lpips, "__version__", ""), "weights": str(weights), "weights_sha256": sha,
                "same": same, "differ": differ}

    def vram_before():
        import memcap
        nvml = memcap.Nvml()
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        card = nvml.card(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        return nvml, card, card_view(nvml, card)

    def vram(before):
        def run():
            if isinstance(before, Exception):
                raise RuntimeError(f"NVML before the checks: {type(before).__name__}: {before}")
            nvml, card, first = before
            torch.cuda.synchronize()
            after = card_view(nvml, card)
            if after["this_process_mib"] is None:
                raise RuntimeError("NVML lists no memory figure for this process: memcap could not measure a child")
            return {"torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                    "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
                    "nvml_before": first, "nvml_after": after,
                    "card_used_not_this_process_mib": after["card_used_mib"] - after["this_process_mib"],
                    "memcap_counts": "this_process_mib (the child's own processes), never card_used_mib"}
        return run

    check(report, "device", device)
    try:
        before = vram_before()
    except Exception as e:  # noqa: BLE001 - reported by the vram check
        before = e
    check(report, "wheel", wheel)
    check(report, "matmul", matmul)
    check(report, "build_tools", build_tools)
    check(report, "extension", extension)
    if args.gsplat:
        check(report, "gsplat", gsplat_raster)
        check(report, "lpips_offline", lpips_offline)
    check(report, "vram", vram(before))
    report["passed"] = all(c["passed"] for c in report["checks"])
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
