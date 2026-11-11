"""Proves an env on the card: PyTorch sees one sm_75 GPU, its CUDA is 12.8, the build tools are
the env's own (ninja on PATH; conda-forge's CUDA headers in CUDA_INC_PATH and libraries beside
them), and conda's nvcc builds and runs an extension for it. With --gsplat, gsplat's prebuilt extension rasterizes a
Gaussian and its backward runs.

    <env>/bin/python -I toolchain_check.py --gpu-name NAME [--gsplat] [--build-dir DIR]

NAME is part of the card's name with its spaces as underscores (RTX_2080_Ti).
Prints one JSON report. CUDA_VISIBLE_DEVICES is Ray's and is never changed here.
Exit status: 0 every check passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback

WANT_CAPABILITY = (7, 5)
WANT_CUDA = "12.8"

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


def check(report: dict, name: str, fn) -> None:
    try:
        detail = fn()
        report["checks"].append({"name": name, "passed": True, "detail": detail})
    except Exception as e:  # noqa: BLE001 - every failure is recorded, none stops the others
        report["checks"].append({"name": name, "passed": False,
                                 "detail": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]})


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
        inc = os.environ.get("CUDA_INC_PATH", "")
        if not os.path.isfile(os.path.join(inc, "cuda_runtime.h")):
            raise RuntimeError(f"no cuda_runtime.h in CUDA_INC_PATH {inc!r}")
        lib = os.path.join(CUDA_HOME or "", "targets", "x86_64-linux", "lib")
        cudart = glob.glob(os.path.join(lib, "libcudart.so*"))
        if not cudart:
            raise RuntimeError(f"no libcudart.so in {lib}")
        cxx = shutil.which("c++") or ""
        cxx_version = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.split("\n")[0] if cxx else ""
        return {"ninja": shutil.which("ninja"), "cuda_home": CUDA_HOME, "cuda_include": inc, "cudart": sorted(cudart),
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
        from gsplat import csrc  # noqa: F401 - the prebuilt extension, not the JIT fallback
        from gsplat import rasterization
        dev = "cuda"
        means = torch.tensor([[0.0, 0.0, 3.0]], device=dev, requires_grad=True)
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)
        scales = torch.full((1, 3), 0.2, device=dev)
        opacities = torch.tensor([0.9], device=dev)
        colors = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
        viewmats = torch.eye(4, device=dev)[None]
        ks = torch.tensor([[[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]], device=dev)
        img, alpha, _ = rasterization(means, quats, scales, opacities, colors, viewmats, ks, 64, 64,
                                      backgrounds=torch.ones(1, 3, device=dev))
        center = alpha[0, 32, 32, 0].item()
        if not 0.5 < center <= 1.0:
            raise RuntimeError(f"alpha at the center is {center}")
        img.sum().backward()
        if means.grad is None or not torch.isfinite(means.grad).all():
            raise RuntimeError(f"bad gradient: {means.grad}")
        return {"gsplat": gsplat.__version__, "alpha_center": center}

    check(report, "device", device)
    check(report, "wheel", wheel)
    check(report, "matmul", matmul)
    check(report, "build_tools", build_tools)
    check(report, "extension", extension)
    if args.gsplat:
        check(report, "gsplat", gsplat_raster)
    report["passed"] = all(c["passed"] for c in report["checks"])
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
