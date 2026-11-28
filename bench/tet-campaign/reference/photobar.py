"""Part 2's photo bar, measured once for the freeze: each scene's frozen model scored by the reference renderer on
its 200 test views at 400 x 400, against the photos, as renderqual scores a candidate's. Not a gate check; run by
hand on the node (eval), one card, nothing else on it.

    python3 -I photobar.py --frozen DIR --scene NAME:MESH:MODEL:TESTDIR [--scene ...] [--device cuda] --out OUT.json

Per scene: the mesh and model must be the freeze's (freeze.json "scenes"); gatefit.score runs scorechild.py on a
copy of the model, confined, with the card (tetloop.evaluate with tetref in float32: the mean PSNR and SSIM of
quality.py over the split's views, each image clamped to [0, 1]; the model is the freeze's file, so its recipe is
not compared: frozen_file); the bar (decision 24) is each mean less PSNR_DROP_DB and SSIM_DROP. OUT: {"tool", "bar",
"scenes": {name: {"psnr", "ssim", "views", "psnr_min", "ssim_min", "mesh_sha256", "model_sha256",
"test_sha256"}}, "passed"}; test_sha256 is the split's tree hash (unpack.tree_hash, staged.json's). freezepkg
--part2 accepts OUT by its sha256 and copies "scenes" into freeze.json "photo". Exit status: 0 every scene
scored, 1 one was not (its row says why), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import landlock  # noqa: E402
import refcommon  # noqa: E402

HERE = Path(__file__).resolve().parent
# Decision 24 (the user, 2026-11-26): test-photo quality may drop at most 0.5 dB in mean PSNR and 0.01 in mean SSIM
# from the reference model's own (it replaced decision 13's 5%).
PSNR_DROP_DB = 0.5
SSIM_DROP = 0.01
BAR = {"psnr_db": PSNR_DROP_DB, "ssim": SSIM_DROP}


def test_hash(test_dir: Path) -> str:
    sys.path.insert(0, str(HERE.parent / "phase0" / "data"))
    import unpack
    return unpack.tree_hash(test_dir)[0]


def measure(scenes: list, frozen: Path, device: str = "cuda", python: str = sys.executable, confine=landlock.confine,
            nvml=None, health=None, score=None, workdir: Path | None = None) -> dict:
    """scenes: [(name, mesh, model, test dir)]."""
    import gatefit
    import prepare
    score = score or gatefit.score
    health = health or gatefit.node_healthy
    values = prepare.freeze(frozen)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None
    if nvml is None and device == "cuda":
        import memcap
        nvml = memcap.Nvml()
    out = {"tool": "photobar.py", "bar": BAR, "freeze_sha256": values["sha256"], "scenes": {}, "passed": True}
    for name, mesh, model, test in scenes:
        row = {}
        try:
            why = prepare.frozen_inputs(name, Path(mesh), Path(model), values)
            if why:
                raise ValueError(why)
            row.update(mesh_sha256=values["scenes"][name]["mesh_sha256"],
                       model_sha256=refcommon.file_sha256(Path(model)), test_sha256=test_hash(Path(test)))
            work = Path(tempfile.mkdtemp(prefix=f"photobar-{name}-", dir=workdir))
            try:
                got = score(python, Path(model), Path(mesh), Path(test), "test", None, work, device, gpu, nvml, confine,
                            health, frozen_file=True)
            finally:
                import shutil
                shutil.rmtree(work, ignore_errors=True)
            if got["kind"] != "ok":
                raise ValueError(f"the score child: {got['reason']}")
            s = got["scores"]
            row.update(psnr=s["psnr"], ssim=s["ssim"], views=s["views"], psnr_min=s["psnr"] - PSNR_DROP_DB,
                       ssim_min=s["ssim"] - SSIM_DROP)
        except (OSError, KeyError, ValueError) as e:
            row["error"] = f"{type(e).__name__}: {e}"
            out["passed"] = False
        out["scenes"][name] = row
    return out


def parse_scene(text: str) -> tuple:
    name, mesh, model, test = text.split(":")
    return name, Path(mesh), Path(model), Path(test)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", default=[], type=parse_scene)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if not args.scene or Path(args.out).exists():
        print("photobar: at least one --scene, and --out must not exist", file=sys.stderr)
        return 2
    import fitrun
    fitrun.subreaper()
    report = measure(args.scene, Path(args.frozen), args.device)
    Path(args.out).write_bytes(refcommon.report_bytes(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
