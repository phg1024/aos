"""Phase 1 sizing on the card: how the reference fit's time and quality grow with the tet count and
the iteration count, on lego, before the freeze picks them.

    <tet env>/bin/python -I sizing.py --scene-dir DIR --out DIR --plan smoke|grid-1|grid-2|hull-a|hull-b|color-a|equal-tet|equal-corner
        [--seconds 3300]

For each mesh of the plan (a uniform one by its point count, about 6.5 tets a point, or a hull one by
its points and placement):
1. the mesh, tetmesh.build_for_scene or hull.build (the scene's own seed; one carving a job), timed;
2. one reference fit, `python -I tetloop.py`, in a child process at the plan's largest iteration
   count, timed by this process, with memcap.Watch polling NVML for the child's peak (limit 8000
   MiB). The recipe has no learning-rate schedule, so a fit of N iterations is the first N
   iterations of a longer one (same seed, same view order): its checkpoints are the shorter fits.
   The child runs with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (ALLOC_CONF).
   A shorter fit's wall time is derived (the whole fit's, less the loop seconds not spent) and
   marked derived;
3. train and test PSNR and SSIM at each iteration level, with the reference renderer;
4. the render time per frame over test poses, one at a time, each synchronized, and the chapter's
   figure: test view FIGURE_VIEW (r_0) at the last level, ground truth | render | error, as
   view-<mesh>-r_0.png (visuals.py's strip), with its PSNR.
Before the fits, a plan with alloc_ab runs two short fits at one size, PyTorch's default allocator
against ALLOC_CONF, for the NVML peak, PyTorch's reserved peak and the step time.
Then, at the plan's profile size, on the fitted model:
5. a profile of one training step by stage: rays, candidates, segments, sort and composite (render's
   own profile, which synchronizes between stages), the loss, the backward and Adam; with the frame's
   candidate pairs and hit segments, and PyTorch's allocated and reserved peaks (for bytes per segment);
6. the variants of the reference (sort two or key, scan float64 or float32): forward and backward
   time, and the largest image difference from the current reference;
7. the chunk_rows sweep: forward and backward time and PyTorch's peak, each value in turn.
Everything goes to OUT/sizing.json after each step, so a job cut short keeps what it measured. A
step that would start after --seconds is skipped and marked so. CUDA_VISIBLE_DEVICES is Ray's card,
by UUID; it is read, never set. All fits run before this process touches the card.
Exit status: 0 measured (cells may be skipped for time), 1 a fit or a measurement failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "reference"))

# This process's own allocator too (its profile and sweeps), set before PyTorch is imported.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np  # noqa: E402

import hull  # noqa: E402
import memcap  # noqa: E402
import tetloop  # noqa: E402
assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == tetloop.ALLOC_CONF
import tetmesh  # noqa: E402

SCENE = "lego"
LIMIT_MIB = 8000
# The fit's allocator, tetloop's: s1 held 7.1 GB on the card for 2.8 GB allocated with the default pool.
ALLOC_CONF = tetloop.ALLOC_CONF
VARIANTS = [("two", "float64"), ("key", "float64"), ("two", "float32"), ("key", "float32")]
# The chapter's figure: this test view of every mesh at its last level, the same in uniform and hull runs.
FIGURE_VIEW = "r_0"
# Retuned after smoke (s1: 0.32 s an iteration at 20k points, 134k tets, so 3000 iterations take
# about 16 minutes, the freeze's target). The grid brackets it: 10k to 40k points, each to 3000
# iterations, two sizes a job. Candidate pairs grow about as the cube root of the tet count: about
# 0.25, 0.32, 0.37 and 0.40 s an iteration expected at 10k, 20k, 30k and 40k. Train PSNR on the first
# train_views views at each level, test PSNR on all 200. alloc_ab: before the fits, two short fits at
# that size, the default allocator against ALLOC_CONF, for NVML peak and step time.
PLANS = {
    "smoke": {"points": [20_000], "iterations": 100, "levels": [100], "profile_points": 20_000,
              "chunk_rows": [32, 64, 128], "render_views": 8, "profile_views": 3, "train_views": None,
              "alloc_ab": None},
    "grid-1": {"points": [10_000, 20_000], "iterations": 3000, "levels": [500, 1000, 2000, 3000],
               "profile_points": 20_000, "chunk_rows": [32, 64, 128], "render_views": 24, "profile_views": 5,
               "train_views": 25, "alloc_ab": {"points": 20_000, "iterations": 100}},
    "grid-2": {"points": [30_000, 40_000], "iterations": 3000, "levels": [500, 1000, 2000, 3000],
               "profile_points": 40_000, "chunk_rows": [32, 64, 128], "render_views": 24, "profile_views": 5,
               "train_views": 25, "alloc_ab": None},
    # Hull meshes (hull.py), after g1 and capacity.py: at 20k points the hull mesh had 12 times the
    # uniform mesh's tets in the hull, 2.3 times finer, and 25 percent fewer hit segments a frame. g1's
    # curves gained little after 1000 iterations, so 1500. hull-a: the default placement at three
    # sizes; hull-b: the placements at one size (shell 0.8 again, so the job compares on its own).
    "hull-a": {"meshes": [{"name": f"shell-0.8-{k}k", "points": k * 1000, "builder": "hull",
                           "placement": {"mode": "shell", "inside": 0.8}} for k in (50, 100, 200)],
               "iterations": 1500, "levels": [500, 1000, 1500], "profile_mesh": "shell-0.8-100k",
               "chunk_rows": [32, 64], "render_views": 24, "profile_views": 5, "train_views": 25,
               "alloc_ab": None, "variants": False},
    "hull-b": {"meshes": [{"name": f"{mode}-{inside}-50k", "points": 50_000, "builder": "hull",
                           "placement": {"mode": mode, "inside": inside}}
                          for mode, inside in (("shell", 0.8), ("fill", 0.8), ("shell", 0.9))],
               "iterations": 1500, "levels": [500, 1000, 1500], "profile_mesh": None, "chunk_rows": [],
               "render_views": 24, "profile_views": 5, "train_views": 25, "alloc_ab": None, "variants": False},
    # The linear color layouts on h2's winning mesh, shell 0.9 at 50k points, 1500 iterations: per tet
    # corner and per mesh vertex, barycentrically interpolated. The control, one color per tet, is h2's
    # shell-0.9-50k (24.571 dB test, 0.275 s an iteration): the same mesh, recipe and seed, and h1 and h2
    # reproduced each other to 2e-5 dB. The profile and chunk sweep on the per-vertex fit, for its memory.
    "color-a": {"meshes": [{"name": f"shell-0.9-50k-{color}", "points": 50_000, "builder": "hull",
                            "placement": {"mode": "shell", "inside": 0.9}, "color": color}
                           for color in ("corner", "vertex")],
                "iterations": 1500, "levels": [500, 1000, 1500], "profile_mesh": "shell-0.9-50k-vertex",
                "chunk_rows": [32, 64], "render_views": 24, "profile_views": 5, "train_views": 25,
                "alloc_ab": None, "variants": False},
    # Equal time, about 15 minutes of fit on lego, shell 0.9 (hull.PLACEMENT), levels every 500 so that
    # near-equal-time cells can be read off the curves. Sized by the speed model, 0.091 s + 1.055e-8 s a hit
    # segment (tet) or about 1.9e-8 (corner with plane barycentrics; c1 measured 2.15e-8 before), with
    # hits 17.5M at 50k points growing as the cube root of the points: tet 200k 0.38 s an iteration, 400k
    # 0.46; corner 80k about 0.48, 100k about 0.51. The corner job profiles its 100k fit, for its step and
    # memory with plane barycentrics.
    "equal-tet": {"meshes": [{"name": "shell-0.9-200k-tet", "points": 200_000, "builder": "hull",
                              "placement": {"mode": "shell", "inside": 0.9}, "color": "tet",
                              "iterations": 2500, "levels": [500, 1000, 1500, 2000, 2500]},
                             {"name": "shell-0.9-400k-tet", "points": 400_000, "builder": "hull",
                              "placement": {"mode": "shell", "inside": 0.9}, "color": "tet",
                              "iterations": 2000, "levels": [500, 1000, 1500, 2000]}],
                  "profile_mesh": None, "chunk_rows": [], "render_views": 24, "profile_views": 5, "train_views": 25,
                  "alloc_ab": None, "variants": False},
    "equal-corner": {"meshes": [{"name": f"shell-0.9-{k}k-corner", "points": k * 1000, "builder": "hull",
                                 "placement": {"mode": "shell", "inside": 0.9}, "color": "corner",
                                 "iterations": 2000, "levels": [500, 1000, 1500, 2000]} for k in (80, 100)],
                     "profile_mesh": "shell-0.9-100k-corner", "chunk_rows": [32, 64], "render_views": 24,
                     "profile_views": 5, "train_views": 25, "alloc_ab": None, "variants": False},
}


def mesh_specs(plan: dict) -> list:
    """The plan's meshes, by name; a plan of point counts means uniform meshes named by their count."""
    if "meshes" in plan:
        return plan["meshes"]
    return [{"name": str(p), "points": p, "builder": "uniform"} for p in plan["points"]]


def profile_mesh(plan: dict):
    if "profile_mesh" in plan:
        return plan["profile_mesh"]
    return str(plan["profile_points"]) if plan.get("profile_points") else None


def build_mesh(spec: dict, scene_dir: Path, carved: dict) -> tetmesh.TetMesh:
    """One plan mesh; carved caches the scene's hull, so a job carves it once."""
    if spec["builder"] == "uniform":
        return tetmesh.build_for_scene(SCENE, spec["points"])
    if spec["builder"] == "hull":
        if "hull" not in carved:
            carved["hull"] = hull.scene_hull(scene_dir)
        return hull.build(scene_dir, SCENE, spec["points"], spec.get("placement"), hull=carved["hull"])
    raise ValueError(f"builder {spec['builder']!r}")


def schedule(plan: dict, spec: dict | None = None) -> tuple:
    """(iterations, levels) of a mesh's fit: its own, or the plan's."""
    spec = spec or {}
    return spec.get("iterations", plan.get("iterations")), spec.get("levels", plan.get("levels"))


def check_plan(plan: dict, checkpoint_every: int) -> None:
    """For every mesh, every level but the last must be a checkpoint of its fit, and the last its length."""
    for spec in (mesh_specs(plan) if "meshes" in plan or "points" in plan else [None]):
        iterations, levels = schedule(plan, spec)
        if levels != sorted(set(levels)) or levels[-1] != iterations:
            raise ValueError(f"levels {levels} must rise to the iteration count {iterations}")
        for level in levels[:-1]:
            if level % checkpoint_every:
                raise ValueError(f"level {level} is not a checkpoint (every {checkpoint_every})")


def derived_wall(whole_wall: float, loop_seconds: float, iterations: int, level: int) -> float:
    """The wall time of a fit of `level` iterations, from the whole fit of `iterations`."""
    return whole_wall - loop_seconds * (1.0 - level / iterations)


def median_ms(times: list) -> float:
    return 1e3 * float(np.median(times)) if times else float("nan")


class Clock:
    def __init__(self, seconds: float):
        self.deadline = time.monotonic() + seconds

    def left(self) -> float:
        return self.deadline - time.monotonic()


def write(out: Path, report: dict) -> None:
    tmp = out / "sizing.json.tmp"
    tmp.write_text(json.dumps(report, indent=1) + "\n")
    os.replace(tmp, out / "sizing.json")


def run_fit(scene_dir: Path, mesh_path: Path, cell: Path, iterations: int, seconds: float,
            alloc_conf: str | None = ALLOC_CONF, color: str = "tet") -> dict:
    """tetloop.py in a child process group, timed here, its NVML peak watched; stopped at seconds.
    alloc_conf is the child's PYTORCH_CUDA_ALLOC_CONF (None: PyTorch's default allocator)."""
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    nvml = memcap.Nvml()
    handle = nvml.card(card)
    cmd = [sys.executable, "-I", str(CODE / "reference" / "tetloop.py"), "--scene-dir", str(scene_dir),
           "--mesh", str(mesh_path), "--out", str(cell), "--iterations", str(iterations), "--device", "cuda",
           "--color", color]
    t0 = time.perf_counter()
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
                             env=child_env(alloc_conf))

    def kill():
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    with memcap.Watch(lambda: nvml.processes(handle), root_pid=child.pid, limit_mib=LIMIT_MIB, on_over=kill) as watch:
        try:
            stdout, stderr = child.communicate(timeout=max(1.0, seconds))
            timed_out = False
        except subprocess.TimeoutExpired:
            kill()
            stdout, stderr = child.communicate()
            timed_out = True
    wall = time.perf_counter() - t0
    result = {"exit": child.returncode, "timed_out": timed_out, "wall_seconds": wall, "nvml": watch.result(),
              "stderr_tail": stderr[-2000:]}
    try:
        result["summary"] = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        result["summary"] = None
    return result


def child_env(alloc_conf: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    if alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    return env


def model_at(cell: Path, level: int, iterations: int) -> Path:
    """The model of a fit of `level` iterations: the fit's own, or one written from its checkpoint."""
    if level == iterations:
        return cell / "model.npz"
    import torch
    state = torch.load(cell / f"checkpoint-{level:06d}.pt", map_location="cpu", weights_only=False)
    color = state["recipe"].get("color", "tet")
    path = cell / f"model-{level:06d}.npz"
    tetloop.save_model(path, {k: v.numpy() for k, v in tetloop.render_params(state["params"], color).items()},
                       {"recipe": dict(state["recipe"], iterations=level), "iterations": level,
                        "mesh_sha256": state["mesh_sha256"], "scene": SCENE, "renderer": "tetref",
                        "from_checkpoint_of": iterations})
    return path


def load_scene(scene_dir: Path, split: str, size: int):
    import blender
    return blender.load_split(scene_dir, split, size)


def gpu_model(mesh_path: Path, model_path: Path):
    import torch
    import tetref
    mesh = tetmesh.load(mesh_path)
    arrays, meta = tetloop.load_model(model_path)
    prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device="cuda"),
                              torch.as_tensor(mesh.tets, dtype=torch.long, device="cuda"), device="cuda")
    params = {k: torch.as_tensor(v, device="cuda") for k, v in arrays.items()}
    return prepared, params, meta


def render_times(prepared, params, split, views: int, warmup: int = 3, **kw) -> list:
    """Seconds per frame over the first `views` poses, one at a time, after warmup frames."""
    import torch
    import tetref
    times = []
    with torch.no_grad():
        for k in range(warmup + views):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tetref.render(prepared, params, tetloop.camera(split, k % len(split.names)), **kw)
            torch.cuda.synchronize()
            if k >= warmup:
                times.append(time.perf_counter() - t0)
    return times


def figure(path: Path, prepared, params, split, view: str = None) -> dict:
    """The fixed figure view at the fit's last level: ground truth | render | error (visuals.py), and its PSNR."""
    import torch
    import quality
    import tetref
    import visuals
    view = view or FIGURE_VIEW
    i = visuals.view_index(split.names, view)
    with torch.no_grad():
        img = tetref.render(prepared, params, tetloop.camera(split, i)).clamp(0.0, 1.0).double().cpu().numpy()
    visuals.write_png(path, visuals.comparison(split.images[i], img))
    return {"view": view, "file": path.name, "psnr": quality.psnr(img, split.images[i].astype(np.float64) / 255.0)}


def train_step_times(prepared, params, train, views: int, warmup: int = 1, **kw) -> dict:
    """Seconds per stage of a training step: render (by stage), loss, backward, Adam."""
    import torch
    import tetref
    trained = {k: v.clone().requires_grad_() for k, v in params.items()}
    opt = torch.optim.Adam(list(trained.values()), lr=1e-3, eps=1e-15)
    images = torch.as_tensor(train.images[:max(views, 1)], device="cuda").float() / 255.0
    stages: dict = {}
    torch.cuda.reset_peak_memory_stats()
    for k in range(warmup + views):
        profile = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = tetref.render(prepared, trained, tetloop.camera(train, k % views),
                            profile=profile, **kw)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gt = images[k % views]
        loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1.0 - tetloop.ssim_torch(img, gt))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        if k < warmup:
            continue
        counts = {k: profile.pop(k) for k in ("candidate_pairs", "hit_segments")}
        for name, v in dict(profile, render=t1 - t0, loss=t2 - t1, backward=t3 - t2, adam=t4 - t3, step=t4 - t0).items():
            stages.setdefault(name, []).append(v)
        for name, v in counts.items():
            stages.setdefault(name, []).append(v)
    out = {name: median_ms(v) for name, v in stages.items() if name not in ("candidate_pairs", "hit_segments")}
    out.update(candidate_pairs=float(np.median(stages["candidate_pairs"])),
               hit_segments=float(np.median(stages["hit_segments"])),
               torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
               torch_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20)
    return out


def run(scene_dir: Path, out: Path, plan_name: str, seconds: float) -> int:
    plan = PLANS[plan_name]
    check_plan(plan, tetloop.RECIPE["checkpoint_every"])
    clock = Clock(seconds)
    out.mkdir(parents=True)
    report = {"plan": plan_name, "settings": plan, "recipe": tetloop.RECIPE, "scene": SCENE, "alloc_conf": ALLOC_CONF,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "cells": [], "skipped": []}
    failed = False
    meshes, specs, carved = {}, {m["name"]: m for m in mesh_specs(plan)}, {}
    for name, spec in specs.items():
        t0 = time.perf_counter()
        mesh = build_mesh(spec, scene_dir, carved)
        path = out / f"mesh-{name}.npz"
        tetmesh.save(mesh, path)
        meshes[name] = path
        if "hull" in carved:
            share = float(hull.lookup(carved["hull"], hull.GRID, mesh.vertices.astype(np.float64)[mesh.tets].mean(1)).mean())
        else:
            share = None
        report.setdefault("meshes", {})[name] = {"tets": mesh.meta["tets"], "build_seconds": time.perf_counter() - t0,
                                                 "tets_in_hull": share,
                                                 "sha256": mesh.meta["sha256"], "builder": spec["builder"],
                                                 "points": spec["points"], "placement": mesh.meta.get("placement"),
                                                 "hull": mesh.meta.get("hull")}
    write(out, report)
    ab = plan["alloc_ab"]
    if ab and clock.left() > 600:
        mesh_path = meshes[str(ab["points"])]
        for name, conf in (("default", None), ("expandable", ALLOC_CONF)):
            run = run_fit(scene_dir, mesh_path, out / f"alloc-{name}", ab["iterations"], clock.left() - 30, conf)
            s_ = run["summary"] or {}
            report.setdefault("alloc_ab", {})[name] = {
                "alloc_conf": conf, "exit": run["exit"], "nvml_peak_mib": run["nvml"]["peak_mib"],
                "seconds_per_iteration": s_.get("seconds_per_iteration"),
                "torch_peak_allocated_mib": s_.get("torch_peak_allocated_mib"),
                "torch_peak_reserved_mib": s_.get("torch_peak_reserved_mib")}
            write(out, report)
    fits = {}
    for name in specs:
        if clock.left() < 60:
            report["skipped"].append(f"fit of mesh {name}: out of time")
            continue
        cell = out / f"fit-{name}"
        fits[name] = fit = run_fit(scene_dir, meshes[name], cell, schedule(plan, specs[name])[0], clock.left() - 30,
                                   color=specs[name].get("color", "tet"))
        report.setdefault("fits", {})[name] = fit
        failed |= fit["exit"] != 0 and not fit["timed_out"]
        write(out, report)
    import tetref
    import torch  # the card, from here on in this process too
    for name, fit in fits.items():
        cell, summary = out / f"fit-{name}", fit["summary"]
        iterations, levels = schedule(plan, specs[name])
        for level in levels:
            entry = {"mesh": name, "points": specs[name]["points"], "builder": specs[name]["builder"],
                     "color": specs[name].get("color", "tet"),
                     "placement": specs[name].get("placement"), "tets": report["meshes"][name]["tets"],
                     "iterations": level}
            have = (cell / "model.npz").exists() if level == iterations else \
                (cell / f"checkpoint-{level:06d}.pt").exists()
            if not have:
                entry["skipped"] = "the fit did not reach this level"
            elif clock.left() < 120:
                entry["skipped"] = "out of time"
            else:
                try:
                    model = model_at(cell, level, iterations)
                    for split in ("train", "test"):
                        ev = tetloop.evaluate(tetref, scene_dir, meshes[name], model, split, "cuda",
                                              plan["train_views"] if split == "train" else None)
                        entry[split] = {"psnr": ev["psnr"], "ssim": ev["ssim"], "views": ev["views"]}
                    if summary:
                        entry["fit_wall_seconds"] = (fit["wall_seconds"] if level == iterations else
                                                     derived_wall(fit["wall_seconds"], summary["loop_seconds"],
                                                                  iterations, level))
                        entry["fit_wall_derived"] = level != iterations
                        entry["seconds_per_iteration"] = summary["seconds_per_iteration"]
                        entry["torch_peak_allocated_mib"] = summary["torch_peak_allocated_mib"]
                        entry["torch_peak_reserved_mib"] = summary.get("torch_peak_reserved_mib")
                    entry["nvml_peak_mib"] = fit["nvml"]["peak_mib"]
                except Exception as e:  # noqa: BLE001 - recorded
                    entry["error"] = f"{type(e).__name__}: {e}"
                    failed = True
            report["cells"].append(entry)
            write(out, report)
        if (cell / "model.npz").exists() and clock.left() > 120:
            test = load_scene(scene_dir, "test", tetloop.RECIPE["size"])
            prepared, params, _ = gpu_model(meshes[name], cell / "model.npz")
            report.setdefault("render_ms_per_frame", {})[name] = median_ms(
                render_times(prepared, params, test, plan["render_views"]))
            report.setdefault("figures", {})[name] = figure(out / f"view-{name}-{FIGURE_VIEW}.png", prepared, params, test)
            del prepared, params
            torch.cuda.empty_cache()
            write(out, report)
    points = profile_mesh(plan)
    model = out / f"fit-{points}" / "model.npz" if points else None
    if points is None:
        pass
    elif not model.exists():
        report["skipped"].append("profile, variants and chunk sweep: no model at the profile size")
    else:
        train = load_scene(scene_dir, "train", tetloop.RECIPE["size"])
        prepared, params, _ = gpu_model(meshes[points], model)
        views = plan["profile_views"]
        if clock.left() > 120:
            stages = train_step_times(prepared, params, train, views)
            mem = {k: stages.pop(k) for k in ("candidate_pairs", "hit_segments", "torch_peak_allocated_mib",
                                              "torch_peak_reserved_mib")}
            report["profile"] = {"points": points, "views": views, "stages_ms": stages, "memory": mem,
                                 "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
            write(out, report)
        with torch.no_grad():
            base = tetref.render(prepared, params, tetloop.camera(train, 0)).cpu().numpy()
        for sort, scan in (VARIANTS if plan.get("variants", True) else []):
            if clock.left() < 120:
                report["skipped"].append(f"variant {sort}/{scan}: out of time")
                continue
            with torch.no_grad():
                img = tetref.render(prepared, params, tetloop.camera(train, 0), sort=sort, scan=scan).cpu().numpy()
            stages = train_step_times(prepared, params, train, views, sort=sort, scan=scan)
            report.setdefault("variants", []).append({"sort": sort, "scan": scan, "step_ms": stages["step"],
                                                      "torch_peak_reserved_mib": stages["torch_peak_reserved_mib"],
                                                      "render_ms": stages["render"], "backward_ms": stages["backward"],
                                                      "max_abs_diff": float(np.abs(img - base).max())})
            write(out, report)
        for rows in plan["chunk_rows"]:
            if clock.left() < 120:
                report["skipped"].append(f"chunk_rows {rows}: out of time")
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            entry = {"chunk_rows": rows}
            try:
                stages = train_step_times(prepared, params, train, views, chunk_rows=rows)
                entry.update(step_ms=stages["step"], render_ms=stages["render"], backward_ms=stages["backward"],
                             hit_segments=stages["hit_segments"],
                             torch_peak_allocated_mib=stages["torch_peak_allocated_mib"],
                             torch_peak_reserved_mib=stages["torch_peak_reserved_mib"])
            except torch.cuda.OutOfMemoryError as e:
                entry["error"] = f"out of memory: {e}"[:300]
            report.setdefault("chunk_sweep", []).append(entry)
            write(out, report)
    report["complete"] = True
    write(out, report)
    print(json.dumps({"cells": report["cells"], "skipped": report["skipped"]}))
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--seconds", type=float, default=3300.0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"sizing: {out} exists", file=sys.stderr)
        return 2
    try:
        return run(Path(args.scene_dir), out, args.plan, args.seconds)
    except Exception as e:  # noqa: BLE001 - reported, then the job fails
        print(f"sizing: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
