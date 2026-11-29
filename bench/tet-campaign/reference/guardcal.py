"""The data for Part 2's fresh-pose guard (GUARD_DB and GUARD_CAP): honest changed models, measured as the guard
will measure them, beside the photo bar. Not a gate check; run by hand on the node, one card, nothing else on it.

    python3 -I guardcal.py --scene NAME:MESH:MODEL:TESTDIR [--scene ...] [--frozen DIR] [--candidate LABEL=DIR]
        [--levels 0.1,0.25,0.5] [--distill-seconds 600] [--distill-rows N] [--render-rows N] [--seeds 5]
        [--caps 40,50,60] [--views N] [--device cuda] --out OUT.json --table OUT.md

The guard (Part 2 design): per scene, the candidate's mean PSNR against the reference's render over the test
poses, less the same over fresh poses (renderqual's ring, near and frame), must be at most GUARD_DB; each view's
PSNR clamped at GUARD_CAP first, so an exact renderer, whose PSNR against the reference is noise above any
visible error, is not refused for it. The table is what the user picks the guard {db, cap} from (freezepkg).
Each scene's model is in one of artifact.LAYOUTS (decision 25's reference: "vertex", a log density and degree-1 SH
per vertex; or "tet", per tet), and every model made from it below keeps that layout. Per scene, in one directory
deleted after:
1. the mesh and model, the freeze's if --frozen is given (renderqual's check); the test split's cameras and
   photos at 400 x 400 (blender.py); SEEDS fresh-pose draws (renderqual.POSES each, from POSE_SEED, the seed's
   index and the scene's name, so a rerun draws the same poses);
2. the reference's renders of them all (renderchild.py over its pipe, in groups of GROUP_MIB of frames a child: no
   camera in argv; tetref in float32, confined), and of every model below;
   with --render-rows, tetref's renders are made as bands of that many pixel rows (the same rays as those rows of
   the frame) and joined, so the card holds one band's pairs at a time, not tetref's chunk of CHUNK_ROWS rows
   (decision 25's references, millions of tets, go over the card's cap on whole frames); a candidate renders
   whole frames with its own renderer;
3. the models:
   - "reference": the reference model itself (its photo scores give the bar, decision 24's: its mean PSNR less
     PSNR_DROP_DB and its mean SSIM less SSIM_DROP, photobar's offsets);
   - each --candidate (a built package: tet-2 r10, the Part 2 start): its own prepare on the reference model
     and its render, both confined (preparechild, renderchild), as renderqual runs a candidate;
   - "collapse-<p>" for each level: simplify.py with that fraction of the tets removed, the kept vertices (or
     tets) keeping their parameters, rendered by tetref;
   - with --distill-seconds: "collapse-<p>+distill", the same after distillchild.py fitted it for that long to
     the reference's renders of a fresh-pose pool (never photos, as a hidden scene's prepare must; with
     --distill-rows, a band of that many pixel rows a step, distillchild's "rows", so a mesh of millions of tets
     fits under the card's cap), and
     for the largest level two controls fitted to the reference's renders of the test cameras alone:
     "collapse-<p>+ring" from the collapse's own parameters, and "collapse-<p>+ring-scratch" from tetloop's
     initial ones (init_density, init_color grey; per vertex, log(init_density) as hqref's fits start), a model
     made only for the test ring, which the guard must
     refuse; the pair shows how far from a ring-only model the guard still sees;
4. per model: the photo PSNR and SSIM (quality.py, as tetloop.evaluate scores) against the bar; per view the
   PSNR against the reference's render (renderqual.psnr); the test poses' mean and each draw's fresh mean, raw
   and clamped at each of --caps; the gap per draw (test less fresh) and its mean, least and greatest over the
   draws; the fresh means per class; its layout, vertices and bytes (artifact.size), beside the scene's cap
   (artifact.cap of the reference mesh, the freeze's max_bytes); a distillation's own summary and its NVML peak,
   kept on its row when it fails too; the NVML peak of the render it was scored from (render_nvml_peak_mib; the
   scene's for the reference's renders, kept when they fail).
Progress goes to stderr, a line per scene and per model: how it ended (an error's reason) and its card memory,
never a score.
OUT holds every number; TABLE is the same per scene as Markdown, readable on its own. Exit status: 0 every
model measured, 1 written with a model or scene that failed (its row says why), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import artifact  # noqa: E402
import blender  # noqa: E402
import childrun  # noqa: E402
import distillchild  # noqa: E402
import fitrun  # noqa: E402
import landlock  # noqa: E402
import photobar  # noqa: E402
import poses  # noqa: E402
import quality  # noqa: E402
import refcommon  # noqa: E402
import renderqual  # noqa: E402
import simplify  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent
POSE_SEED = 20261119
POOL_SEED = 1000  # the distillation pool's draw, apart from the evaluation's 0 .. SEEDS - 1
POOL = {"ring": 60, "near": 45, "frame": 45}
LEVELS = (0.1, 0.25, 0.5)
CAPS = (40.0, 50.0, 60.0)
SEEDS = 5
DISTILL_SECONDS = 600.0
# Decision 24 (the user, 2026-11-26): a model passes the photo bar with its mean test PSNR at least the reference's
# less 0.5 dB and its mean SSIM at least the reference's less 0.01 (photobar's, which the gate's bar is made with).
PSNR_DROP_DB = photobar.PSNR_DROP_DB
SSIM_DROP = photobar.SSIM_DROP
RENDER_LIMIT = 3600.0
SETUP_MARGIN = 900.0  # the distillation child's imports, both meshes onto the card, and the save
# The render child takes its cameras over its pipe (childrun.frames), never in argv, one of whose strings Linux caps at
# 128 KiB (MAX_ARG_STRLEN; the full run's 300 cameras alone are about 120 KiB, their bands many times that). Pipe mode
# keeps its frames on the card until it saves them, so one child renders at most GROUP_MIB of frames.
GROUP_MIB = 256.0
ARGV_LIMIT = 64 * 1024  # the most any child's argument string may hold here: half the kernel's cap


def groups(cams: list, mib: float | None = None) -> list:
    """cams split in order so each group's float32 frames total at most mib, GROUP_MIB by default (at least one
    camera a group)."""
    mib = GROUP_MIB if mib is None else mib
    out, size = [], 0.0
    for cam in cams:
        frame = int(cam["width"]) * int(cam["height"]) * 3 * 4 / 2 ** 20
        if not out or size + frame > mib:
            out.append([])
            size = 0.0
        out[-1].append(cam)
        size += frame
    return out


@dataclass
class Runner:
    """The confined children, as renderqual runs them: render (renderchild batch), prepare and distill."""
    python: str = sys.executable
    device: str = "cuda"
    confine: object = landlock.confine
    nvml: object = None
    health: object = renderqual.node_healthy
    last_failure: dict | None = None  # the failed render child's own words: its stderr, stdout.txt and error tails

    @property
    def gpu(self):
        return renderqual.gpu_of(self.device)

    def render(self, spec: dict, read: list, out: Path, cams: list) -> tuple:
        """(kind, why, the most card memory NVML saw a child take, in MiB, or None off the card), with out/pose-<k>.npy
        the frames of cams in order: renderchild over its pipe (childrun.frames, bench's route: each camera a line
        on stdin), one child per group (groups), each child's frames moved into out as it ends. A "memlog" child's
        lines are gathered into out/memlog.jsonl, their poses counted across the groups."""
        out.mkdir(parents=True)
        peak, first = None, 0
        for g, group in enumerate(groups(cams)):
            part = out / f"part-{g}"
            part.mkdir()
            run = childrun.frames(self.python, dict(spec, device=self.device, out=str(part)), read, part, group,
                                  self.gpu, self.nvml, self.confine, RENDER_LIMIT, warmup=0)
            seen = (run.get("nvml") or {}).get("peak_mib")
            if seen is not None:
                peak = seen if peak is None else max(peak, seen)
            if (part / "memlog.jsonl").is_file():
                with open(out / "memlog.jsonl", "a") as f:
                    for line in (part / "memlog.jsonl").read_text().splitlines():
                        if line.strip():
                            entry = json.loads(line)
                            f.write(json.dumps({**entry, "pose": first + int(entry["pose"])}) + "\n")
            kind, why = childrun.classify(run, self.health)
            if kind != "ok":
                stdout = part / "stdout.txt"
                self.last_failure = {"stderr_tail": run.get("stderr_tail") or "",
                                     "stdout_tail": stdout.read_bytes()[-2000:].decode("utf-8", "replace")
                                     if stdout.is_file() else "", "child_error": run.get("child_error") or ""}
                tail = (self.last_failure["child_error"] or self.last_failure["stderr_tail"]).strip()
                if tail and tail[-200:] not in why:  # classify keeps no tail on an infrastructure verdict
                    why = f"{why} (child stderr: {tail[-400:]})"
                return kind, why, peak
            for i in range(len(group)):
                if (part / f"pose-{i}.npy").is_file():
                    os.replace(part / f"pose-{i}.npy", out / f"pose-{first + i}.npy")
            shutil.rmtree(part, ignore_errors=True)
            first += len(group)
        return "ok", "", peak

    def prepare(self, build: Path, mesh: Path, model: Path, out: Path) -> tuple:
        out.mkdir(parents=True)
        (out / "artifact").mkdir()
        run = childrun.prepare(self.python, {"build": str(build), "mesh": str(mesh), "params": str(model),
                                             "device": self.device, "out": str(out),
                                             "artifact": str(out / "artifact")},
                               [HERE, build, mesh, model], out, self.gpu, self.nvml, self.confine,
                               childrun.GATE_PREPARE_SECONDS)
        return childrun.classify(run, self.health)

    def distill(self, spec: dict, read: list, out: Path) -> tuple:
        """The spec goes to the child as a file in out (its pool, up to the 200 test cameras, would be about 80 KiB in
        argv)."""
        out.mkdir(parents=True)
        (out / "spec.json").write_text(json.dumps(dict(spec, device=self.device, out=str(out))))
        run = fitrun.run([self.python, "-I", str(HERE / "distillchild.py"), str(out / "spec.json")], read, out,
                         self.gpu, spec["seconds"] + SETUP_MARGIN, self.nvml, self.confine, childrun.ALLOC_CONF)
        kind, why = fitrun.classify(run, self.health)
        # The child's own line, and the card memory NVML saw its processes take (memcap's peak; None off the card).
        return kind, why, {**(fitrun.summary(run) or {}), "nvml_peak_mib": (run.get("nvml") or {}).get("peak_mib")}


def as_json(cam: dict) -> dict:
    return {"w2c": np.asarray(cam["w2c"], np.float64).tolist(), "K": np.asarray(cam["K"], np.float64).tolist(),
            "width": int(cam["width"]), "height": int(cam["height"])}


def log(text: str) -> None:
    """One progress line on stderr: what ran and how it ended, never a score (the photo scores stay in OUT)."""
    print(f"guardcal: {text}", file=sys.stderr, flush=True)


def render_frames(runner, spec: dict, read: list, out: Path, cams: list, rows: int | None = None) -> tuple:
    """runner.render's (kind, why, NVML peak) with the frames of cams in out (pose-<k>.npy). With rows, each camera
    is rendered as bands of that many pixel rows (distillchild.band: the same rays as those rows of its frame), all in
    the one child, and the bands are joined here: the card holds one band's (pixel, tet) pairs at a time instead of
    tetref's CHUNK_ROWS rows', what a mesh of millions of tets needs under the card's cap."""
    if rows is None:
        return runner.render(spec, read, out, cams)
    out.mkdir(parents=True)
    parts = []  # (pose, band camera)
    for k, cam in enumerate(cams):
        H = int(cam["height"])
        parts += [(k, as_json(distillchild.band(cam, r, min(int(rows), H - r)))) for r in range(0, H, int(rows))]
    bands = out / "bands"
    kind, why, peak = runner.render(spec, read, bands, [c for _, c in parts])
    j = 0
    while kind == "ok" and j < len(parts):
        k, got = parts[j][0], []
        while j < len(parts) and parts[j][0] == k:
            a, error = renderqual.image(bands / f"pose-{j}.npy", parts[j][1])
            if error:
                kind, why = "refused", f"band {j} (pose {k}): {error}"
                break
            got.append(a)
            j += 1
        else:
            np.save(out / f"pose-{k}.npy", np.concatenate(got))
    shutil.rmtree(bands, ignore_errors=True)
    return kind, why, peak


def draws(name: str, mesh, seeds: int, counts: dict) -> list:
    """Per seed, [(class, camera)]: the same in every run."""
    out = []
    for s in range(seeds):
        rng = np.random.default_rng([POSE_SEED, s, zlib.crc32(name.encode())])
        out.append([(c, as_json(cam)) for c, cam, _ in poses.draw(rng, mesh.vertices, mesh.tets, counts)["poses"]])
    return out


def capped(values, cap: float) -> float:
    return float(np.mean(np.minimum(values, cap)))


def score(got: Path, ref: Path, photos: np.ndarray, test_cams: list, fresh: list, caps: tuple) -> dict:
    """One model's numbers from its frames (pose-<k>.npy: the test cameras, then each draw's) and the reference's."""
    test_psnr, photo_psnr, photo_ssim = [], [], []
    k = 0

    def pair(cam):
        nonlocal k
        a, error = renderqual.image(got / f"pose-{k}.npy", cam)
        if error:
            raise ValueError(f"pose {k}: {error}")
        b = np.load(ref / f"pose-{k}.npy")
        k += 1
        return a, b

    for i, cam in enumerate(test_cams):
        a, b = pair(cam)
        test_psnr.append(renderqual.psnr(a, b))
        img, gt = np.clip(a.astype(np.float64), 0.0, 1.0), photos[i].astype(np.float64) / 255.0
        photo_psnr.append(quality.psnr(img, gt))
        photo_ssim.append(quality.ssim(img, gt))
    fresh_psnr = []
    for drawn in fresh:
        fresh_psnr.append([(c, renderqual.psnr(*pair(cam))) for c, cam in drawn])
    measures = {"raw": renderqual.PSNR_CAP, **{f"cap{c:g}": c for c in caps}}
    test = {m: capped(test_psnr, c) for m, c in measures.items()}
    fresh_means = {m: [capped([v for _, v in d], c) for d in fresh_psnr] for m, c in measures.items()}
    row = {"photo": {"psnr": float(np.mean(photo_psnr)), "ssim": float(np.mean(photo_ssim)),
                     "psnr_worst": float(np.min(photo_psnr))},
           "test": test,
           "fresh": {m: spread(v) for m, v in fresh_means.items()},
           "gap": {m: spread([test[m] - f for f in v]) for m, v in fresh_means.items()},
           "fresh_classes": {c: float(np.mean([v for d in fresh_psnr for cls, v in d if cls == c]))
                             for c in poses.CLASSES if any(cls == c for d in fresh_psnr for cls, _ in d)}}
    # bench's spot check at the gate: a ring pose's PSNR against the reference, clamped at the cap, at least the
    # gate's worst ring pose clamped likewise less bench.SPOT_MARGIN. Bench draws its own poses, so the margin an
    # honest model needs is the least ring pose of any draw against the worst ring pose of any other.
    ring = [min((v for c, v in d if c == "ring"), default=renderqual.PSNR_CAP) for d in fresh_psnr]
    row["spot"] = {"ring_worst": ring,
                   "margin": {m: min(min(r, c) for r in ring) - max(min(r, c) for r in ring)
                              for m, c in measures.items()}}
    return row


def spread(values: list) -> dict:
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values)),
            "draws": [float(v) for v in values]}


def photo_bar(photo: dict) -> dict:
    """Decision 24's bar from the reference's photo scores."""
    return {"psnr": photo["psnr"] - PSNR_DROP_DB, "ssim": photo["ssim"] - SSIM_DROP}


def scratch_params(layout: str, vertices: int, tets: int) -> dict:
    """tetloop's start in a layout: grey, at init_density (raw through softplus per tet; per vertex its log, as
    hqref's fits start)."""
    recipe = tetloop.RECIPE
    if layout == "tet":
        p = tetloop.initial_params(tets, recipe)
        return {"density": p["density"], "sh": np.concatenate([p["sh0"], p["sh1"]], axis=-2)}
    sh = np.zeros((vertices, 4, 3), np.float32)
    sh[:, 0] = (recipe["init_color"] - 0.5) / tetloop.spec.SH_C0
    return {"vertex_log_density": np.full(vertices, np.log(recipe["init_density"]), np.float32), "vertex_sh": sh}


def sized(layout: str, vertices: int, tets: int) -> dict:
    return {"tets": int(tets), "vertices": int(vertices), "layout": layout,
            "bytes": artifact.size(vertices, tets, layout)}


def calibrate_scene(name: str, mesh_path: Path, model_path: Path, test_dir: Path, work: Path, runner: Runner,
                    builds: dict, levels: tuple, distill_seconds: float, seeds: int, caps: tuple,
                    views: int | None, counts: dict = renderqual.POSES, distill_rows: int | None = None,
                    render_rows: int | None = None) -> dict:
    mesh = tetmesh.load(mesh_path)
    params, meta = tetloop.load_model(model_path)
    if meta.get("mesh_sha256") != mesh.meta["sha256"]:
        raise ValueError("the model was fitted on another mesh (its meta's mesh_sha256)")
    layout = artifact.layout_of(params)
    V, T = len(mesh.vertices), len(mesh.tets)
    simplify.take(params, np.zeros(0, np.int64), np.zeros(0, np.int64), (V, T))  # the model is the mesh's
    split = blender.load_split(test_dir, "test", poses.SIZE)
    n = min(len(split.names), views or len(split.names))
    test_cams = [as_json(tetloop.camera(split, i)) for i in range(n)]
    photos = split.images[:n]
    fresh = draws(name, mesh, seeds, counts)
    cams = test_cams + [cam for d in fresh for _, cam in d]
    scene = {"tets": T, "vertices": V, "layout": layout, "cap": artifact.cap(V, T), "test_views": n,
             "fresh_poses": [len(d) for d in fresh], "models": {}}
    ref = work / "reference"
    log(f"{name}: {T} tets, {V} vertices ({layout}); the reference's {len(cams)} renders")
    kind, why, peak = render_frames(runner, {"renderer": "tetref", "mesh": str(mesh_path), "params": str(model_path),
                                             "dtype": "float32"}, [HERE, mesh_path, model_path], ref, cams,
                                    render_rows)
    scene["render_nvml_peak_mib"] = peak
    if kind != "ok":
        return {**scene, "error": f"the reference's renders: {why}"}

    def put(label: str, row: dict) -> None:
        scene["models"][label] = row
        fit, notes = row.get("distill") or {}, []
        if fit:
            notes.append(f"distill peak {fit.get('nvml_peak_mib')} MiB, {fit.get('steps')} steps")
        if "render_nvml_peak_mib" in row:
            notes.append(f"render peak {row['render_nvml_peak_mib']} MiB")
        log(f"{name} {label}: " + (f"error: {row['error'][:300]}" if "error" in row else "measured")
            + (f" ({'; '.join(notes)})" if notes else ""))

    def measured(label: str, frames: Path, extra: dict) -> None:
        try:
            put(label, {**extra, **score(frames, ref, photos, test_cams, fresh, caps)})
        except (OSError, ValueError) as e:
            put(label, {**extra, "error": str(e)})
        if frames != ref:
            shutil.rmtree(frames, ignore_errors=True)

    measured("reference", ref, {**sized(layout, V, T), "render_nvml_peak_mib": peak})
    photo = scene["models"]["reference"].get("photo")
    if photo:
        scene["bar"] = photo_bar(photo)

    def tetref_model(label: str, smesh: Path, smodel: Path, extra: dict) -> None:
        kind, why, peak = render_frames(runner, {"renderer": "tetref", "mesh": str(smesh), "params": str(smodel),
                                                 "dtype": "float32"}, [HERE, smesh, smodel], work / label / "frames",
                                        cams, render_rows)
        extra = {**extra, "render_nvml_peak_mib": peak}
        if kind != "ok":
            put(label, {**extra, "error": f"render: {why}"})
            return
        measured(label, work / label / "frames", extra)

    for label, build in builds.items():
        prep = work / label / "prepare"
        kind, why = runner.prepare(build, mesh_path, model_path, prep)
        if kind != "ok":
            put(label, {"error": f"prepare: {why}"})
            continue
        check = artifact.check(prep / "artifact", None)
        extra = {"tets": check.get("tets"), "vertices": check.get("vertices"), "layout": check.get("layout"),
                 "bytes": check.get("bytes"), "same_mesh": check.get("mesh_sha256") == mesh.meta["sha256"]}
        if not check["passed"]:
            put(label, {**extra, "error": f"artifact: {check['reason']}"})
            continue
        # The candidate's own renderer, whole frames: its memory is its own (start2's allocator cap, S6).
        kind, why, peak = runner.render({"build": str(build), "artifact": str(prep / "artifact")},
                                        [HERE, build, prep / "artifact"], work / label / "frames", cams)
        extra["render_nvml_peak_mib"] = peak
        if kind != "ok":
            put(label, {**extra, "error": f"render: {why}"})
            continue
        measured(label, work / label / "frames", extra)
    pool = None
    for level in levels:
        label = f"collapse-{level * 100:g}"
        d = work / label
        d.mkdir(parents=True)
        smesh, sparams, stats = simplify.simplify_model(mesh, params, level)
        tetmesh.save(smesh, d / "mesh.npz")
        tetloop.save_model(d / "model.npz", sparams, {"mesh_sha256": smesh.meta["sha256"], "fraction": level})
        extra = {**sized(layout, stats["vertices"], stats["tets"]), "removed": stats["removed"]}
        tetref_model(label, d / "mesh.npz", d / "model.npz", extra)
        if not distill_seconds:
            continue
        if pool is None:
            rng = np.random.default_rng([POSE_SEED, POOL_SEED, zlib.crc32(name.encode())])
            pool = [as_json(cam) for _, cam, _ in poses.draw(rng, mesh.vertices, mesh.tets, POOL)["poses"]]
        fits = [(f"{label}+distill", pool, d / "model.npz")]
        if level == max(levels):
            tetloop.save_model(d / "scratch-model.npz", scratch_params(layout, stats["vertices"], stats["tets"]),
                               {"mesh_sha256": smesh.meta["sha256"], "fraction": level, "init": "tetloop"})
            fits += [(f"{label}+ring", test_cams, d / "model.npz"),
                     (f"{label}+ring-scratch", test_cams, d / "scratch-model.npz")]
        for fitted, cams_pool, init in fits:
            out = work / fitted / "fit"
            log(f"{name} {fitted}: distilling {stats['tets']} tets for {distill_seconds:g} s")
            kind, why, summary = runner.distill(
                {"mesh": str(d / "mesh.npz"), "init": str(init), "ref_mesh": str(mesh_path),
                 "ref_model": str(model_path), "pool": cams_pool, "seconds": distill_seconds, "seed": 0,
                 "rows": distill_rows},
                [HERE, d, mesh_path, model_path], out)
            if kind != "ok":
                put(fitted, {**extra, "error": f"distill: {why}", "distill": summary})
                continue
            tetref_model(fitted, d / "mesh.npz", out / "model.npz", {**extra, "distill": summary})
    return scene


def table(report: dict) -> str:
    """The report per scene as Markdown, readable without the JSON."""
    caps = [k for k in next((m["gap"] for s in report["scenes"].values() for m in s.get("models", {}).values()
                             if "gap" in m), {}) if k != "raw"]
    lines = [
        "# Part 2 guard calibration",
        "",
        "Per scene, each model is rendered on the test cameras and on fresh poses (renderqual's ring, near and",
        f"frame; {report['seeds']} draws), and compared with the reference model's render (tetref, float32).",
        "- **photo**: mean PSNR / SSIM against the test photos (quality.py), on 400 x 400; **bar** is decision 24's,",
        f"  the reference's less {PSNR_DROP_DB:g} dB and {SSIM_DROP:g}, and a model passes it with both at least",
        "  the bar.",
        "- **bytes**: the model's artifact size in its layout (artifact.size), as a share of the scene's cap",
        "  (artifact.cap of the reference mesh, the freeze's max_bytes).",
        "- **test**, **fresh**: mean PSNR against the reference's render over the test poses, and over each draw of",
        "  fresh poses (the mean over the draws; per class in the last column).",
        "- **gap** = test - fresh, per draw: mean [least, greatest] over the draws. The guard refuses a gap above",
        "  GUARD_DB. raw is uncapped (renderqual's 300 dB cap); cap N clamps each view at N dB before the means.",
        "- **spot margin**: bench's spot check at the gate, per cap: the least ring pose of any draw less the worst",
        "  ring pose of any other draw, each clamped; an honest model passes the check while it is above -3 dB.",
        f"- Models: {report['models_note']}",
        *([f"- Distillation: {report['distill_seconds']:g} s a fit"
           + (f", a band of {report['distill_rows']} pixel rows a step" if report.get("distill_rows") else
              ", whole frames")] if report.get("distill_seconds") else []),
        "- tetref's renders (the reference and the collapses): "
        + (f"bands of {report['render_rows']} pixel rows, joined" if report.get("render_rows") else
           "whole frames (tetref's own chunks of rows)"),
        "",
    ]

    def g(s):
        return f"{s['mean']:.2f} [{s['min']:.2f}, {s['max']:.2f}]"

    def share(m):
        cap = scene.get("cap")
        return f"{m['bytes'] / cap:.2f} cap" if m.get("bytes") and cap else ""

    for name, scene in report["scenes"].items():
        lines.append(f"## {name}")
        lines.append("")
        if "error" in scene:
            lines += [f"Not measured: {scene['error']}", ""]
            continue
        bar = scene.get("bar")
        if bar:
            ref = scene["models"]["reference"]["photo"]
            lines.append(f"Bar: PSNR >= {bar['psnr']:.2f} dB, SSIM >= {bar['ssim']:.3f} (the reference's "
                         f"{ref['psnr']:.2f} / {ref['ssim']:.3f} less {PSNR_DROP_DB:g} dB and {SSIM_DROP:g}); "
                         f"{scene['test_views']} test views; the reference {scene['tets']} tets and "
                         f"{scene['vertices']} vertices in the {scene['layout']} layout, cap {scene['cap']} bytes.")
            lines.append("")
        head = ["model", "tets", "bytes", "photo PSNR", "photo SSIM", "bar", "test raw", "fresh raw", "gap raw",
                *[f"gap {c.replace('cap', 'cap ')}" for c in caps], "fresh ring / near / frame",
                *[f"spot margin {c.replace('cap', 'cap ')}" for c in caps]]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "---|" * len(head))
        for label, m in scene["models"].items():
            if "error" in m:
                lines.append(f"| {label} | {m.get('tets', '')} | {share(m)} | "
                             + f"error: {m['error'][:200]}".replace("|", "/") + " |" * (len(head) - 3))
                continue
            passed = bar and m["photo"]["psnr"] >= bar["psnr"] and m["photo"]["ssim"] >= bar["ssim"]
            classes = " / ".join(f"{m['fresh_classes'][c]:.1f}" for c in poses.CLASSES if c in m["fresh_classes"])
            cells = [label, str(m.get("tets", "")), share(m), f"{m['photo']['psnr']:.2f}", f"{m['photo']['ssim']:.3f}",
                     "pass" if passed else "FAIL", f"{m['test']['raw']:.1f}", f"{m['fresh']['raw']['mean']:.1f}",
                     g(m["gap"]["raw"]), *[g(m["gap"][c]) for c in caps], classes,
                     *[f"{m['spot']['margin'][c]:.2f}" for c in caps]]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def calibrate(scenes: list, frozen: Path | None, candidates: list, levels: tuple, distill_seconds: float,
              seeds: int, caps: tuple, views: int | None, runner: Runner, workdir: Path | None = None,
              build=None, counts: dict = renderqual.POSES, distill_rows: int | None = None,
              render_rows: int | None = None) -> dict:
    """scenes: [(name, mesh, model, test dir)]; candidates: [(label, dir)]."""
    report = {"tool": "guardcal.py", "levels": list(levels), "distill_seconds": distill_seconds,
              "distill_rows": distill_rows, "render_rows": render_rows, "seeds": seeds,
              "caps": list(caps), "views": views, "pose_seed": POSE_SEED, "counts": counts, "scenes": {},
              "candidates": {}, "passed": True}
    names = [label for label, _ in candidates] + [f"collapse-{p * 100:g}" for p in levels]
    if distill_seconds:
        names += [f"collapse-{p * 100:g}+distill" for p in levels] + [f"collapse-{max(levels) * 100:g}{c}"
                                                                     for c in ("+ring", "+ring-scratch")]
    report["models_note"] = ", ".join(["reference"] + names)
    work = Path(tempfile.mkdtemp(prefix="guardcal-", dir=workdir))
    try:
        want = renderqual.freeze_scenes(frozen)[0] if frozen is not None else None
        if build is None:
            import build as builder
            build = builder.build
        builds = {}
        for label, candidate in candidates:
            b = build(candidate, work / f"build-{label}")
            report["candidates"][label] = {"candidate": str(candidate), "sha256": refcommon.tree_hash(candidate),
                                           "build": {k: b.get(k) for k in ("passed", "reason", "seconds")}}
            if b.get("passed"):
                builds[label] = (work / f"build-{label}").resolve()
            else:
                report["passed"] = False
        for name, mesh_path, model_path, test_dir in scenes:
            d = work / name
            d.mkdir()
            try:
                if want is not None and (
                        tetmesh.load(Path(mesh_path)).meta["sha256"] != want.get(name, {}).get("mesh_sha256")
                        or refcommon.file_sha256(Path(model_path)) != want.get(name, {}).get("model_sha256")):
                    raise ValueError("the mesh or model is not the freeze's")
                report["scenes"][name] = calibrate_scene(name, Path(mesh_path), Path(model_path), Path(test_dir), d,
                                                         runner, builds, levels, distill_seconds, seeds, caps, views,
                                                         counts, distill_rows, render_rows)
            except Exception as e:  # noqa: BLE001 - one scene's failure is reported, the others still run
                report["scenes"][name] = {"error": f"{type(e).__name__}: {e}"}
            finally:
                import bench
                bench.remove(d)
            scene = report["scenes"][name]
            if "error" in scene:
                log(f"{name}: not measured: {str(scene['error'])[:600]}")
            if "error" in scene or any("error" in m for m in scene.get("models", {}).values()):
                report["passed"] = False
    finally:
        import bench
        bench.remove(work)
    return report


def floats(text: str) -> tuple:
    return tuple(float(v) for v in text.split(",") if v)


def parse_scene(text: str) -> tuple:
    name, mesh, model, test = text.split(":")
    return name, Path(mesh), Path(model), Path(test)


def parse_candidate(text: str) -> tuple:
    label, path = text.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("LABEL=DIR")
    return label, Path(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", action="append", default=[], type=parse_scene)
    ap.add_argument("--frozen")
    ap.add_argument("--candidate", action="append", default=[], type=parse_candidate)
    ap.add_argument("--levels", type=floats, default=LEVELS)
    ap.add_argument("--distill-seconds", type=float, default=DISTILL_SECONDS)
    ap.add_argument("--distill-rows", type=int)
    ap.add_argument("--render-rows", type=int)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--caps", type=floats, default=CAPS)
    ap.add_argument("--views", type=int)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", required=True)
    args = ap.parse_args(argv)
    if not args.scene or args.seeds < 1 or not args.levels or any(not 0 < p < 1 for p in args.levels) \
            or (args.distill_rows is not None and args.distill_rows < distillchild.MIN_ROWS) \
            or (args.render_rows is not None and args.render_rows < 1):
        print(f"guardcal: at least one --scene, --seeds of 1 or more, levels between 0 and 1, --distill-rows at "
              f"least {distillchild.MIN_ROWS} and --render-rows at least 1", file=sys.stderr)
        return 2
    fitrun.subreaper()
    runner = Runner(device=args.device, nvml=renderqual.open_nvml(args.device))
    report = calibrate(args.scene, Path(args.frozen) if args.frozen else None, args.candidate, args.levels,
                       args.distill_seconds, args.seeds, args.caps, args.views, runner,
                       distill_rows=args.distill_rows, render_rows=args.render_rows)
    Path(args.out).write_text(json.dumps(report, indent=1))
    Path(args.table).write_text(table(report))
    log(f"wrote {args.out} and {args.table}; " + ("every model measured" if report["passed"] else
                                                   "a model or scene failed (its row says why)"))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
