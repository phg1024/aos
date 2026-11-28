"""The cone under ship's dish (Book, 2026-11-27): vcol-10k r2 and vden r3 both hang floaters below the dish base,
seen against the white background only from the low test arc r_80 to r_119 (errsplit: all of the outside error),
vcol's denser and multi-coloured. Which tets carry them, and could the train photos have told the fit they are
empty? A diagnosis only: its numbers go under reports/, never into a round.

    <tet env>/bin/python -I undercone.py --scene-dir DIR --fit LABEL MESH.npz MODEL.npz [--fit ...] --out DIR
        [--views r_80,r_84,...|all] [--view-step 1] [--fitted-step 1] [--backend cuda --build-dir DIR | --backend torch]

A per-vertex density model (vdensity.KEY); its colour does not enter, so vden and vcol models are read alike. Every
weight is the trainer's VertexComposite (forward judged against tetref's image by score.py's renders), with each
tet's colour 1 and background 0, pixel centres: a tet's weight in a set of pixels is d(sum of the image over them)
/ d(its colour), the sum over its segments there of T (1 - exp(-tau)), in pixels.
1. The floaters: per --views test view (cameras and the photo's alpha only, errsplit's pixel classes), each tet's
   weight in the view's outside pixels, summed over the views (w_out). The test photos' colours are not read.
2. The train cameras on each tet (the fitted views: the train split less the model's holdout; the held-out views
   apart): its weight in each view over all pixels, summed (w_fit, how much the fit sees it), and over the
   pixels whose train alpha is under errsplit.ALPHA_EMPTY (w_fit_bg, how much a train photo shows it against the
   background, the only views that ask it to be empty). Per tet also the count of fitted views whose camera
   centre is below its centroid (could look at it from beneath).
3. Where: each tet's centroid in the carved hull, its margin or outside (saturation.classes), and whether it is a
   start tet (all four vertices the start mesh's, placement.build from the model's recipe, the same seed) or
   grown (a vertex added by a re-mesh). Its mean corner log density against the recipe's initial log density.
4. The visibility rule (remedy 1 of the memo's ranking, Book 2026-11-27: before adopting it, the test-visible
   weight it would empty): per tet the weight in the --views' object pixels (alpha at or over ALPHA_EMPTY, w_obj)
   and in the held-out views' (w_held). Per RULE_EPS: the tets with w_fit at or under it ("tet" rule), and with
   the rule per vertex (a vertex emptied when every tet around it is under it) the tets all four of whose vertices
   are emptied ("vertex_all") or any ("vertex_any", the bound on what moves); each with its count and its shares of
   w_obj, w_held and w_out. --views all takes every test view, --view-step thins the list.
Summaries per fit, over w_out: shares by w_fit_bg bin, by w_fit bin, by region, start against grown; the weighted
centroid height quantiles against the train cameras' lowest centre; the weighted mean corner log density. Plus the
same shares over all tets' total fitted weight, for scale. OUT/undercone.json; prints a summary line.
Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402
import errsplit  # noqa: E402
import refine  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-undercone-1"
HOLDOUT = list(range(5, 100, 10))  # fit.HOLDOUT
VIEWS = tuple(f"r_{i}" for i in range(80, 120, 4))
# Weight bins in pixels (a tet's summed weight): none, under a hundredth of a pixel, under one, at least one.
BINS = (0.0, 0.01, 1.0)
BIN_NAMES = ("zero", "under_0.01", "under_1", "at_least_1")
REGIONS = ("hull", "margin", "outside")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
RULE_EPS = (0.0, 0.01, 0.1, 1.0)  # fitted weight in pixels at or under which the rule empties


def tet_weights(mesh: dict, vlog, camera: dict, masks, backend: str):
    """[T, len(masks)] each tet's weight in the pixels each mask [H, W] (bool numpy, or None for all) sets: up to
    three masks, one per colour channel, from one render and one backward."""
    import torch
    import trainer
    from tetref import vectorized as tv
    if not 1 <= len(masks) <= 3:
        raise ValueError("one to three masks")
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, vlog.dtype, vlog.device)
    boxes = tv.screen_boxes(mesh, w2c, K, W, H)
    rgb = torch.ones(len(mesh["tets"]), 3, dtype=vlog.dtype, device=vlog.device, requires_grad=True)
    img = trainer.VertexComposite.apply(vlog.detach(), rgb, mesh["normals"].contiguous(),
                                        mesh["offsets"].contiguous(), mesh["heights"].contiguous(), mesh["tets"],
                                        origin.contiguous(), dirs.contiguous(), boxes, W, H, 0.0, backend)
    m = torch.zeros(H, W, 3, dtype=vlog.dtype, device=vlog.device)
    for c, mask in enumerate(masks):
        m[..., c] = 1.0 if mask is None else torch.as_tensor(np.asarray(mask), device=vlog.device).to(vlog.dtype)
    (grad,) = torch.autograd.grad((img * m).sum(), rgb)
    return grad[:, :len(masks)].detach().double().cpu().numpy()


def bin_of(w: np.ndarray) -> np.ndarray:
    """[T] index into BIN_NAMES."""
    out = np.full(len(w), 3, np.int8)
    out[w < BINS[2]] = 2
    out[w < BINS[1]] = 1
    out[w <= BINS[0]] = 0
    return out


def start_tets(vertices: np.ndarray, tets: np.ndarray, start_vertices: np.ndarray) -> np.ndarray:
    """[T] bool: all four vertices are start vertices (exact float32 coordinates; a re-mesh keeps its kept vertices'
    coordinates, refine.remesh)."""
    def keys(v):
        return np.ascontiguousarray(np.asarray(v, np.float32)).view(np.dtype((np.void, 12))).ravel()
    is_start = np.isin(keys(vertices), keys(start_vertices))
    return is_start[np.asarray(tets)].all(axis=1)


def wquantiles(x: np.ndarray, w: np.ndarray, qs=QUANTILES) -> list:
    """Weighted quantiles of x under weights w (the first x whose cumulative weight reaches q), [] without weight."""
    keep = w > 0
    if not keep.any():
        return []
    order = np.argsort(x[keep])
    xs, cw = x[keep][order], np.cumsum(w[keep][order])
    cw /= cw[-1]
    return [float(xs[min(np.searchsorted(cw, q), len(xs) - 1)]) for q in qs]


def shares(w: np.ndarray, labels: np.ndarray, names) -> dict:
    total = float(w.sum())
    return {n: (float(w[labels == k].sum()) / total if total else 0.0) for k, n in enumerate(names)}


def summarise(w_out, w_fit, w_fit_bg, below, region, start, z, mean_log, init_log, camera_z_min) -> dict:
    """The fit's summary over the floater weight w_out (all arrays [T]), and over the fitted weight for scale."""
    total = float(w_out.sum())
    floater = w_out > 0
    out = {"outside_weight_px": total, "floater_tets": int(floater.sum()),
           "by_fitted_background_weight": shares(w_out, bin_of(w_fit_bg), BIN_NAMES),
           "by_fitted_weight": shares(w_out, bin_of(w_fit), BIN_NAMES),
           "by_region": shares(w_out, region, REGIONS),
           "start_share": float(w_out[start].sum()) / total if total else 0.0,
           "by_views_from_below": shares(w_out, np.minimum(below, 3), ("0", "1", "2", "3_or_more")),
           "centroid_z_quantiles": wquantiles(z, w_out),
           "camera_z_min": camera_z_min,
           "mean_log_density": float((w_out * mean_log).sum() / total) if total else None,
           "init_log_density": init_log,
           "fitted_scale": {"by_region": shares(w_fit, region, REGIONS),
                            "start_share": float(w_fit[start].sum() / w_fit.sum()) if w_fit.sum() else 0.0}}
    return out


def visibility_rule(w_fit, tets, n_vertices: int, weights: dict, eps_list=RULE_EPS) -> dict:
    """{eps: {rule: {"tets", share of each weights[name] on the tets the rule empties}}} (see the docstring, 4)."""
    tets = np.asarray(tets)
    vmax = np.zeros(n_vertices)
    for c in range(4):
        np.maximum.at(vmax, tets[:, c], w_fit)
    out = {}
    for eps in eps_list:
        empty_v = vmax[tets] <= eps
        rules = {"tet": w_fit <= eps, "vertex_all": empty_v.all(axis=1), "vertex_any": empty_v.any(axis=1)}
        out[str(eps)] = {name: dict({"tets": int(sel.sum())},
                                    **{k: (float(w[sel].sum() / w.sum()) if w.sum() else 0.0)
                                       for k, w in weights.items()})
                         for name, sel in rules.items()}
    return out


def analyse(scene_dir: Path, mesh_path: Path, model_path: Path, views, fitted_step: int = 1,
            backend: str = "torch", device: str = "cpu", view_step: int = 1) -> dict:
    import torch
    import placement
    import saturation
    import trainer
    import vdensity
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    if vdensity.KEY not in arrays:
        raise ValueError(f"{model_path}: undercone takes a per-vertex density model ({vdensity.KEY})")
    recipe = meta["recipe"]
    size = int(recipe["size"])
    tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long), device=device)
    vlog = torch.as_tensor(np.asarray(arrays[vdensity.KEY], np.float32), device=device)

    test = blender.load_split(scene_dir, "test", size, with_images=False)
    stems = [Path(n).stem for n in test.names]
    views = (stems if list(views) == ["all"] else list(views))[::view_step]
    missing = [v for v in views if v not in stems]
    if missing:
        raise ValueError(f"no test view {missing}")
    idx = [stems.index(v) for v in views]
    talpha = errsplit.alphas(scene_dir, "test", size, [test.names[i] for i in idx])
    w_out = np.zeros(len(mesh.tets))
    w_obj = np.zeros(len(mesh.tets))
    for i in idx:
        a = talpha[test.names[i]]
        # errsplit's outside class from the alpha alone: under ALPHA_EMPTY and EDGE_RADIUS px clear of any pixel
        # at or over it (its photo edge test adds nothing on the empty white background)
        outside = (a < errsplit.ALPHA_EMPTY) & ~errsplit.dilate(a >= errsplit.ALPHA_EMPTY, errsplit.EDGE_RADIUS)
        w = tet_weights(tm, vlog, tetloop.camera(test, i), [outside, a >= errsplit.ALPHA_EMPTY], backend)
        w_out += w[:, 0]
        w_obj += w[:, 1]

    train = blender.load_split(scene_dir, "train", size, with_images=False)
    held = set(recipe.get("holdout", HOLDOUT))  # fit.merged's, the study's HOLDOUT
    fitted = [i for i in range(len(train.names)) if i not in held][::fitted_step]
    falpha = errsplit.alphas(scene_dir, "train", size, [train.names[i] for i in fitted])
    w_fit = np.zeros(len(mesh.tets))
    w_fit_bg = np.zeros(len(mesh.tets))
    cent = refine.centroids(mesh.vertices, mesh.tets)
    centres = np.stack([np.linalg.inv(np.asarray(train.w2c[i], np.float64))[:3, 3] for i in fitted])
    below = np.zeros(len(mesh.tets), np.int64)
    for k, i in enumerate(fitted):
        cam = tetloop.camera(train, i)
        w = tet_weights(tm, vlog, cam, [None, falpha[train.names[i]] < errsplit.ALPHA_EMPTY], backend)
        w_fit += w[:, 0]
        w_fit_bg += w[:, 1]
        below += centres[k, 2] < cent[:, 2]
    held_idx = sorted(i for i in held if i < len(train.names))
    halpha = errsplit.alphas(scene_dir, "train", size, [train.names[i] for i in held_idx])
    w_held = np.zeros(len(mesh.tets))
    for i in held_idx:
        w_held += tet_weights(tm, vlog, tetloop.camera(train, i), [halpha[train.names[i]] >= errsplit.ALPHA_EMPTY],
                              backend)[:, 0]

    region = saturation.classes(scene_dir, cent)
    start_mesh = placement.build(scene_dir, scene_dir.name, recipe["points"], recipe["placement"])
    start = start_tets(mesh.vertices, mesh.tets, start_mesh.vertices)
    v = np.clip(np.asarray(arrays[vdensity.KEY], np.float64), -vdensity.LOG_MAX, vdensity.LOG_MAX)
    mean_log = v[np.asarray(mesh.tets)].mean(axis=1)
    report = {"model": model_path.name, "mesh": mesh_path.name, "tets": int(len(mesh.tets)), "size": size,
              "views": list(views), "fitted_views": len(fitted), "fitted_step": fitted_step,
              "heldout_views": len(held_idx),
              "start_tets": int(start.sum()), "start_mesh_tets": int(len(start_mesh.tets)),
              "tets_by_region": {n: int((region == k).sum()) for k, n in enumerate(REGIONS)}}
    report.update(summarise(w_out, w_fit, w_fit_bg, below, region, start, cent[:, 2], mean_log,
                            float(np.log(recipe["init_density"])), float(centres[:, 2].min())))
    report["visibility_rule"] = visibility_rule(w_fit, mesh.tets, len(mesh.vertices),
                                                {"test_object": w_obj, "heldout_object": w_held, "outside": w_out})
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--fit", nargs=3, action="append", required=True, metavar=("LABEL", "MESH", "MODEL"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default=",".join(VIEWS))
    ap.add_argument("--view-step", type=int, default=1)
    ap.add_argument("--fitted-step", type=int, default=1)
    ap.add_argument("--backend", choices=("cuda", "torch"), default="torch")
    ap.add_argument("--build-dir")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("undercone: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    if len({f[0] for f in args.fit}) != len(args.fit) or args.fitted_step < 1 or args.view_step < 1:
        print("undercone: --fit labels must differ and the steps be at least 1", file=sys.stderr)
        return 2
    try:
        device = "cpu"
        if args.backend == "cuda":
            import trainer
            if not (Path(args.build_dir) / "build.json").exists():
                trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
            device = "cuda"
        views = [v for v in args.views.split(",") if v]
        report = {"format": FORMAT, "scene": Path(args.scene_dir).name, "backend": args.backend,
                  "bins_px": list(BINS), "quantiles": list(QUANTILES), "fits": {}}
        for label, mesh, model in args.fit:
            report["fits"][label] = analyse(Path(args.scene_dir), Path(mesh), Path(model), views, args.fitted_step,
                                            args.backend, device, args.view_step)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "undercone.json").write_text(json.dumps(report, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"undercone: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({label: {"outside_px": round(r["outside_weight_px"], 1),
                              "no_background_view": round(r["by_fitted_background_weight"]["zero"]
                                                          + r["by_fitted_background_weight"]["under_0.01"], 4),
                              "start_share": round(r["start_share"], 4), "by_region": r["by_region"],
                              "rule_0.01_vertex_all": r["visibility_rule"]["0.01"]["vertex_all"]}
                      for label, r in report["fits"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
