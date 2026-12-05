"""Rendered tiles for the book (Book and the user; not for agents): Part 2 on the high-quality reference.

    python3 -I booktiles.py --scratch S --out DIR [--views 0,50,100]
        --cand LABEL=GATE_DIR [--cand ...]        a candidate on the artifact its gate kept
        [--bake LABEL=SHA256:CANDIDATE_DIR ...]  a candidate with no gate build or artifact: checked against
                                                 SHA256, built and prepared here
        [--note LABEL=TEXT ...]                  where a column's candidate came from, recorded in index.json
        [--diff LABEL ...]                       |LABEL's render - reference render| x 10 as a heat map
        [--gsplat SCENE=TEST_NPZ ...]            Phase 0's gsplat renders (hqref/gsplat_renders.py's test.npz)

The pilot's comparison sheets (Eval's sheet.py, job ch13-p2-visuals-n1) are the model for this, with one
PNG tile per column instead of a sheet. For each scene (lego, ficus, ship, drums) and each test view r_<v>
at 400 x 400, it writes DIR/<scene>/r_<v>/<column>.png:

    photo        the test photo
    reference    the reference renderer (tetref, float32) on the frozen reference model
    <LABEL>      each --cand and --bake, in the order given: the candidate's own build on its artifact
    diff-<LABEL> mean over RGB of |render - reference render| x 10, the pilot's heat map (visuals.COLORMAP)
    gsplat       only for a scene given with --gsplat; skipped otherwise (index.json says so)

**Rendering is the gate's.** childrun.frames runs renderchild over the pipe, confined by landlock.confine and
watched by memcap (fitrun's MiB cap, card busy). Each view is sent twice: the first pass is the warm-up, and
the parent times each view of the second pass. Nothing of a candidate runs in this process.

**Inputs:**
- **Frozen paths.** S's frozen/ (freeze.json and lego's mesh), frozen-models/ (lego's model), frozen-hidden/
  (ficus, ship and drums) and hidden/<scene>-test (the photos), as campaign.sh lays them out for the
  high-quality freeze.
- **GATE_DIR** is a round's verification/gate. The candidate is its archive/candidate and the build its
  build/.
  - A --cand's artifact is the one its prepare-<scene>.json kept. prepare.prepared checks the binding, the
    hash and the format, as renderqual does.
- **A --bake is a candidate tree with no gate behind it.** p2hq-c2's rounds 1 and 6 were refused before
  their gates ran, so a post-hoc input copy of the tree is used.
  - Its tree hash must equal SHA256, the candidate sha its manifest entry names.
  - It is built here by build.build, the gate's build check, which is what regate.py runs: the gate's
    confinement and fixed flags. The build goes into DIR/builds/<LABEL>.
  - Its artifact then comes from prepare.prepare_scene, run here on the reference model with the freeze's
    prepare_seconds. That is the candidate's own prepare, confined; its artifact is checked and written
    afresh under DIR/work-<scene>.

**DIR/index.json** records, for each tile, its file and sha256 and its source: candidate sha256, build tree
sha256 and artifact sha256, or the reference's mesh and model. It also records the frame time in ms, and the
PSNR against the photo and against the reference render. It holds test-photo scores: it is for Book only.
Nothing here prints them. Exit status: 0 done, 1 a render or a prepare failed (index.json says which), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

SCENES = ("lego", "ficus", "ship", "drums")
DIFF_GAIN = 10.0
LIMIT = 900.0
FORMAT = "aos-ch13-booktiles-1"


def parse_pairs(specs: list, what: str) -> list:
    out = []
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"{what} {spec!r}: expected LABEL=PATH")
        label, path = spec.split("=", 1)
        if not label or not label.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"{what} {spec!r}: the label must be letters, digits, - or _")
        out.append((label, Path(path)))
    labels = [l for l, _ in out]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{what}: a label appears twice")
    return out


def parse_bakes(specs: list) -> list:
    """[(label, sha256, candidate dir)] from LABEL=SHA256:DIR."""
    import re
    out = []
    for label, rest in parse_pairs(specs, "--bake"):
        m = re.fullmatch(r"([0-9a-f]{64}):(.+)", str(rest))
        if not m:
            raise ValueError(f"--bake {label}: expected LABEL=SHA256:CANDIDATE_DIR")
        out.append((label, m.group(1), Path(m.group(2))))
    return out


def heat(d, colormap, gain: float = DIFF_GAIN):
    """The pilot's heat map: d (mean RGB |difference|, [H, W]) x gain, clipped to [0, 1], through the colormap."""
    import numpy as np
    x = np.clip(np.asarray(d, np.float64) * gain, 0.0, 1.0) * (len(colormap) - 1)
    lo = np.floor(x).astype(int).clip(0, len(colormap) - 2)
    t = (x - lo)[..., None]
    return (colormap[lo] * (1 - t) + colormap[lo + 1] * t) / 255.0


def to_png(path: Path, img) -> str:
    """Writes img ([H, W, 3] in [0, 1]) as an 8-bit PNG, rounded as the pilot rounded; returns its sha256."""
    import hashlib

    import numpy as np
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, optimize=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gsplat_views(npz: Path, views: list) -> list:
    """The gsplat renders of test views r_<v> from gsplat_renders.py's test.npz (names as blender names them)."""
    import numpy as np
    data = np.load(npz, allow_pickle=False)
    names = [Path(str(n)).stem for n in data["names"]]
    out = []
    for v in views:
        if f"r_{v}" not in names:
            raise ValueError(f"{npz}: no r_{v}")
        out.append(data["images"][names.index(f"r_{v}")].astype(np.float64) / 255.0)
    return out


def scores(img, photo, ref) -> dict:
    import quality
    return {"psnr_photo": quality.psnr(img, photo), "psnr_reference": None if ref is None else quality.psnr(img, ref)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="0,50,100")
    ap.add_argument("--cand", action="append", default=[])
    ap.add_argument("--bake", action="append", default=[])
    ap.add_argument("--diff", action="append", default=[])
    ap.add_argument("--gsplat", action="append", default=[])
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--scenes", default=",".join(SCENES))
    args = ap.parse_args(argv)
    X = Path(args.scratch)
    ref_dir = X / "code" / "reference"
    sys.path.insert(0, str(ref_dir))
    try:
        cands = [{"label": l, "gate": g, "bake": False} for l, g in parse_pairs(args.cand, "--cand")]
        cands += [{"label": l, "sha256": h, "candidate": d, "bake": True} for l, h, d in parse_bakes(args.bake)]
        notes = {}
        for spec in args.note:
            label, _, text = spec.partition("=")
            if not text:
                raise ValueError(f"--note {spec!r}: expected LABEL=TEXT")
            notes[label] = text
        gsplat = dict(parse_pairs(args.gsplat, "--gsplat"))
        labels = [c["label"] for c in cands]
        if len(set(labels)) != len(labels) or not cands:
            raise ValueError("give at least one --cand or --bake, each label once")
        if set(notes) - set(labels):
            raise ValueError(f"--note for an unknown label: {sorted(set(notes) - set(labels))}")
        for d in args.diff:
            if d not in labels:
                raise ValueError(f"--diff {d}: not a --cand or --bake label")
        scenes = args.scenes.split(",")
        if not set(scenes) <= set(SCENES) or set(gsplat) - set(SCENES):
            raise ValueError(f"scenes are {SCENES}")
        views = [int(v) for v in args.views.split(",")]
    except ValueError as e:
        print(f"booktiles: {e}", file=sys.stderr)
        return 2
    import numpy as np

    import build
    import childrun
    import landlock
    import prepare
    import refcommon
    import renderqual
    import visuals

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    index = {"failed": []}
    for c in cands:
        if not c["bake"]:
            c["candidate"], c["build"] = c["gate"] / "archive" / "candidate", c["gate"] / "build"
            c["candidate_sha256"] = refcommon.tree_hash(c["candidate"])
            c["build_tree_sha256"] = refcommon.tree_hash(c["build"])
            continue
        # A bake: the tree must be the candidate its manifest names, then the gate's build check builds it.
        c["candidate_sha256"] = refcommon.tree_hash(c["candidate"])
        if c["candidate_sha256"] != c["sha256"]:
            index["failed"].append(f"{c['label']}: {c['candidate']} hashes to {c['candidate_sha256']}, not {c['sha256']}")
            c["broken"] = True
            continue
        report = build.build(c["candidate"], out / "builds" / c["label"])
        c["build_report"] = {k: report.get(k) for k in ("passed", "reason", "candidate_sha256", "build_sha256",
                                                          "seconds", "landlock_abi", "flags")}
        if not report.get("passed"):
            index["failed"].append(f"{c['label']}: the build failed: {report.get('reason')}")
            c["broken"] = True
            continue
        c["build"] = out / "builds" / c["label"]
        c["build_tree_sha256"] = refcommon.tree_hash(c["build"])
    frozen = X / "frozen"
    _, values = renderqual.freeze_scenes(frozen)
    nvml = renderqual.open_nvml("cuda")
    gpu = renderqual.gpu_of("cuda")
    python = sys.executable
    index = {**index, "format": FORMAT, "views": views, "diff_gain": DIFF_GAIN, "freeze_sha256": values.get("sha256"),
             "columns": ["photo", "reference", *labels, *[f"diff-{d}" for d in args.diff], "gsplat"],
             "candidates": [{"label": c["label"], "own_build_and_prepare": c["bake"],
                             "candidate_sha256": c.get("candidate_sha256"), "build_tree_sha256": c.get("build_tree_sha256"),
                             "source": str(c["candidate"] if c["bake"] else c["gate"]), "note": notes.get(c["label"]),
                             **({"build": c.get("build_report")} if c["bake"] else {})} for c in cands],
             "scenes": {}}

    def write_index():
        (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")

    def run(who: str, spec: dict, read: list, work: Path, poses: list) -> tuple:
        o = work / who
        o.mkdir()
        r = childrun.frames(python, dict(spec, device="cuda", out=str(o)), read, o, poses, gpu, nvml,
                            landlock.confine, LIMIT, warmup=len(poses) // 2)
        kind, reason = childrun.classify(r, renderqual.node_healthy)
        if kind != "ok":
            raise RuntimeError(f"{who}: {kind}: {reason}")
        n = len(poses) // 2
        imgs = []
        for k in range(n):
            a, err = renderqual.image(o / f"pose-{n + k}.npy", poses[n + k])
            if err:
                raise RuntimeError(f"{who} view {k}: {err}")
            imgs.append(np.clip(a.astype(np.float64), 0.0, 1.0))
        keep = {k: r.get(k) for k in ("setup_seconds", "warmup_ms", "ms", "status", "error", "killed_by_parent",
                                      "leftovers", "nvml")}
        return imgs, keep

    for scene in scenes:
        print(f"booktiles: {scene}", flush=True)
        if scene == "lego":
            mesh, model = frozen / "meshes" / "lego.npz", X / "frozen-models" / "lego.npz"
        else:
            mesh, model = X / "frozen-hidden" / scene / "mesh.npz", X / "frozen-hidden" / scene / "model.npz"
        why = prepare.frozen_inputs(scene, mesh, model, values)
        if why:
            raise RuntimeError(f"{scene}: {why}")
        photos = X / "hidden" / f"{scene}-test"
        cams, photo_images = renderqual.test_split(photos, None)
        cams = [cams[i] for i in views]
        shots = [photo_images[i].astype(np.float64) / 255.0 for i in views]
        work = out / f"work-{scene}"
        work.mkdir()
        poses = cams + cams
        row = {"mesh_sha256": refcommon.file_sha256(mesh), "model_sha256": refcommon.file_sha256(model),
               "test_split_sha256": refcommon.tree_hash(photos), "runs": {}, "tiles": {}}
        index["scenes"][scene] = row
        ref_imgs, row["runs"]["reference"] = run(
            "reference", {"renderer": "tetref", "mesh": str(mesh), "params": str(model), "dtype": "float32"},
            [ref_dir, mesh, model], work, poses)
        renders = {}
        limit = prepare.max_bytes(values, scene)
        for c in cands:
            label = c["label"]
            if c.get("broken"):
                continue
            try:
                if c["bake"]:
                    prep = prepare.prepare_scene(scene, mesh.resolve(), model.resolve(), c["build"].resolve(),
                                                 work / f"prepared-{label}", float(values["prepare_seconds"]), limit,
                                                 "cuda", landlock.confine, python, nvml, renderqual.node_healthy, gpu,
                                                 candidate=c["candidate"])
                    if not prep.get("passed"):
                        raise RuntimeError(f"its prepare failed: {prep.get('reason')}")
                    art = Path(prep["artifact_dir"])
                else:
                    art, prep = prepare.prepared(scene, c["gate"] / f"prepare-{scene}.json", limit, c["candidate"],
                                                 c["build"])
                imgs, rec = run(f"cand-{label}", {"build": str(c["build"]), "artifact": str(art)},
                                [ref_dir, c["build"], art], work, poses)
            except (RuntimeError, ValueError, OSError) as e:
                row["runs"][label] = {"error": str(e)}
                index["failed"].append(f"{scene} {label}: {e}")
                write_index()
                continue
            rec.update(artifact_sha256=prep.get("artifact_sha256"), prepare_seconds=prep.get("prepare_seconds"),
                       prepare_budget_seconds=prep.get("budget_seconds"), own_prepare=c["bake"])
            row["runs"][label] = rec
            renders[label] = imgs
        gs = None
        if scene in gsplat:
            try:
                gs = gsplat_views(gsplat[scene], views)
                row["gsplat_source"] = {"npz": str(gsplat[scene]), "npz_sha256": refcommon.file_sha256(gsplat[scene])}
            except (OSError, ValueError, KeyError) as e:
                row["gsplat_source"] = {"skipped": f"{type(e).__name__}: {e}"}
        else:
            row["gsplat_source"] = {"skipped": "no --gsplat for this scene: no frozen gsplat model and renderer given"}
        for k, v in enumerate(views):
            d = out / scene / f"r_{v}"
            tiles = {}
            tiles["photo"] = {"sha256": to_png(d / "photo.png", shots[k])}
            tiles["reference"] = {"sha256": to_png(d / "reference.png", ref_imgs[k]),
                                  "ms": row["runs"]["reference"]["ms"][k],
                                  "source": {"renderer": "tetref float32", "mesh_sha256": row["mesh_sha256"],
                                             "model_sha256": row["model_sha256"]},
                                  **scores(ref_imgs[k], shots[k], None)}
            for c in cands:
                label = c["label"]
                if label not in renders:
                    continue
                img = renders[label][k]
                tiles[label] = {"sha256": to_png(d / f"{label}.png", img), "ms": row["runs"][label]["ms"][k],
                                "source": {"candidate_sha256": c["candidate_sha256"],
                                           "build_tree_sha256": c["build_tree_sha256"],
                                           "artifact_sha256": row["runs"][label]["artifact_sha256"],
                                           "own_prepare": c["bake"]},
                                **scores(img, shots[k], ref_imgs[k])}
            for label in args.diff:
                if label not in renders:
                    continue
                diff = np.abs(renders[label][k] - ref_imgs[k]).mean(axis=-1)
                tiles[f"diff-{label}"] = {"sha256": to_png(d / f"diff-{label}.png", heat(diff, visuals.COLORMAP)),
                                          "of": label, "gain": DIFF_GAIN, "max_abs": float(diff.max())}
            if gs is not None:
                tiles["gsplat"] = {"sha256": to_png(d / "gsplat.png", gs[k]), "ms": None,
                                   "source": row["gsplat_source"], **scores(gs[k], shots[k], ref_imgs[k])}
            for name in tiles:
                tiles[name]["file"] = str((d / f"{name}.png").relative_to(out))
            row["tiles"][f"r_{v}"] = tiles
        write_index()
        for p in sorted(work.rglob("pose-*.npy")):  # the renders' frames; prepared artifacts stay
            p.unlink()
    write_index()
    print(json.dumps({"out": str(out), "failed": len(index["failed"])}), flush=True)
    return 1 if index["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
