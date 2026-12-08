"""The freeze: what the campaign measures against, assembled once from reviewed inputs, and checked
before every round. Since decision 12 (2026-11-14) the campaign speeds up rendering a fixed fitted model,
over four scenes: lego (visible to the agents, its model included), and ficus, ship and drums (hidden).

    python3 -I freezepkg.py --assemble --scratch S --set NAME --review REVIEW.json
    python3 -I freezepkg.py --part2 --scratch S --set NAME --review REVIEW.json
    python3 -I freezepkg.py --code-only --scratch S --review REVIEW.json
    python3 -I freezepkg.py --check --scratch S [--code DIR]

--assemble writes <S>/frozen/, <S>/frozen-models/ and <S>/frozen-hidden/, none of which may exist, from the
review (REVIEW_FORMAT), which accepts each input by sha256 (ACCEPT) and names its path relative to <S>
("paths"): per scene its freeze fits' record (gatefit --freeze: its mesh's sha256, and the fits' test
quality, kept for Part 2) and its fitted model (seed 0's); and the reference speed (bench.py
--reference-speed: the start package measured as a candidate is, REFERENCE_RUNS times over the four scenes,
on these models). An input that does not hash to what the review accepts is refused, and so is a non-empty
tolerance_overrides and a code tree whose COMMIT is dirty.
Into frozen/:
- meshes/lego.npz, built again (hull.py) from data/nerf_synthetic, as every scene's mesh is, each refused
  unless it hashes to freeze-size.json's and its fits record's;
- freeze.json: "scenes" (each scene's mesh and model sha256), "reference" (per scene the start package's
  frame-time median over the runs' medians, every run, the prepare's seconds; the geometric mean's CV over
  the runs and min_improvement, the ledger's noise floor), "quality" (the render bar, psnr_mean_min and
  psnr_worst_min, and the fits' test quality per scene), "prepare_seconds", "artifact" (artifact.py's caps),
  "measured_code" (the sha256 of every file in MEASURED), "inputs" (every input's sha256), the review's sha256
  and the code's commit;
- manifest.json (manifest()): the sha256 of every code file in CODE, every file in frozen/ but itself, in
  frozen-models/ and in frozen-hidden/; the commit, and the code updates since the freeze.
With "meshes": "fitted" in the review (decision 25: the high-quality reference, a refined mesh per scene from its
own fit, which hull.py cannot rebuild), each scene's mesh is an input as well (mesh_<scene>, accepted by its sha256,
read with tetmesh.load, which checks its arrays' hash), its fits record names that hash, and each model must be in
the vertex layout (tetloop's meta density "vertex"; its recipe, each fit's own, is not compared: the review accepts
the file). freeze.json then says "meshes": "fitted", and holds no number measured against the test photos (the
fits' quality, which every agent could read in frozen/ until --part2 moves it aside): its "quality" "fits" is
replaced by "fits_sha256", the hash of <S>/frozen-fits/fits.json (read-only, mounted by no agent), which holds each
scene's fits record quality and which --part2 checks against that hash and copies into frozen-gate.p2/photo.json. The review may name "history", an earlier freeze.json accepted
by its sha256, whose "reference" block (the old denominator) goes into freeze.json "history" beside its set and
sha256: the reference speed itself is always measured on this freeze's models.
Into frozen-models/ (the agents mount it): lego.npz. Into frozen-hidden/ (the gate and the bench only):
<scene>/mesh.npz and <scene>/model.npz for ficus, ship and drums. Each model is checked as scorechild checks a
model. Every file is then 0444 and every directory 0555.

--part2 (decision 16) writes <S>/frozen.p2/, which must not exist, from Part 1's frozen/ and the review, which
accepts by sha256 (ACCEPT_P2) and names in "paths": the photo bar (photobar.py over the four scenes' test splits,
each the split staged.json records, on the freeze's meshes and models) and the start's speed (bench.py
--reference-speed --package reference/start2, REFERENCE_RUNS runs on the freeze's scenes); and gives "guard":
{"db", "cap"}, the user's choice from guardcal.py's table. frozen.p2/ holds the same meshes, byte for byte, and a
freeze.json (FORMAT_P2), which every agent reads, with Part 1's "scenes", "visible" and "reference" (the
denominator, unchanged), and Part 2's "guard", "start" (start2's tree hash, its frame times and its speedup per
scene and their geometric mean, the campaigns' first best), "prepare_seconds" and "agent_prepare_seconds"
(childrun's), "artifact" ("max_bytes" per scene: the reference model's size in artifact.size's terms),
"measured_code" for the code as it is now, and "part1" (Part 1's freeze.json sha256 and set); and a manifest.
"max_bytes" is artifact.cap of each scene's mesh (the larger layout's size there, so a per-tet bake fits).
No number measured against the test photos goes in it: <S>/frozen-gate.p2/photo.json, which only the verifier and
the gate mount, holds the photo bar ("scenes": per scene the reference model's test PSNR and SSIM, the bar,
decision 24's each less photobar.PSNR_DROP_DB and photobar.SSIM_DROP, refused otherwise, and the test split's hash) and Part 1's fits' test scores ("fits"). frozen-models/ and frozen-hidden/
are unchanged. The operator moves frozen/ aside (frozen-part1/), frozen.p2/ into its place and frozen-gate.p2/ to
frozen-gate/.

--code-only, for a code change outside MEASURED (purity's rules, the driver): the review names the update
(code_update: commit and reason); <S>/frozen.next/ gets the same data, byte for byte, and a new manifest
with the update appended, after checking that MEASURED's hashes are still freeze.json's. The operator moves
frozen/ aside and frozen.next/ into its place. A change inside MEASURED needs a new freeze set.

--check (campaign.sh, before every round; exit 5 refuses the round): every file the manifest names hashes
as it says; no other file is in frozen/, frozen-models/, frozen-hidden/ or the code's CODE directories; every
mode is still read-only; code/COMMIT is the manifest's; the synced MEASURED files hash as freeze.json's
measured_code; freeze.json has every field the checks read. It prints a JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FORMAT = "aos-ch13-freeze-2"
FORMAT_P2 = "aos-ch13-freeze-3"
MANIFEST_FORMAT = "aos-ch13-manifest-1"
REVIEW_FORMAT = "aos-ch13-review-1"
SCENES = ("lego", "ficus", "ship", "drums")
VISIBLE = ("lego",)
REFERENCE_RUNS = 5
# The render bar (decision 12): per scene, the mean PSNR over renderqual's poses and its worst view.
QUALITY = {"psnr_mean_min": 40.0, "psnr_worst_min": 35.0}
# What the manifest covers, relative to <S>/code: directories whole (no __pycache__), and single files.
CODE_DIRS = ("reference", "campaign", "node")
CODE_FILES = ("phase0/env/versions.env", "workflows/tet-round.json", "workflows/tet-round-research.json",
              "workflows/tet-round-overlap.json")
# The timing and judging path: a change here invalidates the freeze's measurements. The fit campaign's
# tetloop, gradchild, scorechild and quality left it with decision 12; the prepare and render children, the
# artifact's format and the runner that times them joined.
MEASURED_FILES = ("reference/hull.py", "reference/tetmesh.py", "reference/fitrun.py", "reference/childrun.py",
                  "reference/candidate.py", "reference/preparechild.py", "reference/renderchild.py",
                  "reference/artifact.py", "reference/poses.py", "reference/blender.py", "reference/landlock.py",
                  "reference/memcap.py", "phase0/env/versions.env",
                  # Part 2: the prepare check's budget and re-save, the photo bar's scoring, and the timing, the
                  # build's flags and the judging: a change to any is a new freeze, never a code update.
                  "reference/prepare.py", "reference/quality.py", "reference/bench.py", "reference/build.py",
                  "reference/buildchild.py", "reference/renderqual.py", "reference/photobar.py",
                  "reference/refcommon.py")
MEASURED_DIRS = ("reference/tetref", "reference/start", "reference/start2")
ACCEPT = tuple(f"{kind}_{scene}" for scene in SCENES for kind in ("fits", "model")) + ("reference_speed",)
# The noise floor (reference_block): max(2%, 3 coefficients of variation of the reference's geometric mean
# over its runs).
MIN_IMPROVEMENT_FLOOR, NOISE_CVS = 0.02, 3.0
REQUIRED = (("scenes",), ("reference", "scenes"), ("reference", "min_improvement"), ("quality", "psnr_mean_min"),
            ("quality", "psnr_worst_min"), ("prepare_seconds",), ("artifact",), ("measured_code",))
ACCEPT_P2 = ("photo_bar", "start_speed")
REQUIRED_P2 = (("scenes",), ("reference", "scenes"), ("reference", "min_improvement"), ("guard", "db"),
               ("guard", "cap"), ("start", "sha256"), ("start", "speedup"), ("prepare_seconds",),
               ("agent_prepare_seconds",), ("artifact", "max_bytes"), ("measured_code",), ("visible",))
# Part 1's prepare cap and artifact caps, as its freeze recorded them (decision 12); Part 2's are childrun's and
# artifact.py's.
PART1_PREPARE_SECONDS = 60.0
PART1_ARTIFACT = {"per_tet_max": 16, "aux_factor": 1.0}


class Refused(ValueError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def files_under(root: Path) -> list:
    """Relative paths of the regular files under root, sorted, without __pycache__; a link is refused."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in filenames:
            p = Path(dirpath, name)
            if p.is_symlink() or not p.is_file():
                raise Refused(f"not a regular file: {p}")
            out.append(p.relative_to(root).as_posix())
    return sorted(out)


def code_file(code: Path, rel: str) -> Path:
    """A CODE_FILES file: in the synced tree, or, for a round template, where workflows/tet-round.json is: beside
    the code as sync.sh puts it, or at a repository checkout's root. Both templates are read from the same place,
    so a synced tree missing tet-5's is missing it, never read from elsewhere."""
    import refcommon
    if rel.startswith("workflows/"):
        return refcommon.workflow_template(code).with_name(Path(rel).name)
    return code / rel


def code_hashes(code: Path) -> dict:
    out = {}
    for d in CODE_DIRS:
        for rel in files_under(code / d):
            out[f"{d}/{rel}"] = sha256(code / d / rel)
    for f in CODE_FILES:
        path = code_file(code, f)
        if not path.is_file():
            raise Refused(f"{f} is missing ({path})")
        out[f] = sha256(path)
    return out


def measured(code_part: dict) -> dict:
    return {p: h for p, h in code_part.items()
            if p in MEASURED_FILES or any(p.startswith(d + "/") for d in MEASURED_DIRS)}


def tree_hashes(root: Path) -> dict:
    return {rel: sha256(root / rel) for rel in files_under(root)}


def read_commit(code: Path) -> dict:
    try:
        commit = json.loads((code / "COMMIT").read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"no readable {code}/COMMIT: {e}")
    if not isinstance(commit.get("commit"), str) or len(commit["commit"]) != 40:
        raise Refused(f"{code}/COMMIT names no commit")
    return commit


def manifest(scratch: Path, commit: str, updates: list, frozen: Path | None = None, code: Path | None = None,
             gate: Path | None = None) -> dict:
    """gate: Part 2's frozen-gate (the photo bar, which only the verifier and the gate read); its hashes are in
    the manifest when it exists."""
    frozen = frozen or scratch / "frozen"
    gate = gate or scratch / "frozen-gate"
    out = {"format": MANIFEST_FORMAT, "commit": commit, "code_updates": updates,
           "code": code_hashes(code or scratch / "code"),
           "frozen": {k: v for k, v in tree_hashes(frozen).items() if k != "manifest.json"},
           "models": tree_hashes(scratch / "frozen-models"), "hidden": tree_hashes(scratch / "frozen-hidden")}
    if gate.is_dir():
        out["gate"] = tree_hashes(gate)
    return out


def read_only(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            os.chmod(Path(dirpath, name), 0o444)
    for dirpath, _, _ in sorted(os.walk(root), key=lambda w: -len(w[0])):
        os.chmod(dirpath, 0o555)


def writable_anywhere(root: Path) -> list:
    out = []
    for dirpath, _, filenames in os.walk(root):
        for p in [Path(dirpath), *(Path(dirpath, n) for n in filenames)]:
            if os.stat(p).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                out.append(str(p))
    return out


def load_review(path: Path) -> dict:
    review = json.loads(path.read_text())
    if review.get("format") != REVIEW_FORMAT:
        raise Refused(f"{path}: format {review.get('format')!r}, want {REVIEW_FORMAT}")
    if review.get("tolerance_overrides") != {}:
        raise Refused("tolerance_overrides must be {} (overrides are not designed)")
    return review


def answered(review: dict, calibration: dict, name: str) -> None:
    """Every finding and review item of a calibration needs a key in the review's notes, with a decision."""
    notes = review.get("notes") or {}
    for item in [*calibration.get("findings", []), *calibration.get("review", [])]:
        note = notes.get(item)
        if not isinstance(note, dict) or not str(note.get("decision", "")).strip():
            raise Refused(f"{name}: no decision in the review's notes for: {item}")


def accepted(review: dict, key: str, path: Path) -> Path:
    want = (review.get("accept") or {}).get(key)
    got = sha256(path)
    if got != want:
        raise Refused(f"{path} hashes to {got[:12]}, not what the review accepts as {key} ({str(want)[:12]})")
    return path


def reference_block(speed: dict, scenes: dict, start_sha256: str) -> dict:
    """The reference's frame times from bench --reference-speed's record, held to the freeze's scenes and the
    synced start package."""
    if speed.get("status") != "measured" or speed.get("runs", 0) < REFERENCE_RUNS:
        raise Refused(f"the reference speed is not {REFERENCE_RUNS} measured runs: {speed.get('reason')}")
    if speed.get("start_sha256") != start_sha256:
        raise Refused("the reference speed was measured on another start package")
    if sorted(speed.get("scenes", {})) != sorted(SCENES) or speed.get("inputs") != scenes:
        raise Refused("the reference speed was not measured on these four scenes' meshes and models")
    import math
    runs = len(next(iter(speed["scenes"].values()))["runs"])
    per_run = [math.exp(sum(math.log(speed["scenes"][s]["runs"][k]) for s in SCENES) / len(SCENES))
               for k in range(runs)]
    cv = statistics.stdev(per_run) / statistics.mean(per_run)
    return {"scenes": {s: {"ms": statistics.median(speed["scenes"][s]["runs"]), "runs": speed["scenes"][s]["runs"],
                           "prepare_seconds": speed["scenes"][s]["prepare_seconds"]} for s in SCENES},
            # The campaign's noise floor: a new best must beat the best's geometric-mean speedup by at least
            # this fraction, and rounds that each improve by less count toward the plateau (campaign/ledger.py).
            "geomean_runs_ms": per_run, "geomean_cv": cv, "min_improvement": max(MIN_IMPROVEMENT_FLOOR, NOISE_CVS * cv)}


def build_meshes(scratch: Path, fits: dict) -> dict:
    """{scene: TetMesh}, each built again from data/nerf_synthetic and held to freeze-size.json and its fits."""
    import hull
    size = json.loads((Path(__file__).resolve().parent / "freeze-size.json").read_text())["scenes"]
    out = {}
    for scene in SCENES:
        mesh = hull.build(scratch / "data" / "nerf_synthetic" / scene, scene, hull.POINTS)
        sha = mesh.meta["sha256"]
        if sha != (size.get(scene) or {}).get("mesh_sha256") or sha != fits[scene].get("mesh_sha256"):
            raise Refused(f"{scene}'s mesh is {sha[:12]}: not freeze-size.json's or its freeze fits'")
        out[scene] = mesh
    return out


def fitted_meshes(scratch: Path, review: dict, fits: dict) -> dict:
    """{scene: TetMesh} from the review's mesh_<scene> inputs (decision 25's refined meshes), each held to its fits
    record's hash."""
    import tetmesh
    out = {}
    for scene in SCENES:
        mesh = tetmesh.load(input_path(scratch, review, f"mesh_{scene}"))
        if mesh.meta["sha256"] != fits[scene].get("mesh_sha256"):
            raise Refused(f"{scene}'s mesh is {mesh.meta['sha256'][:12]}: not its fits record's")
        out[scene] = mesh
    return out


def input_path(scratch: Path, review: dict, key: str) -> Path:
    rel = (review.get("paths") or {}).get(key)
    if not rel or os.path.isabs(rel) or ".." in Path(rel).parts:
        raise Refused(f"the review names no path inside the scratch for {key}")
    return accepted(review, key, scratch / rel)


def assemble(scratch: Path, set_name: str, review_path: Path, build=build_meshes) -> dict:
    frozen, models, hidden = scratch / "frozen", scratch / "frozen-models", scratch / "frozen-hidden"
    for d in (frozen, models, hidden):
        if d.exists() or d.is_symlink():
            raise Refused(f"{d} exists: a freeze is made once; move it aside to make another")
    code = scratch / "code"
    commit = read_commit(code)
    if commit.get("dirty"):
        raise Refused("the synced code is from a dirty tree: a freeze must name a commit")
    review = load_review(review_path)
    kind = review.get("meshes", "hull")
    if kind not in ("hull", "fitted"):
        raise Refused(f"the review's meshes are {kind!r}: hull or fitted")
    fits = {s: json.loads(input_path(scratch, review, f"fits_{s}").read_text()) for s in SCENES}
    model_paths = {s: input_path(scratch, review, f"model_{s}") for s in SCENES}
    speed = json.loads(input_path(scratch, review, "reference_speed").read_text())
    meshes = fitted_meshes(scratch, review, fits) if kind == "fitted" else build(scratch, fits)
    history = None
    if "history" in (review.get("paths") or {}):
        old = json.loads(input_path(scratch, review, "history").read_text())
        if old.get("format") not in (FORMAT, FORMAT_P2) or "reference" not in old:
            raise Refused("the history is not a freeze.json with a reference block")
        history = {"reference": old["reference"], "set": old.get("set"), "freeze_sha256": review["accept"]["history"]}
    import refcommon
    import scorechild
    import tetloop
    import tetmesh
    scenes = {}
    for s in SCENES:
        scorechild.check_model(model_paths[s], meshes[s],
                               {"recipe": None if kind == "fitted" else tetloop.RECIPE,
                                "mesh_sha256": meshes[s].meta["sha256"],
                                "max_bytes": 52 * len(meshes[s].tets) + (1 << 20)})
        if kind == "fitted" and tetloop.load_model(model_paths[s])[1].get("density") != "vertex":
            raise Refused(f"{s}'s model is not in the vertex layout (decision 25's reference)")
        scenes[s] = {"mesh_sha256": meshes[s].meta["sha256"], "model_sha256": sha256(model_paths[s])}
    reference = reference_block(speed, scenes, refcommon.tree_hash(code / "reference" / "start"))
    fits_dir = scratch / "frozen-fits"
    if kind == "fitted" and (fits_dir.exists() or fits_dir.is_symlink()):
        raise Refused(f"{fits_dir} exists: a freeze is made once; move it aside to make another")
    code_part = code_hashes(code)
    frozen.mkdir()
    models.mkdir()
    hidden.mkdir()
    (frozen / "meshes").mkdir()
    for s in SCENES:
        if s in VISIBLE:
            tetmesh.save(meshes[s], frozen / "meshes" / f"{s}.npz")
            shutil.copyfile(model_paths[s], models / f"{s}.npz")
        else:
            (hidden / s).mkdir()
            tetmesh.save(meshes[s], hidden / s / "mesh.npz")
            shutil.copyfile(model_paths[s], hidden / s / "model.npz")
    freeze = {"format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "aos_commit": commit["commit"],
              "set": set_name, "scenes": scenes, "visible": list(VISIBLE), "reference": reference,
              "quality": {**QUALITY, **({} if kind == "fitted" else {"fits": {s: fits[s].get("quality") for s in SCENES}})},
              "prepare_seconds": PART1_PREPARE_SECONDS, "artifact": PART1_ARTIFACT,
              "measured_code": measured(code_part), "meshes": kind,
              "inputs": {k: review["accept"][k] for k in (*ACCEPT, *(f"mesh_{s}" for s in SCENES if kind == "fitted"),
                                                          *(["history"] if history else []))},
              "review_sha256": sha256(review_path)}
    if history:
        freeze["history"] = history
    if kind == "fitted":
        fits_dir.mkdir()
        body = json.dumps({s: fits[s].get("quality") for s in SCENES}, indent=1, sort_keys=True) + "\n"
        (fits_dir / "fits.json").write_text(body)
        read_only(fits_dir)
        freeze["fits_sha256"] = sha256(fits_dir / "fits.json")
    (frozen / "freeze.json").write_text(json.dumps(freeze, indent=1, sort_keys=True) + "\n")
    (frozen / "manifest.json").write_text(
        json.dumps(manifest(scratch, commit["commit"], []), indent=1, sort_keys=True) + "\n")
    for d in (frozen, models, hidden):
        read_only(d)
    return freeze


def photo_block(photo: dict, scenes: dict, staged: dict) -> dict:
    """photobar.py's report held to the freeze's scenes and the staged test splits: {scene: its row}."""
    if not photo.get("passed") or sorted(photo.get("scenes", {})) != sorted(SCENES):
        raise Refused("the photo bar is not a passed measurement of the four scenes")
    out = {}
    for s in SCENES:
        row = photo["scenes"][s]
        if (row.get("mesh_sha256"), row.get("model_sha256")) != (scenes[s]["mesh_sha256"], scenes[s]["model_sha256"]):
            raise Refused(f"the photo bar of {s} was not measured on the freeze's mesh and model")
        if row.get("test_sha256") != ((staged.get("stages") or {}).get(f"hidden/{s}-test") or {}).get("tree_sha256"):
            raise Refused(f"the photo bar of {s} was not measured on the staged test split")
        if not (0 < row["psnr_min"] < row["psnr"] and 0 < row["ssim_min"] < row["ssim"] <= 1):
            raise Refused(f"the photo bar of {s} is not a bar under its scores")
        import photobar
        if abs(row["psnr"] - row["psnr_min"] - photobar.PSNR_DROP_DB) > 1e-9 \
                or abs(row["ssim"] - row["ssim_min"] - photobar.SSIM_DROP) > 1e-9:
            raise Refused(f"the photo bar of {s} is not decision 24's (the means less {photobar.PSNR_DROP_DB} dB "
                          f"and {photobar.SSIM_DROP})")
        out[s] = {k: row[k] for k in ("psnr", "ssim", "views", "psnr_min", "ssim_min", "test_sha256")}
    return out


def start_block(speed: dict, scenes: dict, reference: dict, start_sha256: str) -> dict:
    """The start's frame times from bench --reference-speed --package reference/start2, and its speedup over the
    reference's: per scene and the geometric mean, the first best a Part 2 campaign must beat."""
    if speed.get("status") != "measured" or speed.get("runs", 0) < REFERENCE_RUNS:
        raise Refused(f"the start's speed is not {REFERENCE_RUNS} measured runs: {speed.get('reason')}")
    if speed.get("start_sha256") != start_sha256:
        raise Refused("the start's speed was measured on another package than reference/start2")
    if sorted(speed.get("scenes", {})) != sorted(SCENES) or speed.get("inputs") != scenes:
        raise Refused("the start's speed was not measured on these four scenes' meshes and models")
    import math
    per = {s: {"ms": statistics.median(speed["scenes"][s]["runs"]), "runs": speed["scenes"][s]["runs"]}
           for s in SCENES}
    for s in SCENES:
        per[s]["speedup"] = reference["scenes"][s]["ms"] / per[s]["ms"]
    return {"sha256": start_sha256, "scenes": per,
            "speedup": math.exp(sum(math.log(per[s]["speedup"]) for s in SCENES) / len(SCENES))}


def part2(scratch: Path, set_name: str, review_path: Path) -> dict:
    frozen, nxt, gate = scratch / "frozen", scratch / "frozen.p2", scratch / "frozen-gate.p2"
    for d in (nxt, gate, scratch / "frozen-gate"):
        if d.exists() or d.is_symlink():
            raise Refused(f"{d} exists")
    code = scratch / "code"
    commit = read_commit(code)
    if commit.get("dirty"):
        raise Refused("the synced code is from a dirty tree: a freeze must name a commit")
    review = load_review(review_path)
    old = json.loads((frozen / "freeze.json").read_text())
    if old.get("format") != FORMAT:
        raise Refused(f"{frozen}/freeze.json is not Part 1's ({old.get('format')!r})")
    guard = review.get("guard") or {}
    if not all(isinstance(guard.get(k), (int, float)) and guard[k] > 0 for k in ("db", "cap")):
        raise Refused("the review gives no guard {db, cap}: the user picks them from guardcal's table")
    photo = json.loads(input_path(scratch, review, "photo_bar").read_text())
    speed = json.loads(input_path(scratch, review, "start_speed").read_text())
    staged = json.loads((scratch / "staged.json").read_text())
    import artifact
    import childrun
    import refcommon
    import tetmesh
    meshes = {s: tetmesh.load(frozen / "meshes" / f"{s}.npz" if s in VISIBLE else scratch / "frozen-hidden" / s /
                              "mesh.npz") for s in SCENES}
    for s in SCENES:
        if meshes[s].meta["sha256"] != old["scenes"][s]["mesh_sha256"]:
            raise Refused(f"{s}'s frozen mesh is not the one Part 1's freeze.json names")
    freeze = {"format": FORMAT_P2, "part": 2, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "aos_commit": commit["commit"], "set": set_name, "scenes": old["scenes"], "visible": old["visible"],
              "reference": old["reference"],
              "guard": {"db": float(guard["db"]), "cap": float(guard["cap"])},
              "start": start_block(speed, old["scenes"], old["reference"], refcommon.tree_hash(code / "reference" / "start2")),
              "prepare_seconds": childrun.GATE_PREPARE_SECONDS, "agent_prepare_seconds": childrun.AGENT_PREPARE_SECONDS,
              "artifact": {"max_bytes": {s: artifact.cap(len(m.vertices), len(m.tets)) for s, m in meshes.items()}},
              "measured_code": measured(code_hashes(code)),
              "inputs": {**old.get("inputs", {}), **{k: review["accept"][k] for k in ACCEPT_P2}},
              "part1": {"freeze_sha256": sha256(frozen / "freeze.json"), "set": old.get("set")},
              "meshes": old.get("meshes", "hull"), "review_sha256": sha256(review_path)}
    if review.get("verify_once") is True:
        # Opted in by the review: each artifact's bytes checked once a gate (prepare.verify_once).
        freeze["verify_once"] = True
    if "history" in old:
        freeze["history"] = old["history"]
    if old.get("meshes") == "fitted":
        fits_file = scratch / "frozen-fits" / "fits.json"
        if not fits_file.is_file() or sha256(fits_file) != old.get("fits_sha256"):
            raise Refused(f"{fits_file} is not the fits record the freeze names (fits_sha256)")
        fits_quality = json.loads(fits_file.read_text())
    else:
        fits_quality = (old.get("quality") or {}).get("fits")
    bar = {"scenes": photo_block(photo, old["scenes"], staged), "fits": fits_quality}
    gate.mkdir()
    (gate / "photo.json").write_text(json.dumps(bar, indent=1, sort_keys=True) + "\n")
    read_only(gate)
    nxt.mkdir()
    shutil.copytree(frozen / "meshes", nxt / "meshes")
    (nxt / "freeze.json").write_text(json.dumps(freeze, indent=1, sort_keys=True) + "\n")
    (nxt / "manifest.json").write_text(
        json.dumps(manifest(scratch, commit["commit"], [], nxt, gate=gate), indent=1, sort_keys=True) + "\n")
    read_only(nxt)
    return {**freeze, "photo_bar": bar}


def code_only(scratch: Path, review_path: Path) -> dict:
    frozen, nxt = scratch / "frozen", scratch / "frozen.next"
    if nxt.exists():
        raise Refused(f"{nxt} exists")
    review = load_review(review_path)
    update = review.get("code_update") or {}
    commit = read_commit(scratch / "code")
    if commit.get("dirty") or update.get("commit") != commit["commit"] or not str(update.get("reason", "")).strip():
        raise Refused("the review's code_update must name the synced (clean) commit and a reason")
    freeze = json.loads((frozen / "freeze.json").read_text())
    now = measured(code_hashes(scratch / "code"))
    if now != freeze["measured_code"]:
        changed = sorted(set(now.items()) ^ set(freeze["measured_code"].items()))
        raise Refused(f"the measured code changed ({changed[0][0]}…): this needs a new freeze set, not a code update")
    old = json.loads((frozen / "manifest.json").read_text())
    shutil.copytree(frozen, nxt, ignore=shutil.ignore_patterns("manifest.json"))
    for dirpath, _, _ in os.walk(nxt):
        os.chmod(dirpath, 0o755)
    updates = [*old.get("code_updates", []), {"commit": commit["commit"], "reason": update["reason"],
                                              "review_sha256": sha256(review_path)}]
    (nxt / "manifest.json").write_text(json.dumps(manifest(scratch, commit["commit"], updates, nxt), indent=1,
                                                  sort_keys=True) + "\n")
    read_only(nxt)
    return {"into": str(nxt), "code_updates": updates}


def check(scratch: Path, code: Path | None = None) -> list:
    """The reasons the freeze does not hold, or []. code: the tree the driver runs (<S>/code by default)."""
    frozen, models, hidden = scratch / "frozen", scratch / "frozen-models", scratch / "frozen-hidden"
    code = code or scratch / "code"
    problems = []
    try:
        m = json.loads((frozen / "manifest.json").read_text())
        freeze = json.loads((frozen / "freeze.json").read_text())
    except (OSError, ValueError) as e:
        return [f"no readable manifest or freeze.json: {e}"]
    if m.get("format") != MANIFEST_FORMAT or freeze.get("format") not in (FORMAT, FORMAT_P2):
        problems.append("the manifest's or freeze.json's format is not this script's")
    parts = [("code", code, m.get("code", {})), ("frozen", frozen, m.get("frozen", {})),
             ("models", models, m.get("models", {})), ("hidden", hidden, m.get("hidden", {}))]
    if "gate" in m or freeze.get("format") == FORMAT_P2:
        parts.append(("gate", scratch / "frozen-gate", m.get("gate", {})))
    for part, root, want in parts:
        try:
            got = code_hashes(code) if part == "code" else {k: v for k, v in tree_hashes(root).items()
                                                             if not (part == "frozen" and k == "manifest.json")}
        except (OSError, Refused) as e:
            problems.append(f"{part}: {e}")
            continue
        for path in sorted(set(want) | set(got)):
            if path not in got:
                problems.append(f"{part}: {path} is missing")
            elif path not in want:
                problems.append(f"{part}: {path} is not in the manifest")
            elif got[path] != want[path]:
                problems.append(f"{part}: {path} has changed")
    for root in (frozen, models, hidden, *([scratch / "frozen-gate"] if (scratch / "frozen-gate").is_dir() else [])):
        left = writable_anywhere(root)
        if left:
            problems.append(f"{root} is writable: {left[0]}")
    try:
        if read_commit(code)["commit"] != m.get("commit"):
            problems.append("code/COMMIT is not the manifest's commit")
    except Refused as e:
        problems.append(str(e))
    try:
        if measured(code_hashes(code)) != freeze.get("measured_code"):
            problems.append("the synced measured code is not what the freeze measured")
    except (OSError, Refused) as e:
        problems.append(f"measured code: {e}")
    for path in REQUIRED_P2 if freeze.get("format") == FORMAT_P2 else REQUIRED:
        node = freeze
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if node is None:
            problems.append(f"freeze.json has no {'.'.join(path)}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--assemble", action="store_true")
    mode.add_argument("--part2", action="store_true")
    mode.add_argument("--code-only", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--code", help="--check: the tree the driver runs (default <scratch>/code)")
    ap.add_argument("--set")
    ap.add_argument("--review")
    args = ap.parse_args(argv)
    scratch = Path(args.scratch)
    try:
        if args.check:
            problems = check(scratch, Path(args.code) if args.code else None)
            print(json.dumps({"check": "freeze", "passed": not problems, "problems": problems[:50]}))
            return 0 if not problems else 5
        if not args.review:
            ap.error("--review is needed")
        if args.part2:
            if not args.set:
                ap.error("--part2 needs --set")
            out = part2(scratch, args.set, Path(args.review))
            print(json.dumps({k: out[k] for k in ("aos_commit", "guard", "start", "artifact", "inputs",
                                                  "review_sha256")}))
        elif args.assemble:
            if not args.set:
                ap.error("--assemble needs --set")
            out = assemble(scratch, args.set, Path(args.review))
            print(json.dumps({k: out[k] for k in ("aos_commit", "scenes", "reference", "quality", "inputs",
                                                  "review_sha256")}))
        else:
            print(json.dumps(code_only(scratch, Path(args.review))))
        return 0
    except Refused as e:
        print(f"freezepkg: refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
