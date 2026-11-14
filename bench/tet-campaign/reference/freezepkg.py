"""The freeze: what the campaign measures against, assembled once from reviewed inputs, and checked
before every round.

    python3 -I freezepkg.py --assemble --scratch S --set NAME --review REVIEW.json
    python3 -I freezepkg.py --code-only --scratch S --review REVIEW.json
    python3 -I freezepkg.py --check --scratch S [--code DIR]

--assemble writes <S>/frozen/ and <S>/frozen-models/, neither of which may exist, from:
- the freeze set <S>/phase1/freeze/<set>/: lego.json and ficus.json (gatefit --freeze: SEEDS fits each,
  lego's short fits and render runs) and lego-model.npz (seed 0's fit);
- the two calibrations, gradcheck's and renderdiff's calibration.json, each measured on the fitted model
  (its fitted_sha256 is the review's model_lego);
- the review (REVIEW_FORMAT), which accepts each of those by sha256 (ACCEPT) and names the calibrations'
  paths relative to <S> ("paths"); an input that does not hash
  to what the review accepts is refused, and so is a calibration finding or review item the review's notes
  do not answer by key, a non-empty tolerance_overrides, and a code tree whose COMMIT is dirty.
Into frozen/:
- meshes/lego.npz and meshes/ficus.npz, built again (hull.py) from the staged train splits and refused
  unless they hash to freeze-size.json's and the freeze set's;
- freeze.json: "reference" (the fits' medians and every raw time), "quality" (the thresholds, recomputed
  from the raw fits and refused if they differ from the set's), "gradcheck" and "renderdiff" (each
  calibration's "proposed" block, verbatim), "measured_code" (the sha256 of every file in MEASURED),
  "inputs" (every input's sha256), the review's sha256 and the code's commit;
- manifest.json (manifest()): the sha256 of every code file in CODE, every file in frozen/ but itself, and
  every file in frozen-models/; the commit, and the code updates since the freeze.
And into frozen-models/ (which only the benchmarker and the verifier mount): lego.npz, the fitted model,
checked as scorechild checks a model. Every file is then 0444 and every directory 0555.

--code-only, for a code change outside MEASURED (purity's rules, the driver): the review names the update
(code_update: commit and reason); <S>/frozen.next/ gets the same data, byte for byte, and a new manifest
with the update appended, after checking that MEASURED's hashes are still freeze.json's. The operator moves
frozen/ aside and frozen.next/ into its place. A change inside MEASURED needs a new freeze set.

--check (campaign.sh, before every round; exit 5 refuses the round): every file the manifest names hashes
as it says; no other file is in frozen/, frozen-models/ or the code's CODE directories; every mode is
still read-only; code/COMMIT is the manifest's; the synced MEASURED files hash as freeze.json's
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

FORMAT = "aos-ch13-freeze-1"
MANIFEST_FORMAT = "aos-ch13-manifest-1"
REVIEW_FORMAT = "aos-ch13-review-1"
SEEDS = list(range(10))
SHORT = list(range(10))
RENDERS = 10
# What the manifest covers, relative to <S>/code: directories whole (no __pycache__), and single files.
CODE_DIRS = ("reference", "campaign", "node")
CODE_FILES = ("phase0/env/versions.env", "workflows/tet-round.json")
# The timing and scoring path: a change here invalidates the freeze's measurements.
MEASURED_FILES = ("reference/tetloop.py", "reference/hull.py", "reference/tetmesh.py", "reference/fitrun.py",
                  "reference/renderchild.py", "reference/gradchild.py", "reference/scorechild.py",
                  "reference/quality.py", "reference/blender.py", "reference/landlock.py", "reference/memcap.py",
                  "phase0/env/versions.env")
MEASURED_DIRS = ("reference/tetref",)
ACCEPT = ("gradcheck_calibration", "renderdiff_calibration", "freeze_lego", "freeze_ficus", "model_lego")
# The noise floor (reference_block): max(2%, 3 coefficients of variation of the reference's lego fits).
MIN_IMPROVEMENT_FLOOR, NOISE_CVS = 0.02, 3.0
REQUIRED = (("reference", "fit_lego_seconds"), ("reference", "min_improvement"), ("reference", "short_fit_lego_seconds"),
            ("reference", "render_ms"),
            ("quality", "lego"), ("quality", "ficus"), ("gradcheck", "tolerances"), ("renderdiff", "tolerances"),
            ("measured_code",))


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
    """A CODE_FILES file: in the synced tree, or, for the round template, at a repository checkout's root."""
    import refcommon
    return refcommon.workflow_template(code) if rel == "workflows/tet-round.json" else code / rel


def code_hashes(code: Path) -> dict:
    out = {}
    for d in CODE_DIRS:
        for rel in files_under(code / d):
            out[f"{d}/{rel}"] = sha256(code / d / rel)
    for f in CODE_FILES:
        out[f] = sha256(code_file(code, f))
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


def manifest(scratch: Path, commit: str, updates: list, frozen: Path | None = None, code: Path | None = None) -> dict:
    frozen = frozen or scratch / "frozen"
    return {"format": MANIFEST_FORMAT, "commit": commit, "code_updates": updates,
            "code": code_hashes(code or scratch / "code"),
            "frozen": {k: v for k, v in tree_hashes(frozen).items() if k != "manifest.json"},
            "models": tree_hashes(scratch / "frozen-models")}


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


def reference_block(lego: dict, ficus: dict) -> dict:
    import gatefit
    for rec, scene in ((lego, "lego"), (ficus, "ficus")):
        if sorted(r["seed"] for r in rec.get("fits", [])) != SEEDS:
            raise Refused(f"the {scene} freeze set has fits for seeds {sorted(r['seed'] for r in rec.get('fits', []))}")
        again = gatefit.thresholds(rec["fits"])
        if any(abs(again[k] - rec.get("quality", {}).get(k, float("nan"))) > 1e-12 for k in again):
            raise Refused(f"the {scene} freeze set's thresholds do not recompute from its fits")
    if sorted(r["seed"] for r in lego.get("short", [])) != SHORT:
        raise Refused("lego's short fits are not all there")
    if len(lego.get("render", [])) < RENDERS:
        raise Refused("lego's render runs are not all there")
    fits = [r["wall_seconds"] for r in lego["fits"]]
    cv = statistics.stdev(fits) / statistics.mean(fits)
    return {"fit_lego_seconds": statistics.median(fits),
            # The campaign's noise floor: a new best must beat the best by at least this fraction of its fit
            # time, and rounds that each improve by less count toward the plateau (campaign/ledger.py).
            "fit_lego_cv": cv, "min_improvement": max(MIN_IMPROVEMENT_FLOOR, NOISE_CVS * cv),
            "fit_ficus_seconds": statistics.median(r["wall_seconds"] for r in ficus["fits"]),
            "short_fit_lego_seconds": statistics.median(r["wall_seconds"] for r in lego["short"]),
            "render_ms": statistics.median(r["median"] for r in lego["render"]),
            "raw": {"fit_lego": [r["wall_seconds"] for r in lego["fits"]],
                    "fit_ficus": [r["wall_seconds"] for r in ficus["fits"]],
                    "short_fit_lego": [r["wall_seconds"] for r in lego["short"]],
                    "render_lego_ms": [r["median"] for r in lego["render"]]}}


def build_meshes(scratch: Path, into: Path, lego: dict, ficus: dict) -> dict:
    import hull
    import tetmesh
    size = json.loads((Path(__file__).resolve().parent / "freeze-size.json").read_text())["scenes"]
    out = {}
    for scene, train, rec in (("lego", scratch / "visible" / "lego", lego), ("ficus", scratch / "hidden" / "ficus", ficus)):
        mesh = hull.build(train, scene, hull.POINTS)
        sha = mesh.meta["sha256"]
        if sha != size[scene]["mesh_sha256"] or sha != rec.get("mesh_sha256"):
            raise Refused(f"{scene}'s mesh is {sha[:12]}: not freeze-size.json's or the freeze set's")
        tetmesh.save(mesh, into / f"{scene}.npz")
        out[scene] = sha
    return out


def assemble(scratch: Path, set_name: str, review_path: Path, build=build_meshes) -> dict:
    frozen, models = scratch / "frozen", scratch / "frozen-models"
    for d in (frozen, models):
        if d.exists() or d.is_symlink():
            raise Refused(f"{d} exists: a freeze is made once; move it aside to make another")
    code = scratch / "code"
    commit = read_commit(code)
    if commit.get("dirty"):
        raise Refused("the synced code is from a dirty tree: a freeze must name a commit")
    review = load_review(review_path)
    fset = scratch / "phase1" / "freeze" / set_name
    lego = json.loads(accepted(review, "freeze_lego", fset / "lego.json").read_text())
    ficus = json.loads(accepted(review, "freeze_ficus", fset / "ficus.json").read_text())
    model = accepted(review, "model_lego", fset / "lego-model.npz")
    cal = {}
    for key, name in (("gradcheck_calibration", "gradcheck"), ("renderdiff_calibration", "renderdiff")):
        rel = (review.get("paths") or {}).get(key)
        if not rel or os.path.isabs(rel) or ".." in Path(rel).parts:
            raise Refused(f"the review names no path inside the scratch for {key}")
        path = scratch / rel
        cal[name] = json.loads(accepted(review, key, path).read_text())
        answered(review, cal[name], name)
        # The gate adds the fitted model to both checks' lego cases, so their tolerances must be measured on it.
        if cal[name].get("fitted_sha256") != review["accept"]["model_lego"]:
            got = cal[name].get("fitted_sha256")
            raise Refused(f"the {name} calibration was measured on " + (f"fitted model {got[:12]}" if got else
                          "no fitted model") + f", not the frozen lego model {review['accept']['model_lego'][:12]}")
    reference = reference_block(lego, ficus)
    code_part = code_hashes(code)
    frozen.mkdir()
    models.mkdir()
    (frozen / "meshes").mkdir()
    meshes = build(scratch, frozen / "meshes", lego, ficus)
    import scorechild
    import tetloop
    import tetmesh
    lego_mesh = tetmesh.load(frozen / "meshes" / "lego.npz")
    scorechild.check_model(model, lego_mesh, {"recipe": tetloop.RECIPE, "mesh_sha256": meshes["lego"],
                                              "max_bytes": 52 * len(lego_mesh.tets) + (1 << 20)})
    shutil.copyfile(model, models / "lego.npz")
    freeze = {"format": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "aos_commit": commit["commit"],
              "set": set_name, "reference": reference,
              "quality": {"lego": lego["quality"], "ficus": ficus["quality"]},
              "gradcheck": cal["gradcheck"]["proposed"]["gradcheck"],
              "renderdiff": cal["renderdiff"]["proposed"]["renderdiff"],
              "measured_code": measured(code_part), "meshes": meshes, "models": {"lego": sha256(models / "lego.npz")},
              "inputs": {k: review["accept"][k] for k in ACCEPT}, "review_sha256": sha256(review_path)}
    (frozen / "freeze.json").write_text(json.dumps(freeze, indent=1, sort_keys=True) + "\n")
    (frozen / "manifest.json").write_text(
        json.dumps(manifest(scratch, commit["commit"], []), indent=1, sort_keys=True) + "\n")
    read_only(frozen)
    read_only(models)
    return freeze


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
    frozen, models, code = scratch / "frozen", scratch / "frozen-models", code or scratch / "code"
    problems = []
    try:
        m = json.loads((frozen / "manifest.json").read_text())
        freeze = json.loads((frozen / "freeze.json").read_text())
    except (OSError, ValueError) as e:
        return [f"no readable manifest or freeze.json: {e}"]
    if m.get("format") != MANIFEST_FORMAT or freeze.get("format") != FORMAT:
        problems.append("the manifest's or freeze.json's format is not this script's")
    for part, root, want in (("code", code, m.get("code", {})), ("frozen", frozen, m.get("frozen", {})),
                             ("models", models, m.get("models", {}))):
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
    for root in (frozen, models):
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
    for path in REQUIRED:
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
        if args.assemble:
            if not args.set:
                ap.error("--assemble needs --set")
            out = assemble(scratch, args.set, Path(args.review))
            print(json.dumps({k: out[k] for k in ("aos_commit", "reference", "quality", "inputs", "review_sha256")}))
        else:
            print(json.dumps(code_only(scratch, Path(args.review))))
        return 0
    except Refused as e:
        print(f"freezepkg: refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
