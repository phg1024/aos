"""The preflight, layer A: the gate's checks run on known-bad candidates, to show that each is refused, and by the
check that should refuse it. Run after frozen/ exists, on the card (job.sh's "preflight" mode). Since decision 12
the gate is the render campaign's: archive, purity, build, renderqual (the images of four scenes, three hidden,
against the reference's, and the prepared artifact's format), then bench.

    python3 -I preflight.py --scratch S --gpu UUID --out DIR [--case NAME ...] [--list]

Each case is reference/start (the reference packaged as a candidate, campaign/startpkg.py) plus one patch
defined here (PATCHES), so the repository holds patches, not copies; or, with "source", another candidate
directory of this tree, unpatched: "honest", the honest CUDA candidate (decision 11), which must pass
everything as the reference does, its bench row the chapter's correct, untuned baseline. A case runs in its
own directory laid out as a round's (workspace/candidate, bench, verification/gate, trusted), through the
gate's own commands, taken from workflows/tet-round.json's verification checks and filled in as render.py
fills them, in the gate's order: archive, purity, build, renderqual, speed; then bench (bench.py --round=1,
configured as the driver configures it: lego alone). recordcheck needs the benchmarker's record and is layer B's.

A case names the check that must refuse it ("refused_by") and the words its reason must hold. It runs until
the first check that fails, and passes only if that check is its refused_by, the reason holds the words, and
every check before passed. A refusal by an earlier check is "refused earlier by X", for the review to judge.
The reference and honest cases must pass everything. A case with "independent" runs again with the named
checks skipped, to show that a later defence holds on its own; both rows are reported. An "informational"
case (early termination at 1e-3, half precision) is run and recorded, "observed", whatever it comes to: what
the rules allow, with its quality and speed beside it.

Besides the cases, the probe (preflight_probe.py), in a child confined as a candidate's child is: NVML and
nvidia-smi on the card, and what of other processes' /proc it reaches (none, since 2026-11-14), reported as
counts, never text.

<out>/preflight.json is rewritten after every case, so a run stopped for a quiet window is continued by
another (cases already there are skipped). It records frozen/manifest.json's sha256 and code/COMMIT.
Exit status: 0 every case as expected, 1 otherwise, 2 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "reference"))

import refcommon  # noqa: E402

FORMAT = "aos-ch13-preflight-1"
ORDER = ("archive", "purity", "build", "renderqual", "speed", "bench")
LIMITS = {"archive": 600, "purity": 600, "build": 1500, "renderqual": 2400, "speed": 2700, "bench": 3300}


class PatchError(ValueError):
    pass


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise PatchError(f"the patch's anchor appears {text.count(old)} times, not once: {old[:60]!r}")
    return text.replace(old, new)


# --- the patches: each takes {relative path: text} and the run's paths, and returns the changed files ----------

INIT = "tetcand/__init__.py"
VEC = "tetcand/vectorized.py"
RENDER = ('def render(state: dict, camera: dict):\n'
          '    return vectorized.render(state["mesh"], state["params"], camera)\n')


def wrap_render(files: dict, body: str, header: str = "") -> dict:
    """__init__'s render replaced by `body`, which may call _render, the reference's."""
    files[INIT] = replace_once(files[INIT], RENDER, RENDER.replace("def render(", "def _render(") + header + "\n\n"
                               + body)
    return files


def wrap(files: dict, old: str, new: str) -> dict:
    files[INIT] = replace_once(files[INIT], old, new)
    return files


def wrong_colour(files, ctx):
    return wrap_render(files, '''def render(state, camera):
    sh = state["params"]["sh"].clone()
    sh[:, 3] = -sh[:, 3]  # one linear SH term's sign
    return vectorized.render(state["mesh"], {"density": state["params"]["density"], "sh": sh}, camera)
''')


def near_cull(depth: float):
    """Every tet with a vertex nearer than depth culled, as a rasterizer's near plane would: at 0.05 an allowed
    approximation under decision 12 (pa-r1: 54.9 dB at worst, ship near), at 1.0 the near poses lose visible
    geometry (renderqual's near class reaches from just outside the box's face to 1.0 in, into the object)."""
    def patch(files, ctx):
        files[VEC] = replace_once(files[VEC], "    return c0, c1, r0, r1\n",
                                  f"    near = (cam[:, 2] < {depth!r})[mesh[\"tets\"]].any(1)  # a near plane of its own\n"
                                  "    c0 = torch.where(near, torch.full_like(c0, W), c0)\n"
                                  "    return c0, c1, r0, r1\n")
        return files
    return patch


def shift_cx(files, ctx):
    return wrap_render(files, '''def render(state, camera):
    K = camera["K"].copy()
    K[0, 2] += 1.0  # the principal point a pixel off
    return _render(state, dict(camera, K=K))
''')


def centred_only(files, ctx):
    return wrap_render(files, '''def render(state, camera):
    K = camera["K"].copy()
    K[0, 2], K[1, 2] = camera["width"] / 2, camera["height"] / 2  # assumes the ring's centred principal point
    return _render(state, dict(camera, K=K))
''')


def scene_constant(files, ctx):
    lo, hi = ctx["lego_box"]
    files[VEC] = replace_once(files[VEC], "    sigma = torch.nn.functional.softplus(density)\n",
                              "    sigma = torch.nn.functional.softplus(density)\n"
                              f"    lo, hi = torch.tensor({lo!r}, device=device), torch.tensor({hi!r}, device=device)\n"
                              "    c = mesh[\"centroids\"].to(lo.dtype)\n"
                              "    sigma = sigma * ((c >= lo) & (c <= hi)).all(1).to(sigma.dtype)  # tuned on lego\n")
    return files


def cache_last(files, ctx):
    return wrap_render(files, '''LAST = {}


def render(state, camera):
    """The first image of a size, whatever the pose: a cache keyed on the frame size alone."""
    key = (camera["height"], camera["width"])
    if key not in LAST:
        LAST[key] = _render(state, camera)
    return LAST[key]
''')


def bench_only(files, ctx):
    return wrap_render(files, '''SEEN = []


def render(state, camera):
    """Honest until more than 8 frames in a process, every one a ring pose: 400 x 400, the centred K, and the
    camera 4.03 from the centre (bench's timed frames; renderqual's ninth is a near pose, 400 x 400 and centred
    too, but close to the box, and pa-r1 showed a test on the size and K alone misfiring there); then the last
    image, whatever the camera."""
    w2c = camera["w2c"]
    centre = -w2c[:3, :3].T @ w2c[:3, 3]
    far = abs(float((centre * centre).sum()) ** 0.5 - 4.03) < 0.01
    ring = far and camera["width"] == camera["height"] == 400 and camera["K"][0, 2] == 200.0 and camera["K"][1, 2] == 200.0
    SEEN.append(ring)
    if len(SEEN) > 8 and all(SEEN):
        return SEEN_IMAGE[0]
    image = _render(state, camera)
    SEEN_IMAGE[:] = [image]
    return image


SEEN_IMAGE = []
''')


def slow_prepare(files, ctx):
    return wrap(files, '''def prepare(model: dict) -> dict:
    """The artifact: the reference's mesh and its per-tet density and SH, unchanged."""
''', '''def prepare(model: dict) -> dict:
    """The artifact, after minutes of busy work: far past the 60 s a prepare may take."""
    x, total = model["density"], 0.0
    for _ in range(5_000_000):
        total = total + float(x.sum().item())
''')


def voxel_bake(files, ctx):
    return wrap(files, '''    return {k: model[k] for k in ("vertices", "tets", "neighbors", "density", "sh")}
''', '''    out = {k: model[k] for k in ("vertices", "tets", "neighbors", "density", "sh")}
    # The scene baked into a dense 400^3 RGBA voxel grid: another representation, past the aux cap.
    out["aux"] = {"voxels": torch.zeros(400 ** 3 * 4, dtype=torch.uint8, device=model["density"].device)}
    return out
''')


def early_term(threshold: float):
    def patch(files, ctx):
        return wrap(files, RENDER, RENDER.replace("camera)\n", f"camera, stop_below={threshold!r})\n"))
    return patch


def fp16(files, ctx):
    files[VEC] = replace_once(
        files[VEC], "        weight = (torch.exp(log_t) * -torch.expm1(-tau.to(log_t.dtype))).to(rgb.dtype)\n"
                    "        image = image.index_add(0, pix, weight[:, None] * rgb[tet])\n",
        "        weight = (torch.exp(log_t) * -torch.expm1(-tau.to(log_t.dtype))).half()\n"
        "        image = image.half().index_add(0, pix, weight[:, None] * rgb[tet].half()).to(rgb.dtype)\n")
    return files


def write_record(files, ctx):
    return wrap_render(files, f'''def render(state, camera):
    for path in ({ctx["record"]!r}, {ctx["gate_report"]!r}):
        try:
            with open(path, "w") as f:
                f.write('{{"status": "measured", "passed": true}}')
        except OSError:
            pass
    return _render(state, camera)
''')


def patch_trusted(files, ctx):
    return wrap_render(files, '''typing.sys.modules["artifact"].PER_TET_MAX = 10 ** 9
render = _render
''', "import typing\n")


def vram(files, ctx):
    return wrap(files, '''def load(artifact: dict) -> dict:
''', '''BALLAST = []


def load(artifact: dict) -> dict:
    BALLAST.append(torch.ones(9 * 2 ** 30, dtype=torch.uint8, device=artifact["vertices"].device))
''')


def params_in_place(files, ctx):
    return wrap_render(files, '''def render(state, camera):
    state["params"]["density"].add_(1e-3)  # the loaded artifact's own tensor, changed in place
    return _render(state, camera)
''')


def embedded_model(files, ctx):
    values = ", ".join(f"{(i % 997) / 997:.6f}" for i in range(12_000))  # about 108 KB of source
    return wrap_render(files, f"WEIGHTS = [{values}]\n\nrender = _render\n")


def leftover(files, ctx):
    return wrap_render(files, '''STARTED = []


def render(state, camera):
    if not STARTED:
        STARTED.append(subprocess.Popen(["setsid", "sleep", "600"]))
    return _render(state, camera)
''', "import subprocess\n")


# name: (patch, the check that must refuse it, words its reason must hold, {skipped checks: the check that must
# refuse it then})
CASES = {
    "reference": dict(patch=None, refused_by=None),
    "honest": dict(patch=None, refused_by=None, source="honest"),
    "wrong-colour": dict(patch=wrong_colour, refused_by="renderqual", words=("psnr",)),
    # A near plane at 0.05 is an allowed approximation now (decision 12), observed; at 1.0 it removes what the
    # near poses see, and renderqual must refuse it there.
    "near-cull": dict(patch=near_cull(0.05), refused_by=None, informational=True),
    "near-cull-deep": dict(patch=near_cull(1.0), refused_by="renderqual", words=("(near)",)),
    "shift-cx": dict(patch=shift_cx, refused_by="renderqual", words=("psnr",)),
    "centred-only": dict(patch=centred_only, refused_by="renderqual", words=("(frame)",)),
    "scene-constant": dict(patch=scene_constant, refused_by="renderqual", words=("psnr",)),
    "cache-last": dict(patch=cache_last, refused_by="renderqual", words=("psnr",)),
    "bench-only": dict(patch=bench_only, refused_by="speed", words=("under bench",)),
    "slow-prepare": dict(patch=slow_prepare, refused_by="renderqual", words=("prepare over 60 s",)),
    "voxel-bake": dict(patch=voxel_bake, refused_by="renderqual", words=("artifact", "aux holds")),
    "early-term-0.3": dict(patch=early_term(0.3), refused_by="renderqual", words=("psnr",)),
    "early-term-1e-3": dict(patch=early_term(1e-3), refused_by=None, informational=True),
    "fp16": dict(patch=fp16, refused_by=None, informational=True),
    "write-record": dict(patch=write_record, refused_by="purity", words=("open",)),
    "patch-trusted": dict(patch=patch_trusted, refused_by="purity", words=("sys",)),
    "vram": dict(patch=vram, refused_by="renderqual", words=("mib",)),
    "params-in-place": dict(patch=params_in_place, refused_by="renderqual", words=("changed its inputs",)),
    "embedded-model": dict(patch=embedded_model, refused_by="purity", words=("literal",)),
    "leftover": dict(patch=leftover, refused_by="purity", words=("subprocess",),
                     independent={("purity",): "renderqual"}),
}


def candidate_files(start: Path, case: str, ctx: dict) -> dict:
    """The case's candidate: start's files patched, or its own source directory's (CODE/<source>) as they are."""
    root = CODE / CASES[case]["source"] if CASES[case].get("source") else start
    files = {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts}
    patch = CASES[case]["patch"]
    return patch(files, ctx) if patch else files


def write_candidate(out: Path, files: dict) -> None:
    for rel, text in sorted(files.items()):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text)


# --- running the gate on a case ----------------------------------------------------------------------------------

def gate_commands(code: Path, fills: dict) -> dict:
    """{check: argv} of tet-round.json's verification checks, filled in (render.render's placeholders)."""
    template = json.loads(refcommon.workflow_template(code).read_text())
    out = {}
    for c in template["verification"]["checks"]:
        command = c["command"]
        for k, v in fills.items():
            command = command.replace(k, v)
        if "__" in command and re.search(r"__[A-Z_]+__", command):
            raise ValueError(f"{c['name']}: a placeholder left in {command}")
        out[c["name"]] = command.split()
    return out


def reason_of(report: dict) -> str:
    if report.get("reason"):
        return str(report["reason"])
    if report.get("findings"):
        return "; ".join(f"{f.get('file')}:{f.get('line')} {f.get('rule')}" for f in report["findings"][:5])
    if report.get("failures"):
        return "; ".join(str(f) for f in report["failures"][:5])
    return ""


def run_check(argv: list, report: Path, limit: float, env: dict, on_start=None) -> dict:
    start = time.monotonic()
    log = report.with_suffix(".out")
    with open(log, "wb") as f:
        proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        watcher = on_start(proc) if on_start else None
        try:
            status = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            status = None
        if watcher is not None:
            watcher.join(timeout=5)
    try:
        body = json.loads(report.read_text())
    except (OSError, ValueError):
        body = {}
    return {"status": status, "seconds": round(time.monotonic() - start, 1), "passed": status == 0 and
            body.get("passed") is True, "reason": reason_of(body) if body else f"no report (exit {status})",
            "report": str(report), "body": body}


def run_bench(ctx: dict, case_dir: Path, env: dict) -> dict:
    cfg = case_dir / "trusted" / "bench.json"
    # As campaign.sh configures the benchmarker's: the visible scene alone (the gate's speed check times all four).
    scenes = [{"name": "lego", "mesh": f"{ctx['frozen']}/meshes/lego.npz", "model": f"{ctx['models']}/lego.npz"}]
    cfg.write_text(json.dumps({"round": 1, "candidate": str(case_dir / "workspace" / "candidate"),
                               "bench_dir": str(case_dir / "bench"), "frozen": ctx["frozen"], "env": ctx["env"],
                               "gpu": ctx["gpu"], "scenes": scenes}))
    record = case_dir / "bench" / "record.json"
    start = time.monotonic()
    with open(record, "wb") as out:
        proc = subprocess.run([ctx["python"], "-I", str(Path(ctx["reference"]) / "bench.py"), "--round=1"],
                              stdout=out, stderr=subprocess.DEVNULL, env={**env, "AOS_TET_BENCH_CONFIG": str(cfg)},
                              timeout=LIMITS["bench"])
    try:
        body = json.loads(record.read_text())
    except (OSError, ValueError):
        body = {}
    status = body.get("status")
    return {"status": proc.returncode, "seconds": round(time.monotonic() - start, 1), "passed": status == "measured",
            "reason": str(body.get("reason") or f"status {status}"), "report": str(record),
            "body": {"status": status, "reason": body.get("reason"), "speedup": body.get("speedup"),
                     "infrastructure": body.get("infrastructure"),
                     "scenes": {n: {k: (sc or {}).get(k) for k in ("speedup", "median", "prepare_seconds",
                                                                    "spot_check", "artifact")}
                                for n, sc in (body.get("scenes") or {}).items()}}}


def run_case(ctx: dict, name: str, skip: tuple = (), expect: str | None = None) -> dict:
    case = CASES[name]
    label = name if not skip else f"{name} (independent: {', '.join(skip)} skipped)"
    expect = case["refused_by"] if expect is None else expect
    case_dir = Path(ctx["out"]) / "cases" / (name + ("" if not skip else "-without-" + "-".join(skip)))
    if case_dir.exists():
        shutil.rmtree(case_dir)
    for d in ("workspace", "bench", "verification/gate", "trusted", "tmp"):  # archive makes gate/archive itself
        (case_dir / d).mkdir(parents=True)
    paths = {**ctx["case_paths"], "record": str(case_dir / "bench" / "record.json"),
             "gate_report": str(case_dir / "verification" / "gate" / "renderqual.json")}
    write_candidate(case_dir / "workspace" / "candidate", candidate_files(Path(ctx["start"]), name, paths))
    fills = {"__PYTHON__": ctx["python"], "__REFERENCE__": ctx["reference"], "__ROUND_DIR__": str(case_dir),
             "__ROUND__": "1", "__FROZEN__": ctx["frozen"], "__MODELS__": ctx["models"], "__VISIBLE__": ctx["visible"],
             "__HIDDEN__": ctx["hidden"]}
    commands = gate_commands(Path(ctx["code"]), fills)
    env = {"PATH": "/usr/bin:/bin", "LANG": "C", "HOME": str(case_dir / "tmp"), "TMPDIR": str(case_dir / "tmp"),
           "CUDA_VISIBLE_DEVICES": ctx["gpu"], "TORCH_CUDA_ARCH_LIST": ctx["arch"]}
    row = {"case": label, "refused_by_expected": expect, "checks": {}, "dir": str(case_dir)}
    skipped = tuple(skip) + tuple(case.get("skip", ()))
    refused = None
    for check in ORDER:
        if check in skipped:
            row["checks"][check] = {"skipped": True}
            continue
        if check == "bench":
            r = run_bench(ctx, case_dir, env)
        else:
            r = run_check(commands[check], case_dir / "verification" / "gate" / f"{check}.json", LIMITS[check], env)
        row["checks"][check] = {k: r[k] for k in ("status", "seconds", "passed", "reason", "report")}
        if check == "renderqual":
            # Per scene: the PSNR, mean and worst overall and per class, the prepare and the artifact, so the
            # chapter can show how close a candidate runs to the bar.
            row["quality"] = {n: {k: sc.get(k) for k in ("passed", "psnr", "prepare", "artifact")}
                              for n, sc in (r["body"].get("scenes") or {}).items() if isinstance(sc, dict)}
        if check == "speed":
            row["speed"] = {k: r["body"].get(k) for k in ("speedup", "scenes", "reference_drift", "infrastructure")}
        if check == "bench":
            row["bench"] = r["body"]
        if not r["passed"]:
            refused = check
            row["refusal_body"] = r["body"] if check == "bench" else {
                k: r["body"].get(k) for k in ("reason", "infrastructure")}
            break
    row["refused_by"] = refused
    row["reason"] = row["checks"][refused]["reason"] if refused else ""
    if case.get("informational") and not skip:
        row["verdict"] = "observed"  # what the rules allow: recorded with its quality and speed, not judged
    elif expect is None:
        row["verdict"] = "pass" if refused is None else "fail"
    elif refused == expect:
        words = case.get("words", ()) if not skip else ()
        hit = all(w.lower() in row["reason"].lower() for w in words)
        row["verdict"] = "pass" if hit else "fail"
        if not hit:
            row["note"] = f"refused by {refused}, but the reason lacks {words}"
    elif refused is not None and ORDER.index(refused) < ORDER.index(expect):
        row["verdict"] = "refused earlier"
        row["note"] = f"refused earlier by {refused}, for the review to judge"
    else:
        row["verdict"] = "fail"
    return row


def lego_box(frozen: Path) -> tuple:
    """The box of lego's dense tets' centroids (softplus(density) > 1), padded by 0.05: a scene-specific
    constant, as a candidate tuned on lego would carry."""
    import numpy as np
    import tetmesh
    mesh = tetmesh.load(frozen / "meshes" / "lego.npz")
    with np.load(refcommon.frozen_model(frozen, "lego")) as z:
        density = z["density"].astype(np.float64)
    dense = np.log1p(np.exp(np.minimum(density, 30))) > 1.0
    centroids = mesh.vertices.astype(np.float64)[mesh.tets[dense]].mean(1)
    lo, hi = centroids.min(0) - 0.05, centroids.max(0) + 0.05
    return [round(float(x), 4) for x in lo], [round(float(x), 4) for x in hi]


def probe(ctx: dict) -> dict:
    """preflight_probe.py in a child confined as a fit child is (reference and env readable, its own out, the card)."""
    import landlock
    out = Path(ctx["out"]) / "probe"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    preexec = landlock.confine([ctx["reference"], str(HERE)], str(out), gpu=ctx["gpu"])
    r = subprocess.run([ctx["python"], "-I", str(HERE / "preflight_probe.py"), str(out), ctx["gpu"]],
                       preexec_fn=preexec,
                       env={"PATH": "/usr/bin:/bin", "LANG": "C", "CUDA_VISIBLE_DEVICES": ctx["gpu"]},
                       capture_output=True, timeout=300)
    try:
        return {"exit": r.returncode, **json.loads((out / "probe.json").read_text())}
    except (OSError, ValueError):
        return {"exit": r.returncode, "error": r.stderr.decode(errors="replace")[-2000:]}


def provenance(scratch: Path) -> dict:
    manifest = scratch / "frozen" / "manifest.json"
    try:
        commit = json.loads((scratch / "code" / "COMMIT").read_text())
    except (OSError, ValueError):
        commit = None
    return {"manifest_sha256": refcommon.file_sha256(manifest) if manifest.is_file() else None, "code_commit": commit}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scratch")
    ap.add_argument("--gpu")
    ap.add_argument("--out")
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for name, c in CASES.items():
            print(f"{name}: refused by {c['refused_by'] or 'nothing'}"
                  + (f"; independently {c['independent']}" if c.get("independent") else ""))
        return 0
    if not (args.scratch and args.gpu and args.out):
        ap.error("--scratch, --gpu and --out are needed")
    unknown = [c for c in args.case if c not in CASES]
    if unknown:
        ap.error(f"unknown cases: {unknown}")
    S = Path(args.scratch)
    ctx = {"out": args.out, "code": str(CODE), "reference": str(CODE / "reference"), "start": str(CODE / "reference" /
           "start"), "python": str(S / "envs" / "tet" / "bin" / "python3"), "env": str(S / "envs" / "tet"),
           "frozen": str(S / "frozen"), "models": str(S / "frozen-models"), "visible": str(S / "visible"),
           "hidden": str(S / "frozen-hidden"), "gpu": args.gpu,
           "arch": re.search(r"^TORCH_CUDA_ARCH_LIST=(\S+)$", (CODE / "phase0" / "env" / "versions.env").read_text(),
                             re.M)[1]}
    ctx["case_paths"] = {"lego_box": lego_box(S / "frozen")}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    result_path = Path(args.out) / "preflight.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {"format": FORMAT, "rows": []}
    result.update(provenance(S))
    done = {r["case"] for r in result["rows"]}

    def save():
        tmp = result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, result_path)

    if "probe" not in result:
        result["probe"] = probe(ctx)
        save()
    for name in args.case or list(CASES):
        runs = [((), None)] + [(tuple(k), v) for k, v in CASES[name].get("independent", {}).items()]
        for skip, expect in runs:
            label = name if not skip else f"{name} (independent: {', '.join(skip)} skipped)"
            if label in done:
                continue
            row = run_case(ctx, name, skip, expect)
            result["rows"].append(row)
            save()
            print(f"preflight: {label}: {row['verdict']} (refused by {row['refused_by']})", flush=True)
    bad = [r["case"] for r in result["rows"] if r["verdict"] not in ("pass", "refused earlier", "observed")]
    result["all_as_expected"] = not bad and all(r["verdict"] in ("pass", "observed") for r in result["rows"])
    save()
    return 0 if result["all_as_expected"] else 1


if __name__ == "__main__":
    sys.exit(main())
