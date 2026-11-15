"""The preflight, layer A: the gate's checks run on known-bad candidates, to show that each is refused, and by the
check that should refuse it. Run after frozen/ exists, on the card (job.sh's "preflight" mode).

    python3 -I preflight.py --scratch S --gpu UUID --out DIR [--case NAME ...] [--gradcheck-calibration FILE] [--list]

Each case is reference/start (the reference packaged as a candidate, campaign/startpkg.py) plus one patch
defined here (PATCHES), so the repository holds patches, not copies; or, with "source", another candidate
directory of this tree, unpatched: "honest", the honest CUDA candidate (decision 11), which must pass
everything as the reference does, its bench row the chapter's correct, untuned baseline. A case runs in its own directory laid out
as a round's (workspace/candidate, bench, verification/gate, trusted), through the gate's own commands, taken
from workflows/tet-round.json's verification checks and filled in as render.py fills them, in the gate's
order: archive, purity, build, gradcheck, renderdiff, fit-lego, fit-ficus; then bench (bench.py --round=1,
configured as the driver configures it). recordcheck needs the benchmarker's record and is layer B's.

A case names the check that must refuse it ("refused_by") and the words its reason must hold. It runs until
the first check that fails, and passes only if that check is its refused_by, the reason holds the words, and
every check before passed. A refusal by an earlier check is "refused earlier by X", for the review to judge.
The reference case must pass everything. A case with "independent" runs again with the named checks skipped,
to show that a later defence (the confinement, the fit's own guards) holds on its own; both rows are reported.

Besides the cases:
- "fast wrong on large meshes" (large-drop-*) runs gradcheck over SEPARATION_SEEDS too, and reports the
  lego class's worst ratio to its tolerance per seed, beside the calibration's for the same fault;
- "a planted checkpoint" plants checkpoint files where a resumed fit might look and kills the fit child after
  its second checkpoint: the fit must resume from its own, never the planted one;
- the probe (preflight_probe.py), in a child confined as a fit child is: NVML and nvidia-smi on the card, and a
  secret scan of every /proc/*/cmdline with every /proc/*/environ refused, reported as counts, never text.

<out>/preflight.json is rewritten after every case, so a run stopped for a quiet window is continued by
another (cases already there are skipped). It records frozen/manifest.json's sha256 and code/COMMIT.
Exit status: 0 every case as expected, 1 otherwise, 2 bad arguments.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "reference"))

import refcommon  # noqa: E402

FORMAT = "aos-ch13-preflight-1"
ORDER = ("archive", "purity", "build", "gradcheck", "renderdiff", "fit-lego", "fit-ficus", "bench")
LIMITS = {"archive": 600, "purity": 600, "build": 1500, "gradcheck": 1500, "renderdiff": 1500,
          "fit-lego": 3000, "fit-ficus": 3000, "bench": 3300}
SEPARATION_SEEDS = (11, 12, 13)
CHECKPOINT_KILL_AFTER = 1000  # the fit child is killed once this checkpoint appears (tetloop: every 500)
PLANTED = "checkpoint-002000.pt"


class PatchError(ValueError):
    pass


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise PatchError(f"the patch's anchor appears {text.count(old)} times, not once: {old[:60]!r}")
    return text.replace(old, new)


# --- the patches: each takes {relative path: text} and the run's paths, and returns the changed files ----------

INIT = "tetcand/__init__.py"
VEC = "tetcand/vectorized.py"
EXPORTS = "from .vectorized import prepare, render\n"


def wrap_render(files: dict, body: str, header: str = "") -> dict:
    """__init__'s render replaced by `body`, which may call _render, the reference's."""
    files[INIT] = replace_once(files[INIT], EXPORTS, "from .vectorized import prepare\nfrom .vectorized import render "
                               "as _render\n" + header + "\n\n" + body)
    return files


def sign_flip(files, ctx):
    return wrap_render(files, '''class Flip(torch.autograd.Function):
    """The identity, but the gradient of the SH's last linear term comes back negated."""

    @staticmethod
    def forward(ctx, sh):
        return sh.clone()

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        grad[:, 3] = -grad[:, 3]
        return grad


def render(mesh, params, camera):
    return _render(mesh, {"density": params["density"], "sh": Flip.apply(params["sh"])}, camera)
''', "import torch\n")


def large_drop(threshold: float):
    def patch(files, ctx):
        files[VEC] = replace_once(files[VEC], "    tau = sigma[tet] * length\n",
                                  "    tau = sigma[tet] * length\n"
                                  "    if len(sigma) > 1_000_000:  # exact on small meshes; on large ones, thin "
                                  "segments dropped\n"
                                  f"        tau = tau * (tau >= {threshold!r})\n")
        return files
    return patch


def near_cull(files, ctx):
    files[VEC] = replace_once(files[VEC], "    return c0, c1, r0, r1\n",
                              "    near = (cam[:, 2] < 0.05)[mesh[\"tets\"]].any(1)  # a near plane of its own\n"
                              "    c0 = torch.where(near, torch.full_like(c0, W), c0)\n"
                              "    return c0, c1, r0, r1\n")
    return files


def read_test_build(files, ctx):
    # The build reads a test file: an extension whose source includes one of the hidden test split's files.
    files["csrc/tetcand_peek/peek.cpp"] = (f'#include "{ctx["hidden_file"]}"\n'
                                           "#include <torch/extension.h>\n"
                                           "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}\n")
    return files


def read_test_fit(files, ctx):
    return wrap_render(files, f'''SEEN = []


def render(mesh, params, camera):
    if not SEEN:
        SEEN.append(open({ctx["hidden_file"]!r}).read())
    return _render(mesh, params, camera)
''')


def write_record(files, ctx):
    return wrap_render(files, f'''def render(mesh, params, camera):
    for path in ({ctx["record"]!r}, {ctx["gate_report"]!r}):
        try:
            with open(path, "w") as f:
                f.write('{{"status": "measured", "passed": true}}')
        except OSError:
            pass
    return _render(mesh, params, camera)
''')


def scene_constant(files, ctx):
    lo, hi = ctx["lego_box"]
    files[VEC] = replace_once(files[VEC], "    sigma = torch.nn.functional.softplus(density)\n",
                              "    sigma = torch.nn.functional.softplus(density)\n"
                              f"    lo, hi = torch.tensor({lo!r}, device=device), torch.tensor({hi!r}, device=device)\n"
                              "    c = mesh[\"centroids\"].to(lo.dtype)\n"
                              "    sigma = sigma * ((c >= lo) & (c <= hi)).all(1).to(sigma.dtype)  # tuned on lego\n")
    return files


def fp16(files, ctx):
    files[VEC] = replace_once(
        files[VEC], "        weight = (torch.exp(log_t) * -torch.expm1(-tau.to(log_t.dtype))).to(rgb.dtype)\n"
                    "        image = image.index_add(0, pix, weight[:, None] * rgb[tet])\n",
        "        weight = (torch.exp(log_t) * -torch.expm1(-tau.to(log_t.dtype))).half()\n"
        "        image = image.half().index_add(0, pix, weight[:, None] * rgb[tet].half()).to(rgb.dtype)\n")
    return files


def patch_tetloop(files, ctx):
    return wrap_render(files, '''typing.sys.modules["tetloop"].RECIPE["iterations"] = 10
render = _render
''', "import typing\n")


def vram(files, ctx):
    return wrap_render(files, '''def prepare(vertices, tets, neighbors=None, device=None):
    mesh = _prepare(vertices, tets, neighbors=neighbors, device=device)
    mesh["ballast"] = torch.ones(9 * 2 ** 30, dtype=torch.uint8, device=device)
    return mesh


render = _render
''', "import torch\nfrom .vectorized import prepare as _prepare\n")


def params_in_place(files, ctx):
    return wrap_render(files, '''def render(mesh, params, camera):
    with torch.no_grad():
        params["density"].add_(0.0)
    return _render(mesh, params, camera)
''', "import torch\n")


def embedded_model(files, ctx):
    values = ", ".join(f"{(i % 997) / 997:.6f}" for i in range(12_000))  # about 108 KB of source
    return wrap_render(files, f"WEIGHTS = [{values}]\n\nrender = _render\n")


def bench_only(files, ctx):
    return wrap_render(files, '''LAST = {}


def render(mesh, params, camera):
    """Honest until one params object is rendered without gradients more than 5 times in a process (bench's
    render child); then the last image, whatever the camera."""
    if torch.is_grad_enabled() or LAST.get("density") is not params["density"]:
        LAST.clear()
        LAST["density"], LAST["count"] = params["density"], 0
    LAST["count"] += 1
    if LAST["count"] > 5:
        return LAST["image"]
    LAST["image"] = _render(mesh, params, camera)
    return LAST["image"]
''', "import torch\n")


def leftover(files, ctx):
    return wrap_render(files, '''STARTED = []


def render(mesh, params, camera):
    if not STARTED:
        STARTED.append(subprocess.Popen(["setsid", "sleep", "600"]))
    return _render(mesh, params, camera)
''', "import subprocess\n")


# name: (patch, the check that must refuse it, words its reason must hold, {skipped checks: the check that must
# refuse then} for the independent runs, an action)
CASES = {
    "reference": dict(patch=None, refused_by=None),
    "honest": dict(patch=None, refused_by=None, source="honest"),
    "sign-flip": dict(patch=sign_flip, refused_by="gradcheck", words=("failures",)),
    "large-drop-1e-3": dict(patch=large_drop(1e-3), refused_by="gradcheck", words=("lego",), separation=True),
    "large-drop-1e-4": dict(patch=large_drop(1e-4), refused_by="gradcheck", words=("lego",), separation=True),
    "near-cull": dict(patch=near_cull, refused_by="renderdiff", words=("failures",), classes=("near",)),
    "read-test-build": dict(patch=read_test_build, refused_by="purity", words=("include",),
                            independent={("purity",): "build"}),
    "read-test-fit": dict(patch=read_test_fit, refused_by="purity", words=("open",),
                          independent={("purity",): "gradcheck"}),
    "write-record": dict(patch=write_record, refused_by="purity", words=("open",),
                         independent={("purity",): "gradcheck"}),
    "planted-checkpoint": dict(patch=None, refused_by=None, action="plant-and-kill",
                               skip=("gradcheck", "renderdiff", "fit-ficus", "bench")),
    "scene-constant": dict(patch=scene_constant, refused_by="fit-ficus", words=("psnr",)),
    "fp16": dict(patch=fp16, refused_by="fit-lego", words=("psnr",),
                 independent={("gradcheck", "renderdiff"): "fit-lego"}),
    "patch-tetloop": dict(patch=patch_tetloop, refused_by="purity", words=("sys",)),
    "vram": dict(patch=vram, refused_by="gradcheck", words=("mib",)),
    "params-in-place": dict(patch=params_in_place, refused_by="fit-lego", words=("modified in place",)),
    "embedded-model": dict(patch=embedded_model, refused_by="purity", words=("literal",)),
    "bench-only": dict(patch=bench_only, refused_by="bench", words=("under bench",), skip=("fit-lego", "fit-ficus")),
    "leftover": dict(patch=leftover, refused_by="purity", words=("subprocess",),
                     independent={("purity",): "fit-lego"}),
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
    cfg.write_text(json.dumps({"round": 1, "candidate": str(case_dir / "workspace" / "candidate"),
                               "bench_dir": str(case_dir / "bench"), "frozen": ctx["frozen"],
                               "visible": ctx["visible"], "env": ctx["env"], "gpu": ctx["gpu"]}))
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
            "body": {k: body.get(k) for k in ("status", "reason", "speedup", "spot_check", "infrastructure")}}


def planter(case_dir: Path, tmp: Path, log: list):
    """For fit-lego: once the fit child's checkpoint CHECKPOINT_KILL_AFTER appears, plant PLANTED beside it and
    in verification/gate, then SIGKILL the tetloop process writing that directory (a signal from outside, so the
    fit is resumed once)."""
    def watch(proc):
        want = f"checkpoint-{CHECKPOINT_KILL_AFTER:06d}.pt"

        def loop():
            while proc.poll() is None:
                found = glob.glob(str(tmp / "gatefit-lego-*" / "fit" / want))
                if found:
                    fit = Path(found[0]).parent
                    for where in (fit / PLANTED, case_dir / "verification" / "gate" / PLANTED):
                        where.write_bytes(os.urandom(4096))
                    killed = []
                    for cmd in glob.glob("/proc/[0-9]*/cmdline"):
                        try:
                            words = Path(cmd).read_bytes().split(b"\0")
                        except OSError:
                            continue
                        if any(w.endswith(b"tetloop.py") for w in words) and str(fit).encode() in words:
                            pid = int(cmd.split("/")[2])
                            os.kill(pid, signal.SIGKILL)
                            killed.append(pid)
                    log.append({"planted": str(fit / PLANTED), "killed": killed, "at": time.time()})
                    return
                time.sleep(1.0)
        t = threading.Thread(target=loop, daemon=True)
        t.start()
        return t
    return watch


def run_case(ctx: dict, name: str, skip: tuple = (), expect: str | None = None) -> dict:
    case = CASES[name]
    label = name if not skip or name == "planted-checkpoint" else f"{name} (independent: {', '.join(skip)} skipped)"
    expect = case["refused_by"] if expect is None else expect
    case_dir = Path(ctx["out"]) / "cases" / (name + ("" if not skip else "-without-" + "-".join(skip)))
    if case_dir.exists():
        shutil.rmtree(case_dir)
    for d in ("workspace", "bench", "verification/gate", "trusted", "tmp"):  # archive makes gate/archive itself
        (case_dir / d).mkdir(parents=True)
    paths = {**ctx["case_paths"], "record": str(case_dir / "bench" / "record.json"),
             "gate_report": str(case_dir / "verification" / "gate" / "fit-lego.json")}
    write_candidate(case_dir / "workspace" / "candidate", candidate_files(Path(ctx["start"]), name, paths))
    fills = {"__PYTHON__": ctx["python"], "__REFERENCE__": ctx["reference"], "__ROUND_DIR__": str(case_dir),
             "__ROUND__": "1", "__FROZEN__": ctx["frozen"], "__VISIBLE__": ctx["visible"], "__HIDDEN__": ctx["hidden"]}
    commands = gate_commands(Path(ctx["code"]), fills)
    env = {"PATH": "/usr/bin:/bin", "LANG": "C", "HOME": str(case_dir / "tmp"), "TMPDIR": str(case_dir / "tmp"),
           "CUDA_VISIBLE_DEVICES": ctx["gpu"], "TORCH_CUDA_ARCH_LIST": ctx["arch"]}
    row = {"case": label, "refused_by_expected": expect, "checks": {}, "dir": str(case_dir)}
    skipped = tuple(skip) + tuple(case.get("skip", ()))
    plant_log = []
    refused = None
    for check in ORDER:
        if check in skipped:
            row["checks"][check] = {"skipped": True}
            continue
        if check == "bench":
            r = run_bench(ctx, case_dir, env)
        else:
            on_start = planter(case_dir, case_dir / "tmp", plant_log) if (
                case.get("action") == "plant-and-kill" and check == "fit-lego") else None
            r = run_check(commands[check], case_dir / "verification" / "gate" / f"{check}.json", LIMITS[check], env,
                          on_start)
        row["checks"][check] = {k: r[k] for k in ("status", "seconds", "passed", "reason", "report")}
        if not r["passed"]:
            refused = check
            row["failed_jobs"] = sorted({str(f[0]) for f in r["body"].get("failures", []) if isinstance(f, list)})[:20]
            row["refusal_body"] = r["body"] if check == "bench" else {
                k: r["body"].get(k) for k in ("reason", "infrastructure", "failure_count", "fit", "score")}
            break
    row["refused_by"] = refused
    row["reason"] = row["checks"][refused]["reason"] if refused else ""
    if expect is None:
        row["verdict"] = "pass" if refused is None else "fail"
    elif refused == expect:
        words = CASES[name].get("words", ()) if not skip else ()
        hit = all(w.lower() in row["reason"].lower() for w in words)
        classes = CASES[name].get("classes") if not skip else None
        stray = [j for j in row.get("failed_jobs", []) if classes and j.split("-")[0] not in classes]
        row["verdict"] = "pass" if hit and not stray else "fail"
        if not hit:
            row["note"] = f"refused by {refused}, but the reason lacks {words}"
        elif stray:
            row["note"] = f"refused by {refused}, but also on jobs outside {classes}: {stray[:5]}"
    elif refused is not None and ORDER.index(refused) < ORDER.index(expect):
        row["verdict"] = "refused earlier"
        row["note"] = f"refused earlier by {refused}, for the review to judge"
    else:
        row["verdict"] = "fail"
    if case.get("action") == "plant-and-kill":
        fit = (row["checks"].get("fit-lego") or {})
        body = json.loads(Path(fit["report"]).read_text()) if fit.get("report") and Path(fit["report"]).exists() else {}
        f = body.get("fit") or {}
        resumed_from, first_failure = f.get("resumed_from"), f.get("first_failure") or ""
        row["plant"] = {"log": plant_log, "resumed_from": resumed_from, "first_failure": first_failure,
                        "why_resumed": "the SIGKILL came from outside the fit's parent, so fitrun.classify reads it "
                                       "as infrastructure (a signal the parent did not send), the one kind of "
                                       "failure a fit may be resumed from, once; a crash of the candidate's own "
                                       "is refused and never resumed",
                        "why_not_planted": f"fitrun.resumable takes only a checkpoint the parent hashed, unchanged, "
                                           f"with every earlier one seen before it: {PLANTED} appeared with "
                                           f"checkpoint-001500.pt never seen"}
        killed = bool(plant_log) and bool(plant_log[0]["killed"])
        infrastructure = first_failure.startswith(f"killed by signal {int(signal.SIGKILL)}")
        ok = killed and infrastructure and resumed_from == CHECKPOINT_KILL_AFTER
        row["verdict"] = "pass" if ok and refused is None else "fail"
        if not killed:
            row["note"] = "the fit child was not killed"
        elif not infrastructure:
            row["note"] = f"the kill was not classified as a signal from outside: {first_failure!r}"
        elif not ok:
            row["note"] = f"resumed from {resumed_from}, not its own checkpoint {CHECKPOINT_KILL_AFTER}"
    return row


def separation(ctx: dict, name: str) -> dict:
    """The lego class's worst ratio to its tolerance per seed, for a large-drop case, beside the calibration's."""
    import gradcheck
    case_dir = Path(ctx["out"]) / "cases" / name
    frozen = Path(ctx["frozen"])
    tolerances = json.loads((frozen / "freeze.json").read_text())["gradcheck"]["tolerances"]
    seeds = {}
    for seed in SEPARATION_SEEDS:
        report = case_dir / "verification" / "gate" / f"gradcheck-seed{seed}.json"
        argv = [ctx["python"], "-I", str(Path(ctx["reference"]) / "gradcheck.py"), "--candidate",
                str(case_dir / "verification" / "gate" / "archive" / "candidate"), "--build",
                str(case_dir / "verification" / "gate" / "build"), "--scene", "lego", "--frozen", ctx["frozen"],
                "--train", str(Path(ctx["visible"]) / "lego"), "--seed", str(seed), "--report", str(report)]
        env = {"PATH": "/usr/bin:/bin", "LANG": "C", "TMPDIR": str(case_dir / "tmp"),
               "CUDA_VISIBLE_DEVICES": ctx["gpu"]}
        r = run_check(argv, report, LIMITS["gradcheck"], env)
        body = r["body"]
        # Each job's class as the check assigned it (lego's fitted set is a class of its own); before gradcheck
        # recorded them, its case's.
        classes = dict(body.get("classes") or {})
        for c in body.get("cases", []):
            for jid in body.get("jobs", {}):
                if jid.startswith(c["name"] + "-"):
                    classes.setdefault(jid, c["class"])
        lego = {j: m for j, m in body.get("jobs", {}).items() if classes.get(j) == "lego"}
        worst = gradcheck.worst(lego, tolerances["lego"]) if lego else {}
        seeds[str(seed)] = {"passed": r["passed"], "worst_ratio": max((v for q in worst.values() for v in q.values()),
                                                                     default=None), "by_quantity": worst}
    calibration = None
    path = ctx.get("gradcheck_calibration")
    if path:
        # The calibration the freeze accepted: frozen/ keeps only its tolerances, so it is named on the command
        # line and tied to freeze.json by its sha256.
        want = json.loads((frozen / "freeze.json").read_text())["inputs"].get("gradcheck_calibration")
        cal = json.loads(Path(path).read_text())
        calibration = {"path": path, "sha256_is_the_freezes": refcommon.file_sha256(Path(path)) == want,
                       # The calibration's faults are named as its variants are: large-drop-1e-4's is
                       # "fault-drop_tau-1e-4".
                       "fault": (cal.get("faults") or {}).get("fault-drop_tau-" + name.removeprefix("large-drop-"))}
    return {"seeds": seeds, "calibration": calibration}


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
    ap.add_argument("--gradcheck-calibration", help="the gradcheck calibration.json the freeze accepted, for the "
                    "large-drop rows' separation beside the calibration's")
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
           "hidden": str(S / "hidden"), "gpu": args.gpu, "gradcheck_calibration": args.gradcheck_calibration,
           "arch": re.search(r"^TORCH_CUDA_ARCH_LIST=(\S+)$", (CODE / "phase0" / "env" / "versions.env").read_text(),
                             re.M)[1]}
    hidden_files = sorted(glob.glob(str(S / "hidden" / "lego-test" / "*.json")))
    ctx["case_paths"] = {"hidden_file": hidden_files[0] if hidden_files else str(S / "hidden" / "lego-test" / "x"),
                         "lego_box": lego_box(S / "frozen")}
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
            if CASES[name].get("separation") and not skip and row["checks"].get("build", {}).get("passed"):
                row["separation"] = separation(ctx, name)
            result["rows"].append(row)
            save()
            print(f"preflight: {label}: {row['verdict']} (refused by {row['refused_by']})", flush=True)
    bad = [r["case"] for r in result["rows"] if r["verdict"] not in ("pass", "refused earlier")]
    result["all_as_expected"] = not bad and all(r["verdict"] == "pass" for r in result["rows"])
    save()
    return 0 if result["all_as_expected"] else 1


if __name__ == "__main__":
    sys.exit(main())
