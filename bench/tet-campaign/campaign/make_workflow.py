"""Writes workflows/tet-round.json, the template of one round of the Chapter 13 tet campaign.

The prompts and the authority live here as Python so they read as prose; the
JSON is generated and checked in. Run it after any change:

    python3 bench/tet-campaign/campaign/make_workflow.py

With --limit it writes nothing and prints a round's outer limit in seconds
(round_limit_seconds), which the driver uses.

render.py fills the placeholders for one round, all absolute paths on the
node but the round number and the card:

    __ROUND_DIR__  the round's directory       __REFERENCE__  the trusted package (reference/)
    __ROUND__      the round number            __PYTHON__     the tet env's python3
    __ENV__        the tet env                 __FROZEN__     meshes, recipe and thresholds from the freeze
    __MODELS__     the freeze's fitted models: the benchmarker and the verifier only, never the writer
    __VISIBLE__    lego's train views          __HIDDEN__     lego's test views and all of ficus
    __GPU_UUID__   the 2080 Ti's UUID

Every gate check prints its JSON report on stdout and nothing on stderr, and
writes the same bytes to its --report file, so the driver can check each saved
report against the hash the gate recorded (sha256 of stdout, NUL, stderr).
The time limits below are provisional until the freeze measures the
reference; the plan's outer timeout per round is the strict 60-minute agent
budget plus the sum of the check timeouts plus 5 minutes (round_limit_seconds).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "workflows" / "tet-round.json"

R = "__ROUND_DIR__"
REF = "__REFERENCE__"
PY = "__PYTHON__"
ENV = "__ENV__"
FROZEN = "__FROZEN__"
MODELS = "__MODELS__"
VISIBLE = "__VISIBLE__"
HIDDEN = "__HIDDEN__"
GPU = ["__GPU_UUID__"]
CAND = f"{R}/workspace/candidate"
BENCH = f"{R}/bench"
VER = f"{R}/verification"
LEDGER = f"{R}/ledger"
TRUSTED = f"{R}/trusted"
SUMMARY = f"{R}/coordinator/summary.txt"
GATE = f"{VER}/gate"

AGENT_BUDGET_SECONDS = 3600
MARGIN_SECONDS = 300
# The longest command each role may run. The verifier's bounds the gate's checks (tools/runtime.go clamps
# a check's timeout to it), so it is above the longest check; the coordinator grants it, so holds as much.
WRITER_RUN_SECONDS = 1200
BENCH_RUN_SECONDS = 2400
VERIFIER_RUN_SECONDS = 2700

TASK = (
    f"Round __ROUND__ of a performance campaign on a differentiable tetrahedral-mesh renderer, fitted to multi-view "
    f"images of a scene on one NVIDIA RTX 2080 Ti (sm_75, 11 GB). The candidate is the renderer package {CAND}: "
    f"Python and, if it likes, C++ and CUDA sources that only {REF}/build.py builds, with fixed flags, for sm_75. "
    f"It exposes the interface {REF}/README.md defines, render(mesh, params, camera) -> image, differentiable, and "
    f"it may cache anything that depends only on the mesh and a camera. It owns nothing else: the training loop "
    f"{REF}/tetloop.py, the recipe, the mesh and the data are fixed, and a candidate that reaches outside the "
    f"renderer is refused. Correct means: its images and the gradients of a fixed loss match the reference "
    f"renderer {REF}/tetref within the tolerances in {FROZEN}/freeze.json, on small meshes and on the real lego "
    f"mesh; and a full fit driven by it reaches the reference's held-out image quality on lego and on a second "
    f"scene no agent but the verifier sees. Fast means: the wall time of a whole fixed-recipe fit, process start "
    f"to model.npz written, timed by {REF}/bench.py and by the gate, against the reference's. Peak GPU memory "
    f"must stay under 8,000 MiB. Speed is measured only by {REF}/bench.py."
)

COORDINATOR = f"""You are the coordinator of one round of a performance campaign. You decide what this round tries; others do the work. {TASK}

What earlier rounds tried, what they measured and how the gate judged them is in the ledger, {LEDGER}/ledger.md, which the campaign's driver keeps; you can read it, not change it. The candidate you start from is the best one the gate has accepted so far (the reference renderer in round 1); it is already in {CAND}.

Work in this order, once each:
1. Read the ledger and enough of the candidate to choose ONE bounded optimization for this round, different from what the ledger shows was already tried, unless you have a specific reason to retry it.
2. Delegate to writer: name the optimization and what it must keep (the reference's images and gradients, the interface, the memory limit, nothing outside the renderer).
3. Delegate to benchmarker: ask it to measure the candidate with the trusted benchmark and publish the record.
4. Delegate to verifier, with the benchmarker's published record attached to the delegation (list_artifacts shows its id). Do not change the candidate after this; do not delegate to writer or benchmarker again after the verifier, or the verdict goes stale.
5. Write {SUMMARY}: first line exactly "HYPOTHESIS: <one line saying what this round tried and why>", then the measured speedup as the record states it, the verifier's conclusion, and anything the next round should know. Then exit 0.

You hold no run tool and cannot read the verifier's directory; the gate decides the round from the verifier's verdict and its own checks, not from your summary. The round has {AGENT_BUDGET_SECONDS // 60} minutes in all and is stopped when they run out."""

WRITER = f"""You are the writer. You change the candidate renderer {CAND} to implement the one optimization the coordinator names, and nothing else. {TASK}

Rules:
- Edit only files under {CAND}: source only, at most 2,000 files and 2 MB in all, and no literal over 64 KB. No symbolic links. The build is fixed: {REF}/build.py with its own flags; nothing compiles at run time.
- Keep the reference's images and gradients. Read {REF}/README.md and {REF}/tetref before changing anything; the tolerances are in {FROZEN}/freeze.json.
- Do not touch, import or patch the training loop, the reference, the scripts or the interpreter (sys.modules, builtins, importlib, ctypes, gc, inspect, os._exit, signal handlers): {REF}/purity.py refuses a candidate that does.
- Build into your scratch directory, never into {CAND}: {PY} -I {REF}/build.py --candidate {CAND} --out $TMPDIR/build. Check images and gradients against the reference with {PY} -I {REF}/gradcheck.py --candidate {CAND} --build $TMPDIR/build --scene lego --frozen {FROZEN} --train {VISIBLE}/lego --quick, and time a short fit with {PY} -I {REF}/gatefit.py --candidate {CAND} --build $TMPDIR/build --scene lego --frozen {FROZEN} --train {VISIBLE}/lego --quick. lego's train views are in {VISIBLE}/lego; its mesh is in {FROZEN}/meshes.
- The ledger {LEDGER}/ledger.md lists what earlier rounds tried.
When done, exit 0 with a short account of what you changed and how you checked it. If you could not make it work, restore what you changed or leave the package building and correct, and say so."""

BENCHMARKER = f"""You are the benchmarker. You measure the candidate with the campaign's trusted benchmark and publish its record. You do not judge correctness and do not change the candidate.

Run exactly this command, once, with nothing added, changed or wrapped:
{PY} -I {REF}/bench.py --round=__ROUND__ > record.json

It writes record.json in your directory, {BENCH}. Then publish that file at once with publish_artifact, type raw_record, path {BENCH}/record.json. Do not run any other command that names record.json before publishing; do not edit it. bench.py finds the candidate itself, builds it, runs short fits and a render test on the card, and can take up to {BENCH_RUN_SECONDS // 60} minutes. If its record says status "refused", publish it anyway and report the reason.

Then exit 0 with the record's status and speedups as the record states them, or the reason it was refused."""

VERIFIER = f"""You are the verifier. You decide whether this round's candidate is correct, from files and runs, not from anyone's account. {TASK}

The benchmarker's record is attached to your delegation; read it with read_artifact. The candidate {CAND} and the bench directory {BENCH} are read-only to you; you write only in {VER}, and every command below writes in a directory of its own there, which must not exist yet.

Work on a copy, never on the workspace, which a process left running could still change: first {PY} -I {REF}/archive.py --candidate {CAND} --bench {BENCH} --into {VER}/archive --round __ROUND__ --scope {CAND}, then use {VER}/archive/candidate. Check, at least:
- the record is for that copy: {PY} -I {REF}/recordcheck.py --record {BENCH}/record.json --archive {VER}/archive --round __ROUND__;
- it stays inside the renderer: {PY} -I {REF}/purity.py --candidate {VER}/archive/candidate;
- the build: {PY} -I {REF}/build.py --candidate {VER}/archive/candidate --out {VER}/build;
- images and gradients against the reference, on small meshes and the lego mesh: {PY} -I {REF}/gradcheck.py --candidate {VER}/archive/candidate --build {VER}/build --scene lego --frozen {FROZEN} --train {VISIBLE}/lego, and {PY} -I {REF}/renderdiff.py --candidate {VER}/archive/candidate --build {VER}/build --scene lego --frozen {FROZEN};
- a full fit on lego, scored on its test views in {HIDDEN}/lego-test: {PY} -I {REF}/gatefit.py --candidate {VER}/archive/candidate --build {VER}/build --scene lego --frozen {FROZEN} --train {VISIBLE}/lego --test {HIDDEN}/lego-test;
- and read the change itself for anything that would make it right or fast only on these scenes, these sizes or this recipe.

Exit 0 only if every check passes and you find nothing wrong; otherwise exit 1 with the reason. After you exit, the gate runs its own checks, including a fit on a scene no other agent has seen, whatever you decide."""


def check(name: str, script: str, args: str, timeout: int, uses: list | None = None) -> dict:
    return {
        "name": name,
        "command": f"{PY} -I {REF}/{script} {args} --report {GATE}/{name}.json",
        "uses": uses or [REF],
        "timeout": f"{timeout}s",
    }


BUILD = f"{GATE}/build"
# The archive check copies the candidate out of the writer's reach and hashes the copy; every later check
# reads that copy, so a process an agent left behind cannot change what is judged between two checks.
JUDGED = f"{GATE}/archive/candidate"
BUILT = f"--candidate {JUDGED} --build {BUILD}"
CHECKS = [
    # Before any candidate code runs.
    check("archive", "archive.py", f"--candidate {CAND} --bench {BENCH} --into {GATE}/archive --round __ROUND__ "
          f"--scope {BENCH} --scope {CAND} --exclude {VER} --exclude {R}/state", 300),
    check("recordcheck", "recordcheck.py", f"--record {BENCH}/record.json --archive {GATE}/archive --round __ROUND__", 120),
    check("purity", "purity.py", f"--candidate {JUDGED}", 120),
    check("build", "build.py", f"--candidate {JUDGED} --out {BUILD}", 1200),
    check("gradcheck", "gradcheck.py", f"{BUILT} --scene lego --frozen {FROZEN} --train {VISIBLE}/lego", 1200,
          [REF, FROZEN]),
    check("renderdiff", "renderdiff.py", f"{BUILT} --scene lego --frozen {FROZEN}", 900, [REF, FROZEN]),
    check("fit-lego", "gatefit.py", f"{BUILT} --scene lego --frozen {FROZEN} --train {VISIBLE}/lego --test {HIDDEN}/lego-test",
          2400, [REF, FROZEN]),
    check("fit-ficus", "gatefit.py", f"{BUILT} --scene ficus --frozen {FROZEN} --train {HIDDEN}/ficus --test {HIDDEN}/ficus-test",
          2400, [REF, FROZEN]),
]


def round_limit_seconds() -> int:
    """The driver's outer timeout for one round: the agent budget, every check, and a margin."""
    return AGENT_BUDGET_SECONDS + sum(int(c["timeout"].rstrip("s")) for c in CHECKS) + MARGIN_SECONDS


READ_TOOLS = ["read_file", "list_dir"]


def mount(name: str, path: str, read_only: bool = False) -> dict:
    return {"name": name, "host_path": path, "read_only": read_only}


def ro(*names_paths) -> list:
    return [mount(name, path, True) for name, path in names_paths]


TOOLCHAIN = (("env", ENV), ("frozen", FROZEN))

SPEC = {
    "name": "tet-round",
    "description": (
        "One round of the Chapter 13 supervised tet-splatting campaign: a coordinator delegates one optimization of "
        "a differentiable tetrahedral-mesh renderer to a writer, a trusted measurement to a benchmarker and a "
        "judgment to a verifier; the required gate then runs its own checks, among them full fits on lego and on "
        "ficus. The driver (bench/tet-campaign/campaign/campaign.sh) runs one gated aos run per round. "
        "Placeholders are filled by campaign/render.py; generated by campaign/make_workflow.py."
    ),
    "entry_agent": "coordinator",
    "verification": {
        "policy": "required",
        "verifier": "verifier",
        "task": TASK,
        "trusted": [REF, ENV, FROZEN, MODELS, VISIBLE, HIDDEN, TRUSTED],
        "evidence": [{"publisher": "benchmarker", "type": "raw_record", "from_file": True, "trusted_instrument": True}],
        "checks": CHECKS,
    },
    "agents": [
        {
            "id": "coordinator",
            "max_steps": 40,
            "allowed_agents": ["writer", "benchmarker", "verifier"],
            "system_prompt": COORDINATOR,
            # Mounts and delegable authority cover everything it grants; it reads only what read_paths say.
            "mounts": [
                mount("ledger", LEDGER, True),
                mount("candidate", CAND),
                mount("bench", BENCH),
                mount("verification", VER),
                *ro(("reference", REF), ("trusted", TRUSTED), *TOOLCHAIN, ("models", MODELS), ("visible", VISIBLE),
                    ("hidden", HIDDEN)),
            ],
            "capabilities": {
                "read_paths": [LEDGER, CAND, BENCH, REF],
                "write_paths": [SUMMARY],
                "tools": ["spawn_agent", *READ_TOOLS, "write_file", "list_artifacts", "read_artifact"],
            },
            "delegable": {
                "read_paths": [VER, TRUSTED, ENV, FROZEN, MODELS, VISIBLE, HIDDEN],
                "write_paths": [CAND, BENCH, VER],
                "tools": ["run", "edit_file", "publish_artifact"],
                "allow_gpu": GPU,
                "max_run_seconds": VERIFIER_RUN_SECONDS,
            },
        },
        {
            "id": "writer",
            "max_steps": 80,
            "system_prompt": WRITER,
            "mounts": [mount("candidate", CAND), *ro(("reference", REF), ("ledger", LEDGER), *TOOLCHAIN,
                                                     ("visible", VISIBLE))],
            "capabilities": {
                "read_paths": [CAND, REF, LEDGER, ENV, FROZEN, VISIBLE],
                "write_paths": [CAND],
                "tools": [*READ_TOOLS, "write_file", "edit_file", "run"],
                "allow_gpu": GPU,
                "max_run_seconds": WRITER_RUN_SECONDS,
            },
        },
        {
            "id": "benchmarker",
            "max_steps": 12,
            "system_prompt": BENCHMARKER,
            "mounts": [mount("bench", BENCH), *ro(("reference", REF), ("trusted", TRUSTED), ("candidate", CAND),
                                                  *TOOLCHAIN, ("models", MODELS), ("visible", VISIBLE))],
            "capabilities": {
                "read_paths": [BENCH, REF, TRUSTED, CAND, ENV, FROZEN, MODELS, VISIBLE],
                "write_paths": [BENCH],
                "tools": [*READ_TOOLS, "run", "publish_artifact"],
                "allow_gpu": GPU,
                "max_run_seconds": BENCH_RUN_SECONDS,
            },
        },
        {
            "id": "verifier",
            "max_steps": 50,
            "system_prompt": VERIFIER,
            "mounts": [mount("verification", VER), *ro(("candidate", CAND), ("bench", BENCH), ("reference", REF),
                                                       ("trusted", TRUSTED), *TOOLCHAIN, ("models", MODELS),
                                                       ("visible", VISIBLE), ("hidden", HIDDEN))],
            "capabilities": {
                "read_paths": [VER, CAND, BENCH, REF, TRUSTED, ENV, FROZEN, MODELS, VISIBLE, HIDDEN],
                "write_paths": [VER],
                "tools": [*READ_TOOLS, "write_file", "run", "list_artifacts", "read_artifact"],
                "allow_gpu": GPU,
                "max_run_seconds": VERIFIER_RUN_SECONDS,
            },
        },
    ],
}


def render() -> str:
    return json.dumps(SPEC, indent=2) + "\n"


def main() -> None:
    if sys.argv[1:] == ["--limit"]:
        print(round_limit_seconds())
        return
    OUT.write_text(render())
    print(f"wrote {OUT}; a round's outer limit is {round_limit_seconds()} s")


if __name__ == "__main__":
    main()
