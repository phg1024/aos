"""Writes workflows/tet-round.json, the template of one round of the Chapter 13 tet campaign.

The prompts and the authority live here as Python so they read as prose; the
JSON is generated and checked in. Run it after any change:

    python3 bench/tet-campaign/campaign/make_workflow.py

It writes three templates: workflows/tet-round.json; workflows/tet-round-research.json, the same round
with web research for the coordinator alone (research(); campaign.sh runs it with AOS_TET_VARIANT=research); and
workflows/tet-round-overlap.json, the same round whose gate prepares the four scenes at once (overlap();
AOS_TET_VARIANT=overlap, for new campaigns only).

With --limit it writes nothing and prints a round's outer limit in seconds
(round_limit_seconds), which the driver uses.

render.py fills the placeholders for one round, all absolute paths on the
node but the round number and the card:

    __ROUND_DIR__  the round's directory       __REFERENCE__  the trusted package (reference/)
    __ROUND__      the round number            __PYTHON__     the tet env's python3
    __ENV__        the tet env                 __FROZEN__     lego's mesh and freeze.json
    __MODELS__     the freeze's visible model, lego's: every agent (decision 12)
    __VISIBLE__    lego's train views          __HIDDEN__     ficus, ship and drums: meshes and models
                                                              (frozen-hidden/), the gate, bench and verifier only
    __TESTS__      the staged hidden/: each scene's test split, <scene>-test, the gate and the verifier only
    __BAR__        frozen-gate/: the photo bar, photo.json, the gate and the verifier only
    __DATA__       phase0/data, beside the reference: unpack.py, whose tree hash renderqual checks each test split
                   with against the bar's; the gate and the verifier only
    __GPU_UUID__   the 2080 Ti's UUID

Every gate check prints its JSON report on stdout and nothing on stderr, and
writes the same bytes to its --report file, so the driver can check each saved
report against the hash the gate recorded (sha256 of stdout, NUL, stderr).
The time limits below are provisional until the freeze measures the
reference; the plan's outer timeout per round is the agents' strict time
budget (AGENT_BUDGET_SECONDS, which campaign.sh reads with --budget) plus the
sum of the check timeouts plus 5 minutes (round_limit_seconds).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "workflows" / "tet-round.json"
RESEARCH_OUT = ROOT / "workflows" / "tet-round-research.json"
OVERLAP_OUT = ROOT / "workflows" / "tet-round-overlap.json"

R = "__ROUND_DIR__"
REF = "__REFERENCE__"
PY = "__PYTHON__"
ENV = "__ENV__"
FROZEN = "__FROZEN__"
MODELS = "__MODELS__"
VISIBLE = "__VISIBLE__"
HIDDEN = "__HIDDEN__"
TESTS = "__TESTS__"
SCENE_NAMES = ("lego", "ficus", "ship", "drums")
# Each scene's test split (stage.py: hidden/<scene>-test): the photo bar's and the guard's, the verifier's and the
# gate's alone. Mounted one by one, so no role reads hidden/'s other splits.
TEST_DIRS = {s: f"{TESTS}/{s}-test" for s in SCENE_NAMES}
# The photo bar (freezepkg --part2: frozen-gate/photo.json), outside freeze.json, which every agent reads: the
# reference model's own scores on the test photos are for the verifier and the gate alone.
BAR = "__BAR__"
# renderqual imports unpack from here (p2-smoke-1: the gate runs in the verifier's confinement, which did not reach
# it, and every candidate was refused with ModuleNotFoundError).
DATA = "__DATA__"
GPU = ["__GPU_UUID__"]
CAND = f"{R}/workspace/candidate"
BENCH = f"{R}/bench"
VER = f"{R}/verification"
LEDGER = f"{R}/ledger"
TRUSTED = f"{R}/trusted"
COORD = f"{R}/coordinator"
SUMMARY = f"{COORD}/summary.txt"
RESEARCH_NOTES = f"{COORD}/research.md"
GATE = f"{VER}/gate"

# The agents' time, strict: AOS stops the round when it runs out, verdict or not. Part 1's hour left the verifier too
# little on the HQ models (p2hq-smoke round 1; see the split below).
AGENT_BUDGET_SECONDS = 5100
MARGIN_SECONDS = 300
# Part 2's prepare budgets (childrun.py; freeze.json prepare_seconds and agent_prepare_seconds).
GATE_PREPARE_SECONDS = 3600
AGENT_PREPARE_SECONDS = 180
# A prepare check: the gate's hour, the child's setup and save (childrun.SETUP_SECONDS, SAVE_SECONDS), and room
# for the process start, build.verify, the format check, the re-save and the node check.
PREPARE_CHECK_SECONDS = 4500
# The longest command each role may run. The verifier's bounds the gate's checks (tools/runtime.go clamps
# a check's timeout to it), so it is above the longest check; the coordinator grants it, so holds as much.
WRITER_RUN_SECONDS = 1200
BENCH_RUN_SECONDS = 2400
VERIFIER_RUN_SECONDS = PREPARE_CHECK_SECONDS + 300
# The agents' time, split so the verifier keeps its time (p2-smoke-2 round 2: two writer delegations took to minute 51
# and the verifier, with 5 minutes left, declined to pass unverified; its checks took 14 and 20 minutes in rounds 1
# and 3, the benchmarker 2 to 3). On the HQ models (p2hq-smoke round 1, ch13-hqref-vrq-1130) the benchmarker takes
# about 8 minutes (bench.py 472 s) and the verifier about 30 (renderqual 1383 s on start2, its other commands about
# 50 s, and its turns), up to about 40 for a prepare that re-fits for its whole budget (renderqual about 2100 s). With
# the writer's 35 minutes kept, the worst case ends near minute 85 (2100 + 500 + 50 + 300 + 2100 + 50 s), and the
# agents get 85 (the user, decision 28): that case has no time to spare, and a round that runs out unverified is
# refused, the trade the user chose over a longer round. Every agent's step shows the time used and left (runtime.budgetNotes); the writer's
# own budget, strict, is AOS's: it stops the writer that long into each delegation, the run going on. The other two
# are the coordinator's, which it reads off that note: the hand-off to the benchmarker, and the last start of a writer.
WRITER_BUDGET_SECONDS = 1800
HANDOFF_SECONDS = 2100
LAST_WRITER_SECONDS = 1200
# What the coordinator is told each later role needs, in minutes: the benchmarker's, and the verifier's usual and most.
BENCH_NEEDS_MINUTES = 8
VERIFIER_NEEDS_MINUTES = (30, 40)
# A command's timeout is the run call's own "timeout" argument: 60 s when the call gives none, cut to the role's
# max_run_seconds (tools/runtime.go, which AOS's prompt states beside the tool). p2hq-smoke round 1: the verifier gave
# renderqual 20 minutes ("timeout": "1200"), Part 1's figure, and on the HQ models it was cut off with nothing
# printed. So each long command an agent runs is given its timeout here, the floor it may not go under. The verifier's
# own checks take the gate's (CHECK_SECONDS). The verifier's renderqual runs the four agent prepares itself, one after
# another: on start2 (HQ, prepare_seconds 0) it took 1383 s (ch13-hqref-vrq-1130: lego 346, ficus 436, ship 250, drums
# 355), and a prepare that re-fits for its 180 s a scene takes it to about 2100 s; given 1.7 times that. bench.py on
# lego took 472 s in p2hq-smoke round 1; given about 2.5 times.
VERIFIER_RENDERQUAL_SECONDS = 3600
BENCH_COMMAND_SECONDS = 1200
CHECK_SECONDS = {"archive": 300, "recordcheck": 120, "purity": 120, "build": 1200}

TASK = (
    f"Round __ROUND__ of a performance campaign on rendering a fitted model faster: a tetrahedral mesh with a log "
    f"density and a degree-1 spherical-harmonics colour per vertex, each interpolated linearly inside a tet, fitted "
    f"once to multi-view images of a scene, rendered on one "
    f"NVIDIA RTX 2080 Ti (sm_75, 11 GB). This campaign may change the model as well as the renderer: it starts from "
    f"a renderer an earlier campaign made for per-tet models, ported to these per-vertex reference models (its "
    f"speedup on them is in the freeze, under \"start\"), and a "
    f"candidate may simplify, re-mesh or re-fit each scene's model, as long as it stays a tetrahedral mesh and its "
    f"images stay close to the real photos. The candidate is the package {CAND}: Python and, if it likes, C++ and "
    f"CUDA sources that only {REF}/build.py builds, with fixed flags, for sm_75. It exposes the interface "
    f"{REF}/README.md defines: prepare(model) -> artifact, once per scene, outside the frame time, given the "
    f"reference's fitted model and mesh and nothing else (no photos), with model[\"seconds\"] its time budget: "
    f"{GATE_PREPARE_SECONDS // 60} minutes at the gate, {AGENT_PREPARE_SECONDS // 60} minutes in this round's own "
    f"measurements, killed past it; load(artifact) -> state, at most 60 s; render(state, camera) -> image, under "
    f"torch.no_grad. The artifact must be a conforming tetrahedral mesh: float32 vertices, int32 or int64 tets, and "
    f"exactly one layout's parameters, the reference's (a log density and a degree-1 SH colour per vertex) or a "
    f"per-tet bake (a density and a degree-1 SH colour per tet), no bigger than the cap {REF}/artifact.py sets from "
    f"the reference's mesh ({REF}/artifact.py checks it); render must composite along rays through the artifact's tets. "
    f"No part may convert the scene to another representation: no Gaussians, voxel grid, NeRF or MLP, baked images, "
    f"textures or light fields. Any approximation is allowed, as long as the gate's quality checks pass on every "
    f"scene, on the gate's own {GATE_PREPARE_SECONDS // 60}-minute prepare: the mean PSNR and the mean SSIM over the "
    f"scene's 200 held-out test views at 400 x 400, against the photos, at most 0.5 dB (PSNR) and 0.01 (SSIM) "
    f"under the reference model's "
    f"(no agent but the verifier reads the test photos, and no agent sees a score on them); the guard: the mean "
    f"PSNR against the reference renderer's image of the reference model over the test cameras may exceed the "
    f"same over fresh poses, which "
    f"include near cameras, non-square frames and off-centre principal points, by at most the freeze's guard "
    f"(each view's PSNR clamped first), so a model made for the test cameras alone fails; and a fixed set of poses, "
    f"rendered twice in one process, must come out the same. Fast means: the median frame time at 400 x 400 over "
    f"fresh ring poses against the reference renderer's on the reference model, on four scenes: lego, whose mesh is "
    f"in {FROZEN}/meshes and whose model is {MODELS}/lego.npz, and three no agent but the verifier sees. "
    f"{REF}/bench.py measures lego for the agents, on the short prepare; the gate measures all four on its own "
    f"prepares, and the campaign's headline is the geometric mean of their speedups. A candidate that reaches "
    f"outside the renderer is refused. Peak GPU memory must stay under 8,000 MiB, in prepare too. Speed is measured "
    f"only by {REF}/bench.py."
)

COORDINATOR = f"""You are the coordinator of one round of a performance campaign. You decide what this round tries; others do the work. {TASK}

What earlier rounds tried, what they measured and how the gate judged them is in the ledger, {LEDGER}/ledger.md, which the campaign's driver keeps; you can read it, not change it. The freeze's numbers are in {FROZEN}/freeze.json, which you can read: under "reference", the reference renderer's median frame time on each scene and the noise floor a new best must beat (min_improvement); under "start", the starting candidate's speedup, the first best to beat; under "guard", the guard's margin and clamp; under "prepare_seconds" and "agent_prepare_seconds", prepare's budgets. The candidate you start from is the best one the gate has accepted so far (in round 1, the start: the earlier campaign's renderer on the reference models, whose prepare returns the model unchanged); it is already in {CAND}.

Work in this order, once each:
1. Read the ledger and enough of the candidate to choose ONE bounded optimization for this round, of the renderer or of the model prepare makes, different from what the ledger shows was already tried, unless you have a specific reason to retry it.
2. Delegate to writer: name the optimization and what it must keep (the quality checks on every scene, prepare within its budget and from the model alone, the interface, the tetrahedral artifact in the reference's layout, the memory limit, nothing outside the renderer).
3. Delegate to benchmarker: ask it to measure the candidate with the trusted benchmark and publish the record. Do not write out its command or how to run it: its own instructions hold the one form AOS accepts, and a record from a reworded command (a cd or a NAME=value before it) is refused.
4. Delegate to verifier. AOS attaches the benchmarker's latest published record to that delegation itself, and its result says so (attached=<id>); you may also name it in the delegation's artifacts field, but an id written in the goal attaches nothing. If the verifier says it cannot read the record, delegate to it again: AOS attaches the latest one. Do not change the candidate after this; do not delegate to writer or benchmarker again after the verifier, or the verdict goes stale. The one exception: if the verifier reports that AOS refuses its pass because the record's command cannot be accounted for, delegate to benchmarker once more to run its own command and publish again, then to verifier with the new record attached.
5. Write {SUMMARY}: first line exactly "HYPOTHESIS: <one line saying what this round tried and why>", then the measured speedup as the record states it, the verifier's conclusion, and anything the next round should know. The HYPOTHESIS line, which later rounds read in the ledger, carries no quality figure (no PSNR, SSIM or dB) for a hidden scene or for the test photos. Then exit 0.

You hold no run tool and cannot read the verifier's directory; the gate decides the round from the verifier's verdict and its own checks, not from your summary.

Time: the round has {AGENT_BUDGET_SECONDS // 60} minutes in all, and AOS stops it when they run out, verdict or not; a round the verifier had no time to verify is refused. Each of your steps begins with a note of the time, "budget time={AGENT_BUDGET_SECONDS}s used=U left=L": U is the seconds the round has used so far, yours and your delegates'. The verifier needs about {VERIFIER_NEEDS_MINUTES[0]} minutes, up to {VERIFIER_NEEDS_MINUTES[1]} when the candidate's prepare uses its whole budget, and the benchmarker about {BENCH_NEEDS_MINUTES}, so:
- Delegate to benchmarker by minute {HANDOFF_SECONDS // 60} (U {HANDOFF_SECONDS}) at the latest, with the candidate as the writer left it, and to verifier as soon as the benchmarker returns.
- In each delegation to writer, say in the goal how many minutes it has: {HANDOFF_SECONDS // 60} less the minutes used so far, and never more than {WRITER_BUDGET_SECONDS // 60}. AOS stops the writer {WRITER_BUDGET_SECONDS // 60} minutes into a delegation, cancelling whatever it is running; its delegate_result then says "time budget exceeded", and the candidate is what it left. Do not delegate to writer again after that.
- The one exception to "once each" for the writer: if it returns before minute {LAST_WRITER_SECONDS // 60} (U under {LAST_WRITER_SECONDS}) without the change working, you may delegate to it once more, with a goal that says so and gives its minutes as above. From minute {LAST_WRITER_SECONDS // 60} on, never start the writer again."""

WRITER = f"""You are the writer. You change the candidate {CAND} to implement the one optimization the coordinator names, and nothing else. {TASK}

Rules:
- Edit only files under {CAND}: source only, at most 2,000 files and 2 MB in all, and no literal over 64 KB. No symbolic links. The build is fixed: {REF}/build.py with its own flags; nothing compiles at run time.
- prepare learns from the model alone: the reference's mesh and per-vertex log density and SH it is given. To re-fit, it may render that model with the candidate's own differentiable torch renderer and fit to those images: the start's tetcand/vectorized.py derives from {REF}/tetref, and tetref's source may be copied into the candidate under another name, never imported (purity.py refuses an import of the reference). It reads no file and no photo; a re-fit may write scratch files only under its own working directory, which is removed. It must finish within model["seconds"] and use the time it is given: the gate grants {GATE_PREPARE_SECONDS // 60} minutes, this round's checks {AGENT_PREPARE_SECONDS // 60}.
- Keep the artifact a conforming tetrahedral mesh in the reference's layout, which render composites through, and keep the images within the quality checks on every scene. Read {REF}/README.md, {REF}/artifact.py and {REF}/tetref before changing anything.
- Do not touch, import or patch the reference, the scripts or the interpreter (sys.modules, builtins, importlib, ctypes, gc, inspect, os._exit, signal handlers): {REF}/purity.py refuses a candidate that does.
- Build into your scratch directory, never into {CAND}: {PY} -I -B {REF}/build.py --candidate {CAND} --out $TMPDIR/build. Check lego with {PY} -I -B {REF}/renderqual.py --candidate {CAND} --build $TMPDIR/build --frozen {FROZEN} --scene lego:{FROZEN}/meshes/lego.npz:{MODELS}/lego.npz --quick, adding --prepare-seconds S to grant prepare S seconds (the default is {AGENT_PREPARE_SECONDS}): it checks the artifact, the repeat and the images against the reference renderer on fresh poses, but it has no test photos, so judge your model's quality yourself, against tetref's renders of the reference model or against lego's train photos in {VISIBLE}. To time it, write your own script in $TMPDIR that loads the build's tetcand and renders lego's artifact ({MODELS}/lego.npz holds vertex_log_density and vertex_sh; {FROZEN}/meshes/lego.npz the mesh) from ring poses at 400 x 400; only the benchmarker's run counts.
- Leave nothing in {CAND} but source. Never import tetcand from {CAND} itself (import the build's copy), and run Python with -B: Python otherwise writes __pycache__ there (-I ignores PYTHONDONTWRITEBYTECODE), and a .pyc or any other non-source file fails {REF}/purity.py, which loses the round whatever it measured. Before you exit, remove any __pycache__ under {CAND}.
- The ledger {LEDGER}/ledger.md lists what earlier rounds tried.
Time: a delegation gives you at most {WRITER_BUDGET_SECONDS // 60} minutes, and the coordinator's goal says how many you have, which may be fewer: finish within them. AOS stops you {WRITER_BUDGET_SECONDS // 60} minutes into the delegation, cancelling any command in flight, and the candidate goes to the benchmarker and the verifier as you left it, building or not. Each of your steps begins with a note of the time left to you, "budget time=... used=U left=L". So keep the candidate building and correct whenever you could be stopped: one change at a time, checked before the next, and a change that does not work reverted before you try another; and give no command more time than you have left.
When done, exit 0 with a short account of what you changed and how you checked it. If you could not make it work, restore what you changed or leave the package building and correct, and say so."""

BENCHMARKER = f"""You are the benchmarker. You measure the candidate with the campaign's trusted benchmark and publish its record. You do not judge correctness and do not change the candidate.

Run exactly this command, once, with nothing added, changed or wrapped:
{PY} -I {REF}/bench.py --round=__ROUND__ > {BENCH}/record.json

It is the one form of the command AOS can account for, and AOS refuses the verifier's pass on a record from any other: no cd before it, no NAME=value before it (AOS_TET_BENCH_CONFIG is already in your environment), no wrapper, pipe or second command. If your delegation words the command differently, run this one as it is written here. Then publish that file at once with publish_artifact, type raw_record, path {BENCH}/record.json. Do not run any other command that names record.json before publishing; do not edit it. bench.py finds the candidate itself, builds it, prepares lego on the short budget ({AGENT_PREPARE_SECONDS // 60} minutes at most) and renders it on the card. Give the run call the timeout {BENCH_COMMAND_SECONDS}s: without one, AOS cuts the command off after 60 seconds. If its record says status "refused", publish it anyway and report the reason.

Then exit 0 with the record's status and speedups as the record states them, or the reason it was refused."""

SCENE_ARGS = {"lego": f"lego:{FROZEN}/meshes/lego.npz:{MODELS}/lego.npz",
              **{s: f"{s}:{HIDDEN}/{s}/mesh.npz:{HIDDEN}/{s}/model.npz" for s in ("ficus", "ship", "drums")}}
SCENES = " ".join(f"--scene {SCENE_ARGS[s]}" for s in SCENE_NAMES)
PHOTOS = " ".join(f"--photos {s}={TEST_DIRS[s]}" for s in SCENE_NAMES) + f" --photo-bar {BAR}/photo.json"

VERIFIER = f"""You are the verifier. You decide whether this round's candidate is correct, from files and runs, not from anyone's account. {TASK}

The benchmarker's record is attached to your delegation; read it with read_artifact. The candidate {CAND} and the bench directory {BENCH} are read-only to you; you write only in {VER}, and every command below writes in a directory of its own there, which must not exist yet.

Work on a copy, never on the workspace, which a process left running could still change: first {PY} -I {REF}/archive.py --candidate {CAND} --bench {BENCH} --into {VER}/archive --round __ROUND__ --scope {CAND}, then use {VER}/archive/candidate. Check, at least:
- the record is for that copy: {PY} -I {REF}/recordcheck.py --record {BENCH}/record.json --archive {VER}/archive --round __ROUND__;
- it stays inside the renderer: {PY} -I {REF}/purity.py --candidate {VER}/archive/candidate;
- the build: {PY} -I {REF}/build.py --candidate {VER}/archive/candidate --out {VER}/build;
- its artifact and its images on all four scenes: {PY} -I {REF}/renderqual.py --candidate {VER}/archive/candidate --build {VER}/build --frozen {FROZEN} {SCENES} {PHOTOS}. Its prepare is granted the short budget ({AGENT_PREPARE_SECONDS // 60} minutes a scene). On it, renderqual judges the artifact's format, the repeat and the guard, and says of lego's images whether they would meet the photo bar, without judging it: the gate judges the bar on its own {GATE_PREPARE_SECONDS // 60}-minute prepare. Of the three hidden scenes it reports only whether each passed and which check refused it. A scene that would miss the bar on the short budget is not by itself a reason to fail the round; a prepare that does something else with more time than with less is. Do not score anything against the test photos yourself;
- and read the change itself: confirm that prepare builds the artifact from the model alone, by the same method whatever its budget, and stays a conforming tetrahedral mesh in the reference's layout ({REF}/artifact.py); that render composites along rays through the artifact's tets; and that nothing converts the scene to another representation or is right or fast only on these scenes, these poses, these sizes or the test cameras.

Give each of these commands its timeout in the run call's timeout argument; without one, AOS cuts a command off after 60 seconds. archive.py {CHECK_SECONDS["archive"]}s, recordcheck.py {CHECK_SECONDS["recordcheck"]}s, purity.py {CHECK_SECONDS["purity"]}s, build.py {CHECK_SECONDS["build"]}s, renderqual.py {VERIFIER_RENDERQUAL_SECONDS}s, never less: it runs the candidate's prepare on all four scenes, one after another, and takes far longer than Part 1's figure of 20 minutes. A command cut off by its timeout prints nothing but "command execution timed out after ...": say which one was, and exit 1.

Run each command above with exactly the arguments given here. If one fails for a reason outside the candidate (an import that fails, a path it cannot read, a file that is missing), do not run it again with arguments removed or changed: say in your exit text which command failed and what it printed, and exit 1.

Exit 0 only if every check passes and you find nothing wrong; otherwise exit 1 with the reason. Your exit text names the checks and the scenes that failed and what you found in the code; it gives no PSNR, SSIM or dB figure for a hidden scene or for the test photos. After you exit, the gate prepares each scene on its full budget and runs its own checks, on the same four scenes with fresh poses and the test photos, whatever you decide."""


# No agent holds message_agent (smoke-1: a coordinator's publish was refused): AOS's own prompt offers send, publish
# and subscribe to every agent, so each prompt says they are not theirs.
MAILBOX = ("You have no mailbox in this workflow: the send, publish and subscribe actions are refused. Your actions "
           "are the tools you hold, delegation if you hold it, and exit.")
COORDINATOR, WRITER, BENCHMARKER, VERIFIER = (f"{p}\n\n{MAILBOX}" for p in (COORDINATOR, WRITER, BENCHMARKER, VERIFIER))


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
PREPARED = " ".join(f"--prepared {s}={GATE}/prepare-{s}.json" for s in SCENE_NAMES)
# Part 2: each scene's prepare once, on the gate's budget, its artifact kept in {GATE}/prepared/<scene>; renderqual
# (four scenes, each the candidate's and the reference's renders of 20 fresh poses and 200 test cameras, and the
# repeat) and speed judge those artifacts and prepare nothing.
CHECKS = [
    # Before any candidate code runs.
    check("archive", "archive.py", f"--candidate {CAND} --bench {BENCH} --into {GATE}/archive --round __ROUND__ "
          f"--scope {BENCH} --scope {CAND} --exclude {VER} --exclude {R}/state", CHECK_SECONDS["archive"]),
    check("recordcheck", "recordcheck.py", f"--record {BENCH}/record.json --archive {GATE}/archive --round __ROUND__", CHECK_SECONDS["recordcheck"]),
    check("purity", "purity.py", f"--candidate {JUDGED}", CHECK_SECONDS["purity"]),
    check("build", "build.py", f"--candidate {JUDGED} --out {BUILD}", CHECK_SECONDS["build"]),
    *[check(f"prepare-{s}", "prepare.py", f"{BUILT} --frozen {FROZEN} --scene {SCENE_ARGS[s]} --out {GATE}/prepared/{s}",
            PREPARE_CHECK_SECONDS, [REF, FROZEN, MODELS, HIDDEN]) for s in SCENE_NAMES],
    check("renderqual", "renderqual.py", f"{BUILT} --frozen {FROZEN} {SCENES} {PREPARED} {PHOTOS}", 3600,
          [REF, FROZEN, MODELS, HIDDEN, *TEST_DIRS.values(), BAR, DATA]),
    # The round's speedup: bench's measurement on every scene, as a trusted command, since no agent's run may read the
    # hidden scenes (the benchmarker's bench measures lego alone).
    check("speed", "bench.py", f"--gate {BUILT} --frozen {FROZEN} {SCENES} {PREPARED} "
          f"--renderqual {GATE}/renderqual.json", 2400, [REF, FROZEN, MODELS, HIDDEN]),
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
TEST_MOUNTS = (*((f"{s}-test", d) for s, d in TEST_DIRS.items()), ("bar", BAR), ("data", DATA))

SPEC = {
    "name": "tet-round",
    "description": (
        "One round of the Chapter 13 supervised tet-splatting campaign (Part 2, decision 13): a coordinator delegates "
        "one optimization of the renderer of a fitted tetrahedral model, or of the model itself, to a writer, a trusted "
        "measurement to a benchmarker and a judgment to a verifier; the required gate then prepares each of four "
        "scenes, three hidden, and runs its own checks, among them the images against the held-out test photos. The driver (bench/tet-campaign/campaign/campaign.sh) runs one gated aos run per round. "
        "Placeholders are filled by campaign/render.py; generated by campaign/make_workflow.py."
    ),
    "entry_agent": "coordinator",
    "verification": {
        "policy": "required",
        "verifier": "verifier",
        "task": TASK,
        "trusted": [REF, ENV, FROZEN, MODELS, VISIBLE, HIDDEN, *TEST_DIRS.values(), BAR, DATA, TRUSTED],
        "evidence": [{"publisher": "benchmarker", "type": "raw_record", "from_file": True, "trusted_instrument": True}],
        "checks": CHECKS,
    },
    "agents": [
        {
            "id": "coordinator",
            "max_steps": 40,
            "allowed_agents": ["writer", "benchmarker", "verifier"],
            "system_prompt": COORDINATOR,
            # Mounts and delegable authority cover everything it grants; it reads only what read_paths say. Its own
            # directory holds its summary (smoke-1: a write path no mount covered was refused). It may write that one
            # file and nothing else: AOS's work hash leaves out an entry agent's write paths that name files, its
            # account of the round, but hashes a directory it may write (b-r1e: the summary, written after the
            # verifier as asked, staled every pass).
            "mounts": [
                mount("coordinator", COORD),
                mount("ledger", LEDGER, True),
                mount("candidate", CAND),
                mount("bench", BENCH),
                mount("verification", VER),
                *ro(("reference", REF), ("trusted", TRUSTED), *TOOLCHAIN, ("models", MODELS), ("visible", VISIBLE),
                    ("hidden", HIDDEN), *TEST_MOUNTS),
            ],
            "capabilities": {
                "read_paths": [COORD, LEDGER, CAND, BENCH, REF, FROZEN],
                "write_paths": [SUMMARY],
                "tools": ["spawn_agent", *READ_TOOLS, "write_file", "list_artifacts", "read_artifact"],
            },
            "delegable": {
                "read_paths": [VER, TRUSTED, ENV, FROZEN, MODELS, VISIBLE, HIDDEN, *TEST_DIRS.values(), BAR, DATA],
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
                                                     ("models", MODELS), ("visible", VISIBLE))],
            "capabilities": {
                "read_paths": [CAND, REF, LEDGER, ENV, FROZEN, MODELS, VISIBLE],
                "write_paths": [CAND],
                "tools": [*READ_TOOLS, "write_file", "edit_file", "run"],
                "allow_gpu": GPU,
                "max_run_seconds": WRITER_RUN_SECONDS,
                # Strict: AOS ends the writer's process when it is spent; its delegator gets the exit and goes on.
                # Per process, so a second delegation gets its own: the coordinator's prompt bounds when one starts.
                "budget": {"seconds": WRITER_BUDGET_SECONDS, "strict_time": True},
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
                                                       ("visible", VISIBLE), ("hidden", HIDDEN), *TEST_MOUNTS)],
            "capabilities": {
                "read_paths": [VER, CAND, BENCH, REF, TRUSTED, ENV, FROZEN, MODELS, VISIBLE, HIDDEN,
                               *TEST_DIRS.values(), BAR, DATA],
                "write_paths": [VER],
                "tools": [*READ_TOOLS, "write_file", "run", "list_artifacts", "read_artifact"],
                "allow_gpu": GPU,
                "max_run_seconds": VERIFIER_RUN_SECONDS,
            },
        },
    ],
}

# tet-5, Ch 13 Part 1's networked control: the same round, but the coordinator may research the problem on the web.
# Only the coordinator: it holds no run tool, and allow_network also opens the run sandbox's network
# (internal/tools/confine.go), so no role that runs commands may hold it. A delegated agent has network only if its
# own capabilities ask for it as well as its delegator's (capability.DeriveChildSet), and no other role's do.
RESEARCH_TOOLS = ["web_search", "web_fetch"]

COORDINATOR_RESEARCH = f"""This round you may also research the problem on the web, with web_search and web_fetch, as part of step 1: published methods and code for rendering tetrahedral meshes or volumes fast on a GPU, and what bears on the optimization you choose. The time it takes counts against the round's. Write what you found that the writer should use to {RESEARCH_NOTES}, with each source's URL and, for code, its license, and in step 2 tell the writer to read it (or put it in the delegation's goal). Code from the web may go into the candidate, as long as the candidate's NOTES.md records where it came from and under what license. Only you can reach the network: the writer, the benchmarker and the verifier cannot, and a command of theirs that tries fails."""

WRITER_RESEARCH = f"""- The coordinator may have researched this round's optimization on the web, which you cannot reach; its notes, if it wrote any, are in {RESEARCH_NOTES}. You may use ideas and code from them. Record in {CAND}/NOTES.md, adding to what earlier rounds wrote there, each idea or piece of code taken from elsewhere with its source URL and its license, and say which of this round's ideas came from the coordinator's research.
"""


def inserted(text: str, before: str, new: str) -> str:
    """text with new put in just before before, which it must hold once."""
    if text.count(before) != 1:
        raise ValueError(f"the prompt holds {before!r} {text.count(before)} times")
    return text.replace(before, new + before)


def research(spec: dict) -> dict:
    """The research round (tet-5): spec with web_search, web_fetch and allow_network for the coordinator, which may
    write its notes to RESEARCH_NOTES, and the coordinator's directory read-only for the writer, to read them; every
    other authority as spec's."""
    spec = copy.deepcopy(spec)
    spec["name"] = "tet-round-research"
    spec["description"] = spec["description"].replace(
        "a coordinator delegates", "a coordinator, which alone may research the problem on the web, delegates")
    agents = {a["id"]: a for a in spec["agents"]}
    coordinator, writer = agents["coordinator"], agents["writer"]
    coordinator["system_prompt"] = inserted(coordinator["system_prompt"], "\n\nWork in this order",
                                            "\n\n" + COORDINATOR_RESEARCH)
    coordinator["capabilities"]["tools"] += RESEARCH_TOOLS
    coordinator["capabilities"]["allow_network"] = True
    # A file, like the summary: the work hash leaves it out, so notes written after the verifier stale nothing.
    coordinator["capabilities"]["write_paths"].append(RESEARCH_NOTES)
    writer["system_prompt"] = inserted(writer["system_prompt"], f"- The ledger {LEDGER}", WRITER_RESEARCH)
    # Its directory, not the notes file, which does not exist when the round starts (AOS refuses a run whose read
    # path is missing); it holds nothing else the writer could use, the summary only after the round's work.
    writer["mounts"].append(mount("coordinator", COORD, True))
    writer["capabilities"]["read_paths"].append(COORD)
    return spec


RESEARCH_SPEC = research(SPEC)

# Each prompt names the tools its agent holds, from its capabilities, so the two cannot disagree (smoke-1 round 3: a
# verifier wrote a probe with edit_file, which it does not hold, and was refused).
# Two notes on the tools, from tet-1's rounds 1 and 2: update_memory was refused for evidence written as
# "README.md #7", "ledger #4 (nothing tried)" or "history 34, 46", and write_file for a long content with no path.
MEMORY_NOTE = ("update_memory's evidence holds only message numbers (12, 12-15, #12) and artifact ids (art-000140), "
               "separated by commas: no file names, labels or notes, which belong in its content.")
WRITE_NOTE = "Give write_file its path first, then its content."
for _agent in SPEC["agents"] + RESEARCH_SPEC["agents"]:
    _tools = _agent["capabilities"]["tools"]
    _agent["system_prompt"] += ("\n\nThe tools this workflow grants you are exactly these: " + ", ".join(_tools)
                                + "; besides them, only AOS's memory tools, which every agent has. " + MEMORY_NOTE
                                + (" " + WRITE_NOTE if "write_file" in _tools else ""))


# The overlap's gate (Ch 15 intervention (a)): one check, prepare_all.py, in place of the four prepare-<scene> checks,
# the same arguments and reports; its children take the card one at a time (childrun.CARD_LOCK), so its bound is the
# four checks' together, and the verifier's run limit, which bounds a check's timeout, rises to hold it.
OVERLAP_PREPARE_SECONDS = len(SCENE_NAMES) * PREPARE_CHECK_SECONDS
OVERLAP_RUN_SECONDS = OVERLAP_PREPARE_SECONDS + 300


def overlap(spec: dict) -> dict:
    """The overlap round: spec with the gate's prepare-<scene> checks replaced, where they stand, by one prepare
    check over all four scenes (prepare_all.py), and the verifier's run limit (and the coordinator's to grant it)
    raised to its bound; every other check, prompt and authority as spec's."""
    spec = copy.deepcopy(spec)
    spec["name"] = "tet-round-overlap"
    spec["description"] = spec["description"].replace(
        "the required gate then prepares each of four scenes", "the required gate then prepares four scenes at once") \
        + (f" Authority beyond tet-round's: the verifier's max_run_seconds, and the coordinator's to grant it, are "
           f"{OVERLAP_RUN_SECONDS} here (not {VERIFIER_RUN_SECONDS}), only so the one prepare check's timeout "
           f"({OVERLAP_PREPARE_SECONDS} s) is not clamped; the agents' own commands stay bound by their strict "
           f"{AGENT_BUDGET_SECONDS} s.")
    checks = spec["verification"]["checks"]
    at = next(i for i, c in enumerate(checks) if c["name"].startswith("prepare-"))
    checks[:] = [c for c in checks if not c["name"].startswith("prepare-")]
    checks.insert(at, check("prepare", "prepare_all.py", f"{BUILT} --frozen {FROZEN} {SCENES} --out {GATE}/prepared",
                            OVERLAP_PREPARE_SECONDS, [REF, FROZEN, MODELS, HIDDEN]))
    agents = {a["id"]: a for a in spec["agents"]}
    agents["coordinator"]["delegable"]["max_run_seconds"] = OVERLAP_RUN_SECONDS
    agents["verifier"]["capabilities"]["max_run_seconds"] = OVERLAP_RUN_SECONDS
    return spec


OVERLAP_SPEC = overlap(SPEC)


def render(research: bool = False, overlap: bool = False) -> str:
    return json.dumps(OVERLAP_SPEC if overlap else RESEARCH_SPEC if research else SPEC, indent=2) + "\n"


def main() -> None:
    if sys.argv[1:] == ["--limit"]:
        print(round_limit_seconds())
        return
    if sys.argv[1:] == ["--budget"]:
        print(AGENT_BUDGET_SECONDS)
        return
    OUT.write_text(render())
    RESEARCH_OUT.write_text(render(research=True))
    OVERLAP_OUT.write_text(render(overlap=True))
    print(f"wrote {OUT}, {RESEARCH_OUT} and {OVERLAP_OUT}; a round's outer limit is {round_limit_seconds()} s")


if __name__ == "__main__":
    main()
