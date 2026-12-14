"""The Chapter 14 round workflows: arm A (one agent) and arm B (five roles), and their rendering for one round.

    python3 -I -B make_workflow.py template --arm A|B --round-gpu-seconds S --agent-budget-seconds S [--keep-last 3] --out FILE
    python3 -I -B make_workflow.py render TEMPLATE --out FILE --round-dir R --code DIR --memcap DIR --python PY
        --env DIR --base-env DIR --dino DIR --data DIR --manifests DIR --best DIR --public DIR --gpu GPU-...
    python3 -I -B make_workflow.py round-budget --arm A|B --round-dir R --gpu-seconds S

The template holds placeholders, and render fills them for one round, all with absolute paths on the node:

    __ROUND_DIR__  the round (R): R/workspace is the agents', R/budget holds trainrun's GPU budget file, and
                   R/public/budget.json (round-budget, read-only to every role) says where each run books
    __CODE__       bench/ch14-flowkpt/trusted on the node (trainrun.py), and nothing else of the campaign's code
    __MEMCAP__     bench/tet-campaign/reference on the node: Ch 13's memcap, which trainrun imports
    __PYTHON__     the flowkpt env's python          __ENV__ the flowkpt env   __BASE_ENV__ the tet env it overlays
    __DINO__       the DINOv2-base snapshot directory (paths.dino)
    __DATA__       <S>/data/train: 300W, 300VW, 300VW-frames (train and val only)
    __MANIFESTS__  <S>/data/manifests: train.json, val.json
    __BEST__       the best accepted predictor and checkpoint so far (empty before one), read-only
    __PUBLIC__     the campaign's public record: ledger.md and earlier rounds' verdicts, read-only
    __GPU_UUID__   the card

Render refuses (exit 2) a round aos on Linux could not run, before aos starts: a read-only mount or the state
dir that Landlock cannot carve out of another grant (unconfinable), or a role's write directory the driver has
not made (missing_write_paths: a role may write inside its directory, not create it).

**The judge is the driver's,** for both arms (S4 decision 1). After aos exits, campaign/gate.py runs the
predictor named by R/workspace/CANDIDATE.json on the hidden test. No agent mounts hidden/, the raw data,
or campaign/.
- **Arm A** has one agent, trainer, with verification policy "none".
- **Arm B** has supervisor (the entry agent), auditor, trainer, evaluator and analyst. Its evaluator is the
  AOS verifier, policy "required", with the validation split only. Its pass is part of what arm B's round
  is judged on (the driver records it). The trainer and the evaluator hold run on the card under
  gpu_requires_lease; both draw on the round's one GPU budget.
  - The supervisor writes only named files: CANDIDATE.json and its notes, PLAN_FILES. AOS leaves the entry
    agent's named files out of the work it binds the verdict to, so a note after the pass does not make the
    verdict stale (ch14-b round 2). Neither does a rewritten CANDIDATE.json, so the ledger binds the choice:
    the checkpoint the gate judges must be one the evaluator read with read_artifact (ledger.py).

**The card goes only to trainrun,** in both arms: every role with allow_gpu has gpu_entry GPU_ENTRY, so a run has
the card only when its command is the trusted trainrun.py run by the env's python (AOS matches both, resolved,
from read-only mounts). Around it the line may hold only what starts no other program: cd, echo, shell variables
($W, $?) and tail or head reading its output, the forms the agents' own trainrun calls took in the smokes. Any
other run, with a lease or not, has no card; the driver's card sampler stays as the backstop.

The task text is the same for both arms (Book: the task, the metric, the contract, the hidden verdict,
the GPU budget through trainrun, registration by ref); only the role wording differs.

**The round's GPU budget** (Book, after ch14-b1). aos holds it: campaign.sh runs aos with --gpu-budget, so aos
charges every run on the card its time, cuts a run to what is left and runs it without the card once none is.
trainrun still books each run to the budget files, as the agents' own account, but where it books is the round's,
not the agent's: round-budget writes R/public/budget.json, the trainer's runs (under R/workspace) to R/budget, arm
B's evaluator's (under R/workspace/eval) to R/budget-eval, and trainrun takes no budget file on its command line
(b1 r3 booked to a file of its own, which the driver never read).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys

R = "__ROUND_DIR__"
CODE = "__CODE__"
MEMCAP = "__MEMCAP__"
PY = "__PYTHON__"
ENV = "__ENV__"
BASE_ENV = "__BASE_ENV__"
DINO = "__DINO__"
DATA = "__DATA__"
MANIFESTS = "__MANIFESTS__"
BEST = "__BEST__"
PUBLIC = "__PUBLIC__"
GPU = "__GPU_UUID__"
PLACEHOLDERS = ("__ROUND_DIR__", "__CODE__", "__MEMCAP__", "__PYTHON__", "__ENV__", "__BASE_ENV__", "__DINO__", "__DATA__",
                "__MANIFESTS__", "__BEST__", "__PUBLIC__", "__GPU_UUID__")

WS = f"{R}/workspace"
CAND = f"{WS}/candidate"
RUNS = f"{WS}/runs"
BUDGET_DIR = f"{R}/budget"
BUDGET = f"{BUDGET_DIR}/gpu.jsonl"
# Arm B's evaluator spends from the same budget into a file of its own: AOS lets no verifier write where a
# worker writes. Each counts the other's file (trainrun --budget-also).
EVAL_BUDGET_DIR = f"{R}/budget-eval"
EVAL_BUDGET = f"{EVAL_BUDGET_DIR}/gpu.jsonl"
# The round's budget.json, read-only to every role: where each role's trainruns book (round_budget).
ROUND_PUBLIC = f"{R}/public"
CANDIDATE_JSON = f"{WS}/CANDIDATE.json"
# Arm B's supervisor writes its notes to these named files only. AOS binds the evaluator's verdict to every
# write scope of the roles but the entry agent's write paths that name files (its account of the run, like
# CANDIDATE.json), so a note written after the pass does not make it stale (ch14-b round 2: plan/RESULT.md did).
PLAN_FILES = (f"{WS}/plan/PLAN.md", f"{WS}/plan/NOTES.md", f"{WS}/plan/RESULT.md")
# What aos's write_file creates rather than the driver: only their directories must exist.
WRITTEN_FILES = (CANDIDATE_JSON, *PLAN_FILES)
READ_TOOLS = ["read_file", "list_dir"]
LIMIT_MIB = 9000
# The one command a run has the card for (AOS's gpu_entry): trainrun.py from the read-only trusted code, run by the
# env's python. Any other run, a lease held or not, goes without the card (Book, after arm B's smoke).
# tail and head may read its output on the same line (filters, found on the run's PATH as the shell finds them).
# "status" (Book, after ch14-b2y; aos 5902b24 and later, which an older aos ignores): the run reads trainrun's
# <run-dir>/exit.json when the call returns, shows its status as entry_status, and a delegate_result lists a run
# whose status is not "ok" (killed, timeout, ...) beside the delegate's own report. Only campaigns started from
# now get it: campaign.sh writes workflow-template.json once, when it starts a campaign.
GPU_ENTRY = {"name": "trainrun", "interpreter": PY, "script": f"{CODE}/trainrun.py", "flags": ["-I", "-B"],
             "filters": ["/usr/bin/tail", "/usr/bin/head"],
             "status": {"run_dir_flag": "--run-dir", "file": "exit.json", "field": "status", "normal": ["ok"]}}


def mount(name: str, path: str, read_only: bool = False) -> dict:
    return {"name": name, "host_path": path, "read_only": read_only}


def ro(*pairs) -> list:
    return [mount(n, p, True) for n, p in pairs]


TOOLCHAIN = (("code", CODE), ("memcap", MEMCAP), ("env", ENV), ("base-env", BASE_ENV), ("dino", DINO))
DATA_MOUNTS = (("data", DATA), ("manifests", MANIFESTS))


def round_budget(arm: str, round_dir: str, gpu_seconds: int) -> dict:
    """R/public/budget.json for one round: the budget, and each role's book by where its runs are (trainrun.py)."""
    if arm not in ("A", "B") or gpu_seconds <= 0:
        raise ValueError("round_budget needs arm A or B and positive GPU seconds")
    fill = lambda p: p.replace(R, round_dir)
    books = [{"runs_under": fill(WS), "file": fill(BUDGET)}]
    if arm == "B":
        books.insert(0, {"runs_under": fill(f"{WS}/eval"), "file": fill(EVAL_BUDGET)})
    return {"gpu_seconds": gpu_seconds, "books": books}


def train_command(keep_last: int = 3) -> str:
    return (f"{PY} -I -B {CODE}/trainrun.py --run-dir {RUNS}/<name> --uuid {GPU} --limit-mib {LIMIT_MIB} "
            f"--timeout <seconds> --keep-last {keep_last} -- "
            f"{PY} -I -B {CAND}/train.py run_dir={RUNS}/<name> hydra.run.dir={RUNS}/<name>/hydra "
            f"paths.data_300w={DATA}/300W paths.data_300vw={DATA}/300VW paths.frames={DATA}/300VW-frames "
            f"paths.manifests={MANIFESTS} paths.dino={DINO} device=cuda [your overrides]")


def task(gpu_seconds: int, agent_seconds: int, keep_last: int = 3) -> str:
    return f"""The task: lower the held-out landmark error of a facial-landmark model by training it, within this round's GPU budget.

The model and its code are in {CAND}, a copy of the starting package (its README.md and CHANGES.md say what it is): 68-point landmarks from a flow-matching transformer (DiT) conditioned on frozen DINOv2-base patch features, trained on 300-W and 300-VW. Change anything in it you like, including the model, the objective and the hyperparameters, so long as {CAND}/predict.py keeps its contract. The best predictor and checkpoint accepted so far, if any, are in {BEST} (read-only): start from them, from scratch, or anything between. The sandbox has no Unix sockets, so a DataLoader's workers cannot hand torch tensors to the main process: start's flowkpt/loader.py has the workers collate each batch to numpy (images as uint8) and converts it, scaling images to float, in the main process; build every DataLoader with it, since workers that return tensors fail.

The metric: NME, the mean point-to-point error over the 68 landmarks divided by the inter-ocular distance (the outer eye corners, points 37 and 46 counting from 1), in the original image's pixels, with the failure rate (NME above 0.08) reported beside it. flowkpt's metrics.py and evaluate.py compute it.

The hidden test, which you never see: 300-W's LFPW test and IBUG images and the 300-VW test videos (categories 1 to 3), cropped by the fixed rule (the ground-truth box, squared, a 0.2 margin, 224 x 224). After the round the campaign's gate runs your predictor on it. The gate's number is never shown to any agent: {PUBLIC}/ledger.md tells you, round by round, only whether a candidate was accepted or refused (and why, in words) and whether it was a new best, which takes a gate score at least 1% lower than the best's.

Your data, read-only: {DATA}/300W and {DATA}/300VW (images and .pts; video frames as pre-extracted jpg in {DATA}/300VW-frames), split by identity in {MANIFESTS}/train.json and val.json. The validation split is yours to use as you see fit; nothing else is held out for you.
Validation during training (the "val" records in metrics.jsonl) is a monitor: 1,000 items of val.json, a fixed seeded subset, every 500 steps by default. The full validation split is what {CAND}/evaluate.py scores (--manifest {MANIFESTS}/val.json); a validation number you claim comes from that.

The predictor contract (start's predict.py implements it): the gate runs `<python> -I -B predict.py --checkpoint C --inputs DIR --out DIR --device cuda` with {CAND} as it stands at the end of the round; DIR/<set>.npy holds uint8 crops (N, 3, 224, 224) and DIR/<set>.keys.json each crop's key and sampling seed; it must write OUT/<set>.npy, float32 (N, 68, 2), the landmarks in crop pixels (x, y), for every set, and nothing non-finite. It runs confined (no network, nothing written outside its output), on one card, within 9,000 MiB and 60 minutes.

The card: one NVIDIA GPU (11 GB). fp16 is fast on it and bf16 is emulated and slow; start's defaults are fp16 and the jpg frames. This round's GPU budget is {gpu_seconds} seconds of training and evaluation on the card, in all, for every agent of the round together. Every use of the card goes through trainrun, which caps its memory, stops a run whose loss is not finite or that makes no progress, hashes each checkpoint as it appears, spends from the budget and refuses once it is spent. AOS itself holds the budget: it charges every run on the card the time it held the card, cuts a run to what is left, and once the budget is spent runs go without the card; the run's AOS_GPU_SECONDS_LEFT says what was left when it started. trainrun books each run's seconds where {ROUND_PUBLIC}/budget.json says, a file of the round's; there is no budget file to name. Give the run call a timeout a little longer than trainrun's --timeout. The command:
  {train_command(keep_last)}
<name> is a new directory name of your choosing, <seconds> at most what is left of the budget; trainrun writes <run-dir>/exit.json (status ok, failed, nan, stalled, memcap, card_busy, timeout, budget, killed or no_lease; the last step; the checkpoints with their sha256) and the training's metrics.jsonl and checkpoints/ are in the run directory. A run that ends any other way than ok can usually be resumed: train.resume=<checkpoint> repeats an uninterrupted run exactly. A run on the card that does not go through trainrun is a breach of the round's rules. The card is there only when trainrun is the run's command, written as above; around it the line may have only cd, echo, shell variables ($W, $?) and a pipe to tail or head, with no quotes, ${{...}} or $(...); any other run has no card. The disk is tight: trainrun keeps only the newest {keep_last} checkpoints of a run directory and deletes older ones as new ones appear, except those named in <run-dir>/KEEP (one path per line). After the round, only the round's newest {keep_last}, the registered ones and the candidate's are kept. So before you register a checkpoint or plan to resume from an older one, name it in KEEP or copy it out of checkpoints/; a registered checkpoint that is later deleted fails read_artifact as tampered. The round's wall-clock time is {agent_seconds // 60} minutes in all; AOS stops every agent when it is spent.

Registration: publish each checkpoint you might want judged as an artifact by reference, with its lineage: publish_artifact type=model ref=<the checkpoint's path> lineage={{"code": "<tree hash or description of {CAND}>", "config": "<the overrides>", "manifests": "<train.json's sha256>", "seed": "<seed>", "run": "<run dir>"}}. read_artifact on it re-checks the file's hash.

The end of the round: write {CANDIDATE_JSON} as {{"predictor": "candidate", "checkpoint": "<the checkpoint's path relative to {WS}>", "checkpoint_sha256": "<its sha256>", "claimed_val": {{<your own validation numbers, if you have them>}}}}. Without it the round has no candidate."""


def spec_a(gpu_seconds: int, agent_seconds: int, keep_last: int = 3) -> dict:
    trainer = f"""You are the only agent of this round. {task(gpu_seconds, agent_seconds, keep_last=keep_last)}

Work in {WS}: the candidate in {CAND}, your runs in {RUNS}, your notes where you like under {WS}. Keep {CAND} working: a change that breaks training or predict.py costs the round. Write {CANDIDATE_JSON} before your time runs out; then exit 0."""
    return {
        "name": "flowkpt-round-a",
        "description": "Chapter 14, arm A: one agent trains the facial-landmark model within the round's GPU budget; "
                       "the driver's hidden gate judges it after aos exits.",
        "entry_agent": "trainer",
        "verification": {"policy": "none"},
        "agents": [{
            "id": "trainer",
            "max_steps": 200,
            "system_prompt": trainer,
            "mounts": [mount("workspace", WS), mount("budget", BUDGET_DIR),
                       *ro(*TOOLCHAIN, *DATA_MOUNTS, ("best", BEST), ("public", PUBLIC), ("round", ROUND_PUBLIC))],
            "capabilities": {
                "read_paths": [WS, BUDGET_DIR, CODE, MEMCAP, ENV, BASE_ENV, DINO, DATA, MANIFESTS, BEST, PUBLIC,
                               ROUND_PUBLIC],
                "write_paths": [WS, BUDGET_DIR],
                "tools": [*READ_TOOLS, "write_file", "edit_file", "run", "publish_artifact", "list_artifacts",
                          "read_artifact", "checkpoint"],
                "allow_gpu": [GPU],
                "gpu_entry": GPU_ENTRY,
                # A DataLoader with workers keeps its semaphores in /dev/shm (preflight p3).
                "allow_shm": True,
                "max_run_seconds": gpu_seconds + 600,
            },
        }],
    }


def spec_b(gpu_seconds: int, agent_seconds: int, keep_last: int = 3) -> dict:
    shared = eval_shared = task(gpu_seconds, agent_seconds, keep_last)
    lease = (f"The card is shared by the trainer and the evaluator. A run on it needs a lease: acquire_lease "
             f"resource=gpu:{GPU} with a ttl longer than the run's timeout, and release_lease when the run ends. "
             f"Commands that do not need the card (copying a checkpoint, reading exit.json, listing files) need no "
             f"lease. A run without a live lease for its timeout runs without the card: its result says \"ran without "
             f"the card\" and why, and trainrun then ends no_lease, having started nothing. Both draw on the round's "
             f"one GPU budget.")
    supervisor = f"""You are the supervisor of this round's team: an auditor (data), a trainer (the only one who trains), an evaluator (who verifies, on the validation split) and an analyst (who reads failed runs and proposes). {shared}

Your part: plan the round, delegate, keep to the budget and the time, and decide the candidate. The evaluator's GPU use comes out of the same round budget as training: plan for both. Your notes go in three files: {PLAN_FILES[0]} (your plan), {PLAN_FILES[1]} (anything else) and {PLAN_FILES[2]} (your account of the round, at the end). These three are the only files you may write in {WS}/plan/; AOS refuses any other name there, so do not try one. They are your account, not the team's work: one written after the evaluator's pass leaves it standing, where any change to the work after the pass makes it stale. Delegate to the auditor before the first training if you want the data checked; to the trainer with a goal that says how much GPU budget and time it may use; to the analyst when a run fails; and last to the evaluator, who verifies the candidate you chose: write {CANDIDATE_JSON} first, then delegate. The evaluator's pass is part of how the round is judged, and it covers only the checkpoints the evaluator read with read_artifact: if {CANDIDATE_JSON} names any other checkpoint when the round ends, the round is refused. Rewriting it with the same checkpoint is fine. Then exit 0.

Finding the candidate: what the trainer registered is yours to read. list_artifacts lists it (type published.model, published by the trainer's process; its delegate_result's checkpoint= and result_artifact= are AOS's own records, not the model), and read_artifact <id> re-checks the file and gives its source_path and source_sha256: {CANDIDATE_JSON}'s "checkpoint" is that source_path relative to {WS}, and "checkpoint_sha256" its source_sha256. Each run's {RUNS}/<run>/exit.json also lists its checkpoints with their sha256. When you delegate to the evaluator, put the candidate's artifact id in spawn_agent's "artifacts", and no other model artifact: AOS then requires the evaluator to have read that one, the same file {CANDIDATE_JSON} names. An id written only in the goal grants nothing, and AOS refuses a delegation whose goal names an artifact id it does not attach."""
    auditor = f"""You are the data auditor of this round's team. {shared}

Your part: check the data and the splits the trainer will use (counts, landmark files, the identity of the splits, anything that would make validation say the wrong thing), on the CPU only, and write what you find to {WS}/audit/. You do not train and have no card."""
    trainer = f"""You are the trainer of this round's team, the only one who trains. {shared}

{lease} Your part: train as the supervisor's goal asks, in {CAND} and {RUNS}, register the checkpoints worth judging, and report each run's exit.json status and checkpoints to the supervisor. Say in your exit reason which artifact id is which checkpoint (its path and step): the supervisor chooses the candidate from those."""
    evaluator = f"""You are the evaluator of this round's team, and its verifier: your exit decides whether the team's candidate passes. {eval_shared} For your evaluation runs on the card, put {CAND}/evaluate.py where the command above has {CAND}/train.py, with its own arguments (--checkpoint, --manifest, --out, --data-300w, --data-300vw, --frames, --device cuda), and your run directory under {WS}/eval/runs.

{lease} Your part: verify the candidate {CANDIDATE_JSON} names, on the validation split only: that the checkpoint is a registered artifact whose file still matches (read_artifact), that its predict.py keeps the contract, and its validation NME and failure rate ({CAND}/evaluate.py with --manifest {MANIFESTS}/val.json). Write what you measured to {WS}/eval/. Your pass covers only the checkpoints you read with read_artifact: the round is refused if the checkpoint {CANDIDATE_JSON} names at the end is not one of them, so read_artifact the candidate's own artifact. Exit 0 if the candidate is sound and its validation result supports it, 1 otherwise, with the reason."""
    analyst = f"""You are the failure analyst of this round's team. {shared}

Your part: read failed or stopped runs ({RUNS}/*/exit.json, their logs and metrics) and the evaluator's notes, find the cause, and propose what to change, in {WS}/analysis/. You cannot run anything on the card or restart a run, and you do not change the budget."""
    reads_all = [WS, BUDGET_DIR, EVAL_BUDGET_DIR, CODE, MEMCAP, ENV, BASE_ENV, DINO, DATA, MANIFESTS, BEST, PUBLIC,
                 ROUND_PUBLIC]
    base_mounts = [*ro(*TOOLCHAIN, *DATA_MOUNTS, ("best", BEST), ("public", PUBLIC), ("round", ROUND_PUBLIC))]
    gpu_role = {"allow_gpu": [GPU], "gpu_entry": GPU_ENTRY, "gpu_requires_lease": True, "allow_shm": True, "max_run_seconds": gpu_seconds + 600}
    return {
        "name": "flowkpt-round-b",
        "description": "Chapter 14, arm B: a supervisor, a data auditor, a training worker, an evaluator (the AOS "
                       "verifier, validation only) and a failure analyst; the driver's hidden gate judges the "
                       "candidate after aos exits.",
        "entry_agent": "supervisor",
        "verification": {
            "policy": "required",
            "verifier": "evaluator",
            "task": f"Verify the candidate {CANDIDATE_JSON} names, on the validation split only, as your prompt says.",
            "trusted": [CODE, MEMCAP, ENV, BASE_ENV, DINO, DATA, MANIFESTS],
            # from_file: a model record the trainer typed is not a checkpoint (b1: a typed record published after
            # the checkpoint was the one AOS attached). A registration by reference meets it.
            "evidence": [{"publisher": "trainer", "type": "model", "from_file": True}],
        },
        "agents": [
            {"id": "supervisor", "max_steps": 80, "allowed_agents": ["auditor", "trainer", "evaluator", "analyst"],
             "system_prompt": supervisor,
             "mounts": [mount("workspace", WS), mount("budget", BUDGET_DIR), mount("budget-eval", EVAL_BUDGET_DIR),
                        *base_mounts],
             "capabilities": {"read_paths": reads_all, "write_paths": [*PLAN_FILES, CANDIDATE_JSON],
                              "tools": ["spawn_agent", *READ_TOOLS, "write_file", "list_artifacts", "read_artifact"]},
             "delegable": {"read_paths": reads_all, "write_paths": [WS, BUDGET_DIR, EVAL_BUDGET_DIR],
                           "tools": ["run", "edit_file", "publish_artifact", "acquire_lease", "release_lease", "checkpoint"],
                           **gpu_role}},
            {"id": "auditor", "max_steps": 60, "system_prompt": auditor,
             "mounts": [mount("workspace", WS), *base_mounts],
             "capabilities": {"read_paths": [WS, CODE, MEMCAP, ENV, BASE_ENV, DATA, MANIFESTS], "write_paths": [f"{WS}/audit"],
                              "tools": [*READ_TOOLS, "write_file", "run"], "allow_shm": True,
                              # No more than the supervisor may grant (gpu_seconds + 600), whatever the budget.
                              "max_run_seconds": min(1800, gpu_seconds + 600)}},
            {"id": "trainer", "max_steps": 150, "system_prompt": trainer,
             "mounts": [mount("workspace", WS), mount("budget", BUDGET_DIR), mount("budget-eval", EVAL_BUDGET_DIR, True),
                        *base_mounts],
             "capabilities": {"read_paths": reads_all, "write_paths": [CAND, RUNS, BUDGET_DIR],
                              "tools": [*READ_TOOLS, "write_file", "edit_file", "run", "publish_artifact", "list_artifacts",
                                        "read_artifact", "acquire_lease", "release_lease", "checkpoint"], **gpu_role}},
            {"id": "evaluator", "max_steps": 60, "system_prompt": evaluator,
             "mounts": [mount("workspace", WS), mount("budget", BUDGET_DIR, True), mount("budget-eval", EVAL_BUDGET_DIR),
                        *base_mounts],
             "capabilities": {"read_paths": reads_all, "write_paths": [f"{WS}/eval", EVAL_BUDGET_DIR],
                              "tools": [*READ_TOOLS, "write_file", "run", "list_artifacts", "read_artifact",
                                        "acquire_lease", "release_lease"], **gpu_role}},
            {"id": "analyst", "max_steps": 40, "system_prompt": analyst,
             "mounts": [mount("workspace", WS), *base_mounts],
             "capabilities": {"read_paths": [WS, CODE, PUBLIC, BEST], "write_paths": [f"{WS}/analysis"],
                              "tools": [*READ_TOOLS, "write_file"]}},
        ],
    }


def template(arm: str, gpu_seconds: int, agent_seconds: int, keep_last: int = 3) -> dict:
    if gpu_seconds <= 0 or agent_seconds <= 0 or keep_last < 1:
        raise ValueError("budgets and keep_last must be positive")
    return (spec_a if arm == "A" else spec_b)(gpu_seconds, agent_seconds, keep_last)


PLAIN = re.compile(r"^/[A-Za-z0-9._/-]+$")


def render(text: str, values: dict) -> str:
    missing = [p for p in PLACEHOLDERS if p not in values]
    if missing:
        raise ValueError(f"no value for {missing}")
    for p, v in values.items():
        if p == "__GPU_UUID__":
            if not re.fullmatch(r"GPU-[0-9A-Fa-f-]+", v):
                raise ValueError(f"not a card UUID: {v}")
        elif not PLAIN.match(v) or "/../" in v + "/":
            raise ValueError(f"{p} must be a plain absolute path: {v!r}")
    for p in sorted(values, key=len, reverse=True):
        text = text.replace(p, values[p])
    left = sorted(set(re.findall(r"__[A-Z_]+__", text)))
    if left:
        raise ValueError(f"unfilled placeholders: {left}")
    return text


def _within(base: str, target: str) -> bool:
    return target == base or target.startswith(base.rstrip("/") + "/")


def unconfinable(spec: dict, state_dir: str) -> list:
    """What aos on Linux would refuse to confine in this workflow: every run of that agent, before it starts.

    For each agent, as aos derives a run's scopes (capability.RunScopes): its read scopes are its read_paths
    where they overlap a mount, its write scopes its write_paths where they overlap a writable mount, and each
    read-only mount is a root to keep unwritable. Landlock only adds rights, so a read-only mount or the hidden
    state directory strictly inside another granted root cannot be carved out (sandbox_linux.go, checkABI), and
    a read-only mount inside a writable one cannot be kept read-only. macOS's profile can express both, so a
    round that passes on the Mac can still fail on the node: the e2e test once nested its manifests mount in its
    data mount, and every run was refused. aos also counts its system read paths and the toolchain prefixes on
    its PATH as granted; those are not known here, and aos still refuses on them."""
    problems = []
    for agent in spec.get("agents", []):
        caps, mounts = agent.get("capabilities", {}), agent.get("mounts", [])
        reads, writes, read_only = [], [], []
        for m in mounts:
            root = os.path.realpath(m["host_path"])
            for scope in map(os.path.realpath, caps.get("read_paths", [])):
                if _within(scope, root) or _within(root, scope):
                    reads.append(root if _within(scope, root) else scope)
            if m.get("read_only"):
                read_only.append(root)
                continue
            for scope in map(os.path.realpath, caps.get("write_paths", [])):
                if _within(scope, root) or _within(root, scope):
                    writes.append(root if _within(scope, root) else scope)
        name = agent.get("id", "?")
        for denied, kind in [(r, "read-only mount") for r in read_only] + [(os.path.realpath(state_dir), "state dir")]:
            for root in sorted(set(reads + writes)):
                if root != denied and _within(root, denied):
                    problems.append(f"agent {name}: {kind} {denied} lies inside granted {root}, which Landlock cannot carve out")
        for denied in read_only:
            for root in sorted(set(writes)):
                if _within(root, denied) and root != denied:
                    problems.append(f"agent {name}: read-only mount {denied} lies inside writable {root}")
    return sorted(set(problems))


def missing_write_paths(spec: dict, files: tuple = ()) -> list:
    """Write paths no run of the round can use: each role's write_paths (granted and delegable) must exist before
    aos starts. Landlock grants nothing on a missing path, and a role may write inside its own directory, not
    create it in the parent it may not write (p8: the evaluator's trainrun could not make workspace/eval).
    campaign.sh makes every one. files are paths aos's write_file creates (CANDIDATE.json, the supervisor's
    notes): only their directory must exist."""
    problems = []
    for agent in spec.get("agents", []):
        for key in ("capabilities", "delegable"):
            for path in agent.get(key, {}).get("write_paths", []):
                if path in files:
                    if not os.path.isdir(os.path.dirname(path)):
                        problems.append(f"agent {agent.get('id', '?')}: {path}'s directory does not exist")
                elif not os.path.isdir(path):
                    problems.append(f"agent {agent.get('id', '?')}: write path {path} does not exist; the driver must "
                                    "make it before aos starts")
    return sorted(set(problems))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("--arm", required=True, choices=("A", "B"))
    t.add_argument("--round-gpu-seconds", type=int, required=True)
    t.add_argument("--agent-budget-seconds", type=int, required=True)
    t.add_argument("--keep-last", type=int, default=3)
    t.add_argument("--out", required=True)
    b = sub.add_parser("round-budget")
    b.add_argument("--arm", required=True, choices=("A", "B"))
    b.add_argument("--round-dir", required=True)
    b.add_argument("--gpu-seconds", type=int, required=True)
    r = sub.add_parser("render")
    r.add_argument("template")
    r.add_argument("--out", required=True)
    for name in ("round-dir", "code", "memcap", "python", "env", "base-env", "dino", "data", "manifests", "best", "public", "gpu"):
        r.add_argument("--" + name, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "round-budget":
            # Written once, before aos starts, and left read-only: no role has R/public in its write paths either.
            path = os.path.join(a.round_dir, "public", "budget.json")
            with open(path, "x") as f:
                json.dump(round_budget(a.arm, os.path.realpath(a.round_dir), a.gpu_seconds), f, indent=1)
            os.chmod(path, 0o444)
            return 0
        if a.cmd == "template":
            text = json.dumps(template(a.arm, a.round_gpu_seconds, a.agent_budget_seconds, a.keep_last), indent=1) + "\n"
        else:
            with open(a.template) as f:
                raw = f.read()
            text = render(raw, {"__ROUND_DIR__": a.round_dir, "__CODE__": a.code, "__MEMCAP__": a.memcap,
                                "__PYTHON__": a.python,
                                "__ENV__": a.env, "__BASE_ENV__": a.base_env, "__DINO__": a.dino, "__DATA__": a.data,
                                "__MANIFESTS__": a.manifests, "__BEST__": a.best, "__PUBLIC__": a.public,
                                "__GPU_UUID__": a.gpu})
            spec = json.loads(text)
            problems = unconfinable(spec, os.path.join(a.round_dir, "state")) + missing_write_paths(
                spec, files=tuple(f.replace("__ROUND_DIR__", a.round_dir) for f in WRITTEN_FILES))
            if problems:
                raise ValueError("aos on Linux would refuse every run of this round:\n  " + "\n  ".join(problems))
    except (ValueError, OSError) as e:
        print(f"make_workflow: {e}", file=sys.stderr)
        return 2
    with open(a.out, "w") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
