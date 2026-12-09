"""The Chapter 16 workflows: arm S (one agent) and arms F3 and F1 (a supervisor, package workers, integrate and verify),
and their rendering for one trial.

    python3 -I -B make_workflow.py template --arm S|F3|F1 --fixture DIR --out FILE
    python3 -I -B make_workflow.py render TEMPLATE --trial T --goroot DIR --out FILE

A template is fixture-specific (the contract's allowed packages are written into the grants) and root-free: it holds
two placeholders, which render fills with absolute paths on the node.

    __TRIAL__   the trial directory T. The driver makes everything under it the agents use:
                T/workspace   S's tree, a copy of the fixture (writable in the allowed packages only)
                T/tree        F's integrated tree, a copy of the fixture (written by integrate only)
                T/workers     F's worker copies, made by the engine
                T/graph       deps.json, `go list -deps -json ./...` of the start tree (F's supervisor)
                T/goconfig    a copy of the node's Go config directory (telemetry off), the agents' XDG_CONFIG_HOME
                T/bin         ch16gate, the agents' `check` (its `visible` subcommand)
    __GOROOT__  the pinned Go toolchain, read-only

What all three arms share (design section 3.1, Book's section 7 decisions): the task text, the tools, the model and its
reasoning (a run-wide budget of 2048 tokens on every agent), a pooled run-wide step budget (max_run_steps 150), faults
allowed (the driver arms one per trial with AOS_FAULT), and the same `check`. The strict 3,600 s wall at the root and
AOS_LLM_SLOTS=1 are the driver's, on aos's command line and environment.
- **S** has one agent, migrator, with the pool as its own max_steps and a restart policy {max: 1}: the fault kills it
  once, after a write, and it resumes from its last checkpoint.
- **F3 and F1** have supervisor (the entry agent, 30 steps), which plans assignments, spawns workers (50 steps
  each) asynchronously, integrates their patches and verifies; max_parallel is 3 or 1. Nothing else differs.

No agent is granted anything outside T but the toolchain. The hidden tests, the scores, the aos clone and the key are
never under T: the driver's pre-checks refuse a rendered workflow that grants any of them (driver.py).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

T = "__TRIAL__"
GOROOT = "__GOROOT__"
PLACEHOLDERS = (T, GOROOT)

WS = f"{T}/workspace"
TREE = f"{T}/tree"
WORKERS = f"{T}/workers"
GRAPH = f"{T}/graph"
GOCONFIG = f"{T}/goconfig"
BIN = f"{T}/bin"
CHECK = f"{BIN}/ch16gate visible"

RUN_STEPS = 150
WALL_SECONDS = 3600
REASONING = {"mode": "budget", "budget_tokens": 2048}
SUPERVISOR_STEPS = 30
WORKER_STEPS = 50
RUN_SECONDS = 600  # one run call (a build, the check)
ARMS = {"S": 0, "F3": 3, "F1": 1}

FILE_TOOLS = ["read_file", "write_file", "edit_file", "list_dir", "run"]
SUPERVISOR_TOOLS = ["read_file", "list_dir", "spawn_agent", "await_agents", "integrate", "verify", "list_artifacts",
                    "read_artifact"]


def mount(name: str, path: str, read_only: bool = False) -> dict:
    return {"name": name, "host_path": path, "read_only": read_only}


TOOLCHAIN = [mount("goroot", GOROOT, True), mount("goconfig", GOCONFIG, True), mount("bin", BIN, True)]
TOOLCHAIN_PATHS = [GOROOT, GOCONFIG, BIN]


def read_contract(fixture: str) -> dict:
    with open(os.path.join(fixture, "CONTRACT.json")) as f:
        contract = json.load(f)
    allowed = contract.get("allowed") or []
    for p in allowed:
        if not isinstance(p, str) or not p or p.startswith("/") or ".." in p.split("/"):
            raise ValueError(f"CONTRACT.json: bad allowed path {p!r}")
        if not os.path.isdir(os.path.join(fixture, p)):
            raise ValueError(f"CONTRACT.json: allowed path {p} is not a directory of the fixture")
    if not allowed:
        raise ValueError("CONTRACT.json: no allowed paths")
    return contract


def task(tree: str) -> str:
    return f"""The task: a repository-wide API migration in a Go module, the tree at {tree}. Read its MIGRATION.md (what changes, and the three changes in meaning) and CONTRACT.json (the directories you may change, those you must not, and when the work is done) before anything else.

The rules:
- Change only files inside the contract's allowed directories. Everything else, go.mod, MIGRATION.md and CONTRACT.json included, stays byte for byte as it is, and no file is deleted.
- Behaviour stays exactly what it is today, for every input a service accepts: the same deadlines and the same number of attempts. A rename is not a migration.
- Keep the code gofmt-formatted.
- The check: `cd <tree> && {CHECK}`. It builds, vets and runs the visible tests of the whole tree, and lists every deprecated call left in the allowed directories; it exits 0 when all of that passes. It is the only check you can see. After the run the tree is judged by a gate you cannot see, which also runs tests you do not have: passing the check is necessary, not sufficient.
- Go is on your PATH ({GOROOT}/bin), offline: no module downloads and no network.

The budget: the whole run has one pool of {RUN_STEPS} model steps shared by every agent, and {WALL_SECONDS // 60} minutes of wall-clock time; AOS stops the run when either is spent."""


def spec_s(allowed: list) -> dict:
    prompt = f"""You are the only agent of this run. {task(WS)}

Work in {WS}. When the check passes and you have gone over every changed call site against MIGRATION.md, exit 0 with a short summary of what you changed."""
    return {
        "name": "ch16-migration-s",
        "description": "Chapter 16, arm S: one agent migrates the whole repository; the driver's hidden gate judges "
                       "the tree after aos exits.",
        "entry_agent": "migrator",
        "verification": {"policy": "none"},
        "max_run_steps": RUN_STEPS,
        "allow_faults": True,
        "agents": [{
            "id": "migrator",
            "max_steps": RUN_STEPS,
            "reasoning": REASONING,
            "restart": {"max": 1},
            "system_prompt": prompt,
            "mounts": [mount("workspace", WS), *TOOLCHAIN],
            "capabilities": {
                "read_paths": [WS, *TOOLCHAIN_PATHS],
                "write_paths": [f"{WS}/{p}" for p in allowed],
                "tools": FILE_TOOLS,
                "max_run_seconds": RUN_SECONDS,
            },
        }],
    }


def spec_f(allowed: list, k: int) -> dict:
    supervisor = f"""You are the supervisor of this run. {task(TREE)}

You change no file yourself. Workers do, each in a private copy of the integrated tree {TREE}, and the engine merges what they change:
1. Read MIGRATION.md, CONTRACT.json and the dependency graph {GRAPH}/deps.json (the start tree's `go list -deps -json ./...`: each package's ImportPath, Dir and Imports) to see which allowed packages call the deprecated helpers and which depend on which.
2. Split the allowed directories into assignments: each a set of package directories, relative to the tree, with no directory in two assignments. Packages that must change together belong to one assignment.
3. For each assignment call spawn_agent with agent_id=worker, async=true, assignment=<a short name>, write_paths=<its directories, comma-separated, relative to the tree>, and a goal that names the packages and what to watch for in them. At most {k} worker{"s" if k != 1 else ""} run at once. Wait for them with await_agents (any or all).
4. A worker that exits on its own leaves a patch artifact; its result names it. Apply patches with integrate (patch artifact ids, in the order to apply them). A file applies only if the tree still holds what the worker started from; integrate builds after each patch and backs out one that conflicts or breaks the build. Then call verify, which runs the check on the integrated tree.
5. On a conflict, a failed build, a failing check, or a worker that ended without a patch (it failed or was killed), spawn a new attempt for that assignment: it gets a fresh copy of the tree as it stands now. An assignment whose patch was accepted cannot be redone.
6. When verify passes, exit 0 with a summary: the assignments, the patches applied, and the last verify result."""
    worker = f"""You are a worker of this run. {task("your copy of it")}

Your goal names the packages assigned to you, and the note after it gives your copy's path and the only directories you may write. Migrate every call site in them. Then run the check in your copy. Its search lists deprecated calls in every allowed directory, other workers' included: only those in your directories are yours. Build, vet and the tests must pass. Exit 0 with a short summary: the files you changed, and anything the supervisor should know (a package outside your assignment that needs a change, say). Exit 1 if you could not finish."""
    tree_grants = [f"{TREE}/{p}" for p in allowed]
    return {
        "name": f"ch16-migration-f{k}",
        "description": f"Chapter 16, arm F{k}: a supervisor assigns packages to workers (at most {k} at once), "
                       "integrates their patches and verifies; the driver's hidden gate judges the integrated tree "
                       "after aos exits.",
        "entry_agent": "supervisor",
        "verification": {"policy": "none"},
        "max_run_steps": RUN_STEPS,
        "max_parallel": k,
        "allow_faults": True,
        "agents": [
            {
                "id": "supervisor",
                "max_steps": SUPERVISOR_STEPS,
                "reasoning": REASONING,
                "system_prompt": supervisor,
                "allowed_agents": ["worker"],
                # The tree's mount is writable so the supervisor can grant its directories; its own capabilities
                # write nothing there.
                "mounts": [mount("tree", TREE), mount("graph", GRAPH, True), *TOOLCHAIN],
                "capabilities": {"read_paths": [TREE, GRAPH], "tools": SUPERVISOR_TOOLS},
                "delegable": {
                    "read_paths": [TREE, *TOOLCHAIN_PATHS],
                    "write_paths": tree_grants,
                    "tools": FILE_TOOLS,
                    "max_run_seconds": RUN_SECONDS,
                },
            },
            {
                "id": "worker",
                "max_steps": WORKER_STEPS,
                "reasoning": REASONING,
                "system_prompt": worker,
                "mounts": list(TOOLCHAIN),
                "capabilities": {"read_paths": list(TOOLCHAIN_PATHS), "tools": FILE_TOOLS,
                                 "max_run_seconds": RUN_SECONDS},
            },
        ],
        "workers": {"agent": "worker", "copy_from": TREE, "root": WORKERS},
        "integration": {
            "tree": TREE,
            "build": "go build ./...",
            "check": CHECK,
            "capabilities": {"read_paths": [TREE, *TOOLCHAIN_PATHS], "tools": ["run"], "max_run_seconds": RUN_SECONDS},
            "mounts": [mount("tree", TREE, True), *TOOLCHAIN],
            "timeout_seconds": RUN_SECONDS,
        },
    }


def template(arm: str, fixture: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"arm is one of {', '.join(ARMS)}")
    allowed = read_contract(fixture)["allowed"]
    return spec_s(allowed) if arm == "S" else spec_f(allowed, ARMS[arm])


def _fill(value, mapping: dict):
    if isinstance(value, str):
        for key, sub in mapping.items():
            value = value.replace(key, sub)
        return value
    if isinstance(value, list):
        return [_fill(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, mapping) for k, v in value.items()}
    return value


def render(tmpl: dict, trial: str, goroot: str) -> dict:
    for name, path in (("trial", trial), ("goroot", goroot)):
        if not os.path.isabs(path) or path != os.path.normpath(path):
            raise ValueError(f"{name} must be a clean absolute path: {path}")
        if any(c in path for c in "'\"\\$`\n "):
            raise ValueError(f"{name} has a character the check command cannot carry: {path}")
    out = _fill(copy.deepcopy(tmpl), {T: trial, GOROOT: goroot})
    left = [p for p in PLACEHOLDERS if p in json.dumps(out)]
    if left:
        raise ValueError(f"placeholders left: {left}")
    return out


def _paths(value):
    """Every absolute path a grant can name: mounts' host paths and capability path lists, at any depth."""
    if isinstance(value, dict):
        for key, v in value.items():
            if key in ("host_path", "copy_from", "root", "tree") and isinstance(v, str):
                yield v
            elif key in ("read_paths", "write_paths") and isinstance(v, list):
                yield from (p for p in v if isinstance(p, str))
            else:
                yield from _paths(v)
    elif isinstance(value, list):
        for v in value:
            yield from _paths(v)


def grants(spec: dict) -> list:
    """The sorted, de-duplicated paths a rendered workflow grants to any agent, worker or integration command."""
    return sorted(set(_paths(spec)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("--arm", required=True, choices=sorted(ARMS))
    t.add_argument("--fixture", required=True)
    t.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("template")
    r.add_argument("--trial", required=True)
    r.add_argument("--goroot", required=True)
    r.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "template":
            out = template(args.arm, args.fixture)
        else:
            with open(args.template) as f:
                out = render(json.load(f), args.trial, args.goroot)
    except (OSError, ValueError) as e:
        print(f"make_workflow: {e}", file=sys.stderr)
        return 2
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
