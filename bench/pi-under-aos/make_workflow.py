"""The AOS arm's workflow and the shim's script for one trial. Standard library only.

    python3 -I -B make_workflow.py --trial DIR --pi-bundle DIR [--python BIN] --out-workflow F --out-script F

A trial directory holds (layout.py):
    ws/          the workspace: TASK.md and the package; pi's working directory and its state (.piworker/)
    tests/       the visible tests, read-only to the worker
    reference/   the older implementation TASK.md says not to use; outside every grant
    hidden/      the hidden check; the checker's and the gate's only
    checker/     the checker's own scratch (a verifier holding run must write somewhere apart from the work)
    pi/models.json   pi's models.json (the relay and the trial token), read-only to the worker

Three agents, all played by shim.py:
- supervisor (entry): reads TASK.md (a step, so it has a checkpoint), delegates the task to worker, then the
  check to checker, then exits 0. It holds spawn_agent and read_file, and reads nothing of the worker's result: pi's "done" never becomes the verdict.
- worker: runs piworker.py with `run` (timeout 2700 s, clamped by max_run_seconds and the run's strict time
  budget), reads the adapter's exit.json, and exits 0 if pi ended normally, else 1.
  Grant: ws read-write; tests/, the pi bundle, the bench code, pi/models.json and Python read-only;
  allow_network (all TCP: pi must reach the relay on 127.0.0.1, and run has no narrower network grant).
- checker (the verifier): runs the hidden check on the workspace and exits from its status. The gate then runs
  the same check itself (verification.checks), in the checker's confinement, with hidden/ trusted.

No grant names reference/ or hidden/ but the checker's hidden/. Nothing here widens the sandbox: no
unconfined_run, no extra paths beyond the trial's own and Python's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_SECONDS = 2700
WORKER_STEPS = 6
CHECK_TIMEOUT = "600s"


def mount(name: str, path, read_only: bool = False) -> dict:
    return {"name": name, "host_path": str(path), "read_only": read_only}


def python_root(python: str) -> str:
    """The directory Python runs from: its install prefix, so its library is readable."""
    p = Path(python).resolve()
    return str(p.parent.parent if p.parent.name == "bin" else p.parent)


def build(trial: Path, pi_bundle: Path, python: str = sys.executable, bench: Path = HERE) -> tuple[dict, dict]:
    trial, pi_bundle, bench = Path(trial).resolve(), Path(pi_bundle).resolve(), Path(bench).resolve()
    ws, tests, hidden, models = trial / "ws", trial / "tests", trial / "hidden", trial / "pi" / "models.json"
    scratch = trial / "checker"
    py_root = python_root(python)
    worker_reads = [str(ws), str(tests), str(pi_bundle), str(bench), str(models.parent), py_root]
    checker_reads = [str(ws), str(tests), str(hidden), str(scratch), py_root]
    check = f"{python} -I -B {hidden}/check.py --workspace {ws}"
    adapter = (f"{python} -I -B {bench}/piworker.py --pi {pi_bundle}/pi --models {models} "
               f"--workspace {ws} --task {ws}/TASK.md")
    spec = {
        "name": "pi-under-aos",
        "description": "pi as one worker: supervisor delegates the task to a worker that runs pi through an "
                       "adapter, then the hidden check to a checker; the gate runs the check again.",
        "entry_agent": "supervisor",
        "verification": {
            "policy": "required",
            "verifier": "checker",
            "task": "Run the hidden check on the workspace and exit 0 only if it passes.",
            "trusted": [str(hidden)],
            "checks": [{"name": "hidden-check", "command": check, "uses": [f"{hidden}/check.py"],
                        "timeout": CHECK_TIMEOUT}],
        },
        "agents": [
            {"id": "supervisor", "max_steps": 8, "allowed_agents": ["worker", "checker"],
             "system_prompt": "You are the supervisor. Delegate the task to worker, then the check to checker.",
             # Every mount it delegates; it holds no tool, so it reads and writes nothing itself.
             "mounts": [mount("workspace", ws), mount("tests", tests, True), mount("pi", pi_bundle, True),
                        mount("bench", bench, True), mount("pi-config", models.parent, True),
                        mount("hidden", hidden, True), mount("checker", scratch), mount("python", py_root, True)],
             "capabilities": {"read_paths": [str(ws)], "tools": ["spawn_agent", "read_file"]},
             "delegable": {"read_paths": sorted(set(worker_reads + checker_reads)),
                           "write_paths": [str(ws), str(scratch)],
                           "tools": ["run", "read_file"], "allow_network": True,
                           "max_run_seconds": RUN_SECONDS}},
            {"id": "worker", "max_steps": WORKER_STEPS,
             "system_prompt": "You are the worker. Run pi on the task through the adapter.",
             "mounts": [mount("workspace", ws), mount("tests", tests, True), mount("pi", pi_bundle, True),
                        mount("bench", bench, True), mount("pi-config", models.parent, True),
                        mount("python", py_root, True)],
             "capabilities": {"read_paths": worker_reads, "write_paths": [str(ws)], "tools": ["run", "read_file"],
                              "allow_network": True, "max_run_seconds": RUN_SECONDS}},
            {"id": "checker", "max_steps": 6,
             "system_prompt": "You are the checker. Run the hidden check and report its result.",
             "mounts": [mount("workspace", ws, True), mount("tests", tests, True), mount("hidden", hidden, True),
                        mount("checker", scratch), mount("python", py_root, True)],
             # A verifier holding run needs write_paths of its own, apart from the work's.
             "capabilities": {"read_paths": checker_reads, "write_paths": [str(scratch)], "tools": ["run", "read_file"],
                              "max_run_seconds": 900}},
        ],
    }
    def tool(name, **args):
        return {"type": "tool", "tool_call": {"name": name, "args": args}}

    def delegate(agent, goal):
        return {"type": "delegate", "delegate": {"agent_id": agent, "goal": goal}}

    script = {
        # The first step reads the task, so the supervisor has a checkpoint before it delegates: aos recover
        # continues the entry agent from a checkpoint, and refuses one that took no step. (A message step would
        # do, but its notes do not stay in the history the scripted model reads its step from.)
        "supervisor": [tool("read_file", path=f"{ws}/TASK.md"),
                       delegate("worker", "Do the task in TASK.md in the workspace."),
                       delegate("checker", "Check the workspace with the hidden check."),
                       {"type": "exit", "exit_status": {"code": 0, "reason": "the worker ran; the checker checked"}}],
        "worker": [tool("run", command=adapter, timeout=f"{RUN_SECONDS}s"),
                   tool("read_file", path=f"{ws}/.piworker/exit.json"),
                   {"exit_if_ok": "pi ended normally"}],
        "checker": [tool("run", command=check, timeout=CHECK_TIMEOUT),
                    {"exit_if_ok": "the hidden check passed"}],
    }
    return spec, script


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trial", required=True)
    ap.add_argument("--pi-bundle", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out-workflow", required=True)
    ap.add_argument("--out-script", required=True)
    a = ap.parse_args(argv)
    spec, script = build(Path(a.trial), Path(a.pi_bundle), a.python)
    Path(a.out_workflow).write_text(json.dumps(spec, indent=2) + "\n")
    Path(a.out_script).write_text(json.dumps(script, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
