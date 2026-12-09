#!/usr/bin/env python3
"""A fake `aos run` for the driver's dry run: it records what it was given (names and settings, never the key's
value), migrates one allowed file, and leaves the durable record a real run with the armed fault would: S's
migrator killed after a write and resumed by its successor; F's Nth worker killed, its assignment retried on a
fresh copy, the retry's patch accepted and integrated."""

import json
import os
import shutil
import sys

args = sys.argv[1:]
assert args[0] == "run", args
opt = {args[i]: args[i + 1] for i in range(1, len(args) - 2) if args[i].startswith("--") and not args[i + 1].startswith("--")}
workflow, state = opt["--workflow"], opt["--state-dir"]
trial = os.path.dirname(workflow)
with open(workflow) as f:
    spec = json.load(f)
env = os.environ
with open(os.path.join(trial, "fake-aos.json"), "w") as f:
    json.dump({"argv": [a for a in args], "has_key": bool(env.get("AOS_LLM_API_KEY")),
               "key_file_in_env": "AOS_LLM_KEY_FILE" in env, "slots": env.get("AOS_LLM_SLOTS"),
               "fault": env.get("AOS_FAULT"), "xdg": env.get("XDG_CONFIG_HOME"), "toolchain": env.get("GOTOOLCHAIN"),
               "path": env.get("PATH"), "tmpdir": env.get("TMPDIR"), "cwd": os.getcwd(),
               "context_window": env.get("AOS_LLM_CONTEXT_WINDOW"), "compact_ratio": env.get("AOS_COMPACT_RATIO")}, f)

kernel, arts = os.path.join(state, "kernel"), os.path.join(state, "artifacts")
os.makedirs(kernel, exist_ok=True)
os.makedirs(os.path.join(arts, "payloads"), exist_ok=True)
events, processes, index = [], {}, {}


def event(pid, kind, data):
    events.append({"id": f"evt-{len(events) + 1:06d}", "process_id": pid, "type": kind, "data": data})


def migrate(root, rel):
    with open(os.path.join(root, rel), "a") as f:
        f.write("\n// migrated\n")


def pick(root):
    """The first non-test Go file of the contract's first allowed directory."""
    with open(os.path.join(root, "CONTRACT.json")) as f:
        allowed = json.load(f)["allowed"][0]
    for dirpath, _, files in sorted(os.walk(os.path.join(root, allowed))):
        for name in sorted(files):
            if name.endswith(".go") and not name.endswith("_test.go"):
                return os.path.relpath(os.path.join(dirpath, name), root), allowed
    raise SystemExit("no Go file to migrate")


def sha(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# run.started as aos records it: the window from AOS_LLM_CONTEXT_WINDOW, else "unknown" and the default compaction.
window = env.get("AOS_LLM_CONTEXT_WINDOW", "")
event("pid-000001", "run.started", {"context_window": window or "unknown",
                                    "compaction_source": "configured" if window else "default",
                                    "compact_max_chars": "8000" if not window else "0"})
killed = {"code": 137, "reason": "killed: by fault injection", "retryable": True}
if spec["entry_agent"] == "migrator":
    ws = os.path.join(trial, "workspace")
    migrate(ws, pick(ws)[0])
    processes["pid-000001"] = {"pid": "pid-000001", "role": "workflow"}
    processes["pid-000002"] = {"pid": "pid-000002", "role": "migrator", "exit_status": killed, "superseded_by": "pid-000003"}
    processes["pid-000003"] = {"pid": "pid-000003", "role": "migrator", "exit_status": {"code": 0, "reason": "migrated"}}
    event("pid-000002", "fault.injected", {"fault": env["AOS_FAULT"], "agent_id": "migrator", "spawn": "1", "step": "3"})
else:
    tree, workers = spec["integration"]["tree"], spec["workers"]["root"]
    rel, assignment = pick(tree)
    dead = os.path.join(workers, "a-1")
    shutil.copytree(tree, dead)
    with open(os.path.join(dead, assignment, "dead.go"), "w") as f:
        f.write("package x\n// written by the killed worker\n")
    retry = os.path.join(workers, "a-2")
    shutil.copytree(tree, retry)
    base = sha(os.path.join(retry, rel))
    migrate(retry, rel)
    new = sha(os.path.join(retry, rel))
    shutil.copy2(os.path.join(retry, rel), os.path.join(tree, rel))
    processes["pid-000001"] = {"pid": "pid-000001", "role": "workflow"}
    processes["pid-000002"] = {"pid": "pid-000002", "role": "supervisor", "exit_status": {"code": 0, "reason": "done"}}
    meta = {"assignment": assignment, "attempt": "1", "workspace": dead}
    processes["pid-000003"] = {"pid": "pid-000003", "role": "worker", "metadata": meta, "exit_status": killed}
    meta2 = {"assignment": assignment, "attempt": "2", "workspace": retry}
    processes["pid-000004"] = {"pid": "pid-000004", "role": "worker", "metadata": meta2, "exit_status": {"code": 0, "reason": "migrated"}}
    event("pid-000003", "fault.injected", {"fault": env["AOS_FAULT"], "agent_id": "worker", "spawn": "1", "step": "2"})
    patch = {"assignment": assignment, "attempt": 2, "worker_pid": "pid-000004", "workspace": retry,
             "write_paths": [assignment], "files": [{"path": rel, "base_sha256": base, "new_sha256": new}]}
    with open(os.path.join(arts, "payloads", "art-000001.json"), "w") as f:
        json.dump(patch, f)
    index["art-000001"] = {"id": "art-000001", "type": "patch", "producer_pid": "pid-000004"}
    event("pid-000002", "patch.accepted", {"assignment": assignment, "patch": "art-000001", "attempt": "2"})

for name, value in (("events.json", events), ("processes.json", processes)):
    with open(os.path.join(kernel, name), "w") as f:
        json.dump(value, f)
with open(os.path.join(arts, "index.json"), "w") as f:
    json.dump(index, f)
print("fake aos: done")
