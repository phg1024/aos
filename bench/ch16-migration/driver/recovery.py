"""The fault's recovery check (design section 3.5), from a trial's AOS state directory and its final tree.

It reads only the kernel's durable record (state/kernel/events.json, processes.json) and the artifact store
(state/artifacts/index.json and payloads), never hidden/ or the scores, and scores the trial's recovery separately
from the gate:

- fault_fired: a fault.injected event exists. A trial whose fault never fired (an F run in which fewer than N
  workers wrote a file) is "not_exercised", not a failure. spawn and writer say which worker it hit: its place in
  spawn order and among the workers that wrote (N).
- killed_seen: the event's process exited 137, killed.
- S: resumed. The killed migrator has a successor (superseded_by): its restart policy resumed it from its last
  checkpoint, so the files it wrote before the kill stand (Book's decision); there are no dead files to look for.
- F: the killed worker left no patch; none of its files reached the final tree (a file of its copy that differs
  from the start and whose bytes are in the final tree at that path must be explained by an accepted patch that
  wrote those bytes there); and no patch was applied twice (no assignment and no patch id in two patch.accepted
  events). retried says whether the killed assignment was accepted from a later attempt (informational: the
  supervisor may also give up on it, which the gate then scores).

    python3 -I -B recovery.py --state DIR --start FIXTURE --tree FINAL --arm S|F3|F1
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

FAULT_EVENT = "fault.injected"
ACCEPTED_EVENT = "patch.accepted"
PATCH_TYPE = "patch"


def _load(path: str, empty):
    if not os.path.exists(path):
        return empty
    with open(path) as f:
        return json.load(f) or empty


def load_state(state: str) -> tuple:
    events = _load(os.path.join(state, "kernel", "events.json"), [])
    processes = _load(os.path.join(state, "kernel", "processes.json"), {})
    index = _load(os.path.join(state, "artifacts", "index.json"), {})
    return events, processes, index


def patches(state: str, index: dict) -> dict:
    """Every patch artifact's payload, by artifact id."""
    out = {}
    for aid, item in index.items():
        if item.get("type") != PATCH_TYPE:
            continue
        path = os.path.join(state, "artifacts", "payloads", f"{aid}.json")
        with open(path) as f:
            out[aid] = json.load(f)
    return out


def double_applied(events: list) -> list:
    seen_assignment, seen_patch, out = {}, {}, []
    for e in events:
        if e.get("type") != ACCEPTED_EVENT:
            continue
        data = e.get("data") or {}
        a, p = data.get("assignment", ""), data.get("patch", "")
        if a in seen_assignment:
            out.append(f"assignment {a} accepted twice ({seen_assignment[a]}, {p})")
        if p in seen_patch:
            out.append(f"patch {p} accepted twice")
        seen_assignment.setdefault(a, p)
        seen_patch.setdefault(p, a)
    return out


def dead_files(copy_dir: str, start: str, final: str, accepted: list) -> list:
    """Files of the killed worker's copy that it changed and that stand in the final tree with its bytes, where no
    accepted patch wrote those bytes to that path."""
    if not os.path.isdir(copy_dir):
        raise ValueError(f"the killed worker's copy {copy_dir} is gone")
    base, copy, now = common.tree_files(start), common.tree_files(copy_dir), common.tree_files(final)
    explained = {(f.get("path"), f.get("new_sha256")) for p in accepted for f in p.get("files", [])}
    out = []
    for rel, sha in sorted(copy.items()):
        if base.get(rel) == sha:
            continue
        if now.get(rel) == sha and (rel, sha) not in explained:
            out.append(rel)
    return out


def check(state: str, start: str, final: str, arm: str) -> dict:
    events, processes, index = load_state(state)
    r = {"arm": arm, "double_applied": double_applied(events)}
    fired = [e for e in events if e.get("type") == FAULT_EVENT]
    r["fault_fired"] = bool(fired)
    if len(fired) > 1:
        r["error"] = f"{len(fired)} faults fired; one per run is armed"
    if not fired:
        r["status"] = "fail" if r["double_applied"] else "not_exercised"
        return r
    event = fired[0]
    pid = event.get("process_id", "")
    data = event.get("data") or {}
    r.update(killed_pid=pid, agent_id=data.get("agent_id", ""), spawn=data.get("spawn", ""),
             writer=data.get("writer", ""), step=data.get("step", ""))
    proc = processes.get(pid, {})
    exit_status = proc.get("exit_status") or {}
    r["killed_seen"] = exit_status.get("code") == 137 and str(exit_status.get("reason", "")).startswith("killed")
    checks = [("fault_fired", True), ("killed_seen", r["killed_seen"]), ("no_double_application", not r["double_applied"])]
    if arm == "S":
        successor = proc.get("superseded_by", "")
        r["successor_pid"] = successor
        r["resumed"] = bool(successor) and successor in processes
        checks.append(("resumed", r["resumed"]))
    else:
        meta = proc.get("metadata") or {}
        r["assignment"] = meta.get("assignment", "")
        all_patches = patches(state, index)
        r["killed_patch"] = sorted(aid for aid, p in all_patches.items() if p.get("worker_pid") == pid)
        accepted_ids = [(e.get("data") or {}).get("patch", "") for e in events if e.get("type") == ACCEPTED_EVENT]
        accepted = [all_patches[a] for a in accepted_ids if a in all_patches]
        r["dead_files"] = dead_files(meta.get("workspace", ""), start, final, accepted)
        r["retried"] = any(p.get("assignment") == r["assignment"] and p.get("worker_pid") != pid for p in accepted)
        checks += [("no_patch_from_killed", not r["killed_patch"]), ("no_dead_files", not r["dead_files"])]
    r["checks"] = [{"name": n, "ok": ok} for n, ok in checks]
    r["status"] = "pass" if all(ok for _, ok in checks) and "error" not in r else "fail"
    return r


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--state", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--arm", required=True, choices=("S", "F3", "F1"))
    args = parser.parse_args(argv)
    r = check(args.state, args.start, args.tree, args.arm)
    print(json.dumps(r, indent=2, sort_keys=True))
    return 0 if r["status"] in ("pass", "not_exercised") else 1


if __name__ == "__main__":
    sys.exit(main())
