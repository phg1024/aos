"""A round's aos record as aos writes it, for the ledger's tests: state/artifacts/index.json and the
workflow_summary payload, with the root's exit and, in arm B, the verifier's verdict (agentflow.Verdict)."""

from __future__ import annotations

import hashlib
import json
import os


def write(round_dir: str, code: int, verification: dict | None = None, reason: str = "") -> str:
    """Records one workflow_summary in round_dir/state/artifacts; returns its payload's path."""
    store = os.path.join(round_dir, "state", "artifacts")
    os.makedirs(os.path.join(store, "payloads"), exist_ok=True)
    index_path = os.path.join(store, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    aid = f"art-{len(index) + 1:06d}"
    summary = {"workflow": "ch14", "root_pid": "pid-000001", "entry_pid": "pid-000002",
               "exit_status": {"code": code, "reason": reason or ("workflow completed" if code == 0 else "failed"),
                               "retryable": False, "origin": "engine"}, "agent_runs": []}
    if verification is not None:
        summary["verification"] = verification
    raw = json.dumps(summary, indent=2).encode()
    path = os.path.join(store, "payloads", aid + ".json")
    with open(path, "wb") as f:
        f.write(raw)
    index[aid] = {"id": aid, "type": "workflow_summary", "producer_pid": "pid-000001", "path": path,
                  "sha256": hashlib.sha256(raw).hexdigest()}
    with open(index_path, "w") as f:
        json.dump(index, f)
    return path


def verdict(status: str, reason: str = "", **extra) -> dict:
    return {"policy": "required", "verifier": "evaluator", "status": status, "reason": reason, **extra}


PASS = verdict("pass", "verifier pid-000006 exited 0", verifier_exit={"code": 0, "reason": "sound", "origin": "agent"})
