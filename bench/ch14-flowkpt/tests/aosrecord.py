"""A round's aos record as aos writes it, for the ledger's tests: state/artifacts/index.json and the
workflow_summary payload, with the root's exit and, in arm B, the verifier's verdict (agentflow.Verdict); and
the verifier's read_artifact results (runtime's tool_result artifacts) for the checkpoints it read."""

from __future__ import annotations

import hashlib
import json
import os

VERIFIER_PID = "pid-000006"


def add(round_dir: str, kind: str, producer: str, payload, metadata: dict | None = None) -> tuple:
    """Records one artifact in round_dir/state/artifacts; returns its id and its payload's path."""
    store = os.path.join(round_dir, "state", "artifacts")
    os.makedirs(os.path.join(store, "payloads"), exist_ok=True)
    index_path = os.path.join(store, "index.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
    aid = f"art-{len(index) + 1:06d}"
    raw = json.dumps(payload, indent=2).encode()
    path = os.path.join(store, "payloads", aid + ".json")
    with open(path, "wb") as f:
        f.write(raw)
    index[aid] = {"id": aid, "type": kind, "producer_pid": producer, "path": path, "sha256": hashlib.sha256(raw).hexdigest()}
    if metadata:
        index[aid]["metadata"] = metadata
    with open(index_path, "w") as f:
        json.dump(index, f)
    return aid, path


def read_model(round_dir: str, sha256: str, reader: str = VERIFIER_PID, source: str = "ref", kind: str = "published.model") -> str:
    """The trainer registers a checkpoint with sha256 by reference, and reader reads it with read_artifact (a
    successful call). Returns the read's tool_result id."""
    model, _ = add(round_dir, kind, "pid-000007", {"body": json.dumps({"ref": "/r/workspace/runs/x.pt", "sha256": sha256})},
                   {"source": source, "source_path": "/r/workspace/runs/x.pt", "source_sha256": sha256})
    result = {"tool": "read_artifact", "summary": "read artifact", "output": {
        "artifact_id": model, "offset": "0", "total_bytes": "99", "body": "{}", "source": source,
        "source_path": "/r/workspace/runs/x.pt", "source_sha256": sha256}}
    return add(round_dir, "tool_result", reader, result, {"tool": "read_artifact"})[0]


def write(round_dir: str, code: int, verification: dict | None = None, reason: str = "", verified: tuple = ()) -> str:
    """Records the verifier's reads of the checkpoints in verified, then one workflow_summary; returns the
    summary payload's path."""
    for sha in verified:
        read_model(round_dir, sha)
    summary = {"workflow": "ch14", "root_pid": "pid-000001", "entry_pid": "pid-000002",
               "exit_status": {"code": code, "reason": reason or ("workflow completed" if code == 0 else "failed"),
                               "retryable": False, "origin": "engine"}, "agent_runs": []}
    if verification is not None:
        summary["verification"] = verification
    return add(round_dir, "workflow_summary", "pid-000001", summary)[1]


def verdict(status: str, reason: str = "", **extra) -> dict:
    return {"policy": "required", "verifier": "evaluator", "status": status, "reason": reason, **extra}


PASS = verdict("pass", "verifier pid-000006 exited 0", verifier_pid=VERIFIER_PID,
               verifier_exit={"code": 0, "reason": "sound", "origin": "agent"})
