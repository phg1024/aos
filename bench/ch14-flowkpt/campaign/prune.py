"""After a round's gate: keep only the round's newest N checkpoints, every registered one, and the candidate's.

    python3 -I -B prune.py --round-dir R [--keep-last 3]

The node's disk is tight (a full checkpoint is about 240 MB). Of the *.pt files under R/workspace, it keeps:
- the newest --keep-last, by modification time;
- every checkpoint an agent registered: the paths of the publish-by-reference artifacts in R/state, read
  from each artifact payload whose body is {"ref", "size", "sha256"};
- the one R/workspace/CANDIDATE.json names. The gate also archived its own copy.

It deletes the rest and writes R/pruned.json (the kept files with why, the deleted files with their sizes).
The gate has already run: what it judged is in R/gate/archive, and nothing here touches that.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def registered(state: str) -> set:
    out = set()
    for dirpath, _, names in os.walk(state):
        for n in names:
            if not n.endswith(".json"):
                continue
            try:
                with open(os.path.join(dirpath, n)) as f:
                    payload = json.load(f)
                body = payload.get("body") if isinstance(payload, dict) else None
                ref = json.loads(body) if isinstance(body, str) else None
            except (OSError, ValueError):
                continue
            if isinstance(ref, dict) and isinstance(ref.get("ref"), str) and "sha256" in ref:
                out.add(os.path.realpath(ref["ref"]))
    return out


def prune(round_dir: str, keep_last: int = 3) -> dict:
    ws = os.path.join(round_dir, "workspace")
    found = []
    for dirpath, _, names in os.walk(ws):
        for n in names:
            if n.endswith(".pt"):
                p = os.path.join(dirpath, n)
                if not os.path.islink(p):
                    found.append(p)
    found.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    why = {}
    for p in found[:max(keep_last, 0)]:
        why.setdefault(os.path.realpath(p), "newest")
    for p in registered(os.path.join(round_dir, "state")):
        why.setdefault(p, "registered")
    try:
        with open(os.path.join(ws, "CANDIDATE.json")) as f:
            why.setdefault(os.path.realpath(os.path.join(ws, json.load(f)["checkpoint"])), "candidate")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    kept, deleted = [], []
    for p in found:
        rp = os.path.realpath(p)
        if rp in why:
            kept.append({"path": os.path.relpath(p, round_dir), "why": why[rp]})
            continue
        size = os.path.getsize(p)
        os.remove(p)
        deleted.append({"path": os.path.relpath(p, round_dir), "bytes": size})
    rec = {"keep_last": keep_last, "kept": kept, "deleted": deleted, "freed_bytes": sum(d["bytes"] for d in deleted)}
    with open(os.path.join(round_dir, "pruned.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--keep-last", type=int, default=3)
    a = ap.parse_args(argv)
    rec = prune(a.round_dir, a.keep_last)
    print(json.dumps({"kept": len(rec["kept"]), "deleted": len(rec["deleted"]), "freed_bytes": rec["freed_bytes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
