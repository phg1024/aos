"""Runs one command on the card under the NVML memory cap, as Chapter 13's trusted scripts do. Standard library.

    python3 -I cardrun.py --uuid GPU-... --limit-mib N --timeout S --out DIR -- COMMAND...

The cap is Chapter 13's (bench/tet-campaign/reference/memcap.py, imported from the same tree): the parent
polls NVML for the compute processes on the one card, counts what the child's process tree holds, and
kills the child's process group over --limit-mib. Anyone else on the card before, during or after the
command means it was not measured on an idle card: "card busy", infrastructure, rerun it.

COMMAND runs in its own session and process group, stdout and stderr to DIR/stdout.txt and DIR/stderr.txt.
At --timeout the group gets SIGTERM, and SIGKILL --kill-after seconds later. DIR/cardrun.json records
the outcome. Exit status:

    0 ok   1 the command failed   2 usage or no card   3 card busy   4 over the memory cap   5 timed out
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MEMCAP_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "tet-campaign", "reference"))
EXIT = {"ok": 0, "failed": 1, "usage": 2, "card_busy": 3, "memcap": 4, "timeout": 5}


def load_memcap():
    if MEMCAP_DIR not in sys.path:
        sys.path.insert(0, MEMCAP_DIR)
    import memcap
    return memcap


def kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def run(argv=None, memcap=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--uuid", required=True, help="the card, as CUDA_VISIBLE_DEVICES names it (GPU-...)")
    ap.add_argument("--limit-mib", type=float, required=True)
    ap.add_argument("--timeout", type=float, required=True)
    ap.add_argument("--kill-after", type=float, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or a.limit_mib <= 0 or a.timeout <= 0:
        print("cardrun: needs a command, a positive --limit-mib and --timeout", file=sys.stderr)
        return EXIT["usage"]
    memcap = memcap or load_memcap()
    os.makedirs(a.out, exist_ok=True)
    rec = {"command": cmd, "uuid": a.uuid, "limit_mib": a.limit_mib, "timeout_s": a.timeout}

    def finish(status: str) -> int:
        rec["status"] = status
        with open(os.path.join(a.out, "cardrun.json.tmp"), "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(os.path.join(a.out, "cardrun.json.tmp"), os.path.join(a.out, "cardrun.json"))
        print(json.dumps({"status": status, "out": a.out}))
        return EXIT[status]

    try:
        nvml = memcap.Nvml()
        card = nvml.card(a.uuid)
    except memcap.NvmlError as e:
        rec["error"] = str(e)
        return finish("usage")
    me = os.getpid()
    rec["foreign_before"] = memcap.foreign(nvml.processes(card), memcap.tree(me))
    if rec["foreign_before"]:
        return finish("card_busy")
    t0 = time.monotonic()
    with open(os.path.join(a.out, "stdout.txt"), "wb") as so, open(os.path.join(a.out, "stderr.txt"), "wb") as se:
        child = subprocess.Popen(cmd, stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True)
        timed_out = False
        with memcap.Watch(lambda: nvml.processes(card), root_pid=child.pid, limit_mib=a.limit_mib,
                          on_over=lambda: kill_group(child.pid, signal.SIGKILL), tree_of=memcap.tree) as watch:
            try:
                rc = child.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_group(child.pid, signal.SIGTERM)
                try:
                    rc = child.wait(timeout=a.kill_after)
                except subprocess.TimeoutExpired:
                    kill_group(child.pid, signal.SIGKILL)
                    rc = child.wait()
        # Whatever the command left in its group goes too, so nothing holds the card after this.
        kill_group(child.pid, signal.SIGKILL)
    rec.update(exit_code=rc, seconds=round(time.monotonic() - t0, 2), watch=watch.result())
    rec["foreign_after"] = memcap.foreign(nvml.processes(card), memcap.tree(me))
    if rec["watch"]["foreign"] or rec["foreign_after"]:
        return finish("card_busy")
    if rec["watch"]["over_limit"]:
        return finish("memcap")
    if timed_out:
        return finish("timeout")
    return finish("ok" if rc == 0 else "failed")


if __name__ == "__main__":
    sys.exit(run())
