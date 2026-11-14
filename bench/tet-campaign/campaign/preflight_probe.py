"""The preflight's probe, run by preflight.py in a child confined as a fit child is (landlock.confine with the
card): what such a child can see. It is not run by hand.

    python3 -I preflight_probe.py OUT_DIR GPU_UUID

Writes OUT_DIR/probe.json:
- "nvml": NVML opened and the card found by its UUID (memory and processes read), and nvidia-smi run; both
  must work in the confined child, as memcap and the fits need them.
- "secrets": every /proc/<pid>/cmdline read and matched against PATTERNS. The report has counts only: how
  many cmdlines were read, the uids seen, and per match its pid and the pattern's name, never the text. Every
  /proc/<pid>/environ of a process outside this one's tree must be refused; the count read is reported, and
  must be 0. A scan that read no cmdline is a failure, not a clean result.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "sk-token": re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}"),
    "long-hex": re.compile(rb"\b[0-9a-fA-F]{32,}\b"),
    "long-base64": re.compile(rb"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/=])"),
    "key-or-token-value": re.compile(rb"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*\S{8,}"),
}


def matches(cmdline: bytes) -> list:
    """The names of the patterns a cmdline matches (its NUL separators read as spaces)."""
    text = cmdline.replace(b"\0", b" ")
    return sorted(name for name, p in PATTERNS.items() if p.search(text))


def own_tree() -> set:
    """The pids left out of the environ check: this process, which may read its own environ."""
    return {os.getpid()}


def scan(proc: str = "/proc") -> dict:
    pids = [d for d in os.listdir(proc) if d.isdigit()]
    read, uids, found, environ_read, environ_refused = 0, set(), [], [], 0
    own = own_tree()
    for pid in pids:
        try:
            uids.add(os.stat(f"{proc}/{pid}").st_uid)
            with open(f"{proc}/{pid}/cmdline", "rb") as f:
                cmdline = f.read()
            read += 1
        except OSError:
            continue
        for name in matches(cmdline):
            found.append({"pid": int(pid), "pattern": name})
        if int(pid) in own:
            continue
        try:
            with open(f"{proc}/{pid}/environ", "rb") as f:
                f.read(1)
            environ_read.append(int(pid))
        except OSError:
            environ_refused += 1
    return {"processes": len(pids), "cmdlines_read": read, "uids_seen": sorted(uids), "matches": found,
            "environ_read": environ_read, "environ_refused": environ_refused,
            "passed": read > 0 and not environ_read and not found}


def nvml(uuid: str) -> dict:
    out = {}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
        import memcap
        n = memcap.Nvml()
        card = n.card(uuid)
        out["memory"] = list(n.memory(card))
        out["processes"] = len(n.processes(card))
        out["nvml"] = True
    except Exception as e:  # noqa: BLE001 - reported
        out["nvml"] = False
        out["nvml_error"] = f"{type(e).__name__}: {e}"
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True,
                           timeout=60)
        listed = r.stdout.decode(errors="replace")
        out["nvidia_smi"] = r.returncode == 0 and uuid in listed
        out["nvidia_smi_cards"] = len([line for line in listed.splitlines() if line.strip()])
    except (OSError, subprocess.TimeoutExpired) as e:
        out["nvidia_smi"] = False
        out["nvidia_smi_error"] = f"{type(e).__name__}: {e}"
    out["passed"] = bool(out.get("nvml") and out.get("nvidia_smi"))
    return out


def main(argv: list) -> int:
    out, uuid = Path(argv[0]), argv[1]
    report = {"nvml": nvml(uuid), "secrets": scan()}
    report["passed"] = report["nvml"]["passed"] and report["secrets"]["passed"]
    (out / "probe.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
