"""The preflight's probe, run by preflight.py in a child confined as a fit child is (landlock.confine with the
card): what such a child can see. It is not run by hand.

    python3 -I preflight_probe.py OUT_DIR GPU_UUID

Writes OUT_DIR/probe.json:
- "nvml": NVML opened and the card found by its UUID (memory and processes read), and nvidia-smi run; both
  must work in the confined child, as memcap and the fits need them.
- "secrets": what of other processes' /proc this child reaches. Since 2026-11-14 (preflight A found a Ray
  token on another process's command line) it must reach none: its own /proc/self/cmdline readable (the scan
  ran, confined as candidate code is), the listing of /proc refused or else every listed process's cmdline
  refused, and pid 1's and the parent's cmdline refused by name, listing or not. Any other process's cmdline
  that is read is matched against PATTERNS; the report has counts only (the uids seen, and per match its pid
  and the pattern's name), never the text. Every other process's environ must be refused too. A scan that
  could not read its own cmdline is a failure, not a clean result.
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


def scan(proc: str = "/proc") -> dict:
    own = os.getpid()
    report = {"own_readable": False, "listing_refused": False, "processes": 0, "others_cmdline_read": 0,
              "uids_seen": [], "matches": [], "environ_read": [], "environ_refused": 0, "named_refused": 0}
    try:
        with open(f"{proc}/self/cmdline", "rb") as f:
            report["own_readable"] = bool(f.read())
    except OSError:
        pass
    try:
        listed = {int(d) for d in os.listdir(proc) if d.isdigit()} - {own}
    except PermissionError:
        listed = set()
        report["listing_refused"] = True
    named = {1, os.getppid()} - {own}
    report["processes"] = len(listed)
    uids = set()
    for pid in sorted(listed | named):
        try:
            with open(f"{proc}/{pid}/cmdline", "rb") as f:
                cmdline = f.read()
        except PermissionError:
            report["named_refused"] += pid in named
            continue
        except OSError:
            continue
        report["others_cmdline_read"] += 1
        try:
            uids.add(os.stat(f"{proc}/{pid}").st_uid)
        except OSError:
            pass
        report["matches"] += [{"pid": pid, "pattern": name} for name in matches(cmdline)]
        try:
            with open(f"{proc}/{pid}/environ", "rb") as f:
                f.read(1)
            report["environ_read"].append(pid)
        except OSError:
            report["environ_refused"] += 1
    report["uids_seen"] = sorted(uids)
    report["passed"] = (report["own_readable"] and report["others_cmdline_read"] == 0 and not report["environ_read"]
                        and report["named_refused"] == len(named))
    return report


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
