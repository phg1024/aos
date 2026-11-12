"""Helpers the trusted scripts and the campaign driver share. Standard library only.

The scripts run as `python3 -I`, which leaves their own directory off
sys.path, so each one adds it explicitly before importing this module.

Gate checks report one way (report_to): the JSON report goes to stdout and,
byte for byte, to the --report file, which must not exist yet, and nothing goes
to stderr, which the check moves to <report>.log first. The gate records
sha256(stdout NUL stderr), so the driver can tell a saved report from one
written afterwards (report_matches). AOS's run tool keeps at most 64 KiB of a
command's output (tools.MaxToolOutputBytes), so a report must be smaller than
that; details go in files beside it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

CHUNK = 1 << 20
MAX_REPORT_BYTES = 64 * 1024 - 1


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def tree_hash(root) -> str:
    """SHA-256 over a source tree: each regular file's relative path and
    content, in sorted path order. Symbolic links are refused. (The CPU
    package's refcommon.tree_hash, unchanged.)"""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"not a directory: {root}")
    digest = hashlib.sha256()
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in dirnames + filenames:
            p = Path(dirpath, name)
            if p.is_symlink():
                raise ValueError(f"symbolic link in source tree: {p.relative_to(root)}")
        files.extend(Path(dirpath, n) for n in filenames)
    for p in sorted(files, key=lambda q: q.relative_to(root).as_posix()):
        rel = p.relative_to(root).as_posix().encode()
        content = p.read_bytes()
        digest.update(b"%d:%s\n%d:" % (len(rel), rel, len(content)))
        digest.update(content)
    return digest.hexdigest()


def stderr_to_log(report_path) -> None:
    """Moves this process's stderr, and its children's, to <report>.log, so the gate sees an empty one."""
    if report_path is None:
        return
    sys.stderr.flush()
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(f"{report_path}.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.dup2(fd, 2)
    os.close(fd)


def report_bytes(report: dict) -> bytes:
    return (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()


def report_to(report: dict, report_path) -> None:
    """Writes the report to report_path (which must not exist) and to stdout, the same bytes."""
    data = report_bytes(report)
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError(f"a {len(data)}-byte report would be cut short by the run tool; keep it under 64 KiB")
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "xb") as f:
            f.write(data)
    sys.stdout.buffer.write(data)
    sys.stdout.flush()


def gate_output_sha256(stdout: bytes, stderr: bytes = b"") -> str:
    """The hash the gate records for a check's output (agentflow/gatecheck.go)."""
    return hashlib.sha256(stdout + b"\x00" + stderr).hexdigest()


def report_matches(report_path, output_sha256: str) -> bool:
    """Whether a saved report is the stdout the gate hashed, with an empty stderr."""
    try:
        data = Path(report_path).read_bytes()
    except OSError:
        return False
    return gate_output_sha256(data) == output_sha256
