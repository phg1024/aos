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
import shutil
import stat
import sys
from pathlib import Path

CHUNK = 1 << 20
MAX_REPORT_BYTES = 64 * 1024 - 1
# A candidate is source: anything larger is refused, which also bounds what it can embed (lego's fitted
# model is about 35 MB even in float16: it must not fit), and what keeping every distinct candidate costs
# in scratch.
MAX_CANDIDATE_BYTES = 2_000_000
MAX_CANDIDATE_FILES = 2_000
# A prepared artifact (artifact.py): two .npz files, bounded by the reference model's size; this cap only keeps a
# copy from running away before the format check.
MAX_ARTIFACT_BYTES = 1 << 30
MAX_ARTIFACT_FILES = 2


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


def workflow_template(code) -> Path:
    """workflows/tet-round.json for a code tree in either layout: beside it as sync.sh puts it (<scratch>/code),
    or at the repository's root, two levels up from bench/tet-campaign."""
    code = Path(code)
    synced = code / "workflows" / "tet-round.json"
    return synced if synced.exists() else code.parents[1] / "workflows" / "tet-round.json"


def frozen_model(frozen, scene: str) -> Path:
    """The reference's fitted model of a scene: beside frozen/, in frozen-models/, which only the benchmarker
    and the verifier mount (the writer never sees a fitted model)."""
    return Path(frozen).parent / "frozen-models" / f"{scene}.npz"


class TooLarge(ValueError):
    pass


def candidate_files(root, max_files: int = MAX_CANDIDATE_FILES, max_bytes: int = MAX_CANDIDATE_BYTES) -> list:
    """The candidate's regular files, relative and sorted, after checking the size cap. Symbolic
    links and anything that is neither a file nor a directory are refused."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"not a directory: {root}")
    files, total = [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in dirnames + filenames:
            p = Path(dirpath, name)
            mode = os.lstat(p).st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"symbolic link in the candidate: {p.relative_to(root)}")
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ValueError(f"not a regular file or directory: {p.relative_to(root)}")
        for name in filenames:
            p = Path(dirpath, name)
            files.append(p.relative_to(root).as_posix())
            total += os.lstat(p).st_size
            if len(files) > max_files or total > max_bytes:
                raise TooLarge(f"the tree exceeds {max_files} files or {max_bytes} bytes")
    return sorted(files)


def open_no_links(root, rel: str) -> int:
    """Opens root/rel for reading without following a symbolic link at any component after root, and
    only if it is a regular file: the tree may change while it is read, and a link swapped in then
    must not reach a file the reader can see and the candidate cannot."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        *dirs, name = rel.split("/")
        for d in dirs:
            nxt = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        out = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(os.fstat(out).st_mode):
        os.close(out)
        raise ValueError(f"not a regular file: {rel}")
    return out


def copy_candidate(src, dest, max_files: int = MAX_CANDIDATE_FILES, max_bytes: int = MAX_CANDIDATE_BYTES) -> str:
    """Copies the candidate to dest, which must not exist, read-only, and returns the copy's tree hash.
    What is judged afterwards is the copy: the source may change while it is read, but the copy
    cannot change after it, and no link in the source is followed. A prepared artifact is copied the same way,
    with its own caps (copy_artifact)."""
    src, dest = Path(src), Path(dest)
    files = candidate_files(src, max_files, max_bytes)
    dest.mkdir(parents=False)
    total = 0
    for rel in files:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(open_no_links(src, rel), "rb") as f_in, open(dest / rel, "xb") as f_out:
            while block := f_in.read(CHUNK):
                total += len(block)
                if total > max_bytes:
                    raise TooLarge(f"the tree grew past {max_bytes} bytes while it was copied")
                f_out.write(block)
    candidate_files(dest, max_files, max_bytes)
    digest = tree_hash(dest)
    for dirpath, _, filenames in os.walk(dest):
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), 0o444)
    for dirpath, _, _ in sorted(os.walk(dest), key=lambda w: -len(w[0])):
        os.chmod(dirpath, 0o555)
    return digest


def read_only(root) -> None:
    """Every file under root 0444 and every directory 0555, deepest first."""
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), 0o444)
    for dirpath, _, _ in sorted(os.walk(root), key=lambda w: -len(w[0])):
        os.chmod(dirpath, 0o555)


def copy_artifact(src, dest) -> str:
    """A prepared artifact copied as copy_candidate copies a candidate: read-only, by its tree hash."""
    return copy_candidate(src, dest, MAX_ARTIFACT_FILES, MAX_ARTIFACT_BYTES)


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
