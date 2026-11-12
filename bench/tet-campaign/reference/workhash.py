"""A re-implementation of AOS's work hash (internal/agentflow/workhash.go), the CPU package's, unchanged.
workhash_tet_test.go and tests/test_gate_scripts.py check it against Go's on the same tree.

hash_work(scopes, excluded) feeds one SHA-256 stream with a line per entry
under each scope, in the order Go's filepath.WalkDir visits them:

    missing <root>                          a scope that does not exist
    d <path> <perm octal>                   a directory
    l <path> <link target>                  a symbolic link (not followed)
    f <path> <perm octal> <size> <sha256>   a regular file
    o <path> <type string>                  anything else (FIFO, socket, device)
    error <path> <message>                  an entry that could not be read

Paths are absolute and as walked; excluded paths, and everything under them,
are skipped. The error lines carry Go's message text, which this module
cannot reproduce, so a hash over unreadable entries may differ from AOS's;
the archive check reports such entries. scopes are taken as given: the
caller passes the workflow's scopes in AOS's order (sorted, nested ones
dropped), as the verification.work_hashed event records them.
"""

from __future__ import annotations

import hashlib
import os
import stat

MAX_WORK_FILES = 200_000
MAX_WORK_BYTES = 8 << 30


class WorkTooLarge(Exception):
    pass


def paths_within(path: bytes, root: bytes) -> bool:
    """contract.go pathsWithin: path is root, or below it."""
    return os.path.normpath(path) == os.path.normpath(root) or root == b"/" or path.startswith(root + b"/")


def go_type_string(mode: int) -> str:
    """Go's fs.FileMode.Type().String() for the types hash_work prints as 'o'."""
    letters = ""
    if stat.S_ISCHR(mode):
        letters = "Dc"
    elif stat.S_ISBLK(mode):
        letters = "D"
    elif stat.S_ISFIFO(mode):
        letters = "p"
    elif stat.S_ISSOCK(mode):
        letters = "S"
    else:
        letters = "?"
    return letters + "---------"


def _file_sha256(path: bytes) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_work(scopes: list[str], excluded: list[str]) -> dict:
    """{sha256, files, bytes, errors} or, past the limits, {files, bytes, error}."""
    h = hashlib.sha256()
    ex = [os.fsencode(e) for e in excluded]
    counts = {"files": 0, "bytes": 0}
    errors: list[str] = []

    def left(path: bytes) -> bool:
        return any(paths_within(path, e) for e in ex)

    def emit(line: bytes) -> None:
        h.update(line + b"\n")

    def visit(path: bytes, st: os.stat_result) -> None:
        if left(path):
            return
        mode = st.st_mode
        perm = stat.S_IMODE(mode) & 0o777
        if stat.S_ISDIR(mode):
            emit(b"d %s %s" % (path, oct(perm)[2:].encode()))
            try:
                names = sorted(os.listdir(path))
            except OSError as e:
                errors.append(f"{os.fsdecode(path)}: {e}")
                emit(b"error %s %s" % (path, str(e).encode()))
                return
            for name in names:
                child = os.path.join(path, name)
                try:
                    child_st = os.lstat(child)
                except OSError as e:
                    errors.append(f"{os.fsdecode(child)}: {e}")
                    emit(b"error %s %s" % (child, str(e).encode()))
                    continue
                visit(child, child_st)
        elif stat.S_ISLNK(mode):
            try:
                target = os.readlink(path)
            except OSError:
                target = b""
            emit(b"l %s %s" % (path, target))
        elif stat.S_ISREG(mode):
            counts["files"] += 1
            counts["bytes"] += st.st_size
            if counts["files"] > MAX_WORK_FILES or counts["bytes"] > MAX_WORK_BYTES:
                raise WorkTooLarge()
            try:
                digest = _file_sha256(path)
            except OSError as e:
                errors.append(f"{os.fsdecode(path)}: {e}")
                emit(b"error %s %s" % (path, str(e).encode()))
                return
            emit(b"f %s %s %d %s" % (path, oct(perm)[2:].encode(), st.st_size, digest.encode()))
        else:
            emit(b"o %s %s" % (path, go_type_string(mode).encode()))

    try:
        for root in scopes:
            broot = os.fsencode(root)
            try:
                st = os.lstat(broot)
            except OSError:
                emit(b"missing %s" % broot)
                continue
            visit(broot, st)
    except WorkTooLarge:
        return {**counts, "error": f"more than {MAX_WORK_FILES} files or {MAX_WORK_BYTES} bytes"}
    return {"sha256": h.hexdigest(), **counts, "errors": errors}
