"""The child confinement: a nested Landlock domain for every process that runs candidate code (Linux).

The trusted scripts never import candidate code. Each runs it in a child and,
before exec, applies a domain of its own, nested inside whatever confines the
script already (AOS's sandbox in a round, nothing in the post-hoc grade):

    preexec = landlock.confine(read=[env, reference, candidate, build, mesh, views],
                               out=outdir, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    subprocess.Popen(argv, preexec_fn=preexec, ...)

The child may read and execute the system directories, /sys and the
running Python's prefixes (the env lives in scratch, outside them), read
and write the character devices in SYSTEM_DEVICES (nothing else under /dev: not
/dev/shm, which holds other processes' shared memory), and read what `read`
names. Of /proc it reads PROC_READ only: its own process's directory (/proc/self, resolved in the child,
so the child's own pid) and a few system files, never /proc itself (no pid is listed) or another
process's directory. Other processes' command lines held a Ray token on the node (preflight A, 2026-11-14):
another process's cmdline needs no ptrace access, so Landlock's ptrace rule, which keeps environ, mem,
root, cwd and fd out, did not cover it. A process the child forks has a /proc/self of its own outside
the grant; the children that run candidate code do not fork, and build's compilers, which do, keep all
of /proc (proc="all": they run no candidate code). It may create, write and remove files and
directories inside `out`, a directory the parent made with mkdtemp, and
nothing else. With `gpu`, a card's UUID, it may also open that card's own
/dev/nvidiaN and the two nodes every card shares, /dev/nvidiactl and
/dev/nvidia-uvm, for writing and ioctl, and write in its own /proc/self, which CUDA needs
to name its threads (as AOS's sandbox grants it, sandbox_linux.go). No other
card's node can be opened. The child has no TCP (ABI 4, required), and where
the kernel can (ABI 6) it cannot signal or reach the abstract sockets of
processes outside its domain, the parent included.

`python3 -I landlock.py` prints what this kernel can enforce (coverage); UDP and connect() to
pathname Unix sockets are covered at no ABI, which the plan's Limits state.

No grant may reach NEVER_GRANTED (/mnt, the node's data disks): rules() refuses
a path that is one, lies beneath one or contains one, as given or resolved.

confine() raises Unavailable when the kernel's Landlock is older than MIN_ABI
(4: the network rule is not optional), or than ABI 5 with a card (ioctl on a device cannot be granted otherwise),
and when the card is not on this machine: the scripts then fail rather than
run the candidate unconfined.
"""

from __future__ import annotations

import ctypes
import glob
import os
import platform
import struct
import sys

SYS_CREATE_RULESET, SYS_ADD_RULE, SYS_RESTRICT_SELF = 444, 445, 446
CREATE_RULESET_VERSION = 1
RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38

EXECUTE = 1 << 0
WRITE_FILE = 1 << 1
READ_FILE = 1 << 2
READ_DIR = 1 << 3
REMOVE_DIR = 1 << 4
REMOVE_FILE = 1 << 5
MAKE_DIR = 1 << 7
MAKE_REG = 1 << 8
REFER = 1 << 13  # ABI 2
TRUNCATE = 1 << 14  # ABI 3
IOCTL_DEV = 1 << 15  # ABI 5
FILE_ONLY = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV

NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1  # ABI 4
SCOPE_ABSTRACT_UNIX_SOCKET, SCOPE_SIGNAL = 1 << 0, 1 << 1  # ABI 6

READ = EXECUTE | READ_FILE | READ_DIR
# Inside the output directory: regular files and directories, made, written, renamed and removed.
OUTPUT = READ_FILE | READ_DIR | WRITE_FILE | TRUNCATE | MAKE_REG | MAKE_DIR | REMOVE_FILE | REMOVE_DIR | REFER
DEVICE = READ_FILE | WRITE_FILE | TRUNCATE | IOCTL_DEV

# Everything a candidate may need to read, besides what the parent names.
SYSTEM_READ = ("/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/etc", "/sys")
# What of /proc a child reads: its own directory, and the system files Python, numpy, torch, CUDA and
# nvidia-smi read. /proc/self is opened in the child itself (apply), so the rule is the child's own pid.
PROC_SELF = "/proc/self"
PROC_READ = (PROC_SELF, "/proc/cpuinfo", "/proc/meminfo", "/proc/stat", "/proc/loadavg", "/proc/uptime",
             "/proc/version", "/proc/filesystems", "/proc/devices", "/proc/sys", "/proc/driver/nvidia")
# Character devices a process writes without meaning to: Python's subprocess.DEVNULL, for one.
SYSTEM_DEVICES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/urandom", "/dev/random")
GPU_SHARED = ("/dev/nvidiactl", "/dev/nvidia-uvm")
GPU_INFO = "/proc/driver/nvidia/gpus"
MIN_ABI = 4
# Never granted, nor anything beneath or above them, by any path that resolves there. /mnt holds the
# node's data disks, where a service's config with its key lives (home lab, 2026-11-13); our uid can
# read it, so only this confinement keeps it from candidate code.
NEVER_GRANTED = ("/mnt",)


class Unavailable(RuntimeError):
    pass


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def abi() -> int:
    """The kernel's Landlock ABI version, or 0 without Landlock."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        return 0
    v = _libc().syscall(SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_RULESET_VERSION))
    return max(v, 0)


def handled_access(version: int) -> int:
    handled = (1 << 13) - 1  # ABI 1: EXECUTE .. MAKE_SYM
    if version >= 2:
        handled |= REFER
    if version >= 3:
        handled |= TRUNCATE
    if version >= 5:
        handled |= IOCTL_DEV
    return handled


def ruleset_attr(version: int) -> bytes:
    """struct landlock_ruleset_attr, as long as this kernel reads it: fs, then net (ABI 4), then scoped (ABI 6)."""
    attr = struct.pack("=Q", handled_access(version))
    if version >= 4:
        attr += struct.pack("=Q", NET_BIND_TCP | NET_CONNECT_TCP)
    if version >= 6:
        attr += struct.pack("=Q", SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL)
    return attr


def gpu_devices(uuid: str, info_root: str = GPU_INFO) -> list:
    """The device files of the card with this UUID: its own /dev/nvidiaN and the two shared nodes."""
    for card in sorted(glob.glob(os.path.join(info_root, "*", "information"))):
        try:
            with open(card) as f:
                fields = dict(line.split(":", 1) for line in f.read().splitlines() if ":" in line)
        except OSError:
            continue
        fields = {k.strip(): v.strip() for k, v in fields.items()}
        if fields.get("GPU UUID") == uuid and fields.get("Device Minor", "").isdigit():
            return [*GPU_SHARED, "/dev/nvidia" + fields["Device Minor"]]
    raise Unavailable(f"no NVIDIA card with UUID {uuid!r} on this machine")


def interpreter() -> list:
    """The running Python's prefixes: every child execs it, and the env sits outside SYSTEM_READ."""
    return sorted({sys.prefix, sys.base_prefix})


def check_grants(granted: list) -> None:
    """Unavailable if a grant is, contains or lies beneath a NEVER_GRANTED path, as given or resolved."""
    for path, _ in granted:
        for p in {os.path.normpath(path), os.path.realpath(path)}:
            for never in NEVER_GRANTED:
                if p == never or p.startswith(never + "/") or never.startswith(p.rstrip("/") + "/"):
                    raise Unavailable(f"the grant {path} reaches {never}")


def rules(read: list, out: str, gpu: str | None = None, version: int = 6, info_root: str = GPU_INFO,
          proc: str = "self") -> list:
    """(path, access) pairs the child is granted, before masking by what the kernel handles: the
    interpreter's prefixes, SYSTEM_READ and PROC_READ besides what read names (proc="all": all of /proc,
    for build's compilers alone). Unavailable if any reaches NEVER_GRANTED."""
    if proc not in ("self", "all"):
        raise ValueError(f"proc is self or all, not {proc!r}")
    procs = ("/proc",) if proc == "all" else PROC_READ
    granted = [(p, READ) for p in (*SYSTEM_READ, *procs, *interpreter(), *[str(p) for p in read])]
    granted += [(p, READ_FILE | WRITE_FILE | TRUNCATE) for p in SYSTEM_DEVICES]
    if gpu:
        if version < 5:
            raise Unavailable(f"Landlock ABI {version} cannot grant ioctl on a device (needs 5)")
        granted += [(p, DEVICE) for p in gpu_devices(gpu, info_root)]
        granted.append((procs[0], READ | WRITE_FILE | TRUNCATE))
    granted.append((str(out), OUTPUT))
    check_grants(granted)
    return granted


def confine(read: list, out, gpu: str | None = None, proc: str = "self"):
    """A preexec_fn that confines the child as the module says. out must be an existing directory."""
    version = abi()
    if version < MIN_ABI:
        raise Unavailable(f"Landlock ABI {version}; the child confinement needs {MIN_ABI} or later")
    if not os.path.isdir(out) or os.path.islink(out):
        raise Unavailable(f"the output directory {out} must exist and not be a link")
    handled = handled_access(version)
    attr = ruleset_attr(version)
    granted = rules(read, out, gpu, version, proc=proc)

    def apply():
        libc = _libc()
        ruleset = libc.syscall(SYS_CREATE_RULESET, ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
        if ruleset < 0:
            raise OSError(ctypes.get_errno(), "landlock_create_ruleset")

        def allow(path: str, access: int) -> None:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except FileNotFoundError:
                return
            try:
                if not os.path.isdir(path):
                    access &= FILE_ONLY
                rule = struct.pack("=Qi", access & handled, fd)
                if libc.syscall(SYS_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(RULE_PATH_BENEATH),
                                ctypes.c_char_p(rule), ctypes.c_uint32(0)) != 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule {path}")
            finally:
                os.close(fd)

        for path, access in granted:
            allow(path, access)
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
        if libc.syscall(SYS_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
        os.close(ruleset)

    return apply


def coverage(version: int) -> dict:
    """What the child confinement can enforce at this ABI, and what it cannot at any: for the preflight's record."""
    return {
        "abi": version,
        "files": version >= 3,
        "device_ioctl": version >= 5,
        "tcp_bind_connect": version >= 4,
        "signals_and_abstract_sockets": version >= 6,
        "not_covered": ["UDP", "connect() to pathname Unix sockets"]
        + ([] if version >= 4 else ["TCP"]) + ([] if version >= 6 else ["signals", "abstract Unix sockets"]),
    }


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(coverage(abi()), indent=2))
    sys.exit(0 if abi() >= MIN_ABI else 1)
