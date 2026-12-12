"""The parent's view of the card, from NVML: what the child uses, and who else is there. Standard library.

PyTorch's own counters miss memory taken with raw cudaMalloc, so the trusted
scripts poll NVML from the parent instead, for the compute processes on the
one card:

    nvml = memcap.Nvml()                    # libnvidia-ml.so.1, initialised
    card = nvml.card(uuid)                  # by UUID, as CUDA_VISIBLE_DEVICES names it
    others = memcap.foreign(nvml.processes(card), memcap.tree(os.getpid()))
    with memcap.Watch(lambda: nvml.processes(card), root_pid=child.pid, limit_mib=8000,
                      on_over=lambda: os.killpg(child.pid, signal.SIGKILL)) as watch:
        ...                                 # the timed section
    watch.result()                          # {"peak_mib", "over_limit", "foreign", "samples", ...}

A section with any foreign compute process on the card, before, during or
after it, was not measured on an idle card: its script reports it as
infrastructure ("card busy"), which outcome.py maps to a rerun. A child over
limit_mib is killed by on_over, and its section fails memcap.

The limit counts only the memory NVML lists against the child's own processes,
never the card's used total: an idle card already shows memory in use (282 MiB
on the node's campaign GPU, with no compute process), and that is not the child's.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time

NVML_SUCCESS = 0
NVML_ERROR_INSUFFICIENT_SIZE = 7
NVML_ERROR_TIMEOUT = 10
XID_CRITICAL = 0x8  # nvmlEventTypeXidCriticalError
CLOCK_SM, CLOCK_MEM, TEMPERATURE_GPU = 1, 2, 0
NOT_AVAILABLE = (1 << 64) - 1
MIB = 1 << 20


class NvmlError(RuntimeError):
    pass


class ProcessInfo(ctypes.Structure):
    # nvmlProcessInfo_t, as _v3 returns it (v2 has the same layout).
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


class EventData(ctypes.Structure):
    # nvmlEventData_t.
    _fields_ = [("device", ctypes.c_void_p), ("eventType", ctypes.c_ulonglong), ("eventData", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


class MemoryInfo(ctypes.Structure):
    # nvmlMemory_t.
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class Nvml:
    def __init__(self, library: str = "libnvidia-ml.so.1"):
        try:
            self.lib = ctypes.CDLL(library)
        except OSError as e:
            raise NvmlError(f"cannot load {library}: {e}")
        self.call("nvmlInit_v2")

    def call(self, name: str, *args) -> None:
        rc = getattr(self.lib, name)(*args)
        if rc != NVML_SUCCESS:
            raise NvmlError(f"{name} returned {rc}")

    def card(self, uuid: str):
        handle = ctypes.c_void_p()
        self.call("nvmlDeviceGetHandleByUUID", ctypes.c_char_p(uuid.encode()), ctypes.byref(handle))
        return handle

    def memory(self, handle) -> tuple:
        """(used, total) bytes of the whole card: everyone's, the driver's own included. For the record
        only: the limit counts the child's processes alone (Watch), never this."""
        info = MemoryInfo()
        self.call("nvmlDeviceGetMemoryInfo", handle, ctypes.byref(info))
        return info.used, info.total

    def snapshot(self, handle) -> dict:
        """The card's SM and memory clocks (MHz), temperature (C) and power (W), for the record; a reading the
        card does not give is None."""
        out = {}
        for key, fn, arg in (("sm_mhz", "nvmlDeviceGetClockInfo", CLOCK_SM), ("mem_mhz", "nvmlDeviceGetClockInfo", CLOCK_MEM),
                             ("temperature_c", "nvmlDeviceGetTemperature", TEMPERATURE_GPU)):
            v = ctypes.c_uint(0)
            out[key] = v.value if getattr(self.lib, fn)(handle, ctypes.c_int(arg), ctypes.byref(v)) == NVML_SUCCESS else None
        mw = ctypes.c_uint(0)
        out["power_w"] = mw.value / 1000 if self.lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(mw)) == NVML_SUCCESS else None
        return out

    def xid_events(self, handle):
        """An event set for the card's critical Xid errors, or None where the driver will not register it."""
        events = ctypes.c_void_p()
        if self.lib.nvmlEventSetCreate(ctypes.byref(events)) != NVML_SUCCESS:
            return None
        if self.lib.nvmlDeviceRegisterEvents(handle, ctypes.c_ulonglong(XID_CRITICAL), events) != NVML_SUCCESS:
            self.lib.nvmlEventSetFree(events)
            return None
        return events

    def wait_xid(self, events, timeout_ms: int) -> list:
        """The Xid codes reported within timeout_ms (at most a few); [] if none."""
        out = []
        data = EventData()
        while len(out) < 16:
            rc = self.lib.nvmlEventSetWait_v2(events, ctypes.byref(data), ctypes.c_uint(timeout_ms if not out else 0))
            if rc == NVML_ERROR_TIMEOUT:
                break
            if rc != NVML_SUCCESS:
                raise NvmlError(f"nvmlEventSetWait_v2 returned {rc}")
            out.append(int(data.eventData))
        return out

    def processes(self, handle) -> list:
        """[(pid, used bytes or None)] of the compute processes on the card."""
        count = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), None)
        for _ in range(4):
            if rc == NVML_SUCCESS and count.value == 0:
                return []
            if rc not in (NVML_SUCCESS, NVML_ERROR_INSUFFICIENT_SIZE):
                raise NvmlError(f"nvmlDeviceGetComputeRunningProcesses_v3 returned {rc}")
            n = count.value + 4
            infos = (ProcessInfo * n)()
            count = ctypes.c_uint(n)
            rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), infos)
            if rc == NVML_SUCCESS:
                return [(infos[i].pid, None if infos[i].usedGpuMemory == NOT_AVAILABLE else infos[i].usedGpuMemory)
                        for i in range(count.value)]
        raise NvmlError("the process list kept growing")


def tree(root: int, proc: str = "/proc") -> set:
    """root and every live descendant, from /proc/<pid>/stat."""
    parent = {}
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "stat")) as f:
                stat = f.read()
        except OSError:
            continue
        # The command name is in parentheses and may hold spaces; the fields after it are plain.
        fields = stat[stat.rfind(")") + 2:].split()
        parent[int(name)] = int(fields[1])
    out, frontier = {root}, [root]
    while frontier:
        pid = frontier.pop()
        for child, ppid in parent.items():
            if ppid == pid and child not in out:
                out.add(child)
                frontier.append(child)
    return out


def foreign(processes: list, own: set) -> list:
    """The PIDs on the card that are not in own."""
    return sorted(pid for pid, _ in processes if pid not in own)


class Watch:
    """Polls the card while a section runs: the peak of what root_pid's tree holds, and anyone else."""

    def __init__(self, sample, root_pid: int, limit_mib: float, interval: float = 0.05, on_over=None,
                 tree_of=tree):
        self.sample, self.root, self.limit, self.interval = sample, root_pid, limit_mib, interval
        self.on_over, self.tree_of = on_over, tree_of
        self.peak = 0.0
        self.unmeasured = False
        self.over = False
        self.foreign = set()
        self.seen_own = set()
        self.samples = 0
        self.errors = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def poll(self) -> None:
        try:
            procs = self.sample()
            own = self.tree_of(self.root)
        except (NvmlError, OSError) as e:
            self.errors.append(str(e))
            return
        self.samples += 1
        self.seen_own |= own
        used = [b for pid, b in procs if pid in own]
        if any(b is None for b in used):
            self.unmeasured = True
        mib = sum(b for b in used if b is not None) / MIB
        self.peak = max(self.peak, mib)
        # A process of ours that has exited leaves the tree but may stay on the card's list briefly.
        self.foreign.update(foreign(procs, self.seen_own))
        if mib > self.limit and not self.over:
            self.over = True
            if self.on_over is not None:
                self.on_over()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.poll()
        return False

    def result(self) -> dict:
        return {"peak_mib": round(self.peak, 1), "limit_mib": self.limit, "over_limit": self.over,
                "unmeasured": self.unmeasured, "foreign": sorted(self.foreign), "samples": self.samples,
                "errors": self.errors[:10]}
