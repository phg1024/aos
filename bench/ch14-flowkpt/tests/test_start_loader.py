"""start/flowkpt/loader.py: DataLoader workers that send numpy, so that no Unix socket is needed. CPU only.

AOS's sandbox on Linux allows no stream Unix socket, and torch hands a worker's tensors over one under either
sharing strategy. The Mac test host cannot run that filter; what it shows is the same boundary in aos's macOS
sandbox, under the trainer's own grants (allow_shm included): the default collate fails there, flowkpt.loader
does not. The Linux check is the node's (preflight p4).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np
import torch

import start_fixture as fx
from flowkpt import loader

CH14 = os.path.dirname(fx.START)
REPO = os.path.dirname(os.path.dirname(CH14))
sys.path.insert(0, os.path.join(CH14, "campaign"))

import aosbin  # noqa: E402
import make_workflow  # noqa: E402
import scripted14  # noqa: E402


class Items(torch.utils.data.Dataset):
    """What KeypointData's items hold: tensors, arrays, ints, floats, strings."""

    def __len__(self):
        return 7

    def __getitem__(self, i):
        return {"image": torch.full((3, 4, 4), float(i)), "keypoints": np.full((68, 2), i, np.float32),
                "index": i, "scale": i / 3, "key": f"k{i}", "pair": (torch.tensor([i, -i]), i)}


class LoaderTest(unittest.TestCase):
    def assert_same(self, a, b):
        self.assertEqual(type(a), type(b))
        if isinstance(a, torch.Tensor):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(list(a), list(b))
            for k in a:
                self.assert_same(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_same(x, y)
        else:
            self.assertEqual(a, b)

    def test_batches_are_default_collates_with_workers(self):
        want = list(torch.utils.data.DataLoader(Items(), batch_size=3))
        got = list(loader.dataloader(Items(), batch_size=3, num_workers=2))
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assert_same(g, w)

    def test_a_collate_fn_is_refused(self):
        with self.assertRaises(ValueError):
            loader.dataloader(Items(), collate_fn=lambda b: b)


# Run inside the round: a DataLoader with 2 workers whose batches are tensors (torch's default collate), or
# flowkpt.loader's numpy. It says what happened (say): on stdout, and in the log file argv[3], which the test
# reads directly, since aos may cut a run's result short. Every socket the probe or its workers (forked, so they
# keep the hooks) create or try to is said as "SOCKET <pid> <family> <type> opened" or "... refused <errno>", the
# probe's own AF_UNIX stream attempt first.
# The loader's timeout turns a batch that never arrives into TENSOR_FAILED. On Linux that is what a refused
# handover looks like: under the file_descriptor strategy the worker's queue feeder thread pickles the batch,
# torch's storage reduction calls multiprocessing's DupFd, whose resource sharer opens an AF_UNIX stream
# listener; aos's filter refuses the socket() with EPERM, the feeder thread drops the batch, and the main
# process waits for it. The node showed both halves:
# - at 2837255, the tensor probe ran into the run tool's 2 minute timeout and printed nothing, while the
#   numpy probe gave NUMPY_OK 8;
# - at 288ad9d (suite1), the tensor probe exited 3, and its stderr was a PermissionError [Errno 1] raised at
#   socket() from resource_sharer, Listener, SocketListener: the stream socket was refused, never opened.
PROBE = """import os, socket, sys
sys.path.insert(0, sys.argv[2])

def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    with open(sys.argv[3], "a") as f:  # one short append per line: whole lines, whichever process writes
        f.write(line + "\\n")

def name(value, enum):
    try:
        return enum(value).name
    except ValueError:
        return str(value)

def kind_name(kind):
    # The base type (the low 4 bits, Linux's SOCK_TYPE_MASK) and any flags: SOCK_STREAM|SOCK_CLOEXEC. -1 is
    # socket.socket's default, which it makes SOCK_STREAM: "SOCK_STREAM|default".
    if kind == -1:
        return "SOCK_STREAM|default"
    parts, rest = [name(kind & 0xF, socket.SocketKind)], kind & ~0xF
    for flag in ("SOCK_CLOEXEC", "SOCK_NONBLOCK"):
        bit = getattr(socket, flag, 0)
        if bit and rest & bit:
            parts.append(flag)
            rest &= ~bit
    if rest:
        parts.append(hex(rest))
    return "|".join(parts)

def note(family, kind, what):
    say("SOCKET", os.getpid(), name(family, socket.AddressFamily), kind_name(kind), what)

real_init, real_pair = socket.socket.__init__, socket.socketpair

def init(self, family=-1, type=-1, proto=-1, fileno=None):
    try:
        real_init(self, family, type, proto, fileno)
    except OSError as e:
        # The arguments as given: multiprocessing's SocketListener passes only the family, so its type is -1,
        # socket.socket's default (suite2 logged it as "15", -1 & 0xF). A family of -1 is AF_INET's default.
        note(socket.AF_INET if family == -1 else family, type, f"refused {e.errno}")
        raise
    if fileno is None:
        note(self.family, self.type, "opened")

def pair(*args, **kwargs):
    a, b = real_pair(*args, **kwargs)
    note(a.family, a.type, "opened pair")
    return a, b

socket.socket.__init__, socket.socketpair = init, pair

# A queue's feeder thread that cannot pickle an item prints the traceback to stderr and drops the item. On the
# node those tracebacks (one per worker) filled the run's result, and aos cut it before stdout: one line instead.
import multiprocessing.queues
multiprocessing.queues.Queue._on_queue_feeder_error = staticmethod(
    lambda e, obj: say("FEEDER", os.getpid(), type(e).__name__, str(e)[:200]))
try:
    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()
except OSError:
    pass
import torch
from flowkpt import loader
class Items(torch.utils.data.Dataset):
    def __len__(self):
        return 8
    def __getitem__(self, i):
        return {"image": torch.full((3, 4, 4), float(i))}
if __name__ == "__main__":
    make = loader.dataloader if sys.argv[1] == "numpy" else torch.utils.data.DataLoader
    try:
        n = sum(len(b["image"]) for b in make(Items(), batch_size=2, num_workers=2, timeout=60))
    except Exception as e:
        lines = [ln for ln in str(e).splitlines() if ln.strip() and not ln.lstrip().startswith(("frame #", "Exception raised"))]
        say(sys.argv[1].upper() + "_FAILED", type(e).__name__, " | ".join(lines[-2:])[:500])
        sys.stderr.flush()
        os._exit(3)  # not the workers' shutdown, which can wait on a queue whose item was lost
    say(sys.argv[1].upper() + "_OK", n)
"""


def unix_stream(text: str, what: str) -> set:
    """The pids of the probe's SOCKET lines for an AF_UNIX socket of base type stream, by its type token's base:
    the name (SOCK_STREAM, SOCK_STREAM|SOCK_CLOEXEC, SOCK_STREAM|default) or a raw number whose low 4 bits are
    SOCK_STREAM's."""
    pids = set()
    for m in re.finditer(r"SOCKET (\d+) AF_UNIX (\S+) " + what, text):
        base = m.group(2).split("|")[0]
        if base == "SOCK_STREAM" or (base.isdigit() and int(base) & 0xF == int(socket.SOCK_STREAM)):
            pids.add(m.group(1))
    return pids


class UnixStreamTest(unittest.TestCase):
    def test_both_spellings_and_any_flags_count(self):
        text = "\n".join(["SOCKET 1 AF_UNIX SOCK_STREAM refused 1", "SOCKET 2 AF_UNIX SOCK_STREAM|default refused 1",
                          "SOCKET 3 AF_UNIX SOCK_STREAM|SOCK_CLOEXEC refused 1", "SOCKET 4 AF_UNIX 1 refused 1",
                          "SOCKET 5 AF_UNIX 524289 refused 1", "SOCKET 6 AF_UNIX SOCK_SEQPACKET refused 1",
                          "SOCKET 7 AF_INET SOCK_STREAM refused 1", "SOCKET 8 AF_UNIX SOCK_STREAM opened pair",
                          "SOCKET 9 AF_UNIX SOCK_STREAM|SOCK_CLOEXEC opened"])
        self.assertEqual(unix_stream(text, r"refused 1\b"), {"1", "2", "3", "4", "5"})
        self.assertEqual(unix_stream(text, r"opened(?! pair)"), {"9"})


class SandboxBoundaryTest(unittest.TestCase):
    """The boundary, in aos's real sandbox (built from this tree) under arm A's trainer grants, allow_shm
    included: workers that send tensors fail; flowkpt.loader's workers do not. Outside the sandbox both work, so
    the sandbox is what decides. On the Mac, macOS's profile refuses the connection to torch_shm_manager. On
    Linux, aos's filter refuses socket(AF_UNIX, SOCK_STREAM) itself: the probe's own attempt and the resource
    sharer's must both show as refused (EPERM), and no stream Unix socket may open at all."""

    def test_tensor_workers_fail_and_numpy_workers_do_not(self):
        d = tempfile.mkdtemp(prefix="lb-", dir="/tmp")  # short: torch_shm_manager's socket path, unconfined
        self.addCleanup(shutil.rmtree, d, True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
        env.update(TMPDIR=d, PYTHONDONTWRITEBYTECODE="1")
        aos = aosbin.aos(d)
        places = {n: os.path.join(d, n) for n in ("code", "memcap", "dino", "data", "manifests", "best", "public")}
        for p in places.values():
            os.makedirs(p)
        r = os.path.join(d, "r")
        ws = os.path.join(r, "workspace")
        for sub in ("workspace/runs", "budget", "budget-eval", "public"):
            os.makedirs(os.path.join(r, sub))
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        probe = os.path.join(ws, "probe.py")
        with open(probe, "w") as f:
            f.write(PROBE)
        cand = os.path.join(ws, "candidate")
        for how in ("tensor", "numpy"):  # outside the sandbox both work
            out = subprocess.run([sys.executable, "-I", "-B", probe, how, cand, os.path.join(d, f"outside-{how}.log")],
                                 capture_output=True, text=True,
                                 env=env, timeout=120)
            self.assertIn(how.upper() + "_OK 8", out.stdout, out.stderr[-2000:])
        template, wf = os.path.join(d, "t.json"), os.path.join(r, "workflow.json")
        self.assertEqual(make_workflow.main(["template", "--arm", "A", "--round-gpu-seconds", "60",
                                             "--agent-budget-seconds", "300", "--out", template]), 0)
        args = ["render", template, "--out", wf, "--round-dir", r, "--python", sys.executable, "--env", sys.prefix,
                "--base-env", sys.base_prefix, "--gpu", "GPU-0123abcd-0000"]
        for n, p in places.items():
            args += ["--" + n, p]
        self.assertEqual(make_workflow.main(args), 0)
        with open(wf) as f:
            spec = json.load(f)
        caps = spec["agents"][0]["capabilities"]
        caps.pop("allow_gpu")  # no card here
        caps.pop("gpu_requires_lease", None)
        self.assertTrue(caps["allow_shm"])
        with open(wf, "w") as f:
            json.dump(spec, f)
        run = lambda how: {"type": "tool", "tool_call": {"name": "run", "args": {
            "command": f"{sys.executable} -I -B {probe} {how} {cand} {ws}/probe-{how}.log", "timeout": "120s"}}}
        server = scripted14.scripted_model.serve({"trainer": [run("tensor"), run("numpy"),
                                                              scripted14.scripted_model.exit_action(0, "probed")]})
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env.update(AOS_LLM_BASE_URL=f"http://{scripted14.scripted_model.HOST}:{server.server_address[1]}",
                   AOS_LLM_MODEL=scripted14.scripted_model.MODEL)
        try:
            proc = subprocess.run([aos, "run", "--workflow", wf, "--state-dir", os.path.join(r, "state"), "--output",
                                   os.path.join(r, "final.txt"), "--time-budget", "300s", "Probe the loaders."],
                                  env=env, capture_output=True, text=True, timeout=300)
        finally:
            server.shutdown()
            server.server_close()
        seen = "\n".join(x for e in server.log for x in e.get("since", []))
        logs = {}
        for how in ("tensor", "numpy"):  # the probe's own record, whole even where aos cut the run's result
            try:
                with open(os.path.join(ws, f"probe-{how}.log")) as f:
                    logs[how] = f.read()
            except OSError:
                logs[how] = ""
        said = seen + "\n" + logs["tensor"] + logs["numpy"]
        why = (proc.stdout[-2000:] + proc.stderr[-2000:] + "\n--- the runs' results ---\n" + seen[-8000:]
               + "\n--- probe-tensor.log ---\n" + logs["tensor"][-3000:] + "\n--- probe-numpy.log ---\n" + logs["numpy"][-2000:])
        if sys.platform.startswith("linux"):  # aos's filter: socket(AF_UNIX, SOCK_STREAM) is EPERM, always
            # First: no stream Unix socket opened inside the sandbox, by the probe or a worker. (macOS's profile
            # lets socket() through and refuses the connect: see the darwin check below.)
            # Any opened AF_UNIX socket whose base type is stream, whatever its flags. "opened pair" (socketpair)
            # is not one: connected pairs are what the filter allows.
            opened = unix_stream(said, r"opened(?! pair)")
            self.assertEqual(opened, set(), "SECURITY: a stream Unix socket opened inside the sandbox\n" + why)
            # The probe's own attempt and a worker's (the resource sharer's): two pids, the same refusal, and the
            # feeder thread's PermissionError that dropped the batch.
            refused = unix_stream(logs["tensor"], r"refused 1\b")
            self.assertGreaterEqual(len(refused), 2, why)
            self.assertRegex(logs["tensor"], r"FEEDER \d+ PermissionError", why)
        self.assertIn("TENSOR_FAILED", said, why)
        self.assertNotIn("TENSOR_OK", said, why)
        if sys.platform == "darwin":  # what was refused: the socket to torch_shm_manager
            self.assertRegex(said, r"TENSOR_FAILED[^\n]*torch_shm_manager[^\n]*Operation not permitted", why)
        self.assertIn("NUMPY_OK 8", said, why)

if __name__ == "__main__":
    unittest.main()
