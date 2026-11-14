"""Tests for the gate scripts that need no PyTorch: archive, recordcheck, workhash, purity, memcap, and
refcommon's candidate copy. Standard library only.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'

The workhash test also hashes the same tree with AOS's Go code when `go` is on PATH
(internal/agentflow/workhash_tet_test.go), and is skipped otherwise.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import warnings
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
ROOT = CAMPAIGN.parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import archive  # noqa: E402
import memcap  # noqa: E402
import purity  # noqa: E402
import recordcheck  # noqa: E402
import refcommon  # noqa: E402
import workhash  # noqa: E402

GOOD_RENDERER = '''
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from . import _kernels
from .util import chunks


@dataclass
class Cache:
    planes: Optional[Tensor] = None


class Renderer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cache = Cache()

    def forward(self, mesh, params, camera):
        x = torch.zeros(3, device="cuda")
        return F.relu(x) * math.pi


def render(mesh, params, camera) -> Tensor:
    with torch.no_grad():
        pass
    return torch.autograd.Function.apply
'''
GOOD_CUDA = '''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include "kernels.cuh"

__global__ void composite(const float* in, float* out) { out[threadIdx.x] = in[threadIdx.x]; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("composite", &composite_launch); }
'''


# What the route sweep looks for: the interpreter's modules and those that run processes, open files or sockets.
SWEEP_TARGETS = ("sys", "os", "builtins", "importlib", "ctypes", "gc", "inspect", "signal", "subprocess", "threading",
                 "_thread", "socket", "pickle", "marshal", "shutil", "runpy", "site", "atexit", "posix", "io",
                 "pathlib", "tempfile", "shelve")


def write_tree(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def quiet(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args)


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name).resolve()

    def tearDown(self):
        for dirpath, dirnames, _ in os.walk(self.base):
            for d in dirnames:
                os.chmod(os.path.join(dirpath, d), 0o755)
        self.tmp.cleanup()


class CopyTest(Tmp):
    def test_copy_is_read_only_and_hashes_as_the_source(self):
        src = write_tree(self.base / "src", {"renderer/__init__.py": "x = 1\n", "csrc/k.cu": "//\n"})
        digest = refcommon.copy_candidate(src, self.base / "dst")
        self.assertEqual(digest, refcommon.tree_hash(src))
        self.assertFalse(os.access(self.base / "dst" / "renderer" / "__init__.py", os.W_OK) and os.getuid() != 0)
        with self.assertRaises(FileExistsError):
            refcommon.copy_candidate(src, self.base / "dst")

    def test_links_special_files_and_the_cap(self):
        src = write_tree(self.base / "src", {"a.py": "x\n"})
        (self.base / "secret.png").write_text("hidden")
        os.symlink(self.base / "secret.png", src / "b.py")
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            refcommon.copy_candidate(src, self.base / "dst")
        os.remove(src / "b.py")
        os.mkfifo(src / "pipe")
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            refcommon.candidate_files(src)
        os.remove(src / "pipe")
        for i in range(refcommon.MAX_CANDIDATE_FILES):
            (src / f"f{i}.txt").write_text("")
        with self.assertRaises(refcommon.TooLarge):
            refcommon.candidate_files(src)

    def test_no_link_is_followed_at_any_component(self):
        # As if a leftover process swapped a directory for a link after the listing.
        src = write_tree(self.base / "src", {"d/a.py": "x\n"})
        write_tree(self.base / "hidden", {"a.py": "test image\n"})
        shutil.rmtree(src / "d")
        os.symlink(self.base / "hidden", src / "d")
        with self.assertRaises(OSError):
            refcommon.open_no_links(src, "d/a.py")
        os.remove(src / "d")
        os.mkdir(src / "d")
        os.symlink(self.base / "hidden" / "a.py", src / "d" / "a.py")
        with self.assertRaises(OSError):
            refcommon.open_no_links(src, "d/a.py")


class ArchiveRecordTest(Tmp):
    def setUp(self):
        super().setUp()
        self.cand = write_tree(self.base / "workspace" / "candidate", {"renderer/__init__.py": "x = 1\n"})
        self.bench = self.base / "bench"
        shutil.copytree(self.cand, self.bench / "measured")
        self.sha = refcommon.tree_hash(self.cand)
        self.record = {"tool": "bench.py", "status": "measured", "round": 3, "candidate_sha256": self.sha,
                       "archived": "measured"}
        (self.bench / "record.json").write_text(json.dumps(self.record))
        self.into = self.base / "verification" / "gate" / "archive"

    def archive(self):
        return archive.archive(self.cand, self.bench, self.into, 3, [str(self.bench), str(self.cand)], [])

    def test_archive_then_recordcheck(self):
        report = self.archive()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["candidate_sha256"], self.sha)
        self.assertEqual(report["work"]["sha256"], workhash.hash_work([str(self.bench), str(self.cand)], [])["sha256"])
        self.assertTrue(recordcheck.check(self.bench / "record.json", self.into, 3)["passed"])
        # The workspace changes after the archive: the copy, and so the check, do not.
        (self.cand / "renderer" / "__init__.py").write_text("x = 2\n")
        self.assertTrue(recordcheck.check(self.bench / "record.json", self.into, 3)["passed"])

    def test_an_existing_archive_is_refused(self):
        self.into.mkdir(parents=True)
        report = self.archive()
        self.assertFalse(report["passed"])
        self.assertRegex(report["failures"][0], "exists")

    def test_recordcheck_failures(self):
        self.archive()
        rc = lambda: recordcheck.check(self.bench / "record.json", self.into, 3)  # noqa: E731
        self.assertFalse(recordcheck.check(self.bench / "record.json", self.into, 4)["passed"])
        (self.bench / "record.json").write_text(json.dumps({**self.record, "status": "refused"}))
        self.assertRegex(" ".join(rc()["failures"]), "status")
        (self.bench / "record.json").write_text(json.dumps({**self.record, "candidate_sha256": "f" * 64}))
        failures = " ".join(rc()["failures"])
        self.assertIn("not the one the archive check copied", failures)
        self.assertIn("different candidate", failures)
        (self.bench / "record.json").write_text(json.dumps(self.record))
        (self.bench / "measured" / "renderer" / "__init__.py").write_text("y\n")
        self.assertIn("bench's own copy differs", " ".join(rc()["failures"]))

    def test_the_cli_reports_on_stdout_and_to_the_file(self):
        report_path = self.base / "verification" / "gate" / "archive.json"
        r = subprocess.run([sys.executable, "-I", str(CAMPAIGN / "reference" / "archive.py"), "--candidate",
                            str(self.cand), "--bench", str(self.bench), "--into", str(self.into), "--round", "3",
                            "--scope", str(self.cand), "--report", str(report_path)], capture_output=True)
        self.assertEqual((r.returncode, r.stderr), (0, b""))
        self.assertEqual(r.stdout, report_path.read_bytes())


@unittest.skipUnless(shutil.which("go") and (ROOT / "go.mod").exists(), "needs go and the repository")
class WorkHashAgainstGoTest(Tmp):
    def test_same_hash_as_aos(self):
        tree = write_tree(self.base / "w", {"a.txt": "a", "d/b.txt": "bb", "d/e/c.txt": "ccc", "x/skip.txt": "s"})
        os.chmod(tree / "a.txt", 0o640)
        os.symlink("a.txt", tree / "link")
        scopes, excluded = [str(tree), str(self.base / "missing")], [str(tree / "x")]
        fixture, out = self.base / "fixture.json", self.base / "out.json"
        fixture.write_text(json.dumps({"scopes": scopes, "excluded": excluded}))
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "AOS_LLM_API_KEY", "OPENAI_API_KEY")}
        env.update(AOS_TET_WORKHASH_FIXTURE=str(fixture), AOS_TET_WORKHASH_OUT=str(out))
        r = subprocess.run(["go", "test", "-buildvcs=false", "-count=1", "-run", "^TestWorkHashForTetCampaign$",
                            "./internal/agentflow"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        go = json.loads(out.read_text())
        py = workhash.hash_work(scopes, excluded)
        self.assertEqual((py["sha256"], py["files"], py["bytes"]), (go["sha256"], go["files"], go["bytes"]))


class PurityTest(Tmp):
    def lint(self, files: dict) -> list:
        root = write_tree(self.base / f"c{len(list(self.base.iterdir()))}", files)
        return [f["rule"] for f in purity.check(root)["findings"]]

    def test_a_plain_renderer_passes(self):
        self.assertEqual(self.lint({"tetcand/__init__.py": GOOD_RENDERER, "tetcand/util.py": "def chunks(): pass\n",
                                    "tetcand/_kernels.py": "", "csrc/tetcand_k/kernels.cu": GOOD_CUDA,
                                    "csrc/kernels.cuh": "#pragma once\n", "README.md": "notes"}), [])

    def test_own_modules_are_tetcand_only(self):
        # A root tetloop.py would make `import tetloop` look like the candidate's own; in the child it is the
        # trusted module, already loaded.
        rules = self.lint({"tetcand/__init__.py": "import tetloop\n", "tetloop.py": "x = 1\n"})
        self.assertTrue(any("import tetloop" in r for r in rules), rules)
        self.assertEqual(self.lint({"tetcand/__init__.py": "from tetcand import util\nfrom . import _impl\n"
                                                            "import tetcand.util\n",
                                    "tetcand/util.py": "", "tetcand/_impl.py": ""}), [])

    def test_own_private_attributes_are_fine(self):
        self.assertEqual(self.lint({"tetcand/__init__.py": "from . import _impl\nclass R:\n    def __init__(self):\n"
                                                            "        self._cache = {}\n        _impl._helper()\n",
                                    "tetcand/_impl.py": "def _helper(): pass\n"}), [])

    def test_the_candidates_own_extensions_import(self):
        # build.py builds csrc/<name>/ into the module <name>.
        self.assertEqual(self.lint({"tetcand/__init__.py": "import tetcand_kern\nfrom tetcand_kern import go\n",
                                    "csrc/tetcand_kern/k.cu": GOOD_CUDA}), [])
        self.assertTrue(any("import tetcand_other" in r for r in self.lint({"tetcand/__init__.py": "import tetcand_other\n"})))

    def test_python_escapes_are_refused(self):
        cases = {
            "import sys": "import sys",
            "import importlib": "import importlib",
            "from ctypes import CDLL": "from ctypes import",
            "import os": "import os",
            "import torch.optim": "import torch.optim",
            "from torch import optim": "from torch import optim",
            "import torch\ntorch.optim.Adam": "module torch.optim.Adam",
            "import torch\nx = torch\nx.zeros(1)": "module torch used as a value",
            "from torch import utils\nu = utils\nu.cpp_extension.load": "attribute cpp_extension",
            "import torch\ntorch.manual_seed(0)": "attribute manual_seed",
            "import torch\ntorch.cuda.manual_seed_all(0)": "attribute manual_seed_all",
            "import torch\nt = torch.zeros(1)\nt.register_hook(print)": "attribute register_hook",
            "import torch\ntorch.nn.Module.__call__ = None": "attribute __call__",
            "import torch\ntorch.nn.functional.mse_loss = None": "assignment through module torch",
            "import numpy as np\nnp.random.seed(0)": "module numpy.random",
            "import torch\nm = torch.nn.Linear(1, 1)\nm.compile()": "attribute compile",
            "x = __import__('tetloop')": "name __import__",
            "exec('1')": "name exec",
            "getattr(object, 'x')": "name getattr",
            "open('/etc/passwd')": "name open",
            "x = ().__class__.__bases__": "attribute __class__",
            "import torch\ntorch.set_default_dtype(None)": "attribute set_default_dtype",
            "import torch\ndel torch.zeros": "deletion through module torch",
            "import tetloop": "import tetloop",
            # Reach-through: allowed modules that hold the interpreter's modules as attributes.
            "import typing\nm = typing.sys.modules": "attribute sys",
            "import dataclasses\nb = dataclasses.builtins": "attribute builtins",
            "import typing\nb = typing.stdlib_re.enum.bltns": "attribute bltns",  # Python 3.11's enum
            "import enum": "import enum",
            "import collections\ns = collections._sys": "private attribute _sys",
            "import numpy as np\nc = np.ctypeslib": "attribute ctypeslib",
            "from typing import sys": "from typing import sys",
            # Names by string.
            "import operator, typing\nm = operator.attrgetter('sys.modules')(typing)": "attribute attrgetter",
            "from operator import attrgetter": "from operator import attrgetter",
            "import operator\nf = operator.methodcaller('x')": "attribute methodcaller",
            "import typing\ns = '{0.sys}'.format(typing)": "attribute format",
            "s = '{x}'.format_map({})": "attribute format_map",
            "h = hasattr(object, 'x')": "name hasattr",
            "d = dir(object)": "name dir",
            # Frames, files, private torch, JIT, in-place writes, global numerics.
            "def g():\n    yield 1\nf = g().gi_frame.f_back.f_globals": "attribute gi_frame",
            "import numpy as np\na = np.load('x.npy')": "attribute load",
            "import numpy as np\nm = np.memmap('x')": "attribute memmap",
            "import torch\nc = torch._C": "private attribute _C",
            "import torch\nn = torch.zeros(1)._version": "private attribute _version",
            "import torch\nf = torch.compile": "attribute compile",
            "import torch\nt = torch.utils.triton": "attribute triton",
            "import triton": "import triton",
            "def r(params):\n    params['density'].data.mul_(0)": "attribute data",
            "import torch\ntorch.set_float32_matmul_precision('high')": "attribute set_float32_matmul_precision",
            # Around tetloop's version guard: storages, the graph back to the leaves, shared memory.
            "def r(p):\n    s = p['density'].untyped_storage()": "attribute untyped_storage",
            "def r(p):\n    s = p['density'].storage()": "attribute storage",
            "def r(p, q):\n    p['density'].set_(q)": "attribute set_",
            "def r(p):\n    leaf = p['sh'].grad_fn.next_functions[0][0]": "attribute grad_fn",
            "import torch\nf = torch.utils.dlpack.from_dlpack": "attribute dlpack",
        }
        for code, want in cases.items():
            with self.subTest(code=code):
                rules = self.lint({"renderer/__init__.py": code + "\n"})
                self.assertTrue(any(want in r for r in rules), rules)

    def test_files_and_cpp(self):
        self.assertIn("file type .so is not source", self.lint({"renderer/_ext.so": "x"}))
        self.assertIn("file type .npz is not source", self.lint({"data/table.npz": "x"}))
        cpp = {
            'PyImport_ImportModule("tetloop");': "PyImport_ImportModule",
            'auto m = py::module_::import("sys");': "::import(",
            "void* h = dlopen(0, 0);": "dlopen",
            'asm volatile("nop");': "asm volatile(",
            '__asm__("nop");': "__asm__",
            '.incbin "/x"': ".incbin",
            "#embed </etc/passwd>": "#embed",
            "#if __has_include(<x>)": "__has_include",
            '#include "../../hidden/x.h"': "include",
            '#include "/abs/x.h"': "include",
            "std::system(\"ls\");": "system",
            'char* k = getenv("AOS_LLM_API_KEY");': "getenv",
            'auto s = pybind11::module_::import("sys");': "::import(",
            'py::object m = obj.attr("modules");': ".attr(",
            "PyObject* r = PyObject_CallObject(f, a);": "PyObject_CallObject",
            "PyObject* v = PyDict_GetItemString(d, k);": "PyDict_GetItemString",
            "PyThreadState* t = PyThreadState_Get();": "PyThreadState_Get",
            'FILE* f = fopen("/x", "r");': "fopen",
            'std::ifstream in("/x");': "ifstream",
            "std::thread t(work);": "std::thread",
            "auto f = std::async(work);": "std::async",
            "int s = socket(2, 1, 0);": "socket",
            "at::globalContext().setAllowTF32CuBLAS(true);": "globalContext",
            "x.register_hook(h);": "register_hook",
        }
        for line, want in cpp.items():
            with self.subTest(line=line):
                rules = self.lint({"csrc/k.cu": line + "\n"})
                self.assertTrue(any(want in r for r in rules), rules)

    def test_an_embedded_model_is_refused(self):
        big = purity.MAX_LITERAL_BYTES + 10
        cases = {
            f"W = '{'x' * big}'\n": "a str literal",
            f"W = b'{'x' * big}'\n": "a bytes literal",
            "W = [" + ", ".join(["0.123"] * (big // 6)) + "]\n": "a list literal",
            "W = ((" + ", ".join(["1.5"] * (big // 10)) + "), (" + ", ".join(["2.5"] * (big // 10)) + "))\n": "a tuple literal",
        }
        for code, want in cases.items():
            with self.subTest(want=want):
                rules = self.lint({"tetcand/__init__.py": code})
                self.assertTrue(any(want in r for r in rules), rules[:3])
        self.assertEqual(self.lint({"tetcand/__init__.py": "W = [" + ", ".join(["1.0"] * 1000) + "]\n"}), [])
        array = "const float W[] = {" + ", ".join(["0.123f"] * (big // 7)) + "};\n"
        nested = "const float W[2][N] = {{" + ", ".join(["1.5f"] * (big // 12)) + "}, {" + ", ".join(["2.5f"] * (big // 12)) + "}};\n"
        text = 'const char* S = "' + "x" * (big // 2) + '" "' + "y" * (big // 2) + '";\n'
        for code, want in ((array, "brace initializer"), (nested, "brace initializer"), (text, "string literal")):
            with self.subTest(want=want, code=code[:30]):
                rules = self.lint({"csrc/tetcand_k/k.cu": code})
                self.assertTrue(any(want in r for r in rules), rules[:3])
        body = "void f(float* x) {\n" + "  x[0] = x[1] * 2.0f + sinf(x[2]);\n" * (big // 30) + "}\n"
        self.assertEqual(self.lint({"csrc/tetcand_k/k.cu": body}), [])  # a long body of code is not data

    def test_the_candidate_cap_is_2_mb(self):
        self.assertEqual(refcommon.MAX_CANDIDATE_BYTES, 2_000_000)
        root = write_tree(self.base / "big", {"tetcand/__init__.py": "", "notes.txt": "x" * 2_000_001})
        with self.assertRaises(refcommon.TooLarge):
            refcommon.candidate_files(root)

    def test_cpp_comments_about_threads_pass(self):
        self.assertEqual(self.lint({"csrc/tetcand_k/k.cu": "// one thread per pixel; __syncthreads() below\n"
                                    "__global__ void k(float* x) { x[threadIdx.x] = 0; __syncthreads(); }\n"
                                    "void launch() { cudaMemcpyAsync(0, 0, 0, cudaMemcpyDeviceToDevice); }\n"}), [])

    def test_every_route_to_the_interpreter_from_an_allowed_module_is_refused(self):
        # To depth 4 from each allowed module importable here (torch on the node): every attribute path whose
        # value is one of TARGETS, matched by value so that an alias (import sys as system) counts, must be
        # refused. Only modules are walked into; dunders are skipped; no module repeats within a path.
        import ast, importlib, types
        targets = {}
        for name in SWEEP_TARGETS:
            try:
                targets[id(importlib.import_module(name))] = name
            except ImportError:
                continue
        found = []

        def walk(mod, path, seen, depth):
            for a in dir(mod):
                if a.startswith("__") or purity.module_banned(f"{path}.{a}"):
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        v = getattr(mod, a)
                except Exception:  # noqa: BLE001 - a lazy attribute that fails to load is not a route
                    continue
                here = f"{path}.{a}"
                if id(v) in targets:
                    found.append(here)
                elif isinstance(v, types.ModuleType) and depth < 4 and id(v) not in seen:
                    walk(v, here, seen | {id(v)}, depth + 1)

        for root in sorted(purity.IMPORTS - {"__future__"}):
            try:
                mod = importlib.import_module(root)
            except ImportError:
                continue
            walk(mod, root, {id(mod)}, 1)
        passed = []
        for path in found:
            lint = purity.PyLint({"tetcand"})
            lint.visit(ast.parse(f"import {path.split('.')[0]}\nx = {path}\n"))
            if not lint.findings:
                passed.append(path)
        self.assertGreater(len(found), 15)
        self.assertEqual(passed, [])

    def test_numpys_io_route_is_refused(self):
        for code in ("import numpy\nf = numpy.compat.py3k.io.open('/x')", "import numpy\ng = numpy.compat.py3k.io.FileIO('/x')"):
            rules = self.lint({"tetcand/__init__.py": code + "\n"})
            self.assertTrue(any("compat" in r or "io" in r for r in rules), (code, rules))

    def test_cli(self):
        root = write_tree(self.base / "cli", {"r.py": "import sys\n"})
        r = subprocess.run([sys.executable, "-I", str(CAMPAIGN / "reference" / "purity.py"), "--candidate", str(root)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertFalse(json.loads(r.stdout)["passed"])


class MemcapTest(Tmp):
    def test_tree_from_proc(self):
        proc = self.base / "proc"
        for pid, ppid, comm in ((1, 0, "init"), (10, 1, "py thon) x"), (11, 10, "child"), (12, 11, "gc"), (20, 1, "other")):
            (proc / str(pid)).mkdir(parents=True)
            (proc / str(pid) / "stat").write_text(f"{pid} ({comm}) S {ppid} 0 0\n")
        (proc / "self").mkdir()
        self.assertEqual(memcap.tree(10, str(proc)), {10, 11, 12})
        self.assertEqual(memcap.foreign([(10, 1), (20, 2), (99, None)], {10, 11}), [20, 99])

    def test_watch_peak_limit_and_foreign(self):
        frames = iter([[(5, 100 << 20)], [(5, 300 << 20), (6, 9000 << 20)], [(5, 9000 << 20), (7, 1)], []])
        last = []

        def sample():
            try:
                last[:] = [next(frames)]
            except StopIteration:
                pass
            return last[0] if last else []

        killed = []
        w = memcap.Watch(sample, root_pid=5, limit_mib=8000, on_over=lambda: killed.append(1),
                         tree_of=lambda root: {5, 6})
        for _ in range(4):
            w.poll()
        r = w.result()
        self.assertEqual((r["peak_mib"], r["over_limit"], r["foreign"], killed), (9300.0, True, [7], [1]))

    def test_the_limit_counts_our_processes_not_the_card(self):
        # The idle card shows 282 MiB in use with no compute process; Watch never reads that figure.
        class Lib:
            def nvmlDeviceGetMemoryInfo(self, handle, ref):
                info = ref._obj
                info.total, info.used = 11264 * memcap.MIB, (282 + 7900) * memcap.MIB
                info.free = info.total - info.used
                return memcap.NVML_SUCCESS

        nvml = object.__new__(memcap.Nvml)
        nvml.lib = Lib()
        self.assertEqual(nvml.memory(None), ((282 + 7900) * memcap.MIB, 11264 * memcap.MIB))
        w = memcap.Watch(lambda: [(5, 7900 << 20)], root_pid=5, limit_mib=8000, tree_of=lambda root: {5})
        w.poll()
        self.assertEqual((w.result()["peak_mib"], w.result()["over_limit"]), (7900.0, False))

    def test_an_unreadable_memory_figure_is_said(self):
        w = memcap.Watch(lambda: [(5, None)], root_pid=5, limit_mib=10, tree_of=lambda root: {5})
        w.poll()
        self.assertTrue(w.result()["unmeasured"])

    def test_threaded_use(self):
        w = memcap.Watch(lambda: [(5, 1 << 20)], root_pid=5, limit_mib=10, interval=0.01, tree_of=lambda root: {5})
        with w:
            pass
        self.assertGreaterEqual(w.result()["samples"], 1)


if __name__ == "__main__":
    unittest.main()
