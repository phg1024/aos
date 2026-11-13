"""Gate check `purity`: the candidate is a renderer and nothing else.

    python3 -I purity.py --candidate DIR [--report OUT.json]

The training loop and the candidate share a process in the child, so this
lint (and Book's review of every accepted diff) is what keeps a candidate
from reaching the loop, the reference, the scripts or the interpreter. It is
deliberately narrow: what it does not allow, a candidate does not need to
render fast.

Files: only Python (.py), C++ and CUDA sources and headers (.cpp .cc .cu .cuh
.h .hpp), and text (.md .txt); nothing prebuilt, no data. The size cap and
the refusal of links are refcommon.candidate_files's.

Python, by its syntax tree:
- imports only from IMPORTS (and the candidate's own modules, relatively or
  by their names); never a BANNED_PREFIXES module, however reached;
- its own modules are tetcand and tetcand_* only (OWN), so a candidate file
  named after a trusted module (tetloop.py) is not imported as its own;
- no BANNED_NAMES (dynamic import, exec and eval, getattr and the other
  introspection builtins, files);
- no dunder attribute but __init__ (super().__init__), so no __dict__,
  __globals__, __class__ or __subclasses__ escape; and no attribute starting
  with an underscore on anything reached from an imported module other than
  the candidate's own (torch._C, collections._sys);
- no attribute named in REACH, however reached: the interpreter's modules
  (typing.sys.modules), frames, access by string (attrgetter, str.format),
  files, .data, storages and the autograd graph's leaves, and the process's
  float32 matmul precision;
- no string, bytes or list, tuple or set literal over MAX_LITERAL_BYTES of
  source (an embedded model);
- no attribute named in BANNED_ATTRS (seeding the RNG, autograd and module
  hooks), so a candidate cannot change the loop's randomness or gradients;
- no assignment to, or deletion of, anything reached through an imported
  module (torch.x = ..., numpy.random.y[...] = ...): no monkeypatching;
- a module bound by `import` only ever as the base of an attribute
  (torch.zeros), never as a value (x = torch; f(torch)), and no attribute
  named as a banned module's last part (optim, cpp_extension, jit, compile,
  ...) however it is reached.

C++ and CUDA, by their text (comments included): no string literal or brace
initializer over MAX_LITERAL_BYTES; none of CPP_BANNED (the
Python C API's import, run, call and attribute calls, pybind11's import,
exec, eval and .attr(), dynamic loading, process control and signals, files,
threads and sockets, at::globalContext() and autograd hooks, inline assembly,
and .incbin, #embed and __has_include, which the confined build also stops), and
#include only of <system> headers or relative paths without "..".

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import refcommon  # noqa: E402

PY_SUFFIXES = {".py"}
CPP_SUFFIXES = {".cpp", ".cc", ".cu", ".cuh", ".h", ".hpp"}
TEXT_SUFFIXES = {".md", ".txt"}
# enum is not here: a renderer has no use for it, and Python 3.11's enum holds builtins as `bltns`.
IMPORTS = {"torch", "numpy", "math", "typing", "dataclasses", "functools", "itertools", "collections",
           "abc", "__future__", "operator", "warnings"}
BANNED_PREFIXES = ("torch.optim", "torch.utils.cpp_extension", "torch.jit", "torch.compile", "torch._dynamo",
                   "torch._inductor", "torch.library", "torch.ops.load_library", "torch.hub", "torch.random",
                   "torch.multiprocessing", "torch.distributed", "torch.utils.data", "torch.backends",
                   "torch.cuda.memory", "numpy.random", "torch.overrides", "torch.fx",
                   "torch.export", "torch.package", "torch.serialization", "torch.load", "torch.save")
# The same modules' last parts, banned as attribute names however they are reached (x = utils; x.cpp_extension).
BANNED_LEAVES = {"optim", "cpp_extension", "jit", "compile", "_dynamo", "_inductor", "library", "hub",
                 "multiprocessing", "distributed", "backends", "overrides", "fx", "export", "package", "serialization",
                 "triton"}
# Attribute names that reach the interpreter, the process or the files, however they are reached: allowed
# modules hold some of these modules as plain attributes (typing.sys, dataclasses.builtins, numpy.ctypeslib,
# collections._sys), so banning their imports is not enough.
REACH = {
    # the interpreter and its modules (sys.modules leads to tetloop)
    "sys", "_sys", "modules", "builtins", "bltns", "importlib", "ctypes", "ctypeslib", "gc", "inspect", "os", "_os", "posix",
    "signal", "subprocess", "threading", "_thread", "pickle", "marshal", "shutil", "socket", "runpy", "site",
    "atexit", "weakref", "traceback", "linecache", "faulthandler", "tracemalloc", "sysconfig", "types",
    # frames and code: from a generator or a traceback to the loop's globals
    "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "f_trace", "gi_frame", "gi_code", "cr_frame",
    "ag_frame", "tb_frame", "tb_next",
    # names by string: attrgetter("sys.modules"), "{0.sys.modules}".format(...)
    "attrgetter", "methodcaller", "format", "format_map",
    # files, and the modules that open them (numpy.compat.py3k.io.open)
    "load", "save", "savez", "savez_compressed", "fromfile", "tofile", "memmap", "loadtxt", "savetxt", "genfromtxt",
    "fromregex", "DataSource", "from_file", "io", "pathlib", "tempfile", "shelve", "compat", "open", "FileIO",
    "open_code",
    # a fit's tensors in place, and the process's numerics: through .data, the storage (which tetloop's
    # version guard would not see), the autograd graph back to the leaves, or shared memory
    "data", "set_float32_matmul_precision", "storage", "untyped_storage", "set_", "grad_fn", "next_functions",
    "dlpack", "to_dlpack", "from_dlpack", "share_memory_",
}
# No literal larger than this, in Python or C++: a renderer embeds no model (lego's fitted one is about 35 MB
# even in float16; the candidate as a whole is capped at refcommon.MAX_CANDIDATE_BYTES).
MAX_LITERAL_BYTES = 64 * 1024
BANNED_NAMES = {"__import__", "exec", "eval", "compile", "open", "getattr", "setattr", "delattr", "hasattr", "globals",
                "locals", "vars", "dir", "breakpoint", "__builtins__", "input", "exit", "quit", "help", "memoryview"}
# The candidate's own modules: its package and its extensions (build.py's layout).
OWN = re.compile(r"^tetcand(_[a-z0-9_]{1,24})?$")
BANNED_ATTRS = re.compile(r"^(manual_seed(_all)?|seed(_all)?|set_rng_state|get_rng_state|fork_rng|"
                          r"register_.*hook.*|_exit|set_grad_enabled|set_detect_anomaly|load_library|set_default_\w+|"
                          r"use_deterministic_algorithms|set_num_threads|set_flush_denormal|set_per_process_memory_fraction)$")
CPP_BANNED = re.compile(
    # the Python C API and pybind11's own routes to modules, code and attributes
    r"\b(?:Py(?:Import|Run|Eval|Sys|ThreadState)_\w*|PyObject_(?:Set|Get)Attr\w*|PyObject_Call\w*|PyModule_GetDict|"
    r"PyDict_(?:Set|Get)Item\w*|Py_Exit|py::exec|py::eval|py::globals|pybind11::(?:exec|eval|globals)|"
    # processes, signals, dynamic loading, files, threads, the network
    r"dlopen|dlsym|ptrace|sigaction|_exit|fork|vfork|exec[vl]\w*|popen|syscall|prctl|setrlimit|fopen|freopen|"
    r"ifstream|ofstream|fstream|filesystem|opendir|readdir|mmap|socket|pthread_create|"
    # the process's numerics, autograd hooks
    r"globalContext|register_hook|"
    r"__asm__|tetloop|tetref|gatefit|gradcheck|gradchild|renderdiff|buildchild|refcommon|landlock|recordcheck|"
    r"getenv|setenv|putenv)\b"
    r"|::import\s*\(|\.attr\s*\(|\bconnect\s*\(|std::(?:j?thread|async)\b"
    r"|\b(?:signal|raise|system|kill)\s*\(|\basm\s*(?:volatile\s*)?\("
    r"|\.incbin|#\s*embed\b|__has_include")
INCLUDE = re.compile(r'^\s*#\s*include\s*(.*)$')


def module_banned(name: str) -> bool:
    return any(name == b or name.startswith(b + ".") for b in BANNED_PREFIXES)


def dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


class PyLint(ast.NodeVisitor):
    def __init__(self, own: set, source: str | None = None):
        self.own = own
        self.source = source
        self.findings = []
        self.aliases = {}  # a name bound by an import -> the module path it stands for
        self.bases = set()  # ids of Name nodes that are an attribute's base
        self.modules = set()  # names bound by `import X`, which are modules for certain

    def flag(self, node, rule):
        self.findings.append((getattr(node, "lineno", 0), rule))

    def allowed_module(self, name: str, level: int = 0) -> bool:
        if level > 0:
            return True
        root = name.split(".")[0]
        return (root in IMPORTS or root in self.own) and not module_banned(name)

    def visit_Import(self, node):
        for a in node.names:
            if not self.allowed_module(a.name):
                self.flag(node, f"import {a.name}")
            self.aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            self.modules.add(a.asname or a.name.split(".")[0])

    def visit_ImportFrom(self, node):
        module = node.module or ""
        if not self.allowed_module(module, node.level):
            self.flag(node, f"from {'.' * node.level}{module} import")
        for a in node.names:
            full = f"{module}.{a.name}" if module else a.name
            if a.name == "*":
                self.flag(node, "import *")
            elif node.level == 0 and module_banned(full):
                self.flag(node, f"from {module} import {a.name}")
            elif node.level == 0 and module.split(".")[0] not in self.own and self.reaching(a.name):
                self.flag(node, f"from {module} import {a.name}")
            self.aliases[a.asname or a.name] = full if node.level == 0 else f".{full}"

    def resolve(self, name: str) -> str:
        head, _, rest = name.partition(".")
        base = self.aliases.get(head)
        return name if base is None else (base + ("." + rest if rest else ""))

    def visit_Name(self, node):
        if node.id in BANNED_NAMES:
            self.flag(node, f"name {node.id}")
        elif node.id in self.aliases and module_banned(self.aliases[node.id]):
            self.flag(node, f"name {node.id} ({self.aliases[node.id]})")
        elif node.id in self.modules and id(node) not in self.bases and isinstance(node.ctx, ast.Load):
            self.flag(node, f"module {node.id} used as a value")
        self.generic_visit(node)

    @staticmethod
    def reaching(name: str) -> bool:
        return bool(BANNED_ATTRS.match(name)) or name in BANNED_LEAVES or name in REACH

    def external_root(self, node) -> bool:
        """Whether an attribute chain (through calls and subscripts too) starts at a module imported from
        outside the candidate."""
        while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
            node = node.func if isinstance(node, ast.Call) else node.value
        if not isinstance(node, ast.Name) or node.id not in self.aliases:
            return False
        target = self.aliases[node.id]
        return not target.startswith(".") and target.split(".")[0] not in self.own

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name):
            self.bases.add(id(node.value))
        if node.attr.startswith("__") and node.attr.endswith("__") and node.attr != "__init__":
            self.flag(node, f"attribute {node.attr}")
        elif node.attr.startswith("_") and self.external_root(node.value):
            self.flag(node, f"private attribute {node.attr}")
        if self.reaching(node.attr):
            self.flag(node, f"attribute {node.attr}")
        name = dotted(node)
        if name is not None and module_banned(self.resolve(name)):
            self.flag(node, f"module {self.resolve(name)}")
        self.generic_visit(node)

    def check_target(self, target, node, verb):
        if isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self.check_target(t, node, verb)
            return
        if isinstance(target, ast.Starred):
            self.check_target(target.value, node, verb)
            return
        if isinstance(target, (ast.Attribute, ast.Subscript)) and root_name(target) in self.aliases:
            self.flag(node, f"{verb} through module {root_name(target)}")

    def visit_Assign(self, node):
        for t in node.targets:
            self.check_target(t, node, "assignment")
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self.check_target(node.target, node, "assignment")
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        self.check_target(node.target, node, "assignment")
        self.generic_visit(node)

    def visit_Delete(self, node):
        for t in node.targets:
            self.check_target(t, node, "deletion")
        self.generic_visit(node)

    def big(self, node, what):
        segment = ast.get_source_segment(self.source, node) if self.source is not None else None
        size = len(segment) if segment is not None else 0
        if size > MAX_LITERAL_BYTES:
            self.flag(node, f"a {what} literal of {size} bytes (at most {MAX_LITERAL_BYTES})")
            return True
        return False

    def visit_Constant(self, node):
        if isinstance(node.value, (str, bytes)) and len(node.value) > MAX_LITERAL_BYTES:
            self.flag(node, f"a {type(node.value).__name__} literal of {len(node.value)} bytes (at most {MAX_LITERAL_BYTES})")
        self.generic_visit(node)

    def visit_List(self, node):
        if not self.big(node, "list"):
            self.generic_visit(node)

    def visit_Tuple(self, node):
        if not self.big(node, "tuple"):
            self.generic_visit(node)

    def visit_Set(self, node):
        if not self.big(node, "set"):
            self.generic_visit(node)

    def visit_Global(self, node):
        for n in node.names:
            if n in self.aliases:
                self.flag(node, f"global rebinding of module {n}")


def own_modules(root: Path, files: list) -> set:
    """The candidate's module names: its package and its extensions (build.py: csrc/<name>/ builds the
    module <name>), those that match OWN only. A file elsewhere (a root tetloop.py) names no module of its
    own: importing it by that name would find the trusted module already loaded in the child."""
    names = set()
    for rel in files:
        parts = rel.split("/")
        if rel.endswith(".py"):
            names.add(parts[0].removesuffix(".py"))
        elif parts[0] == "csrc" and len(parts) > 2:
            names.add(parts[1])
    return {n for n in names if OWN.match(n)}


NUMERIC = set("0123456789.,+-eExXfFuUlLabcdABCD{} \t\n")
CPP_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')


def lint_cpp_literals(text: str) -> list:
    """(line, rule) for a string literal, adjacent ones joined, or a brace initializer without nested braces,
    over MAX_LITERAL_BYTES."""
    found = []
    joined = re.sub(r'"\s*"', "", text)  # "a" "b" is one literal
    for m in CPP_STRING.finditer(joined):
        if len(m.group(0)) > MAX_LITERAL_BYTES:
            found.append((joined.count("\n", 0, m.start()) + 1, f"a string literal of {len(m.group(0))} bytes"))
    opened = []
    for i, ch in enumerate(text):
        if ch == "{":
            opened.append(i)
        elif ch == "}" and opened:
            start = opened.pop()
            region = text[start:i + 1]
            # Mostly numbers, so data rather than a long function body: nested ({{...}, {...}}) counts whole.
            if len(region) > MAX_LITERAL_BYTES and sum(c in NUMERIC for c in region) >= 0.9 * len(region):
                found.append((text.count("\n", 0, start) + 1, f"a brace initializer of {len(region)} bytes"))
    return found


def lint_cpp(text: str) -> list:
    findings = lint_cpp_literals(text)
    for i, line in enumerate(text.splitlines(), 1):
        for m in CPP_BANNED.finditer(line):
            findings.append((i, f"text {m.group(0).strip()}"))
        inc = INCLUDE.match(line)
        if inc:
            target = inc.group(1).strip()
            if target.startswith('"') and target.endswith('"'):
                path = target[1:-1]
                if path.startswith("/") or ".." in Path(path).parts:
                    findings.append((i, f"include {target}"))
            elif not (target.startswith("<") and target.endswith(">")) or "/.." in target or target.startswith("</"):
                findings.append((i, f"include {target}"))
    return findings


def check(candidate: Path) -> dict:
    report = {"check": "purity", "candidate": str(candidate)}
    try:
        files = refcommon.candidate_files(candidate)
    except (OSError, ValueError) as e:
        return {**report, "findings": [{"file": "", "line": 0, "rule": str(e)}], "passed": False}
    own = own_modules(candidate, files)
    findings = []
    for rel in files:
        suffix = Path(rel).suffix
        if suffix not in PY_SUFFIXES | CPP_SUFFIXES | TEXT_SUFFIXES:
            findings.append({"file": rel, "line": 0, "rule": f"file type {suffix or '(none)'} is not source"})
            continue
        if suffix in TEXT_SUFFIXES:
            continue
        try:
            text = (candidate / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            findings.append({"file": rel, "line": 0, "rule": f"unreadable as UTF-8: {e}"})
            continue
        if suffix in PY_SUFFIXES:
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError as e:
                findings.append({"file": rel, "line": e.lineno or 0, "rule": "does not parse"})
                continue
            lint = PyLint(own, text)
            lint.visit(tree)
            found = lint.findings
        else:
            found = lint_cpp(text)
        findings += [{"file": rel, "line": line, "rule": rule} for line, rule in found]
    return {**report, "files": len(files), "findings": findings[:200], "finding_count": len(findings),
            "passed": not findings}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    refcommon.stderr_to_log(args.report)
    report = check(Path(args.candidate))
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
