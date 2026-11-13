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
- no BANNED_NAMES (dynamic import, exec and eval, introspection, files);
- no dunder attribute but __init__ (super().__init__), so no __dict__,
  __globals__, __class__ or __subclasses__ escape;
- no attribute named in BANNED_ATTRS (seeding the RNG, autograd and module
  hooks), so a candidate cannot change the loop's randomness or gradients;
- no assignment to, or deletion of, anything reached through an imported
  module (torch.x = ..., numpy.random.y[...] = ...): no monkeypatching;
- a module bound by `import` only ever as the base of an attribute
  (torch.zeros), never as a value (x = torch; f(torch)), and no attribute
  named as a banned module's last part (optim, cpp_extension, jit, compile,
  ...) however it is reached.

C++ and CUDA, by their text (comments included): none of CPP_BANNED (the
Python C API's import, run and attribute calls, pybind11's import, exec and
eval, dynamic loading, process control and signals, inline assembly, and
.incbin, #embed and __has_include, which the confined build also stops), and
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
IMPORTS = {"torch", "numpy", "math", "typing", "dataclasses", "functools", "itertools", "collections", "enum",
           "abc", "__future__", "operator", "warnings"}
BANNED_PREFIXES = ("torch.optim", "torch.utils.cpp_extension", "torch.jit", "torch.compile", "torch._dynamo",
                   "torch._inductor", "torch.library", "torch.ops.load_library", "torch.hub", "torch.random",
                   "torch.multiprocessing", "torch.distributed", "torch.utils.data", "torch.backends",
                   "torch.cuda.memory", "numpy.random", "torch.overrides", "torch.fx",
                   "torch.export", "torch.package", "torch.serialization", "torch.load", "torch.save")
# The same modules' last parts, banned as attribute names however they are reached (x = utils; x.cpp_extension).
BANNED_LEAVES = {"optim", "cpp_extension", "jit", "compile", "_dynamo", "_inductor", "library", "hub",
                 "multiprocessing", "distributed", "backends", "overrides", "fx", "export", "package", "serialization"}
BANNED_NAMES = {"__import__", "exec", "eval", "compile", "open", "getattr", "setattr", "delattr", "globals",
                "locals", "vars", "breakpoint", "__builtins__", "input", "exit", "quit", "help", "memoryview"}
BANNED_ATTRS = re.compile(r"^(manual_seed(_all)?|seed(_all)?|set_rng_state|get_rng_state|fork_rng|"
                          r"register_.*hook.*|_exit|set_grad_enabled|set_detect_anomaly|load_library|set_default_\w+|"
                          r"use_deterministic_algorithms|set_num_threads|set_flush_denormal|set_per_process_memory_fraction)$")
CPP_BANNED = re.compile(
    r"\b(?:Py(?:Import|Run|Eval|Sys)_\w*|PyObject_(?:Set|Get)Attr\w*|PyModule_GetDict|PyDict_SetItem\w*|Py_Exit|"
    r"module_?::import|py::exec|py::eval|py::globals|dlopen|dlsym|ptrace|sigaction|_exit|fork|vfork|"
    r"exec[vl]\w*|popen|__asm__|tetloop|tetref|gatefit|gradcheck|renderdiff|refcommon|landlock|recordcheck|"
    r"getenv|setenv|putenv)\b"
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
    def __init__(self, own: set):
        self.own = own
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

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name):
            self.bases.add(id(node.value))
        if node.attr.startswith("__") and node.attr.endswith("__") and node.attr != "__init__":
            self.flag(node, f"attribute {node.attr}")
        if BANNED_ATTRS.match(node.attr) or node.attr in BANNED_LEAVES:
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

    def visit_Global(self, node):
        for n in node.names:
            if n in self.aliases:
                self.flag(node, f"global rebinding of module {n}")


def own_modules(root: Path, files: list) -> set:
    """The candidate's module names: its Python packages and modules, and its extensions (build.py:
    csrc/<name>/ builds the module <name>, always tetcand_...)."""
    names = set()
    for rel in files:
        parts = rel.split("/")
        if rel.endswith(".py"):
            names.add(parts[0].removesuffix(".py"))
        elif parts[0] == "csrc" and len(parts) > 2 and parts[1].startswith("tetcand_"):
            names.add(parts[1])
    return names


def lint_cpp(text: str) -> list:
    findings = []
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
            lint = PyLint(own)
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
