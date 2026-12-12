"""Gate check `build`: compiles a candidate's extensions, with fixed flags, in a confined child.

    python3 -I build.py --candidate DIR --out DIR [--report OUT.json]

The candidate's layout (README.md says what each part is for):
- tetcand/__init__.py, required; more of the package under tetcand/;
- csrc/<name>/, at most MAX_EXTENSIONS of them: the .cpp, .cc and .cu files under each build one
  extension module, importable as <name>; <name> matches NAME (tetcand_...), so no extension can
  shadow torch, numpy or a trusted module;
- headers (.h, .cuh, .hpp) anywhere under csrc/, which is on the include path;
- anything else purity allows (.md and .txt), but no Python outside tetcand/ (a root tetloop.py
  would shadow the trusted module's name) and no source or header outside csrc/.
There is no setup.py and no flag of the candidate's own: the flags are CXX_FLAGS and CUDA_FLAGS, for
TORCH_CUDA_ARCH_LIST (sm_75) only.

--out must not exist; this check makes it. The parent hashes the candidate, copies it to <out>/src
(refcommon.copy_candidate: read-only, no link followed) and refuses a copy whose hash differs: the
candidate may be a live directory (bench.py's), and what is built must be what was hashed. It checks
the copy's layout and runs buildchild.py once, in its own session, confined (confinement(): no card):
the child reads the env (sys.prefix), this directory and <out>/src besides the system directories,
never the candidate itself, and writes inside <out>/work alone, with a cleared environment whose
HOME, TMPDIR and compiler caches are all there (child_env). Past TIME_LIMIT seconds the parent kills
the child's process group. Below Landlock ABI 4 (landlock.MIN_ABI: no network rule) the check fails:
a candidate is never built unconfined. A candidate without csrc/ builds trivially, with no child.

The parent writes <out>/build.json: the copy's tree hash, each extension's sources and the sha256 of
its module, the flags, the toolchain and the Landlock ABI. The checks after this one (gradcheck,
renderdiff, gatefit, bench) load the package from <out>/src and the modules from <out>/work, only
after verify() has matched both to build.json. The child's output is in <out>/build.log; the report
carries its tail.

Exit status: 0 built, 1 failed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import landlock  # noqa: E402
import refcommon  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME = re.compile(r"^tetcand_[a-z0-9_]{1,24}$")
MAX_EXTENSIONS = 4
SOURCES = {".cpp", ".cc", ".cu"}
HEADERS = {".h", ".cuh", ".hpp"}
CXX_FLAGS = ["-O3", "-std=c++17"]
CUDA_FLAGS = ["-O3", "-std=c++17", "-lineinfo"]
ARCH_LIST = "7.5"  # phase0/env/versions.env's TORCH_CUDA_ARCH_LIST: the campaign GPU
MAX_JOBS = 3
# Of the gate's 1200 s for this check: the rest is for hashing and the report.
TIME_LIMIT = 900.0
LOG_TAIL = 4000
FORMAT = "aos-ch13-build-1"


class Refused(ValueError):
    pass


def layout(candidate: Path) -> dict:
    """{extension name: [its sources, relative to the candidate]}; Refused when the layout is wrong."""
    try:
        files = refcommon.candidate_files(candidate)
    except (OSError, ValueError) as e:
        raise Refused(str(e)) from e
    if "tetcand/__init__.py" not in files:
        raise Refused("no tetcand/__init__.py")
    extensions = {}
    for rel in files:
        parts, suffix = rel.split("/"), Path(rel).suffix
        if suffix in HEADERS and parts[0] != "csrc":
            raise Refused(f"a header outside csrc/: {rel}")
        if suffix == ".py" and parts[0] != "tetcand":
            raise Refused(f"Python outside tetcand/: {rel}")
        if suffix not in SOURCES:
            continue
        if parts[0] != "csrc" or len(parts) < 3:
            raise Refused(f"a source outside csrc/<name>/: {rel}")
        if not NAME.match(parts[1]):
            raise Refused(f"extension name {parts[1]!r} does not match {NAME.pattern}")
        extensions.setdefault(parts[1], []).append(rel)
    if len(extensions) > MAX_EXTENSIONS:
        raise Refused(f"{len(extensions)} extensions; at most {MAX_EXTENSIONS}")
    return {name: sorted(srcs) for name, srcs in sorted(extensions.items())}


def child_env(prefix: str, work: Path) -> dict:
    """The child's whole environment: the env's toolchain, and every cache, home and temporary
    directory under work, so no build reuses another's objects and nothing lands under $HOME."""
    env = {"PATH": f"{prefix}/bin:/usr/bin:/bin", "CUDA_HOME": prefix,
           "CUDA_INC_PATH": f"{prefix}/targets/x86_64-linux/include", "TORCH_CUDA_ARCH_LIST": ARCH_LIST,
           "MAX_JOBS": str(MAX_JOBS), "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"),
           "TORCH_EXTENSIONS_DIR": str(work / "cache" / "torch_extensions"),
           "CUDA_CACHE_PATH": str(work / "cache" / "cuda"), "TRITON_CACHE_DIR": str(work / "cache" / "triton"),
           "LANG": "C", "PYTHONDONTWRITEBYTECODE": "1"}
    if "CUDA_VISIBLE_DEVICES" in os.environ:  # passed through; the child is granted no card anyway
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    return env


def run_child(argv: list, env: dict, preexec, log: Path, limit: float) -> tuple:
    """(exit status, or None past the limit; seconds). The child and everything it starts run in a
    session of their own, killed together at the limit."""
    start = time.monotonic()
    with open(log, "xb") as f:
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                preexec_fn=preexec, start_new_session=True, cwd=env["TMPDIR"])
        try:
            status = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            status = None
    return status, time.monotonic() - start


def toolchain(prefix: str) -> dict:
    """The torch and nvcc the child builds with, found by the parent without importing torch."""
    out = {"python": sys.version.split()[0]}
    try:
        out["torch"] = metadata.version("torch")
    except metadata.PackageNotFoundError:
        out["torch"] = None
    try:
        text = subprocess.run([f"{prefix}/bin/nvcc", "--version"], capture_output=True, text=True, timeout=60).stdout
        out["nvcc"] = next((ln.strip() for ln in text.splitlines() if "release" in ln), None)
    except (OSError, subprocess.SubprocessError):
        out["nvcc"] = None
    return out


def module_file(out: Path, name: str) -> Path:
    return out / "work" / "ext" / name / f"{name}.so"


def tail(path: Path) -> str:
    try:
        return path.read_bytes()[-LOG_TAIL:].decode("utf-8", "replace")
    except OSError:
        return ""


def confinement(out: Path, prefix: str = sys.prefix, confine=landlock.confine):
    """The build child's preexec: it reads the env, this directory and the copy, writes in work."""
    # All of /proc: the compilers fork, and a fork's /proc/self is outside a child's own grant (landlock.py);
    # they run no candidate code, and have no card or network.
    return confine(read=[prefix, str(HERE), str((out / "src").resolve())], out=str((out / "work").resolve()),
                   proc="all")


def build(candidate: Path, out: Path, confine=landlock.confine, limit: float = TIME_LIMIT,
          python: str = sys.executable, prefix: str = sys.prefix) -> dict:
    report = {"check": "build", "format": FORMAT, "candidate": str(candidate), "out": str(out),
              "flags": {"cxx": CXX_FLAGS, "cuda": CUDA_FLAGS, "arch_list": ARCH_LIST}}

    def failed(reason: str) -> dict:
        return {**report, "reason": reason, "passed": False}

    if out.exists() or out.is_symlink():
        return failed(f"{out} exists: the build directory is made only by this check")
    try:
        before = refcommon.tree_hash(candidate)
        out.mkdir(parents=True)
        copied = refcommon.copy_candidate(candidate, out / "src")
    except (OSError, ValueError) as e:
        return failed(f"cannot copy the candidate: {e}")
    if copied != before:
        return failed("the candidate changed while it was copied")
    report["candidate_sha256"] = copied
    try:
        extensions = layout(out / "src")
    except Refused as e:
        return failed(f"layout: {e}")
    report["extensions"] = [{"name": n, "sources": s} for n, s in extensions.items()]
    work = out / "work"
    for d in ("ext", "home", "tmp", "cache/torch_extensions", "cache/cuda", "cache/triton"):
        (work / d).mkdir(parents=True)
    report["landlock_abi"] = None
    if extensions:
        report["toolchain"] = toolchain(prefix)
        try:
            preexec = confinement(out, prefix, confine)
        except landlock.Unavailable as e:
            return failed(f"the child confinement is unavailable: {e}")
        report["landlock_abi"] = landlock.abi()
        spec = {"src": str((out / "src").resolve()), "ext": str((work / "ext").resolve()), "extensions": extensions,
                "cxx_flags": CXX_FLAGS, "cuda_flags": CUDA_FLAGS}
        status, seconds = run_child([python, "-I", str(HERE / "buildchild.py"), json.dumps(spec)],
                                    child_env(prefix, work.resolve()), preexec, out / "build.log", limit)
        report["seconds"] = round(seconds, 3)
        report["log_tail"] = tail(out / "build.log")
        if status is None:
            return failed(f"timeout: the build ran past {limit:g} s")
        if status != 0:
            return failed(f"the build failed with exit status {status}")
        if refcommon.tree_hash(out / "src") != copied:
            return failed("the copy changed during the build")
        for ext in report["extensions"]:
            path = module_file(out, ext["name"])
            if path.is_symlink() or not path.is_file():
                return failed(f"no module {path.relative_to(out)} after the build")
            ext["module_sha256"] = refcommon.file_sha256(path)
    record = {k: report[k] for k in ("format", "candidate_sha256", "extensions", "flags", "landlock_abi")}
    record["toolchain"] = report.get("toolchain")
    (out / "build.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    report["build_sha256"] = refcommon.file_sha256(out / "build.json")
    return {**report, "passed": True}


def verify(out: Path, candidate: Path | None = None) -> dict:
    """{"src": the package's directory, "modules": the modules' directories}, after matching the copy
    (and the candidate, if given) and every module's sha256 to <out>/build.json; ValueError otherwise.
    The checks after this one call it before loading anything."""
    record = json.loads((out / "build.json").read_text())
    if record.get("format") != FORMAT:
        raise ValueError(f"{out}/build.json: format {record.get('format')!r}, want {FORMAT}")
    if refcommon.tree_hash(out / "src") != record["candidate_sha256"]:
        raise ValueError(f"{out}/src is not the copy the build made")
    if candidate is not None and refcommon.tree_hash(candidate) != record["candidate_sha256"]:
        raise ValueError(f"{candidate} is not the candidate {out} was built from")
    dirs = []
    for ext in record["extensions"]:
        path = module_file(out, ext["name"])
        if path.is_symlink() or not path.is_file() or refcommon.file_sha256(path) != ext["module_sha256"]:
            raise ValueError(f"{path} is not the module the build made")
        dirs.append(str(path.parent))
    return {"src": str(out / "src"), "modules": dirs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    refcommon.stderr_to_log(args.report)
    report = build(Path(args.candidate), Path(args.out))
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
