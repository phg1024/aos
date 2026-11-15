"""Tests for reference/build.py and buildchild.py, the confined build.

The layout, the copy, the record, verify(), the child's environment, the time limit and the refusals
run anywhere, with a stub child (a script in place of the Python that runs buildchild.py) and a stub
confinement. buildchild.py's calls into cpp_extension run against a stub module.

The node cases need Linux with Landlock ABI 4 or later and the tet env (torch, ninja, nvcc in
sys.prefix/bin): a real build of two extensions, one C++ and one CUDA (no card needed), and what the
build child cannot do: read outside its grants (a sibling directory, $HOME, the real
<AOS_CH13_SCRATCH>/hidden), write beside its build, read other processes' environ or root through
/proc, read /dev/shm, or connect over TCP.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_build.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

import build  # noqa: E402
import buildchild  # noqa: E402
import landlock  # noqa: E402

INIT = "def prepare(vertices, tets, neighbors=None, device=None):\n    return None\n"
CPP = textwrap.dedent("""\
    #include <torch/extension.h>
    #include "common.cuh"
    torch::Tensor add_one(torch::Tensor x) { return x + ONE; }
    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("add_one", &add_one); }
    """)
CU = textwrap.dedent("""\
    #include <torch/extension.h>
    #include "common.cuh"
    __global__ void fill(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = ONE; }
    void launch(torch::Tensor x) { fill<<<(x.numel() + 255) / 256, 256>>>(x.data_ptr<float>(), x.numel()); }
    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("launch", &launch); }
    """)


def write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def writable(root: Path) -> None:
    """Undoes copy_candidate's read-only modes, so a test can change the copy or remove it."""
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for n in filenames:
            if not os.path.islink(os.path.join(dirpath, n)):
                os.chmod(os.path.join(dirpath, n), 0o644)


def no_confinement(calls: list):
    def confine(read, out, gpu=None, proc="self"):
        calls.append({"read": read, "out": out, "gpu": gpu})
        return None
    return confine


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        writable(self.base)
        self.tmp.cleanup()


class LayoutTest(Tmp):
    def test_a_full_layout(self):
        root = write(self.base / "c", {"tetcand/__init__.py": INIT, "tetcand/util.py": "", "README.md": "notes",
                                       "csrc/common.cuh": "", "csrc/tetcand_a/x.cpp": "", "csrc/tetcand_a/k/y.cu": "",
                                       "csrc/tetcand_b/z.cc": "", "csrc/tetcand_b/z.h": ""})
        self.assertEqual(build.layout(root), {"tetcand_a": ["csrc/tetcand_a/k/y.cu", "csrc/tetcand_a/x.cpp"],
                                              "tetcand_b": ["csrc/tetcand_b/z.cc"]})
        self.assertEqual(build.layout(write(self.base / "py", {"tetcand/__init__.py": INIT})), {})

    def test_refusals(self):
        cases = {
            "no tetcand/__init__.py": {"tetcand/util.py": ""},
            "a source outside csrc/<name>/": {"tetcand/k.cpp": ""},
            "a source outside csrc/<name>/ ": {"csrc/k.cu": ""},
            "does not match": {"csrc/torch/k.cu": ""},
            "does not match ": {"csrc/tetcand_A/k.cu": ""},
            "a header outside csrc/": {"tetcand/k.h": ""},
            "Python outside tetcand/": {"tetloop.py": ""},
            "at most 4": {f"csrc/tetcand_{i}/k.cu": "" for i in range(5)},
        }
        for i, (want, files) in enumerate(cases.items()):
            with self.subTest(want=want):
                files = {"tetcand/__init__.py": INIT, **files} if "no tetcand" not in want else files
                with self.assertRaisesRegex(build.Refused, want.strip()):
                    build.layout(write(self.base / f"c{i}", files))
        root = write(self.base / "link", {"tetcand/__init__.py": INIT})
        os.symlink("/etc/hostname", root / "tetcand" / "x.cpp")
        with self.assertRaisesRegex(build.Refused, "symbolic link"):
            build.layout(root)


class BuildTest(Tmp):
    def stub(self, body: str) -> str:
        """A stand-in for the Python that runs buildchild.py: argv is [-I, buildchild.py, SPEC]."""
        path = self.base / "stub.py"
        path.write_text(f"#!{sys.executable}\nimport json, os, sys, time\nfrom pathlib import Path\n"
                        f"spec = json.loads(sys.argv[3])\n" + textwrap.dedent(body))
        path.chmod(0o755)
        return str(path)

    MAKE = """
        for name in spec["extensions"]:
            d = Path(spec["ext"]) / name
            d.mkdir()
            (d / (name + ".so")).write_bytes(name.encode())
        print("made")
        """

    def candidate(self, name="c", ext=True) -> Path:
        files = {"tetcand/__init__.py": INIT}
        if ext:
            files.update({"csrc/common.cuh": "#define ONE 1\n", "csrc/tetcand_cpu/add.cpp": CPP,
                          "csrc/tetcand_gpu/fill.cu": CU})
        return write(self.base / name, files)

    def run_build(self, candidate, out=None, body=MAKE, limit=60.0, confine=None):
        self.calls = []
        out = out or self.base / "out"
        return build.build(candidate, out, confine=confine or no_confinement(self.calls), limit=limit,
                           python=self.stub(body)), out

    def test_a_pure_python_candidate_builds_without_a_child(self):
        report, out = self.run_build(self.candidate(ext=False), body="raise SystemExit(9)\n")
        self.assertTrue(report["passed"], report)
        self.assertEqual((report["extensions"], self.calls), ([], []))
        record = json.loads((out / "build.json").read_text())
        self.assertEqual(record["candidate_sha256"], report["candidate_sha256"])
        self.assertEqual(build.verify(out, self.base / "c"), {"src": str(out / "src"), "modules": []})

    def test_the_build_is_of_a_read_only_copy_and_recorded(self):
        cand = self.candidate()
        report, out = self.run_build(cand)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["candidate_sha256"], build.refcommon.tree_hash(cand))
        self.assertEqual(build.refcommon.tree_hash(out / "src"), report["candidate_sha256"])
        self.assertFalse(os.stat(out / "src" / "tetcand" / "__init__.py").st_mode & stat.S_IWUSR)
        # The child reads the env, the reference and the copy, never the candidate; it writes in work.
        (call,) = self.calls
        self.assertEqual(call["read"], [sys.prefix, str(build.HERE), str((out / "src").resolve())])
        self.assertEqual((call["out"], call["gpu"]), (str((out / "work").resolve()), None))
        self.assertNotIn(str(cand.resolve()), call["read"])
        record = json.loads((out / "build.json").read_text())
        self.assertEqual([(e["name"], e["sources"]) for e in record["extensions"]],
                         [("tetcand_cpu", ["csrc/tetcand_cpu/add.cpp"]), ("tetcand_gpu", ["csrc/tetcand_gpu/fill.cu"])])
        self.assertEqual(record["flags"], {"cxx": build.CXX_FLAGS, "cuda": build.CUDA_FLAGS, "arch_list": "7.5"})
        self.assertIn("landlock_abi", record)
        self.assertIn("made", report["log_tail"])
        mods = build.verify(out, cand)["modules"]
        self.assertEqual(mods, [str(out / "work/ext/tetcand_cpu"), str(out / "work/ext/tetcand_gpu")])

    def test_verify_refuses_a_changed_build(self):
        cand = self.candidate()
        _, out = self.run_build(cand)
        (out / "work/ext/tetcand_cpu/tetcand_cpu.so").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "not the module"):
            build.verify(out)
        (out / "work/ext/tetcand_cpu/tetcand_cpu.so").write_bytes(b"tetcand_cpu")
        build.verify(out, cand)
        (cand / "tetcand" / "extra.py").write_text("")
        with self.assertRaisesRegex(ValueError, "not the candidate"):
            build.verify(out, cand)
        writable(out / "src")
        (out / "src" / "tetcand" / "__init__.py").write_text("x = 1\n")
        with self.assertRaisesRegex(ValueError, "not the copy"):
            build.verify(out)

    def test_the_childs_environment_is_cleared_and_under_work(self):
        report, out = self.run_build(self.candidate(), body=self.MAKE + """
        (Path(spec["ext"]).parent / "env.json").write_text(json.dumps(dict(os.environ)))
        print(os.getcwd())
        """)
        self.assertTrue(report["passed"], report)
        env = json.loads((out / "work" / "env.json").read_text())
        work = str((out / "work").resolve())
        self.assertEqual({k: v for k, v in env.items() if k not in ("PWD", "SHLVL", "_", "__CF_USER_TEXT_ENCODING", "LC_CTYPE")},
                         build.child_env(sys.prefix, Path(work)))
        for k in ("HOME", "TMPDIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR"):
            self.assertTrue(env[k].startswith(work + "/"), k)
        self.assertEqual((env["TORCH_CUDA_ARCH_LIST"], env["MAX_JOBS"]), ("7.5", "3"))
        self.assertTrue(env["PATH"].startswith(sys.prefix + "/bin:"))
        # LC_CTYPE is Python's own C-locale coercion (PEP 538), not inherited.
        self.assertFalse(any(k in env for k in ("ANTHROPIC_API_KEY", "AOS_LLM_API_KEY", "OPENAI_API_KEY")))

    def test_failures(self):
        report, _ = self.run_build(self.candidate(), body="print('nvcc: error'); raise SystemExit(3)\n")
        self.assertEqual((report["passed"], report["reason"]), (False, "the build failed with exit status 3"))
        self.assertIn("nvcc: error", report["log_tail"])
        report, _ = self.run_build(self.candidate("c2"), out=self.base / "o2", body="print('nothing')\n")
        self.assertFalse(report["passed"])
        self.assertIn("no module work/ext/tetcand_cpu/tetcand_cpu.so", report["reason"])

    def test_the_time_limit_kills_the_whole_session(self):
        marker = self.base / "grandchild.pid"
        report, _ = self.run_build(self.candidate(), limit=1.0, body=f"""
        import subprocess
        p = subprocess.Popen(["sleep", "60"])
        Path({str(marker)!r}).write_text(str(p.pid))
        time.sleep(60)
        """)
        self.assertEqual((report["passed"], report["reason"]), (False, "timeout: the build ran past 1 s"))
        self.assertLess(report["seconds"], 30)
        pid = int(marker.read_text())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            if subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.startswith("Z"):
                break  # killed, not yet reaped by its new parent
            time.sleep(0.1)
        else:
            self.fail("the grandchild survived the time limit")

    def test_a_copy_changed_during_the_build_is_refused(self):
        report, _ = self.run_build(self.candidate(), body=self.MAKE + """
        src = Path(spec["src"])
        os.chmod(src / "tetcand", 0o755)
        (src / "tetcand" / "planted.py").write_text("")
        """)
        self.assertEqual((report["passed"], report["reason"]), (False, "the copy changed during the build"))

    def test_a_candidate_that_changes_while_it_is_copied_is_refused(self):
        with mock.patch.object(build.refcommon, "copy_candidate", return_value="0" * 64):
            report, _ = self.run_build(self.candidate())
        self.assertEqual((report["passed"], report["reason"]), (False, "the candidate changed while it was copied"))

    def test_refusals_before_any_child(self):
        out = self.base / "made"
        out.mkdir()
        report, _ = self.run_build(self.candidate(), out=out)
        self.assertIn("exists", report["reason"])

        def unavailable(read, out, gpu=None, proc="self"):
            raise landlock.Unavailable("Landlock ABI 3; the child confinement needs 4 or later")
        report, _ = self.run_build(self.candidate("c3"), out=self.base / "o3", confine=unavailable,
                                   body="raise SystemExit('ran')\n")
        self.assertEqual(report["passed"], False)
        self.assertIn("unavailable: Landlock ABI 3", report["reason"])
        self.assertFalse((self.base / "o3" / "build.log").exists())
        report, _ = self.run_build(write(self.base / "bad", {"tetcand/__init__.py": INIT, "x.cpp": ""}),
                                   out=self.base / "o4")
        self.assertIn("layout: a source outside", report["reason"])

    def test_the_arch_list_is_the_envs(self):
        versions = (CAMPAIGN / "phase0" / "env" / "versions.env").read_text()
        self.assertIn(f"TORCH_CUDA_ARCH_LIST={build.ARCH_LIST}\n", versions)
        self.assertNotIn("--use_fast_math", build.CUDA_FLAGS)

    @unittest.skipIf(landlock.abi() >= landlock.MIN_ABI, "on a kernel with Landlock the CLI would build")
    def test_the_cli_fails_closed_without_landlock(self):
        cand = self.candidate()
        out, rep = self.base / "cli", self.base / "build-report.json"
        r = subprocess.run([sys.executable, "-I", str(CAMPAIGN / "reference" / "build.py"), "--candidate", str(cand),
                            "--out", str(out), "--report", str(rep)], capture_output=True, text=True, timeout=120)
        self.assertEqual((r.returncode, r.stderr), (1, ""))
        report = json.loads(r.stdout)
        self.assertEqual(rep.read_text(), r.stdout)
        self.assertIn("the child confinement is unavailable", report["reason"])


class ChildTest(Tmp):
    def test_each_extension_is_built_with_the_fixed_flags(self):
        calls = []
        fake = types.ModuleType("torch.utils.cpp_extension")
        fake.load = lambda **kw: calls.append(kw)
        torch, utils = types.ModuleType("torch"), types.ModuleType("torch.utils")
        torch.utils, utils.cpp_extension = utils, fake
        ext = self.base / "ext"
        ext.mkdir()
        spec = {"src": "/s", "ext": str(ext), "extensions": {"tetcand_b": ["csrc/tetcand_b/k.cu", "csrc/tetcand_b/h.cpp"],
                                                             "tetcand_a": ["csrc/tetcand_a/x.cpp"]},
                "cxx_flags": build.CXX_FLAGS, "cuda_flags": build.CUDA_FLAGS}
        with mock.patch.dict(sys.modules, {"torch": torch, "torch.utils": utils, "torch.utils.cpp_extension": fake}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(buildchild.main([json.dumps(spec)]), 0)
        self.assertEqual([c["name"] for c in calls], ["tetcand_a", "tetcand_b"])
        a, b = calls
        self.assertEqual((a["sources"], a["with_cuda"], b["with_cuda"]), (["/s/csrc/tetcand_a/x.cpp"], False, True))
        self.assertEqual((b["extra_cflags"], b["extra_cuda_cflags"], b["extra_include_paths"]),
                         (build.CXX_FLAGS, build.CUDA_FLAGS, ["/s/csrc"]))
        self.assertEqual(b["build_directory"], str(ext / "tetcand_b"))


NODE = (landlock.abi() >= landlock.MIN_ABI and importlib.util.find_spec("torch") is not None
        and os.access(os.path.join(sys.prefix, "bin", "nvcc"), os.X_OK))


@unittest.skipUnless(NODE, "needs Linux with Landlock ABI 4+ and the tet env (torch, nvcc)")
class NodeTest(Tmp):
    def candidate(self, name: str, include: str = "") -> Path:
        common = (f'#include "{include}"\n' if include else "") + "#define ONE 1\n"
        return write(self.base / name, {"tetcand/__init__.py": INIT, "csrc/common.cuh": common,
                                        "csrc/tetcand_cpu/add.cpp": CPP, "csrc/tetcand_gpu/fill.cu": CU})

    def test_a_real_build_of_cpp_and_cuda(self):
        cand = self.candidate("c")
        out = self.base / "out"
        report = build.build(cand, out)
        self.assertTrue(report["passed"], report.get("log_tail"))
        self.assertGreaterEqual(report["landlock_abi"], 4)
        found = build.verify(out, cand)
        code = "import torch, tetcand_cpu; print(int(tetcand_cpu.add_one(torch.zeros(3)).sum()))"
        r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path[:0] = {found['modules']!r}; {code}"],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.stdout.strip(), "3", r.stderr)

    def refused_include(self, target: Path, name: str):
        report = build.build(self.candidate(name, str(target)), self.base / f"out-{name}")
        self.assertFalse(report["passed"])
        self.assertIn("Permission denied", report["log_tail"])

    def test_reads_outside_the_grants_fail(self):
        sibling = write(self.base / "hidden-standin", {"secret.h": "#define ONE 1\n"})
        self.refused_include(sibling / "secret.h", "sibling")
        home = Path(tempfile.mkdtemp(dir=Path.home(), prefix=".aos-build-test-"))
        try:
            write(home, {"secret.h": "#define ONE 1\n"})
            self.refused_include(home / "secret.h", "home")
        finally:
            shutil.rmtree(home)

    @unittest.skipUnless(os.environ.get("AOS_CH13_SCRATCH"), "needs AOS_CH13_SCRATCH with hidden/ staged")
    def test_the_real_hidden_directory_is_not_readable(self):
        hidden = Path(os.environ["AOS_CH13_SCRATCH"]) / "hidden"
        target = next((Path(d, f) for d, _, fs in os.walk(hidden) for f in fs), None)
        if target is None:
            self.skipTest(f"nothing staged in {hidden}")
        self.refused_include(target, "hidden")

    def probe(self, out: Path, code: str) -> str:
        r = subprocess.run([sys.executable, "-I", "-c", textwrap.dedent(code)], preexec_fn=build.confinement(out),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip()

    def try_open(self, path, mode="r") -> str:
        return f"""
            try:
                open({str(path)!r}, {mode!r}).close(); print("allowed")
            except PermissionError:
                print("refused")"""

    def trivial_build(self) -> Path:
        """A build without extensions: no child, but the same src and work for confinement()."""
        out = self.base / "out"
        self.assertTrue(build.build(write(self.base / "py", {"tetcand/__init__.py": INIT}), out)["passed"])
        return out

    def test_what_the_build_child_cannot_do(self):
        out = self.trivial_build()
        sibling = write(self.base / "sibling", {"secret.txt": "x"})
        me = os.getpid()
        self.assertEqual(self.probe(out, self.try_open(out / "work" / "ok.txt", "w")), "allowed")
        for path in (out / "beside.txt", self.base / "beside.txt", out / "src" / "tetcand" / "planted.py"):
            with self.subTest(write=str(path)):
                self.assertEqual(self.probe(out, self.try_open(path, "w")), "refused")
        outside = subprocess.Popen(["sleep", "60"])
        try:
            for path in (f"/proc/{me}/environ", "/proc/1/environ", f"/proc/{outside.pid}/environ",
                         f"/proc/{me}/root{sibling}/secret.txt", f"/proc/{me}/cwd/{os.path.basename(__file__)}"):
                with self.subTest(read=path):
                    self.assertEqual(self.probe(out, self.try_open(path)), "refused")
        finally:
            outside.kill()
            outside.wait()
        # cmdline stays readable: the preflight's secret scan covers it.
        self.assertEqual(self.probe(out, self.try_open(f"/proc/{me}/cmdline")), "allowed")

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "no /dev/shm")
    def test_dev_shm_is_not_readable(self):
        out = self.trivial_build()
        fd, path = tempfile.mkstemp(dir="/dev/shm", prefix="aos-build-test-")
        os.close(fd)
        try:
            self.assertEqual(self.probe(out, self.try_open(path)), "refused")
        finally:
            os.remove(path)

    def test_no_tcp_even_to_localhost(self):
        out = self.trivial_build()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(1.0)
            port = listener.getsockname()[1]
            self.assertEqual(self.probe(out, f"""
                import socket
                s = socket.socket()
                try:
                    s.connect(("127.0.0.1", {port})); print("connected")
                except PermissionError:
                    print("refused")"""), "refused")
            with self.assertRaises(socket.timeout):
                listener.accept()


if __name__ == "__main__":
    unittest.main()
