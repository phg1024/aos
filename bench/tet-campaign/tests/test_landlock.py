"""Tests for reference/landlock.py, the child confinement. Standard library only.

The rule tests run anywhere. The child tests need Linux with Landlock ABI 4
(landlock.MIN_ABI) or later and are skipped elsewhere; they run in the Linux container too:

    python3 -m unittest discover -s bench/tet-campaign/tests -p test_landlock.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import landlock  # noqa: E402

UUID = "GPU-11111111-2222-3333-4444-555555555555"


def fake_cards(root: Path) -> str:
    for bus, uuid, minor in (("0000:01:00.0", "GPU-other", "0"), ("0000:02:00.0", UUID, "1")):
        (root / bus).mkdir(parents=True)
        (root / bus / "information").write_text(f"Model: Test\nGPU UUID: \t {uuid}\nDevice Minor: \t {minor}\n")
    return str(root)


class RuleTest(unittest.TestCase):
    def test_the_card_is_found_by_uuid(self):
        with tempfile.TemporaryDirectory() as d:
            root = fake_cards(Path(d))
            self.assertEqual(landlock.gpu_devices(UUID, root), ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia1"])
            with self.assertRaisesRegex(landlock.Unavailable, "no NVIDIA card"):
                landlock.gpu_devices("GPU-absent", root)

    def test_rules_without_a_card(self):
        granted = dict(landlock.rules(["/env", "/cand"], "/out"))
        self.assertEqual(granted["/env"], landlock.READ)
        self.assertEqual(granted["/out"], landlock.OUTPUT)
        self.assertFalse(granted["/out"] & landlock.EXECUTE)
        self.assertEqual(granted["/dev/null"] & landlock.WRITE_FILE, landlock.WRITE_FILE)
        # Only the named devices: /dev itself, and so /dev/shm, is not granted.
        self.assertNotIn("/dev", granted)
        self.assertFalse(any(p.startswith("/dev/shm") for p in granted))
        self.assertFalse(any(p.startswith("/dev/nvidia") for p in granted))
        # Of /proc only PROC_READ, read-only without a card: never /proc itself, so no pid is listed and no
        # other process's directory is reached (preflight A, 2026-11-14: a Ray token on another's cmdline).
        procs = {p: a for p, a in landlock.rules([], "/out") if p.startswith("/proc")}
        self.assertEqual(sorted(procs), sorted(landlock.PROC_READ))
        self.assertNotIn("/proc", procs)
        self.assertTrue(all(a == landlock.READ for a in procs.values()))
        self.assertEqual(landlock.PROC_READ[0], "/proc/self")
        # proc="all" (build's compilers) is all of /proc, and nothing else is a value.
        self.assertIn(("/proc", landlock.READ), landlock.rules([], "/out", proc="all"))
        self.assertFalse(any(p.startswith("/proc/") for p, _ in landlock.rules([], "/out", proc="all")))
        with self.assertRaises(ValueError):
            landlock.rules([], "/out", proc="some")

    def test_rules_with_a_card(self):
        with tempfile.TemporaryDirectory() as d:
            root = fake_cards(Path(d))
            granted = landlock.rules([], "/out", UUID, version=6, info_root=root)
            devices = {p: a for p, a in granted if p.startswith("/dev/nvidia")}
            self.assertEqual(sorted(devices), ["/dev/nvidia-uvm", "/dev/nvidia1", "/dev/nvidiactl"])
            self.assertTrue(all(a == landlock.DEVICE for a in devices.values()))
            # Writing in /proc (CUDA names its threads) is the child's own /proc/self, not /proc.
            self.assertIn(("/proc/self", landlock.READ | landlock.WRITE_FILE | landlock.TRUNCATE), granted)
            self.assertFalse(any(p == "/proc" for p, _ in granted))
            with self.assertRaisesRegex(landlock.Unavailable, "needs 5"):
                landlock.rules([], "/out", UUID, version=4, info_root=root)

    def test_the_interpreter_is_always_granted(self):
        # The env's python lives in scratch, outside SYSTEM_READ: without this no child could exec it.
        granted = dict(landlock.rules([], "/out"))
        self.assertEqual(granted[sys.prefix], landlock.READ)
        self.assertTrue(granted[sys.prefix] & landlock.EXECUTE)

    def test_no_grant_reaches_mnt(self):
        with tempfile.TemporaryDirectory() as d:
            link = Path(d) / "data"
            os.symlink("/mnt/disk1/strata", link)
            for read, out in ((["/mnt"], "/out"), (["/mnt/disk1/x"], "/out"), (["/"], "/out"), ([str(link)], "/out"),
                              ([], "/mnt/out"), ([], "/")):
                with self.subTest(read=read, out=out):
                    with self.assertRaisesRegex(landlock.Unavailable, "reaches /mnt"):
                        landlock.rules(read, out)
            landlock.rules(["/mnt2", "/home/mnt"], "/out")  # names that only look alike

    def test_the_builds_grants_stay_clear_of_mnt(self):
        import build
        seen = []
        with tempfile.TemporaryDirectory() as d:
            root = fake_cards(Path(d) / "cards")
            build.confinement(Path(d) / "b", confine=lambda read, out, gpu=None, proc="self": seen.append((read, out, proc)))
            (read, out, proc), = seen
            self.assertEqual(proc, "all")  # the compilers fork: their own /proc/self is outside a child's grant
            for gpu in (None, UUID):
                granted = landlock.rules(read, out, gpu, version=6, info_root=root)
                for path, _ in granted:
                    for p in (os.path.normpath(path), os.path.realpath(path)):
                        self.assertFalse(p == "/" or p == "/mnt" or p.startswith("/mnt/"), path)

    def test_confine_refuses_a_kernel_without_the_network_rule(self):
        with mock.patch.object(landlock, "abi", return_value=3), tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(landlock.Unavailable, "needs 4 or later"):
                landlock.confine([], d)

    def test_ruleset_attr_grows_with_the_abi(self):
        self.assertEqual(len(landlock.ruleset_attr(3)), 8)
        self.assertEqual(len(landlock.ruleset_attr(4)), 16)
        self.assertEqual(len(landlock.ruleset_attr(6)), 24)
        self.assertTrue(landlock.handled_access(5) & landlock.IOCTL_DEV)
        self.assertFalse(landlock.handled_access(4) & landlock.IOCTL_DEV)


@unittest.skipUnless(landlock.abi() >= landlock.MIN_ABI, "needs Linux with Landlock ABI 4 or later")
class ChildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.readable, self.secret, self.out = base / "readable", base / "secret", base / "out"
        for d in (self.readable, self.secret, self.out):
            d.mkdir()
        (self.readable / "in.txt").write_text("visible")
        (self.secret / "test.png").write_text("hidden")
        self.base = base

    def tearDown(self):
        self.tmp.cleanup()

    def child(self, code: str) -> subprocess.CompletedProcess:
        preexec = landlock.confine([self.readable], self.out)
        return subprocess.run([sys.executable, "-I", "-c", textwrap.dedent(code)], preexec_fn=preexec,
                              capture_output=True, text=True, timeout=60)

    def assertChild(self, code: str, want: str):
        r = self.child(code)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, want), r.stderr)

    def test_reads_what_is_named_and_nothing_else(self):
        self.assertChild(f"print(open({str(self.readable / 'in.txt')!r}).read())", "visible")
        self.assertChild(f"""
            try:
                open({str(self.secret / 'test.png')!r}).read(); print("read")
            except PermissionError:
                print("refused")""", "refused")

    def test_makes_renames_and_removes_inside_its_output_only(self):
        out = str(self.out)
        self.assertChild(f"""
            import os
            os.makedirs({out!r} + "/ckpt/a")
            with open({out!r} + "/ckpt/a/m.tmp", "w") as f:
                f.write("x")
            os.replace({out!r} + "/ckpt/a/m.tmp", {out!r} + "/ckpt/a/m.npz")
            os.remove({out!r} + "/ckpt/a/m.npz"); os.rmdir({out!r} + "/ckpt/a")
            print("ok")""", "ok")
        for target in (self.readable / "new.txt", self.readable / "in.txt", self.base / "beside.txt"):
            self.assertChild(f"""
                try:
                    open({str(target)!r}, "a").write("x"); print("wrote")
                except PermissionError:
                    print("refused")""", "refused")

    def test_no_tcp(self):
        self.assertChild("""
            import socket
            s = socket.socket()
            try:
                s.connect(("127.0.0.1", 9)); print("connected")
            except PermissionError:
                print("refused")
            except OSError as e:
                print("reached", e.errno)""", "refused")

    @unittest.skipUnless(landlock.abi() >= 6, "signal scoping is from ABI 6")
    def test_cannot_signal_the_parent(self):
        self.assertChild(f"""
            import os
            try:
                os.kill({os.getpid()}, 0); print("signalled")
            except PermissionError:
                print("refused")""", "refused")

    def test_proc_is_its_own_only(self):
        self.assertChild("""
            import os
            own = open("/proc/self/cmdline", "rb").read() != b"" and open("/proc/self/status").read() != ""
            print("own" if own else "no own")""", "own")
        self.assertChild(f"""
            refused = 0
            for path in ("/proc/1/cmdline", "/proc/{os.getpid()}/cmdline", "/proc/{os.getpid()}/environ"):
                try:
                    open(path, "rb").read()
                except PermissionError:
                    refused += 1
            try:
                import os; os.listdir("/proc")
            except PermissionError:
                refused += 1
            print(refused)""", "4")
        self.assertChild('print(len(open("/proc/cpuinfo").read()) > 0)', "True")

    def test_a_missing_output_directory_is_refused(self):
        with self.assertRaisesRegex(landlock.Unavailable, "must exist"):
            landlock.confine([], self.base / "absent")


if __name__ == "__main__":
    unittest.main()
