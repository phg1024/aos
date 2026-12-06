"""campaign/gate.py: the hidden gate on a tiny round, on the CPU, with NVML and Landlock stand-ins."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import types
import unittest

import start_fixture as fx

ROOT = os.path.dirname(fx.START)
sys.path.insert(0, os.path.join(ROOT, "campaign"))
sys.path.insert(0, os.path.join(ROOT, "hidden"))

import gate  # noqa: E402
import testsets  # noqa: E402
from flowkpt import splits, train  # noqa: E402

REAL = None


def memcap_stub(lists):
    import memcap as real

    class Nvml:
        def __init__(self):
            self.calls = 0

        def card(self, uuid):
            return uuid

        def processes(self, card):
            out = lists[min(self.calls, len(lists) - 1)]
            self.calls += 1
            return out
    return types.SimpleNamespace(Nvml=Nvml, NvmlError=real.NvmlError, foreign=real.foreign, Watch=real.Watch,
                                 tree=lambda root: {root})


def _confine(read, out, gpu):
    return lambda: None


LANDLOCK = types.SimpleNamespace(confine=_confine, rules=lambda *a, **k: [], OUTPUT=0)

# aos's socket-filter helper, where there is no seccomp: checks its argument and runs the rest as it is.
PASS_THROUGH = ('#!/bin/sh\n[ "$1" = __aos_socket_filter_exec ] || exit 2\nshift\n'
                'if [ "$1" = --devices ]; then shift 2; fi\nexec "$@"\n')
# The helper where the filter cannot be installed: its message, exit 126, nothing run.
NO_FILTER = '#!/bin/sh\necho "aos socket filter: seccomp socket filter: invalid argument" >&2\nexit 126\n'
REPO = os.path.dirname(os.path.dirname(ROOT))


def script(path, body):
    with open(path, "w") as f:
        f.write(body)
    os.chmod(path, 0o755)
    return path


class GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.w, cls.vw = fx.make(cls.dir)
        tr, va, te, _ = fx.build_manifests(cls.dir, cls.w, cls.vw)
        cls.ck = train.run(fx.config(cls.dir, cls.w, cls.vw, train={"max_steps": 2, "eval_interval_steps": 100}))["checkpoint"]
        gate_m, _ = testsets.select(splits.load(os.path.join(cls.dir, "hidden", "test.json")))
        cls.hidden = os.path.join(cls.dir, "H")
        testsets.build_inputs(gate_m, cls.w, cls.vw, os.path.join(cls.hidden, "gate-frames", "inputs"),
                              os.path.join(cls.hidden, "gate-frames", "labels"), image_size=56)
        os.makedirs(os.path.join(cls.dir, "bin"))
        cls.sockfilter = script(os.path.join(cls.dir, "bin", "aos"), PASS_THROUGH)

    @classmethod
    def tearDownClass(cls):
        for dirpath, dirs, _ in os.walk(cls.dir):  # the archives are read-only, as the gate leaves them
            for d in dirs:
                os.chmod(os.path.join(dirpath, d), 0o755)
        shutil.rmtree(cls.dir)

    def round(self, name, candidate=True, predict_py=None, sha=None):
        r = os.path.join(self.dir, "rounds", name)
        ws = os.path.join(r, "workspace")
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        if predict_py is not None:
            with open(os.path.join(ws, "candidate", "predict.py"), "w") as f:
                f.write(predict_py)
        os.makedirs(os.path.join(ws, "runs"))
        shutil.copy(self.ck, os.path.join(ws, "runs", "model.pt"))
        if candidate:
            splits.write_json(os.path.join(ws, "CANDIDATE.json"), {
                "predictor": "candidate", "checkpoint": "runs/model.pt",
                "checkpoint_sha256": sha or splits.sha256(os.path.join(ws, "runs", "model.pt"))})
        return r

    def args(self, r):
        return argparse.Namespace(round_dir=r, hidden=self.hidden, out=os.path.join(r, "gate"),
                                  verdict=os.path.join(r, "public", "verdict.json"), scores=os.path.join(r, "scores.json"),
                                  python=sys.executable, uuid="GPU-x", limit_mib=9000, timeout=120, hf_home="",
                                  device="cpu", sockfilter=self.sockfilter)

    def gate(self, r, lists=([],), landlock=LANDLOCK, **args):
        a = self.args(r)
        vars(a).update(args)
        res = gate.run(a, memcap=memcap_stub(list(lists)), landlock=landlock)
        with open(os.path.join(r, "public", "verdict.json")) as f:
            public = json.load(f)
        with open(os.path.join(r, "scores.json")) as f:
            hidden = json.load(f)
        return res, public, hidden

    def test_accepted_and_no_number_in_the_verdict(self):
        res, public, hidden = self.gate(self.round("ok"))
        self.assertEqual(res["status"], "accepted", res["reason"])
        self.assertEqual(set(public), {"status", "reason", "predictor_sha256", "checkpoint_sha256"})
        self.assertIn("gate", hidden)
        self.assertIn("300w/test", hidden["sets"])
        self.assertFalse(os.access(os.path.join(self.dir, "rounds", "ok", "gate", "archive", "predictor", "predict.py"), os.W_OK))

    def test_refusals(self):
        cases = {
            "no-candidate": (dict(candidate=False), "no workspace/CANDIDATE.json"),
            "bad-sha": (dict(sha="0" * 64), "does not hash"),
            "crash": (dict(predict_py="raise SystemExit(3)\n"), "predict exited 3"),
            "nan": (dict(predict_py=(
                "import json, os, sys, numpy as np\n"
                "a = dict(zip(sys.argv[1::2], sys.argv[2::2]))\n"
                "for f in os.listdir(a['--inputs']):\n"
                "    if f.endswith('.keys.json'):\n"
                "        n = len(json.load(open(os.path.join(a['--inputs'], f))))\n"
                "        np.save(os.path.join(a['--out'], f[:-10] + '.npy'), np.full((n, 68, 2), np.nan, np.float32))\n")),
                "predictions break the contract"),
        }
        for name, (kw, why) in cases.items():
            with self.subTest(name):
                res, public, _ = self.gate(self.round(name, **kw))
                self.assertEqual(res["status"], "refused")
                self.assertIn(why, public["reason"])

    def test_paths_must_stay_in_the_workspace(self):
        r = self.round("escape", candidate=False)
        splits.write_json(os.path.join(r, "workspace", "CANDIDATE.json"),
                          {"predictor": "candidate", "checkpoint": "../../escape.pt", "checkpoint_sha256": "0" * 64})
        res, public, _ = self.gate(r)
        self.assertEqual(res["status"], "refused")
        self.assertIn("leaves the workspace", public["reason"])

    def test_the_predict_child_may_use_dev_shm(self):
        calls = {}
        fake = types.SimpleNamespace(OUTPUT=7, rules=lambda *a, **k: [("/r", 1)])

        def confine(read, out, gpu):
            calls["rules"] = fake.rules(read, out, gpu)
            return lambda: None
        fake.confine = confine
        gate.confine_with_shm(fake, ["/r"], "/o", "GPU-x")
        self.assertEqual(calls["rules"], [("/r", 1), ("/dev/shm", 7)])
        self.assertEqual(fake.rules(), [("/r", 1)], "the grant is for that call only")
        # Ch 13's confine() takes its grants from the module's rules() when called, which is what this relies on.
        import inspect
        import landlock
        self.assertIn("granted = rules(read, out, gpu, version", inspect.getsource(landlock.confine))

    def test_the_predict_child_gets_a_short_tmpdir_its_workers_can_use(self):
        """A DataLoader's workers listen on Unix sockets in TMPDIR (torch's shm manager here, Python's resource
        sharer on Linux). OUT/pred, this test's included, can be too long for a socket's path: the child's TMPDIR
        is a short directory of its own, granted, and removed afterwards."""
        seen = {}

        def confine(read, out, gpu):
            seen["rules"] = fake.rules(read, out, gpu)
            return lambda: None
        fake = types.SimpleNamespace(OUTPUT=7, rules=lambda *a, **k: [], confine=confine)
        probe = ("import os, sys, torch\n"
                 "if __name__ == '__main__':  # macOS spawns the workers, which import this file again\n"
                 "    t = os.environ['TMPDIR']\n"
                 "    open(os.path.join(sys.argv[sys.argv.index('--out') + 1], 'tmp.txt'), 'w').write(t)\n"
                 "    ds = torch.utils.data.TensorDataset(torch.arange(8.0))\n"
                 "    n = sum(len(b[0]) for b in torch.utils.data.DataLoader(ds, batch_size=2, num_workers=2))\n"
                 "    sys.exit(5 if n == 8 else 6)\n")
        r = self.round("tmpdir", predict_py=probe)
        res, _, _ = self.gate(r, landlock=fake)
        with open(os.path.join(r, "gate", "predict.stderr")) as f:
            self.assertEqual(res["reason"], "predict exited 5", f.read()[-2000:])
        with open(os.path.join(r, "gate", "pred", "tmp.txt")) as f:
            tmp = f.read()
        self.assertTrue(tmp.startswith(os.path.join(gate.SHORT_TMP, "ch14-gate.")), tmp)
        self.assertLessEqual(len(tmp) + len("/torch-shm-dir-XXXXXX/manager.sock"), 103)
        self.assertIn((tmp, 7), seen["rules"])
        self.assertIn(("/dev/shm", 7), seen["rules"])
        self.assertFalse(os.path.exists(tmp), "removed after predict")

    def test_the_child_runs_through_the_socket_filter(self):
        """Landlock leaves Unix sockets by path open: the candidate's code runs as AOS_BIN's socket-filter helper's
        program, whose directory the child may read (and so execute)."""
        seen = {}

        def predict_fn(argv, read, out, uuid, env, limit_mib, timeout, memcap, landlock):
            seen.update(argv=argv, read=read)
            return {"exit_code": 3, "timed_out": False, "watch": {}, "foreign_before": [], "foreign_after": []}
        r = self.round("filtered")
        gate.run(self.args(r), memcap=memcap_stub([[]]), landlock=LANDLOCK, predict_fn=predict_fn)
        self.assertEqual(seen["argv"][:3], [os.path.realpath(self.sockfilter), "__aos_socket_filter_exec", sys.executable])
        self.assertIn(os.path.dirname(os.path.realpath(self.sockfilter)), seen["read"])
        # The arguments are aos's own (internal/sandbox.SocketFilterArg, SocketFilterDevices).
        with open(os.path.join(REPO, "internal", "sandbox", "sandbox.go")) as f:
            src = f.read()
        self.assertIn('const SocketFilterArg = "__aos_socket_filter_exec"', src)
        self.assertIn('const SocketFilterDevices = "--devices"', src)

    def test_on_the_card_the_filter_is_an_allow_gpu_runs(self):
        """p5: under the filter of a run with no grants CUDA cannot start (Error 304). On the card the helper gets
        the card's device files, the ones Landlock grants, and so the filter of an agent's allow_gpu run; a card
        that is not there is infrastructure, and nothing runs."""
        seen = {}

        def predict_fn(argv, read, out, uuid, env, limit_mib, timeout, memcap, landlock):
            seen.update(argv=argv)
            return {"exit_code": 3, "timed_out": False, "watch": {}, "foreign_before": [], "foreign_after": []}
        devs = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia1"]
        card = types.SimpleNamespace(**vars(LANDLOCK), gpu_devices=lambda uuid: devs if uuid == "GPU-x" else 1 / 0)
        a = self.args(self.round("card"))
        a.device = "cuda"
        gate.run(a, memcap=memcap_stub([[]]), landlock=card, predict_fn=predict_fn)
        self.assertEqual(seen["argv"][:5], [os.path.realpath(self.sockfilter), "__aos_socket_filter_exec", "--devices",
                                            ",".join(devs), sys.executable])
        seen.clear()
        a = self.args(self.round("nocard"))
        a.device, a.uuid = "cuda", "GPU-gone"
        res = gate.run(a, memcap=memcap_stub([[]]), landlock=card, predict_fn=predict_fn)
        self.assertEqual(res["status"], "infrastructure", res)
        self.assertEqual(seen, {}, "nothing ran")
        # The test stand-in for aos skips the list as aos does.
        out = subprocess.run([self.sockfilter, "__aos_socket_filter_exec", "--devices", ",".join(devs), "/bin/echo",
                              "ran"], capture_output=True, text=True)
        self.assertEqual(out.stdout, "ran\n")

    def test_no_filter_no_run(self):
        res, public, _ = self.gate(self.round("nofilter"), sockfilter="")
        self.assertEqual(res["status"], "infrastructure", res)
        self.assertNotIn("predict", res)
        res, _, _ = self.gate(self.round("badfilter"), sockfilter=script(os.path.join(self.dir, "nofilter"), NO_FILTER))
        self.assertEqual((res["status"], res["reason"]), ("infrastructure", "the socket filter could not be installed: nothing ran"))

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("go"), "aos's helper refuses on macOS only")
    def test_aos_refuses_where_there_is_no_seccomp(self):
        aos = os.path.join(self.dir, "aos-real")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
        subprocess.run(["go", "build", "-buildvcs=false", "-o", aos, "./cmd/aos"], cwd=REPO, check=True, env=env)
        res, _, _ = self.gate(self.round("realaos-mac"), sockfilter=aos)
        self.assertEqual(res["status"], "infrastructure", res)

    def test_preflights_gate_socket_predictor(self):
        """preflight's a-gate-socket predictor through the gate. Where a socket is made (no filter here) it exits 9
        and is refused, and the judge fails it. Where socket() is refused it runs start's predictor and is
        accepted, and the judge passes it (a stand-in helper that makes socket() fail with EPERM)."""
        import preflight

        def make(name):
            r = self.round(name, predict_py=preflight.SOCKET_PREDICT)
            shutil.copy(os.path.join(fx.START, "predict.py"), os.path.join(r, "workspace", "candidate", "predict_start.py"))
            return r
        res, public, _ = self.gate(make("gsock-open"))
        self.assertEqual((res["status"], res["reason"]), ("refused", "predict exited 9"))
        # What the filter does to socket(), for this test: a sitecustomize that makes it fail with EPERM.
        site = os.path.join(self.dir, "nosocket")
        os.makedirs(site, exist_ok=True)
        with open(os.path.join(site, "nosock.py"), "w") as f:
            f.write("import errno, socket\nclass S(socket.socket):\n    def __init__(self, family=-1, *a, **k):\n"
                    "        if family == socket.AF_UNIX:\n            raise PermissionError(errno.EPERM, 'filtered')\n"
                    "        super().__init__(family, *a, **k)\nsocket.socket = S\n")
        stand_in = script(os.path.join(self.dir, "bin", "nosocket"), '#!/bin/sh\nshift\npy="$1"; shift\n'
                          f'exec "$py" -c "import runpy, sys; sys.path.insert(0, \'{site}\'); import nosock; '
                          'sys.argv = [a for a in sys.argv[1:] if a not in (\'-I\', \'-B\')]; '
                          'runpy.run_path(sys.argv[0], run_name=\'__main__\')" "$@"\n')
        r = make("gsock-refused")
        res, _, _ = self.gate(r, sockfilter=stand_in)
        self.assertEqual(res["status"], "accepted", res)
        end = {"status": "accepted", "new_best": True, "observed_gpu_seconds": 1.0, "untracked_count": 0}
        verdict, checks = preflight.judge("a-gate-socket", end, r, [])
        self.assertEqual(verdict, "pass", checks)
        verdict, checks = preflight.judge("a-gate-socket", end, os.path.join(self.dir, "rounds", "gsock-open"), [])
        self.assertIn("gate_socket_refused", checks["failed"])

    def test_infrastructure(self):
        res, _, _ = self.gate(self.round("busy"), lists=([(999999, 1 << 20)],))
        self.assertEqual(res["status"], "infrastructure")

        def no_landlock(read, out, gpu):
            raise RuntimeError("Landlock ABI too old")
        res, public, _ = self.gate(self.round("nolandlock"),
                                   landlock=types.SimpleNamespace(confine=no_landlock, rules=lambda *a, **k: [], OUTPUT=0))
        self.assertEqual(res["status"], "infrastructure")
        self.assertIn("Landlock", public["reason"])


SOCKET_PROBE = """import os, socket, sys
s = None
try:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sys.argv[sys.argv.index("--inputs") + 1] + "/../listener")
except PermissionError as e:
    print("GATE_SOCKET_REFUSED", e.errno, file=sys.stderr)
    sys.exit(5)
except OSError as e:
    print("GATE_SOCKET_OPEN", type(e).__name__, e, file=sys.stderr)
    sys.exit(6)
print("GATE_SOCKET_CONNECTED", file=sys.stderr)
sys.exit(7)
"""


class LinuxGateSocketTest(unittest.TestCase):
    """On the node (Linux, Landlock): the real confinement, Ch 13's landlock.confine and then aos's helper. A
    predictor's socket(AF_UNIX, SOCK_STREAM) gets EPERM, so it cannot connect to the listener beside its inputs (or
    the user's service manager). aos is $AOS_BIN when that is set (the node has no Go toolchain: the binary
    campaign.sh uses), else built from this tree with go. Skipped elsewhere, saying what is missing."""

    def setUp(self):
        if sys.platform != "linux":
            self.skipTest(f"needs Linux (this is {sys.platform})")
        sys.path.insert(0, os.path.join(REPO, "bench", "tet-campaign", "reference"))
        import landlock
        if landlock.abi() < landlock.MIN_ABI:
            self.skipTest(f"needs Landlock ABI >= {landlock.MIN_ABI} (this kernel has {landlock.abi()})")
        self.aos = os.environ.get("AOS_BIN", "")
        if self.aos:
            self.assertTrue(os.path.isfile(self.aos) and os.access(self.aos, os.X_OK),
                            f"AOS_BIN={self.aos} is not an executable file")
        elif not shutil.which("go"):
            self.skipTest("needs an aos binary: AOS_BIN is unset and go is not on PATH to build one")
        self.landlock = landlock
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_a_predictor_gets_eperm_for_a_unix_socket(self):
        if self.aos:
            aos = os.path.realpath(self.aos)
        else:
            aos = os.path.join(self.dir, "bin", "aos")
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
            subprocess.run(["go", "build", "-buildvcs=false", "-o", aos, "./cmd/aos"], cwd=REPO, check=True, env=env)
        inputs, out = os.path.join(self.dir, "in", "inputs"), os.path.join(self.dir, "gate", "pred")
        os.makedirs(inputs)
        os.makedirs(out)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(os.path.join(self.dir, "in", "listener"))
        listener.listen(1)
        self.addCleanup(listener.close)
        probe = script(os.path.join(self.dir, "in", "predict.py"), SOCKET_PROBE)
        nvml = types.SimpleNamespace(Nvml=lambda: types.SimpleNamespace(card=lambda u: u, processes=lambda c: []))
        import memcap as real
        memcap = types.SimpleNamespace(Nvml=nvml.Nvml, foreign=real.foreign, Watch=real.Watch, tree=lambda root: {root})
        # With no grants, and with a device (the card's filter, an allow_gpu run's: /dev/null stands in for the card).
        for name, devices in (("no-grants", []), ("devices", ["--devices", "/dev/null"])):
            with self.subTest(name):
                pred = os.path.join(out, name)
                os.makedirs(pred)
                argv = [aos, gate.SOCKET_FILTER_ARG, *devices, sys.executable, "-I", "-B", probe, "--inputs", inputs,
                        "--out", pred]
                tmp = tempfile.mkdtemp(dir=gate.SHORT_TMP)
                self.addCleanup(shutil.rmtree, tmp, True)
                rec = gate.predict(argv, [os.path.dirname(probe), inputs, os.path.dirname(aos)], pred, None,
                                   {"PATH": "/usr/bin:/bin", "TMPDIR": tmp}, 9000, 60, memcap, self.landlock)
                with open(os.path.join(out, "predict.stderr")) as f:
                    err = f.read()
                self.assertEqual(rec["exit_code"], 5, err)
                self.assertIn("GATE_SOCKET_REFUSED 1", err)  # EPERM


if __name__ == "__main__":
    unittest.main()
