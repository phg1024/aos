"""renderchild's pool cap and memory log, and rendermem.py, the diagnosis of a reference render memcap refuses."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fitrun  # noqa: E402
import guardcal  # noqa: E402
import poses  # noqa: E402
import renderchild  # noqa: E402
import renderqual  # noqa: E402
import rendermem  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class FakeCuda:
    def __init__(self, total_mib: float):
        self.total, self.set = total_mib * renderchild.MIB, []

    def get_device_properties(self, dev):
        return type("Props", (), {"total_memory": self.total})()

    @staticmethod
    def current_device():
        return 0

    def set_per_process_memory_fraction(self, fraction, dev):
        if not isinstance(dev, int):  # torch's own rule: an index, not a torch.device without one
            raise ValueError(f"Expected a torch.device with a specified index or an integer, but got:{dev}")
        self.set.append((fraction, dev))


class FakeTorch:
    def __init__(self, total_mib: float):
        self.cuda = FakeCuda(total_mib)

    @staticmethod
    def device(d):
        import types
        kind, _, index = str(d).partition(":")
        return types.SimpleNamespace(type=kind, index=int(index) if index else None)


class PoolTest(unittest.TestCase):
    def test_the_cap(self):
        # The pool is the card's guard less the context, as card_start2 keeps its own.
        self.assertEqual(renderchild.POOL_MIB, fitrun.LIMIT_MIB - renderchild.CONTEXT_MIB)
        self.assertEqual((renderchild.POOL_MIB, renderchild.CONTEXT_MIB), (7000, 1000))
        torch = FakeTorch(11264.0)  # the campaign GPU's 11 GiB
        self.assertAlmostEqual(renderchild.cap_pool(torch, "cuda", renderchild.POOL_MIB), 7000 / 11264)
        self.assertEqual(torch.cuda.set, [(7000 / 11264, 0)])
        torch = FakeTorch(11264.0)
        renderchild.cap_pool(torch, "cuda:1", 7000)
        self.assertEqual(torch.cuda.set, [(7000 / 11264, 1)])
        for device, pool in (("cpu", 7000), ("cuda", 0), ("cuda", None)):  # off the card, or no cap asked
            torch = FakeTorch(11264.0)
            self.assertIsNone(renderchild.cap_pool(torch, device, pool))
            self.assertEqual(torch.cuda.set, [])
        torch = FakeTorch(4000.0)
        self.assertEqual(renderchild.cap_pool(torch, "cuda:0", 7000), 1.0)  # never above the whole card
        self.assertEqual(renderchild.memory(None, "cpu"), dict.fromkeys(
            ("allocated", "reserved", "peak_allocated", "peak_reserved", "used")))


CUDA_PATCHES = """
import sys, torch
from unittest import mock
props = type("Props", (), {{"total_memory": 11264 * 2 ** 20}})()
set_fraction = mock.MagicMock()
patches = [mock.patch.object(torch.cuda, "_lazy_init"), mock.patch.object(torch.cuda.memory, "_lazy_init"),
           mock.patch.object(torch.cuda, "current_device", return_value=0),
           mock.patch.object(torch.cuda, "get_device_properties", return_value=props),
           mock.patch.object(torch._C, "_cuda_setMemoryFraction", set_fraction, create=True)]
for p in patches:
    p.start()
"""


@unittest.skipUnless(HAS_TORCH, "torch")
class RealTorchCapTest(unittest.TestCase):
    """cap_pool through torch's own set_per_process_memory_fraction (its device check, its range check), the card's
    calls stubbed: the 644e442 child died here, on torch.device("cuda") without an index."""

    def run_py(self, code: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)

    def test_torchs_own_checks_pass(self):
        r = self.run_py(CUDA_PATCHES.format() + f"""
sys.path.insert(0, {str(CAMPAIGN / "reference")!r})
import renderchild
try:
    torch.cuda.set_per_process_memory_fraction(0.5, torch.device("cuda"))
except ValueError:
    print("bare device refused")
for device in ("cuda", "cuda:0"):
    renderchild.cap_pool(torch, device, renderchild.POOL_MIB)
print(set_fraction.call_args_list)
""")
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("bare device refused", r.stdout)  # the cause, as torch has it
        self.assertEqual(r.stdout.count(f"call({7000 / 11264!r}, 0)"), 2, r.stdout)

    def test_the_setup_with_the_cap(self):
        # renderchild's own main, its setup's cap on the CUDA path (torch's calls stubbed), then a CPU render.
        mesh = tetmesh.build(60, seed=2)
        rng = np.random.default_rng(1)
        model = {"vertex_log_density": rng.normal(0, 0.5, len(mesh.vertices)).astype(np.float32),
                 "vertex_sh": rng.normal(0, 0.5, (len(mesh.vertices), 4, 3)).astype(np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tetmesh.save(mesh, tmp / "mesh.npz")
            tetloop.save_model(tmp / "model.npz", model, {"mesh_sha256": mesh.meta["sha256"]})
            (tmp / "out").mkdir()
            spec = {"renderer": "tetref", "mesh": str(tmp / "mesh.npz"), "params": str(tmp / "model.npz"),
                    "dtype": "float32", "device": "cpu", "out": str(tmp / "out"),
                    "poses": [guardcal.as_json(poses.look_at([4.0, 1.0, 1.0], [0, 0, 0], 16, 12))]}
            r = self.run_py(CUDA_PATCHES.format() + f"""
sys.path.insert(0, {str(CAMPAIGN / "reference")!r})
import renderchild
real = renderchild.cap_pool
calls = []
def on_cuda(torch_, device, pool_mib):
    calls.append(real(torch_, "cuda", pool_mib))  # the setup's call, as on the card
renderchild.cap_pool = on_cuda
code = renderchild.main([{json.dumps(spec)!r}])
sys.stderr.write(repr((code, calls, set_fraction.call_args_list)))
""")
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertIn(f"(0, [{7000 / 11264!r}], [call({7000 / 11264!r}, 0)])", r.stderr)
            self.assertTrue((tmp / "out" / "pose-0.npy").is_file())


@unittest.skipUnless(HAS_TORCH, "torch")
class ChildTest(unittest.TestCase):
    def test_the_images_do_not_change(self):
        # renderchild's batch on the CPU with the memory log on and the pool cap off, against the plain child: the
        # same files, byte for byte, and a start and an end line per pose. (On the card the cap is the allocator's
        # setting alone: no kernel or order changes with it.)
        mesh = tetmesh.build(60, seed=2)
        rng = np.random.default_rng(1)
        model = {"vertex_log_density": rng.normal(0, 0.5, len(mesh.vertices)).astype(np.float32),
                 "vertex_sh": rng.normal(0, 0.5, (len(mesh.vertices), 4, 3)).astype(np.float32)}
        cams = [guardcal.as_json(poses.look_at([4.0 * math.cos(a), 4.0 * math.sin(a), 1.0], [0, 0, 0], 16, 12))
                for a in (0.0, 2.5)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tetmesh.save(mesh, tmp / "mesh.npz")
            tetloop.save_model(tmp / "model.npz", model, {"mesh_sha256": mesh.meta["sha256"]})
            runs = {}
            for label, extra in (("plain", {}), ("logged", {"memlog": True, "pool_mib": 0})):
                out = tmp / label
                out.mkdir()
                spec = {"renderer": "tetref", "mesh": str(tmp / "mesh.npz"), "params": str(tmp / "model.npz"),
                        "dtype": "float32", "device": "cpu", "out": str(out), "poses": cams, **extra}
                r = subprocess.run([sys.executable, "-I", str(CAMPAIGN / "reference" / "renderchild.py"),
                                    json.dumps(spec)], capture_output=True, text=True, timeout=300)
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                runs[label] = out
            for k in range(len(cams)):
                self.assertEqual((runs["plain"] / f"pose-{k}.npy").read_bytes(),
                                 (runs["logged"] / f"pose-{k}.npy").read_bytes())
            self.assertFalse((runs["plain"] / "memlog.jsonl").exists())
            log = [json.loads(line) for line in (runs["logged"] / "memlog.jsonl").read_text().splitlines()]
            self.assertEqual([(e["pose"], e["at"]) for e in log], [(0, "start"), (0, "end"), (1, "start"), (1, "end")])
            self.assertTrue(all(e["seconds"] >= 0 for e in log if e["at"] == "end"))
            self.assertTrue(all(e["allocated"] is None for e in log))  # no card


class RendermemTest(unittest.TestCase):
    def setUp(self):
        import test_guardcal
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.mesh = tetmesh.build(60, seed=2)
        tetmesh.save(self.mesh, self.base / "mesh.npz")
        tetloop.save_model(self.base / "model.npz", {"density": np.ones(len(self.mesh.tets), np.float32),
                                                     "sh": np.zeros((len(self.mesh.tets), 4, 3), np.float32)},
                           {"mesh_sha256": self.mesh.meta["sha256"]})
        test_guardcal.write_test_split(self.base / "test", 3, 0)
        (self.base / "work").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_cameras_are_guardcals(self):
        cams = rendermem.cameras("ficus", self.mesh, self.base / "test", 2, 1)
        drawn = guardcal.draws("ficus", self.mesh, 1, renderqual.POSES)[0]
        self.assertEqual([c for c, _ in cams], ["test", "test"] + [c for c, _ in drawn])
        self.assertEqual([cam for _, cam in cams[2:]], [cam for _, cam in drawn])
        self.assertEqual(len(cams), 2 + sum(renderqual.POSES.values()))
        # The other tools' sets: every test camera (photobar), a renderqual draw then them, bench's ring poses.
        self.assertEqual([c for c, _ in rendermem.cameras("ficus", self.mesh, self.base / "test", 2, 1, "test")],
                         ["test"] * 3)
        rq = rendermem.cameras("ficus", self.mesh, self.base / "test", 2, 1, "renderqual")
        self.assertEqual(len(rq), sum(renderqual.POSES.values()) + 3)
        self.assertEqual(sorted({c for c, _ in rq}), ["frame", "near", "ring", "test"])
        import bench
        b = rendermem.cameras("ficus", self.mesh, None, None, 1, "bench")
        self.assertEqual((len(b), {c for c, _ in b}), (bench.WARMUP + bench.POSES, {"ring"}))
        self.assertEqual(b, rendermem.cameras("ficus", self.mesh, None, None, 1, "bench"))

    def test_a_memcapped_run(self):
        seen = {}

        class Runner:
            def render(self, spec, read, out, cams):
                seen.update(spec=spec, cams=len(cams), read=read, groups=len(guardcal.groups(cams)))
                out.mkdir(parents=True)
                with open(out / "memlog.jsonl", "w") as f:
                    for k in range(3):
                        mem = {"allocated": 100.0 * k, "reserved": 200.0 * k, "peak_allocated": 150.0 * k,
                               "peak_reserved": 250.0 * k, "used": 300.0 * k}
                        f.write(json.dumps({"pose": k, "at": "start", **mem}) + "\n")
                        if k < 2:  # the third pose is killed
                            f.write(json.dumps({"pose": k, "at": "end", "seconds": 0.5, **mem}) + "\n")
                np.save(out / "pose-0.npy", np.zeros((4, 4, 3), np.float32))
                return "refused", "memcap: over 8000 MiB", 8050.0

        rows = rendermem.diagnose("ficus", self.base / "mesh.npz", self.base / "model.npz", self.base / "test", 3, 1,
                                  7000, Runner(), workdir=self.base / "work")
        self.assertEqual(list((self.base / "work").iterdir()), [])  # the frames are gone
        self.assertEqual((seen["spec"]["memlog"], seen["spec"]["pool_mib"], seen["spec"]["renderer"],
                          seen["spec"]["dtype"]), (True, 7000, "tetref", "float32"))
        self.assertEqual(seen["cams"], 3 + sum(renderqual.POSES.values()))
        self.assertEqual((seen["groups"], guardcal.GROUP_MIB), (1, 256.0))  # one child, and the default back after
        self.assertEqual(seen["read"], [guardcal.HERE, self.base / "mesh.npz", self.base / "model.npz"])
        self.assertEqual([(r["pose"], r["class"], r["seconds"]) for r in rows[:3]],
                         [(0, "test", 0.5), (1, "test", 0.5), (2, "test", None)])
        self.assertIsNone(rows[2]["end"])
        self.assertEqual(rows[1]["start"]["peak_allocated"], 150.0)
        self.assertTrue(all(isinstance(r["pairs"], int) and r["pairs"] > 0 for r in rows[:3]))
        self.assertEqual(rows[-1], {"result": "refused", "why": "memcap: over 8000 MiB", "nvml_peak_mib": 8050.0,
                                    "poses": seen["cams"], "ended": 2, "pool_mib": 7000, "set": "guardcal"})
        # A child that failed: its own words come along.
        runner = Runner()
        runner.last_failure = {"stderr_tail": "x" * 3000 + "ValueError: no index", "stdout_tail": "", "child_error": ""}
        rows = rendermem.diagnose("ficus", self.base / "mesh.npz", self.base / "model.npz", self.base / "test", 3, 1,
                                  7000, runner, workdir=self.base / "work")
        self.assertTrue(rows[-1]["stderr_tail"].endswith("ValueError: no index"))
        self.assertEqual(len(rows[-1]["stderr_tail"]), 2000)

    def test_the_cli(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (["--pool-mib", "8000"], ["--pool-mib", "-1"], ["--seeds", "0"], ["--views", "0"]):
                self.assertEqual(rendermem.main(["--scene", "a:b:c:d", *bad]), 2)
        rows = [{"pose": 0}, {"result": "ok"}]
        with mock.patch.object(rendermem, "diagnose", return_value=rows) as diag, mock.patch("fitrun.subreaper"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(rendermem.main(["--scene", "ficus:m:o:t", "--device", "cpu"]), 0)
        self.assertEqual(diag.call_args.args[:7], ("ficus", Path("m"), Path("o"), Path("t"), 10, 1, 7000))
        self.assertEqual(diag.call_args.kwargs, {"which": "guardcal"})
        self.assertTrue(diag.call_args.args[7].health())  # no node check
        self.assertEqual([json.loads(line) for line in out.getvalue().splitlines()], rows)


if __name__ == "__main__":
    unittest.main()
