"""Tests for the vendored snapshot, sizing.py and cardrun.py. CPU only, no download, no card (CUDA is faked).

    cd bench/ch14-flowkpt && python -m unittest discover -s tests
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sizing"))

import fakes  # noqa: E402

fakes.install()

import start_fixture  # noqa: E402

import cardrun  # noqa: E402
import sizing  # noqa: E402

TINY = ["--device", "cpu", "--encoder", "stub", "--tiny", "--precisions", "fp32,fp16,bf16", "--batch", "4",
        "--steps", "2", "--warmup", "1", "--workers", "0", "--loader-batches", "2", "--decode-samples", "3",
        "--cache-samples", "8", "--epoch-seconds", "2", "--image-size", "56"]


class SnapshotTest(unittest.TestCase):
    def test_the_snapshot_is_the_pinned_commit_byte_for_byte(self):
        with open(os.path.join(ROOT, "UPSTREAM.json")) as f:
            rec = json.load(f)
        self.assertEqual(rec["commit"], "129094483c75361eb0766f61ae56aec818066aea")
        up = os.path.join(ROOT, "upstream")
        found = {}
        for dirpath, dirs, names in os.walk(up):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for n in names:
                p = os.path.join(dirpath, n)
                with open(p, "rb") as f:
                    found[os.path.relpath(p, up)] = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(found, rec["files"])

    def test_the_pins_name_one_version_each(self):
        out = subprocess.run(["bash", "-c", 'set -u; . "$1"; printf "%s\\n" "$OVERLAY_PIP" "$DINO_REVISION"',
                              "-", os.path.join(ROOT, "env", "versions.env")], capture_output=True, text=True, check=True)
        pins, rev = out.stdout.strip().split("\n")[:-1], out.stdout.strip().split("\n")[-1]
        for p in " ".join(pins).split():
            self.assertRegex(p, r"^[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.+]*$")
        self.assertRegex(rev, r"^[0-9a-f]{40}$")
        self.assertNotIn("torch==", " ".join(pins), "the overlay never installs PyTorch")


class SizingTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.d300w, self.d300vw = start_fixture.make(self.dir)
        self.out = os.path.join(self.dir, "run", "report.json")
        os.makedirs(os.path.dirname(self.out))

    def tearDown(self):
        shutil.rmtree(self.dir)

    def size(self, *extra, data=True):
        argv = ["--out", self.out] + TINY + list(extra)
        if data:
            argv += ["--data-300w", self.d300w, "--data-300vw", self.d300vw]
        rc = sizing.main(argv)
        with open(self.out) as f:
            return rc, json.load(f)

    def test_every_section_runs_on_start_with_tiny_data(self):
        rc, rep = self.size()
        errors = {k: v for k, v in rep["sections"].items() if "error" in v}
        self.assertEqual(errors, {})
        self.assertEqual(rc, 0)
        s = rep["sections"]
        self.assertEqual(set(s), set(sizing.SECTIONS))
        inv = s["inventory"]
        self.assertEqual(inv["300w"]["images"], sum(start_fixture.W_LAYOUT.values()) + 1)
        self.assertEqual((inv["300vw"]["videos"], inv["300vw"]["annotated_frames"]),
                         (6, sum(start_fixture.VIDEOS.values())))
        self.assertEqual(inv["300vw"]["per_video"][0]["fourcc"], "MJPG")
        # The real defaults (val 10% of 300-W by image, 5 whole videos) put all three training videos in val.
        self.assertEqual(inv["split"]["items"], {"train": 5, "val": 13, "test": 14})
        self.assertEqual(inv["split"]["by_set"]["test:300w/common"], 1)
        self.assertTrue(os.path.exists(os.path.join(self.dir, "run", "manifests", "train.json")))
        self.assertTrue(os.path.exists(os.path.join(self.dir, "run", "test-manifest", "test.json")))
        self.assertEqual(set(s["decode"]) - {"seconds"},
                         {"300w", "300vw_random", "300vw_sequential", "frames_png", "frames_jpg"})
        self.assertGreater(s["decode"]["frames_png"]["bytes_per_frame"], 0)
        for p in ("fp32", "fp16", "bf16"):
            self.assertIn("mean_ms", s["encoder"][p])
            for kind in ("full", "cached"):
                self.assertTrue(s["step"][kind][p]["all_losses_finite"])
            self.assertIn("mean_ms", s["sample"][p])
            for state in ("cold", "warm"):
                self.assertIn("read", s["cache"]["train"][p][state])
        self.assertEqual(s["cache"]["samples"], 8)
        self.assertGreater(s["epoch"]["steps"], 0)
        self.assertEqual(s["epoch"]["epoch_steps"], 2)
        proj = s["projection"]
        self.assertEqual((proj["train"], proj["train_steps_per_epoch"]), (5, 2))
        self.assertEqual([r["300vw_stride"] for r in proj["strides"]], [1, 2, 5, 10])
        self.assertEqual(proj["strides"][1]["train_items"], proj["train_300w"] + math.ceil(proj["train_300vw"] / 2))

    def test_no_loss_value_is_recorded(self):
        _, rep = self.size("--sections", "step,cache,epoch")

        def keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield k
                    yield from keys(v)
        bad = [k for k in keys(rep["sections"]) if "loss" in k and "finite" not in k]
        self.assertEqual(bad, [])

    def test_a_section_that_fails_does_not_stop_the_others(self):
        rc, rep = self.size("--sections", "inventory,encoder,step,projection", data=False)
        s = rep["sections"]
        self.assertEqual(rc, 1)
        self.assertEqual(s["inventory"]["error"], "FileNotFoundError")
        self.assertIn("error", s["projection"])
        self.assertNotIn("error", s["encoder"])
        self.assertNotIn("error", s["step"])

    def test_the_deadline_skips_what_would_not_fit(self):
        rc, rep = self.size("--deadline", "1", "--reserve", "5")
        self.assertEqual(rc, 0)
        self.assertTrue(all(v.get("skipped") == "deadline" for v in rep["sections"].values()))
        self.assertIn("finished", rep)

    def test_bad_arguments_are_refused(self):
        for argv in (["--precisions", "fp8"], ["--sections", "everything"], ["--image-size", "100"]):
            with self.assertRaises(SystemExit):
                sizing.parse(["--out", self.out] + argv)

    def test_the_cuda_default_needs_one_card_named_by_uuid(self):
        """sizing never takes device 0 of several (on the node, another card, not ours): unless
        CUDA_VISIBLE_DEVICES names one card by UUID and CUDA reports that card alone, it exits 2."""
        two = "GPU-0123abcd-0000,GPU-99999999-0000"
        for visible in (None, "", "0", "0,1", two):
            env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
            if visible is not None:
                env["CUDA_VISIBLE_DEVICES"] = visible
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(sizing, "torch", types.SimpleNamespace(manual_seed=lambda s: None, cuda=Untouched())):
                self.assertEqual(sizing.main(["--out", self.out]), 2, visible)
        for n, uuid, want in ((2, "0123abcd-0000", "sees 2 devices"), (1, "99999999-0000", "not GPU-0123abcd-0000"),
                              (1, "0123abcd-0000", "")):
            cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: n,
                                         get_device_properties=lambda i: types.SimpleNamespace(uuid=uuid))
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-0123abcd-0000"}), \
                    mock.patch.object(sizing, "torch", types.SimpleNamespace(cuda=cuda)):
                why = sizing.one_card()
            self.assertIn(want, why) if want else self.assertEqual(why, "")


class Untouched:
    """A torch.cuda that fails any use: the refusals come before CUDA is touched."""

    def __getattr__(self, name):
        raise AssertionError(f"torch.cuda.{name} was used")


class FakeNvml:
    """NVML with a scripted process list: one list per call, the last repeated."""

    def __init__(self, lists):
        self.lists, self.calls = lists, 0

    def card(self, uuid):
        return uuid

    def processes(self, card):
        out = self.lists[min(self.calls, len(self.lists) - 1)]
        self.calls += 1
        return out


class CardrunTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.real = cardrun.load_memcap()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def memcap(self, nvml, own=None):
        r = self.real
        return types.SimpleNamespace(Nvml=lambda: nvml, NvmlError=r.NvmlError, foreign=r.foreign, Watch=r.Watch,
                                     tree=lambda root: own if own is not None else {root})

    def run_(self, nvml, cmd, *extra, own=None):
        rc = cardrun.run(["--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "20", "--kill-after", "2",
                          "--out", self.dir, *extra, "--", *cmd], memcap=self.memcap(nvml, own))
        with open(os.path.join(self.dir, "cardrun.json")) as f:
            return rc, json.load(f)

    def test_a_clean_run_on_an_idle_card(self):
        rc, rec = self.run_(FakeNvml([[]]), [sys.executable, "-c", "print('hi')"])
        self.assertEqual((rc, rec["status"], rec["exit_code"]), (0, "ok", 0))
        with open(os.path.join(self.dir, "stdout.txt")) as f:
            self.assertEqual(f.read(), "hi\n")

    def test_a_failing_command(self):
        rc, rec = self.run_(FakeNvml([[]]), [sys.executable, "-c", "raise SystemExit(7)"])
        self.assertEqual((rc, rec["status"], rec["exit_code"]), (1, "failed", 7))

    def test_someone_else_on_the_card_first_is_card_busy(self):
        rc, rec = self.run_(FakeNvml([[(999999, 1 << 20)]]), [sys.executable, "-c", "pass"])
        self.assertEqual((rc, rec["status"], rec["foreign_before"]), (3, "card_busy", [999999]))
        self.assertNotIn("exit_code", rec)

    def test_someone_else_after_is_card_busy(self):
        rc, rec = self.run_(FakeNvml([[], [(999999, 1 << 20)]]), [sys.executable, "-c", "import time; time.sleep(0.3)"])
        self.assertEqual((rc, rec["status"]), (3, "card_busy"))

    def test_over_the_cap_is_killed(self):
        # Every pid counts as the child's own, holding 200 MiB against a 100 MiB cap.
        own = set(range(1, 1 << 22))
        nvml = FakeNvml([[], [(os.getpid(), 200 << 20)]])
        rc, rec = self.run_(nvml, [sys.executable, "-c", "import time; time.sleep(30)"], own=own)
        self.assertEqual((rc, rec["status"]), (4, "memcap"))
        self.assertLess(rec["seconds"], 15)

    def test_a_timeout_ends_the_group(self):
        marker = os.path.join(self.dir, "survivor")
        child = (f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', "
                 f"\"import time; time.sleep(3); open('{marker}', 'w')\"]); time.sleep(30)")
        rc = cardrun.run(["--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "0.5", "--kill-after", "1",
                          "--out", self.dir, "--", sys.executable, "-c", child], memcap=self.memcap(FakeNvml([[]])))
        self.assertEqual(rc, 5)
        import time
        time.sleep(3.5)
        self.assertFalse(os.path.exists(marker), "a grandchild outlived the run")

    def test_usage(self):
        self.assertEqual(cardrun.run(["--uuid", "GPU-x", "--limit-mib", "100", "--timeout", "5", "--out", self.dir],
                                     memcap=self.memcap(FakeNvml([[]]))), 2)


if __name__ == "__main__":
    unittest.main()
