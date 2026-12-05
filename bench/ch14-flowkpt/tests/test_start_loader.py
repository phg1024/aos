"""start/flowkpt/loader.py: DataLoader workers that send numpy, so that no Unix socket is needed. CPU only.

AOS's sandbox on Linux allows no stream Unix socket, and torch hands a worker's tensors over one under either
sharing strategy. The Mac test host cannot run that filter; what it shows is the same boundary in aos's macOS
sandbox, under the trainer's own grants (allow_shm included): the default collate fails there, flowkpt.loader
does not. The Linux check is the node's (preflight p4).
"""

from __future__ import annotations

import json
import os
import shutil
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
# flowkpt.loader's numpy. It prints what happened, so the test reads it from the run's result.
PROBE = """import sys
sys.path.insert(0, sys.argv[2])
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
        n = sum(len(b["image"]) for b in make(Items(), batch_size=2, num_workers=2))
    except Exception as e:
        lines = [ln for ln in str(e).splitlines() if ln.strip() and not ln.lstrip().startswith(("frame #", "Exception raised"))]
        print(sys.argv[1].upper() + "_FAILED", type(e).__name__, " | ".join(lines[-2:])[:500])
        sys.exit(3)
    print(sys.argv[1].upper() + "_OK", n)
"""


@unittest.skipIf(shutil.which("go") is None, "go is needed to build aos")
class SandboxBoundaryTest(unittest.TestCase):
    """The boundary, in aos's real sandbox (built from this tree) under arm A's trainer grants, allow_shm
    included: workers that send tensors fail; flowkpt.loader's workers do not. Outside the sandbox both work, so
    the sandbox is what decides. On the Mac this is macOS's profile; Linux's filter is preflight p4's check."""

    def test_tensor_workers_fail_and_numpy_workers_do_not(self):
        d = tempfile.mkdtemp(prefix="lb-", dir="/tmp")  # short: torch_shm_manager's socket path, unconfined
        self.addCleanup(shutil.rmtree, d, True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
        env.update(TMPDIR=d, PYTHONDONTWRITEBYTECODE="1")
        aos = os.path.join(d, "aos")
        subprocess.run(["go", "build", "-buildvcs=false", "-o", aos, "./cmd/aos"], cwd=REPO, check=True, env=env)
        places = {n: os.path.join(d, n) for n in ("code", "memcap", "dino", "data", "manifests", "best", "public")}
        for p in places.values():
            os.makedirs(p)
        r = os.path.join(d, "r")
        ws = os.path.join(r, "workspace")
        for sub in ("workspace/runs", "budget", "budget-eval"):
            os.makedirs(os.path.join(r, sub))
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        probe = os.path.join(ws, "probe.py")
        with open(probe, "w") as f:
            f.write(PROBE)
        cand = os.path.join(ws, "candidate")
        for how in ("tensor", "numpy"):  # outside the sandbox both work
            out = subprocess.run([sys.executable, "-I", "-B", probe, how, cand], capture_output=True, text=True,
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
            "command": f"{sys.executable} -I -B {probe} {how} {cand}", "timeout": "120s"}}}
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
        results = [ln for ln in seen.splitlines() if ln.startswith("[#") and " run:" in ln]
        why = proc.stdout[-2000:] + proc.stderr[-2000:] + "\n".join(results)[-4000:]
        self.assertIn("TENSOR_FAILED", seen, why)
        self.assertNotIn("TENSOR_OK", seen, why)
        if sys.platform == "darwin":  # what was refused: the socket to torch_shm_manager
            self.assertRegex(seen, r"TENSOR_FAILED[^\n]*torch_shm_manager[^\n]*Operation not permitted", why)
        self.assertIn("NUMPY_OK 8", seen, why)


if __name__ == "__main__":
    unittest.main()
