"""DINOv2 through every confinement: the HF snapshot's links into blobs/ cannot be read; the flat copy can.

Preflight p2 failed because a run confined to the snapshot directory could not open config.json, a link into
../../blobs/. This builds a cache of that shape, makes the flat copy (env/dino_flat.py), and reads both through:
- an agent's run in a real aos round (built from this tree; the macOS sandbox, like Landlock, checks the path a
  link resolves to): the snapshot is refused, the flat copy is read. trainrun runs inside that same sandbox;
- the gate's child confinement, landlock.confine (Linux only; skipped where Landlock is not available);
- the hidden evaluator, which runs unconfined and reads the flat copy like any path.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CH14 = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(CH14))
sys.path.insert(0, os.path.join(CH14, "env"))
sys.path.insert(0, os.path.join(CH14, "campaign"))
sys.path.insert(0, os.path.join(REPO, "bench", "tet-campaign", "reference"))

import dino_flat  # noqa: E402
import make_workflow  # noqa: E402
import scripted14  # noqa: E402

MARKER = "DINO_CONFIG_MARKER_4c1f"
FILES = {"config.json": '{"model_type": "dinov2", "marker": "%s"}' % MARKER, "model.safetensors": "weights",
         "preprocessor_config.json": "{}"}


def make_cache(root: str) -> tuple:
    """(dino.json, snapshot dir) of a cache in the Hugging Face layout: snapshot files are links into blobs/."""
    repo = os.path.join(root, "hf", "hub", "models--facebook--dinov2-base")
    snap = os.path.join(repo, "snapshots", "f9e4")
    os.makedirs(os.path.join(repo, "blobs"))
    os.makedirs(snap)
    shas = {}
    for name, text in FILES.items():
        h = hashlib.sha256(text.encode()).hexdigest()
        with open(os.path.join(repo, "blobs", h), "w") as f:
            f.write(text)
        os.symlink(os.path.join("..", "..", "blobs", h), os.path.join(snap, name))
        shas[name] = h
    rec = os.path.join(root, "hf", "dino.json")
    with open(rec, "w") as f:
        json.dump({"snapshot": snap, "files": shas}, f)
    return rec, snap


class FlatTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.rec, self.snap = make_cache(self.dir)
        self.flat = os.path.join(self.dir, "hf", "dinov2-base")

    def tearDown(self):
        for dirpath, dirs, _ in os.walk(self.dir):
            for d in dirs:
                os.chmod(os.path.join(dirpath, d), 0o755)
        shutil.rmtree(self.dir)

    def test_the_flat_copy_is_real_files_checked_against_the_record(self):
        self.assertEqual(dino_flat.main(["--record", self.rec, "--out", self.flat]), 0)
        for name, text in FILES.items():
            p = os.path.join(self.flat, name)
            self.assertFalse(os.path.islink(p))
            with open(p) as f:
                self.assertEqual(f.read(), text)
        with open(self.rec) as f:
            rec = json.load(f)
        self.assertEqual(rec["flat"], self.flat)
        self.assertEqual(rec["flat_files"], rec["files"])
        self.assertEqual(dino_flat.main(["--record", self.rec, "--out", self.flat]), 1, "never over an existing copy")

    def test_a_blob_that_changed_is_refused(self):
        blob = os.path.realpath(os.path.join(self.snap, "model.safetensors"))
        with open(blob, "w") as f:
            f.write("other weights")
        self.assertEqual(dino_flat.main(["--record", self.rec, "--out", self.flat]), 1)
        self.assertFalse(os.path.exists(self.flat))

    def test_the_gates_landlock_child(self):
        import landlock
        if landlock.abi() < landlock.MIN_ABI:  # macOS, or an old Linux: the agent-sandbox test below covers the class
            self.skipTest(f"Landlock ABI {landlock.abi()} here")
        self.assertEqual(dino_flat.main(["--record", self.rec, "--out", self.flat]), 0)
        out = tempfile.mkdtemp(dir=self.dir)
        for where, ok in ((self.snap, False), (self.flat, True)):
            r = subprocess.run(["cat", os.path.join(where, "config.json")], capture_output=True, text=True,
                               preexec_fn=landlock.confine(read=[where], out=out))
            self.assertEqual(MARKER in r.stdout, ok, (where, r.stderr))


@unittest.skipIf(shutil.which("go") is None, "go is needed to build aos")
class AgentSandboxTest(unittest.TestCase):
    """An agent's run in a real aos round, reading paths.dino's config.json as the encoder would."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.aos = os.path.join(cls.dir, "aos")
        subprocess.run(["go", "build", "-buildvcs=false", "-o", cls.aos, "./cmd/aos"], cwd=REPO, check=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_LLM_"))})
        cls.rec, cls.snap = make_cache(cls.dir)
        cls.flat = os.path.join(cls.dir, "hf", "dinov2-base")
        assert dino_flat.main(["--record", cls.rec, "--out", cls.flat]) == 0

    @classmethod
    def tearDownClass(cls):
        for dirpath, dirs, _ in os.walk(cls.dir):
            for d in dirs:
                os.chmod(os.path.join(dirpath, d), 0o755)
        shutil.rmtree(cls.dir)

    def read_through_aos(self, dino: str) -> str:
        base = tempfile.mkdtemp(dir=self.dir)
        places = {n: os.path.join(base, n) for n in ("code", "memcap", "env", "base-env", "data", "manifests", "best", "public")}
        for p in places.values():
            os.makedirs(p)
        r = os.path.join(base, "rounds", "01-1")
        for d in ("workspace/candidate", "workspace/runs", "budget", "budget-eval"):
            os.makedirs(os.path.join(r, d))
        template, wf = os.path.join(base, "t.json"), os.path.join(r, "workflow.json")
        assert make_workflow.main(["template", "--arm", "A", "--round-gpu-seconds", "60", "--agent-budget-seconds", "120",
                                   "--out", template]) == 0
        args = ["render", template, "--out", wf, "--round-dir", r, "--python", sys.executable, "--gpu", "GPU-0123abcd-0000",
                "--dino", dino]
        for n, p in places.items():
            args += ["--" + n, p]
        assert make_workflow.main(args) == 0
        # No NVIDIA card here: the run tool refuses allow_gpu for a card it cannot find. Reads are what is tested.
        with open(wf) as f:
            spec = json.load(f)
        for agent in spec["agents"]:
            for key in ("allow_gpu", "gpu_requires_lease"):
                agent["capabilities"].pop(key, None)
        with open(wf, "w") as f:
            json.dump(spec, f)
        script = {"trainer": [{"type": "tool", "tool_call": {"name": "run", "args": {
            "command": f"cat {dino}/config.json", "timeout": "30s"}}},
            scripted14.scripted_model.exit_action(0, "read")]}
        server = scripted14.scripted_model.serve(script)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
        env.update(AOS_LLM_BASE_URL=f"http://{scripted14.scripted_model.HOST}:{server.server_address[1]}",
                   AOS_LLM_MODEL=scripted14.scripted_model.MODEL)
        try:
            subprocess.run([self.aos, "run", "--workflow", wf, "--state-dir", os.path.join(r, "state"), "--output",
                            os.path.join(r, "final.txt"), "--time-budget", "120s", "Read the encoder's config."],
                           env=env, capture_output=True, text=True, timeout=120)
        finally:
            server.shutdown()
            server.server_close()
        # What the run came back with: the messages since the reply that asked for it.
        return "\n".join(s for e in server.log for s in e.get("since", []))

    def test_the_snapshot_is_refused_and_the_flat_copy_is_read(self):
        seen = self.read_through_aos(self.snap)
        self.assertNotIn(MARKER, seen, "the snapshot's links reach blobs/, outside the grant")
        seen = self.read_through_aos(self.flat)
        self.assertIn(MARKER, seen)


if __name__ == "__main__":
    unittest.main()
