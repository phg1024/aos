"""One whole arm-A round on the Mac, through aos's real sandbox, before the node finds what is wrong (Book, after p3).

A scripted trainer, in a real aos round (cmd/aos built from this tree, the workflow rendered from the template):
writes KEEP, trains through trainrun with a DataLoader of 2 workers, keeps the newest 2 checkpoints and KEEP's,
registers the last by reference, and writes CANDIDATE.json. Then the driver's steps run on what it left:
prune.py, and the gate (archive, predict.py in a child, score.py).

What the Mac cannot do here, and what stands in for it:
- no DINOv2 weights: paths.dino=stub (the stub encoder; the weights load is test_dino_paths' and the node's);
- no hydra in the test env: training calls flowkpt.train.run, which start/train.py wraps;
- no NVML: trainrun imports a stand-in memcap from a copy of the code tree;
- no Landlock: the gate's child runs under a no-op confine; allow_gpu is dropped (no card);
- no seccomp: aos's socket filter refuses to run on macOS, so the gate's --sockfilter is a pass-through stand-in
  (the filter's EPERM is test_gate's Linux test and the node's a-gate-socket).

The agent's sandbox, its mounts, read and write paths and allow_shm, the run tool, trainrun, publish_artifact
by ref, read_artifact's re-hash, the DataLoader's worker processes, checkpoints, pruning and the gate's contract
are all real.

What it found, now held by tests of their own:
- the DataLoader's workers need a Unix socket as well as /dev/shm to send tensors, under either torch sharing
  strategy (torch's shm manager, Python's resource sharer). AOS's Linux filter allows none, and allow_shm keeps
  it so (internal/sandbox filter_test): one could reach the user's service manager; on macOS it opens none
  either. start's flowkpt/loader.py has the workers send numpy instead (test_start_loader), so this round's
  training, with 2 workers, runs with no socket at all. That is macOS's sandbox, not Linux's filter:
  preflight p4 on the node is the Linux check;
- a socket's path must fit 104 bytes on macOS and 107 on Linux, and a run's TMPDIR is aos's scratch under aos's
  TMPDIR: campaign.sh gives aos a short TMPDIR of the round's own (test_campaign_driver14), as this test does, and
  the gate gives its predict child one (test_gate).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest

import start_fixture as fx

CH14 = os.path.dirname(fx.START)
REPO = os.path.dirname(os.path.dirname(CH14))
sys.path.insert(0, os.path.join(CH14, "campaign"))
sys.path.insert(0, os.path.join(CH14, "hidden"))

import aosbin  # noqa: E402
import gate  # noqa: E402
import make_workflow  # noqa: E402
import prune  # noqa: E402
import scripted14  # noqa: E402
import testsets  # noqa: E402
from flowkpt import frames, splits  # noqa: E402

# trainrun's memcap where there is no NVML: an idle card that never fills.
FAKE_MEMCAP = '''
class NvmlError(RuntimeError):
    pass
class Nvml:
    def card(self, uuid):
        return uuid
    def processes(self, card):
        return []
def tree(root):
    return {root}
def foreign(processes, own):
    return []
class Watch:
    def __init__(self, sample, root_pid, limit_mib, interval=0.05, on_over=None, tree_of=None):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def result(self):
        return {"peak_mib": 0.0, "limit_mib": 0, "over_limit": False, "unmeasured": False, "foreign": [],
                "samples": 0, "errors": []}
'''


class RoundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        try:
            cls.aos = aosbin.aos(cls.dir)
        except unittest.SkipTest:
            shutil.rmtree(cls.dir)
            raise

    @classmethod
    def tearDownClass(cls):
        for dirpath, dirs, _ in os.walk(cls.dir):
            for d in dirs:
                os.chmod(os.path.join(dirpath, d), 0o755)
        shutil.rmtree(cls.dir)

    @unittest.skipIf(sys.platform == "darwin", "macOS by design: trainrun finds its run's processes there with ps "
                     "(/proc and the child subreaper are Linux's), and AOS's macOS sandbox does not let a confined "
                     "command run ps (PermissionError: Operation not permitted), so trainrun fails before its "
                     "exit.json. The node runs this test.")
    def test_a_whole_round(self):
        S = self.dir
        # The node's layout (campaign.sh): the data mount <S>/data/train and the manifests mount <S>/data/manifests
        # side by side. Nested, as this test had them, aos on Linux refuses every run: the manifests are a read-only
        # mount inside the granted data root, which Landlock cannot carve out (macOS's profile can).
        data = os.path.join(S, "data", "train")  # the fixture's 300W and 300VW go under it
        w, vw = fx.make(data)
        tr, va, te, _ = splits.build(w, vw, val_fraction=0.2, val_videos=1, allow_missing_videos=True)
        man = os.path.join(S, "data", "manifests")
        os.makedirs(man)
        splits.write_json(os.path.join(man, "train.json"), tr)
        splits.write_json(os.path.join(man, "val.json"), va)
        hidden = os.path.join(S, "hidden")
        os.makedirs(os.path.join(hidden, "manifests"))
        splits.write_json(os.path.join(hidden, "manifests", "test.json"), te)
        frames_dir = os.path.join(data, "frames")  # jpg frames: the training subprocess has no cv2, as on start's defaults
        frames.extract([tr, va, te], vw, frames_dir, fmt="jpg")
        gate_m, _ = testsets.select(splits.load(os.path.join(hidden, "manifests", "test.json")))
        testsets.build_inputs(gate_m, w, vw, os.path.join(hidden, "gate-frames", "inputs"),
                              os.path.join(hidden, "gate-frames", "labels"), frames=frames_dir, image_size=56)
        # The trusted tools as the node lays them out, with memcap's stand-in where trainrun looks for it.
        code = os.path.join(S, "code", "bench")
        trusted = os.path.join(code, "ch14-flowkpt", "trusted")
        memcap_dir = os.path.join(code, "tet-campaign", "reference")
        shutil.copytree(os.path.join(CH14, "trusted"), trusted, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(memcap_dir)
        with open(os.path.join(memcap_dir, "memcap.py"), "w") as f:
            f.write(FAKE_MEMCAP)
        # The round.
        r = os.path.join(S, "campaigns", "e2e", "rounds", "01-1")
        ws = os.path.join(r, "workspace")
        shutil.copytree(fx.START, os.path.join(ws, "candidate"), ignore=shutil.ignore_patterns("__pycache__"))
        for d in ("workspace/runs", "budget", "budget-eval", "public"):
            os.makedirs(os.path.join(r, d), exist_ok=True)
        places = {"best": os.path.join(S, "campaigns", "e2e", "best"), "public": os.path.join(S, "campaigns", "e2e", "public"),
                  "dino": os.path.join(S, "no-dino-here")}
        for p in places.values():
            os.makedirs(p)
        template, wf = os.path.join(S, "t.json"), os.path.join(r, "workflow.json")
        self.assertEqual(make_workflow.main(["template", "--arm", "A", "--round-gpu-seconds", "600",
                                             "--agent-budget-seconds", "900", "--keep-last", "2", "--out", template]), 0)
        self.assertEqual(make_workflow.main([
            "render", template, "--out", wf, "--round-dir", r, "--code", trusted, "--memcap", memcap_dir,
            "--python", sys.executable, "--env", sys.prefix, "--base-env", sys.base_prefix, "--dino", places["dino"],
            "--data", data, "--manifests", man, "--best", places["best"], "--public", places["public"],
            "--gpu", "GPU-0123abcd-0000"]), 0)
        self.assertEqual(make_workflow.main(["round-budget", "--arm", "A", "--round-dir", r, "--gpu-seconds", "600"]), 0)
        with open(wf) as f:
            spec = json.load(f)
        caps = spec["agents"][0]["capabilities"]
        caps.pop("allow_gpu")  # no card on the Mac; allow_shm and the rest stay as rendered
        self.assertTrue(caps["allow_shm"])
        # The data the training reads: fixture roots under the data mount.
        with open(wf, "w") as f:
            json.dump(spec, f)
        run_dir = os.path.join(ws, "runs", "a")
        config = (f"dict(paths=dict(data_300w='{w}', data_300vw='{vw}', manifests='{man}', frames='{frames_dir}', "
                  f"dino='stub', feature_cache=''), data=dict(image_size=56, workers=2, frames=True), "
                  f"train=dict(batch_size=2, max_steps=6, eval_interval_steps=6, checkpoint_interval_steps=1, precision='fp32'), "
                  f"eval=dict(batch_size=4, precision='fp32'), device='cpu', run_dir='{run_dir}')")
        train_py = (f"import sys; sys.path.insert(0, '{ws}/candidate'); from flowkpt.config import Config; "
                    f"from flowkpt import train; train.run(Config.from_dict({config}, env=dict()))")
        trainrun = (f"{sys.executable} -I -B {trusted}/trainrun.py --run-dir {run_dir} --uuid GPU-0123abcd-0000 "
                    f"--limit-mib 9000 --timeout 300 --keep-last 2 --poll 0.2 -- {sys.executable} -I -B -c \"{train_py}\"")
        last = f"{run_dir}/checkpoints/step_00000006.pt"
        cand = ("import hashlib, json, sys; ws = sys.argv[1]; ck = sys.argv[2]; "
                "h = hashlib.sha256(open(ws + '/' + ck, 'rb').read()).hexdigest(); "
                "json.dump(dict(predictor='candidate', checkpoint=ck, checkpoint_sha256=h), open(ws + '/CANDIDATE.json', 'w'))")
        run = lambda command, timeout: {"type": "tool", "tool_call": {"name": "run", "args": {"command": command,
                                                                                             "timeout": f"{timeout}s"}}}
        script = {"trainer": [
            {"type": "tool", "tool_call": {"name": "write_file", "args": {"path": f"{run_dir}/KEEP",
                                                                          "content": "checkpoints/step_00000002.pt\n"}}},
            run(trainrun, 600),
            {"type": "tool", "tool_call": {"name": "publish_artifact", "args": {
                "type": "model", "ref": last, "lineage": json.dumps({"code": "start", "seed": "0"})}}},
            {"read_all": "{model_artifact}"},
            run(f"{sys.executable} -I -B -c \"{cand}\" {ws} runs/a/checkpoints/step_00000006.pt", 60),
            scripted14.scripted_model.exit_action(0, "trained, registered, CANDIDATE.json written")]}
        server = scripted14.scripted_model.serve(script)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_", "AOS_"))}
        env.update(AOS_LLM_BASE_URL=f"http://{scripted14.scripted_model.HOST}:{server.server_address[1]}",
                   AOS_LLM_MODEL=scripted14.scripted_model.MODEL, PYTHONDONTWRITEBYTECODE="1",
                   TMPDIR=self.short_tmp())
        try:
            proc = subprocess.run([self.aos, "run", "--workflow", wf, "--state-dir", os.path.join(r, "state"),
                                   "--output", os.path.join(r, "final.txt"), "--time-budget", "900s",
                                   "--strict-time-budget", "Run round 1 of the campaign."],
                                  env=env, capture_output=True, text=True, timeout=900)
        finally:
            server.shutdown()
            server.server_close()
        seen = "\n".join(s for e in server.log for s in e.get("since", []))
        why = proc.stdout[-3000:] + proc.stderr[-3000:] + seen[-4000:]
        self.assertEqual(proc.returncode, 0, why)
        for name in ("stdout.txt", "stderr.txt"):
            try:
                with open(os.path.join(run_dir, name)) as f:
                    why += f"\n--- the training's {name} ---\n" + f.read()[-3000:]
            except OSError:
                pass
        if not os.path.exists(os.path.join(run_dir, "exit.json")):
            # On the node this was only a FileNotFoundError; say what the round did instead.
            listing = sorted(os.listdir(run_dir)) if os.path.isdir(run_dir) else "no run directory"
            self.fail(f"trainrun left no exit.json; {run_dir}: {listing}\n" + why + "\n--- all results ---\n" + seen[-8000:])
        with open(os.path.join(run_dir, "exit.json")) as f:
            exit_rec = json.load(f)
        self.assertEqual((exit_rec["status"], exit_rec["last_step"]), ("ok", 6), why)
        self.assertEqual(exit_rec["book"], os.path.join(os.path.realpath(r), "budget", "gpu.jsonl"), "the round's book")
        left = sorted(os.listdir(os.path.join(run_dir, "checkpoints")))
        self.assertEqual(left, ["step_00000002.pt", "step_00000005.pt", "step_00000006.pt"], "newest 2 and KEEP's")
        self.assertEqual(sorted(c["step"] for c in exit_rec["checkpoints"] if c.get("pruned")), [1, 3, 4])
        self.assertIn(os.path.realpath(last), prune.registered(os.path.join(r, "state")))
        self.assertRegex(seen, r"read_artifact:map\[[^\n]*source:ref ", "read_artifact re-hashed the reference")
        # The driver's steps after aos: prune, then the gate.
        rec = prune.prune(r, keep_last=1)
        kept = {os.path.basename(k["path"]): k["why"] for k in rec["kept"]}
        self.assertEqual(kept["step_00000006.pt"], "newest")
        landlock = types.SimpleNamespace(confine=lambda read, out, gpu: (lambda: None), rules=lambda *a, **k: [], OUTPUT=0)
        import memcap as real
        stub = types.SimpleNamespace(Nvml=lambda: types.SimpleNamespace(card=lambda u: u, processes=lambda c: []),
                                     NvmlError=real.NvmlError, foreign=real.foreign, Watch=real.Watch, tree=lambda root: {root})
        args = types.SimpleNamespace(round_dir=r, hidden=hidden, out=os.path.join(r, "gate"),
                                     verdict=os.path.join(S, "campaigns", "e2e", "public", "verdicts", "01-1.json"),
                                     scores=os.path.join(hidden, "scores-01-1.json"), python=sys.executable,
                                     uuid="GPU-0123abcd-0000", limit_mib=9000, timeout=300, hf_home="", device="cpu")
        args.sockfilter = os.path.join(self.dir, "sockfilter")  # pass-through: macOS has no seccomp
        with open(args.sockfilter, "w") as f:
            f.write('#!/bin/sh\n[ "$1" = __aos_socket_filter_exec ] || exit 2\nshift\n'
                    'if [ "$1" = --devices ]; then shift 2; fi\nexec "$@"\n')
        os.chmod(args.sockfilter, 0o755)
        res = gate.run(args, memcap=stub, landlock=landlock)
        self.assertEqual(res["status"], "accepted", res.get("reason"))


    def short_tmp(self) -> str:
        """aos's TMPDIR, short as campaign.sh makes it: aos's scratch root, and so a run's TMPDIR, is made under it.
        A socket's path must fit 104 bytes on macOS: torch's shm manager listens at
        $TMPDIR/torch-shm-dir-XXXXXX/manager.sock, which the per-user /var/folders temp dir is too long for."""
        d = tempfile.mkdtemp(prefix="e2e-", dir="/tmp")
        self.addCleanup(shutil.rmtree, d, True)
        return d


if __name__ == "__main__":
    unittest.main()
