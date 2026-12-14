"""Tests for the node scripts: job.sh, submit.sh and build_env.sh in their dry runs, with stub tools."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(ROOT))
CLEAN = {k: v for k, v in os.environ.items()
         if not k.startswith(("AOS_", "ANTHROPIC_", "OPENAI_", "CUDA_", "HF_"))}
QUIET_OK = "2026-12-04T12:00:00-08:00"   # far from both windows
NEAR_WINDOW = "2026-12-04T05:30:00-08:00"  # 06:00-07:00 is 30 minutes away


def stub(path: str, body: str) -> None:
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + body + "\n")
    os.chmod(path, 0o755)


class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.scratch = os.path.join(self.dir, "s")
        os.makedirs(self.scratch)
        os.symlink(REPO, os.path.join(self.scratch, "code"))
        self.bin = os.path.join(self.dir, "bin")
        os.makedirs(self.bin)
        stub(os.path.join(self.bin, "nvidia-smi"), 'printf "%s\\n" "0, GPU-0123abcd-0000, NVIDIA Campaign GPU" '
             '"1, GPU-99999999-0000, NVIDIA Second GPU"')
        stub(os.path.join(self.bin, "ray"), 'echo ray "$@"')

    def tearDown(self):
        shutil.rmtree(self.dir)

    def env(self, **kw):
        e = dict(CLEAN, PATH=self.bin + ":" + CLEAN["PATH"], AOS_CH14_SCRATCH=self.scratch)
        e.update(kw)
        return e

    def job(self, *args, **kw):
        env = self.env(AOS_CH14_DRY_RUN="1", CUDA_VISIBLE_DEVICES="0", AOS_GPU_NAME="NVIDIA_Campaign_GPU",
                       AOS_CH14_NOW=QUIET_OK)
        env.update(kw)
        return subprocess.run(["bash", os.path.join(ROOT, "node", "job.sh"), *args], env=env,
                              capture_output=True, text=True)

    def submit(self, *args, **kw):
        if not shutil.which("zsh"):
            self.skipTest("submit.sh is a zsh script, run from the Mac; this host has no zsh")
        env = self.env(AOS_RAY=os.path.join(self.bin, "ray"), AOS_RAY_ADDRESS="http://ray.invalid:8265",
                       AOS_RAY_RESOURCES='{"vram_mib":8500,"host_x":0.001}', AOS_GPU_NAME="NVIDIA_Campaign_GPU",
                       AOS_CH14_NOW=QUIET_OK)
        env.update(kw)
        return subprocess.run(["zsh", os.path.join(ROOT, "node", "submit.sh"), *args], env=env,
                              capture_output=True, text=True)

    def test_sizing_runs_under_the_cap_on_the_card_by_uuid(self):
        r = self.job("s1a", "sizing")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        # Ray named the card by index ("0"): sizing gets it by UUID, so CUDA sees that card and no other.
        self.assertIn("CUDA_VISIBLE_DEVICES=GPU-0123abcd-0000", out)
        for part in ("HF_HUB_OFFLINE=1", "cardrun.py --uuid GPU-0123abcd-0000", "python3 -I -B",
                     "--limit-mib 9000", "--timeout 5400", "sizing.py --out", "--vram-limit-mib 9000",
                     "--deadline 5340", "/runs/sizing/s1a/report.json", "/envs/flowkpt/bin/python"):
            self.assertIn(part, out)
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "runs")), "a dry run makes no run directory")

    def test_the_card_by_uuid_or_index_and_its_name_by_substring(self):
        for dev in ("GPU-0123abcd-0000", "0"):
            r = self.job("s1a", "sizing", CUDA_VISIBLE_DEVICES=dev, AOS_GPU_NAME="Campaign_GPU")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("--uuid GPU-0123abcd-0000", r.stdout)
        r = self.job("s1a", "sizing", CUDA_VISIBLE_DEVICES="GPU-99999999-0000")
        self.assertEqual(r.returncode, 2, "the second GPU is not the card asked for")
        for dev in ("GPU-0123abcd-0000,GPU-99999999-0000", "GPU-ffffffff-0000", "7", ""):
            self.assertEqual(self.job("s1a", "sizing", CUDA_VISIBLE_DEVICES=dev).returncode, 2, dev)

    def test_sizing_refuses_another_card_a_window_and_a_used_name(self):
        self.assertEqual(self.job("s1a", "sizing", AOS_GPU_NAME="Tesla_T4").returncode, 2)
        self.assertEqual(self.job("s1a", "sizing", CUDA_VISIBLE_DEVICES="0,1").returncode, 2)
        self.assertEqual(self.job("s1a", "sizing", AOS_CH14_NOW=NEAR_WINDOW).returncode, 3)
        os.makedirs(os.path.join(self.scratch, "runs", "sizing", "s1a"))
        self.assertEqual(self.job("s1a", "sizing").returncode, 2)
        self.assertEqual(self.job("Bad_Name", "sizing").returncode, 2)

    def test_build_runs_build_env_under_timeout(self):
        r = self.job("b1", "build", "dino")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("timeout --signal=TERM --kill-after=60 3600", r.stdout)
        self.assertIn("env/build_env.sh dino", r.stdout)
        self.assertEqual(self.job("b1", "build", "everything").returncode, 2)

    def test_prep_runs_the_converter_on_a_python_with_scipy(self):
        r = self.job("p1", "prep", AOS_CH14_BASE_PYTHON="/x/envs/tet/bin/python", AOS_CH14_W3D="/raw/w3d")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("/x/envs/tet/bin/python -I", "hidden/prep_300w.py", "--w3d /raw/w3d", "/data/staging/ibug",
                     "/data/private/300W ", "/data/300W-prep", "/runs/prep/p1.json"):
            self.assertIn(part, r.stdout)
        r = self.submit("p1", "prep", AOS_CH14_BASE_PYTHON="/x/envs/tet/bin/python")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("num-gpus", r.stdout)
        self.assertIn("AOS_CH14_BASE_PYTHON=/x/envs/tet/bin/python", r.stdout)
        self.assertIn("job.sh p1 prep", r.stdout)
        self.assertEqual(self.submit("p1", "prep", AOS_CH14_W3D="relative/path").returncode, 2)

    def test_place(self):
        r = self.job("pl1", "place", AOS_CH14_VW_EXCLUDE="/x/exclude.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("/envs/flowkpt/bin/python -I", "hidden/place.py --scratch", "/data/300W-prep",
                     "/data/300VW/300VW_Dataset_2015_12_14/ReadMe.txt", "--vw-exclude /x/exclude.json"):
            self.assertIn(part, r.stdout)
        self.assertNotIn("--final", r.stdout)
        # --final is the final grade's cut: place_frames.py, from the placed jpg frames, as the gate's.
        r = self.job("pl1", "place", "--final")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("/envs/flowkpt/bin/python -I -B", "hidden/place_frames.py --scratch", "--final",
                     "--data-300w " + self.scratch + "/data/300W-prep",
                     "--data-300vw " + self.scratch + "/data/300VW/300VW_Dataset_2015_12_14"):
            self.assertIn(part, r.stdout)
        for absent in ("hidden/place.py", "--extract", "--frames", "--vw-"):
            self.assertNotIn(absent, r.stdout)
        self.assertEqual(self.job("pl1", "place", "--everything").returncode, 2)
        r = self.submit("pl1", "place", "--final")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("job.sh pl1 place --final", r.stdout)
        self.assertNotIn("num-gpus", r.stdout)
        r = self.submit("pl1", "place")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--entrypoint-memory 8589934592", r.stdout)
        self.assertIn("job.sh pl1 place", r.stdout)

    def test_unpack_and_the_default_roots(self):
        r = self.job("u1", "unpack")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("python3 -I", "node/unpack.py --raw", "/data/raw --sums", "node/raw.sha256 --data"):
            self.assertIn(part, r.stdout)
        r = self.submit("u1", "unpack", AOS_CH14_RAW_SUMS="/x/sums.txt")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("AOS_CH14_RAW_SUMS=/x/sums.txt", r.stdout)
        self.assertNotIn("num-gpus", r.stdout)
        r = self.job("pl2", "place")
        self.assertIn("--vw-extra", r.stdout)
        self.assertIn("/data/300VW-extra", r.stdout)
        r = self.job("s1b", "sizing")
        self.assertIn("/data/300W-prep", r.stdout)
        self.assertIn("/data/300VW/300VW_Dataset_2015_12_14", r.stdout)

    def test_frames(self):
        r = self.job("f1", "frames")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("hidden/place_frames.py --scratch", "/data/300VW-frames --extract", "/data/300W-prep",
                     "/data/300VW/300VW_Dataset_2015_12_14", "-I -B"):
            self.assertIn(part, r.stdout)
        r = self.submit("f1", "frames")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("job.sh f1 frames", r.stdout)
        self.assertNotIn("num-gpus", r.stdout)

    def test_campaign(self):
        r = self.job("c1", "campaign", "p1a", "3", CUDA_VISIBLE_DEVICES="GPU-0123abcd-0000")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("AOS_CH14_UUID=GPU-0123abcd-0000", r.stdout)
        self.assertIn("campaign/campaign.sh p1a 3", r.stdout)
        self.assertEqual(self.job("c1", "campaign", "p1a").returncode, 2)
        live = dict(AOS_BIN="/x/aos", AOS_LLM_BASE_URL="http://model.invalid:8000", AOS_LLM_MODEL="m",
                    AOS_CH14_ARM="B", AOS_CH14_ROUND_GPU_SECONDS="1800")
        self.assertEqual(self.submit("c1", "campaign", "p1a", "3", **live).returncode, 2, "live needs the key file")
        r = self.submit("c1", "campaign", "p1a", "3", AOS_LLM_KEY_FILE="/x/key", **live)
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("--entrypoint-num-gpus 1", "AOS_LLM_KEY_FILE=/x/key", "AOS_CH14_ARM=B", "AOS_CH14_ROUND_GPU_SECONDS=1800",
                     "job.sh c1 campaign p1a 3"):
            self.assertIn(part, r.stdout)
        r = self.submit("c1", "campaign", "p1a", "3", AOS_CH14_MODE="scripted", **live)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("KEY_FILE", r.stdout)

    def test_preflight(self):
        r = self.job("p1", "preflight", "s1", "a-clean", "b-clean", AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("AOS_CH14_UUID=GPU-0123abcd-0000", "campaign/preflight.py --scratch", "--set s1",
                     "/runs/preflight/s1", "--case a-clean --case b-clean"):
            self.assertIn(part, r.stdout)
        r = self.submit("p1", "preflight", "s1", AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("job.sh p1 preflight s1", r.stdout)
        self.assertEqual(self.submit("p1", "preflight", "s1").returncode, 2, "needs AOS_BIN")

    def test_suite_runs_its_cuda_tests_on_the_jobs_card_only(self):
        for dev in ("0", "GPU-0123abcd-0000"):
            r = self.job("t1", "suite", CUDA_VISIBLE_DEVICES=dev, AOS_BIN="/x/aos")
            self.assertEqual(r.returncode, 0, r.stderr)
            for part in ("CUDA_VISIBLE_DEVICES=GPU-0123abcd-0000", "AOS_TEST_GPU_UUID=GPU-0123abcd-0000",
                         "timeout --signal=TERM --kill-after=60 3600", "/envs/flowkpt/bin/python -B -m unittest discover -v -s",
                         "/bench/ch14-flowkpt/tests"):
                self.assertIn(part, r.stdout)
            self.assertIn(f"job: card: Ray's CUDA_VISIBLE_DEVICES={dev} -> GPU-0123abcd-0000 (NVIDIA Campaign GPU)",
                          r.stderr)
        for dev in ("0,1", "GPU-0123abcd-0000,GPU-99999999-0000", ""):
            self.assertEqual(self.job("t1", "suite", CUDA_VISIBLE_DEVICES=dev, AOS_BIN="/x/aos").returncode, 2, dev)
        self.assertNotEqual(self.job("t1", "suite").returncode, 0, "needs AOS_BIN")
        self.assertEqual(self.job("t1", "suite", "extra", AOS_BIN="/x/aos").returncode, 2)
        r = self.submit("t1", "suite", AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("--submission-id ch14-s1-suite-t1", "--entrypoint-num-gpus 1", "AOS_BIN=/x/aos",
                     "AOS_GPU_NAME=NVIDIA_Campaign_GPU", "job.sh t1 suite"):
            self.assertIn(part, r.stdout)
        self.assertEqual(self.submit("t1", "suite").returncode, 2, "needs AOS_BIN")

    def test_examples_runs_the_three_rounds_on_the_jobs_card(self):
        specs = ("ch14-a/03-1:043fa0de", "ch14-b2/02-1:40476c8c", "ch14-b2/04-1:7569fd45")
        r = self.job("e1", "examples", *specs, AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        s = self.scratch
        for part in ("timeout --signal=TERM --kill-after=60 10800", "/envs/flowkpt/bin/python -I -B",
                     "/bench/ch14-flowkpt/figures/examples.py --scratch " + s,
                     f"--out {s}/runs/examples/e1 --work {s}/runs/examples/e1.work",
                     f"--model a-best {s}/campaigns/ch14-a/rounds/03-1 043fa0de",
                     f"--model b-best {s}/campaigns/ch14-b2/rounds/02-1 40476c8c",
                     f"--model b-refused {s}/campaigns/ch14-b2/rounds/04-1 7569fd45",
                     "--uuid GPU-0123abcd-0000", f"--hf-home {s}/hf", "--sockfilter /x/aos"):
            self.assertIn(part, r.stdout)
        self.assertIn("job: card: Ray's CUDA_VISIBLE_DEVICES=0 -> GPU-0123abcd-0000", r.stderr)
        self.assertEqual(self.job("e1", "examples", *specs[:2], AOS_BIN="/x/aos").returncode, 2)
        self.assertEqual(self.job("e1", "examples", specs[0], specs[1], "ch14-b2/04-1:7569", AOS_BIN="/x/aos").returncode, 2)
        self.assertEqual(self.job("e1", "examples", specs[0], specs[1], "../x/04-1:7569fd45", AOS_BIN="/x/aos").returncode, 2)
        self.assertNotEqual(self.job("e1", "examples", *specs).returncode, 0, "needs AOS_BIN")
        self.assertEqual(self.job("e1", "examples", *specs, AOS_BIN="/x/aos", CUDA_VISIBLE_DEVICES="0,1").returncode, 2)
        os.makedirs(os.path.join(s, "runs", "examples", "e1"))
        self.assertEqual(self.job("e1", "examples", *specs, AOS_BIN="/x/aos").returncode, 2, "never over an output")
        r = self.submit("e1", "examples", *specs, AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("--submission-id ch14-s1-examples-e1", "--entrypoint-num-gpus 1", "AOS_BIN=/x/aos",
                     "AOS_GPU_NAME=NVIDIA_Campaign_GPU", "job.sh e1 examples " + " ".join(specs)):
            self.assertIn(part, r.stdout)
        self.assertEqual(self.submit("e1", "examples", *specs).returncode, 2, "needs AOS_BIN")
        self.assertEqual(self.submit("e1", "examples", specs[0], specs[1], "x;y", AOS_BIN="/x/aos").returncode, 2)

    def test_final_grade_runs_one_candidate_on_the_jobs_card(self):
        spec = "ch14-a/03-1:043fa0de0123abcd"
        r = self.job("fg1", "final-grade", spec, AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        s = self.scratch
        for part in ("timeout --signal=TERM --kill-after=60 7800", "/envs/flowkpt/bin/python -I -B",
                     "/bench/ch14-flowkpt/hidden/final_grade.py --scratch " + s, "--round ch14-a/03-1",
                     "--sha 043fa0de0123abcd", f"--out {s}/hidden/final-grade/fg1", "--uuid GPU-0123abcd-0000",
                     f"--hf-home {s}/hf", "--sockfilter /x/aos", "--timeout 7200"):
            self.assertIn(part, r.stdout)
        self.assertNotIn("CUDA_VISIBLE_DEVICES=", r.stdout, "the child's card is set by gate.run_predictor, by UUID")
        self.assertIn("job: card: Ray's CUDA_VISIBLE_DEVICES=0 -> GPU-0123abcd-0000", r.stderr)
        r = self.job("fg1", "final-grade", spec, AOS_BIN="/x/aos", AOS_CH14_FINAL_SECONDS="3600")
        self.assertIn("--timeout 3600", r.stdout)
        for bad in ("ch14-a/03-1:043fa0de", "../x/03-1:043fa0de0123abcd", "ch14-a/03-1"):
            self.assertEqual(self.job("fg1", "final-grade", bad, AOS_BIN="/x/aos").returncode, 2, bad)
        self.assertEqual(self.job("fg1", "final-grade", spec, spec, AOS_BIN="/x/aos").returncode, 2)
        self.assertNotEqual(self.job("fg1", "final-grade", spec).returncode, 0, "needs AOS_BIN")
        self.assertEqual(self.job("fg1", "final-grade", spec, AOS_BIN="/x/aos", CUDA_VISIBLE_DEVICES="0,1").returncode, 2)
        os.makedirs(os.path.join(s, "hidden", "final-grade", "fg1"))
        self.assertEqual(self.job("fg1", "final-grade", spec, AOS_BIN="/x/aos").returncode, 2, "never over an output")
        r = self.submit("fg1", "final-grade", spec, AOS_BIN="/x/aos")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("--submission-id ch14-s1-final-grade-fg1", "--entrypoint-num-gpus 1", "AOS_BIN=/x/aos",
                     "AOS_GPU_NAME=NVIDIA_Campaign_GPU", "AOS_CH14_FINAL_SECONDS=7200", "job.sh fg1 final-grade " + spec):
            self.assertIn(part, r.stdout)
        self.assertEqual(self.submit("fg1", "final-grade", spec).returncode, 2, "needs AOS_BIN")
        self.assertEqual(self.submit("fg1", "final-grade", "x;y", AOS_BIN="/x/aos").returncode, 2)

    def test_submit_sizing_takes_the_card(self):
        r = self.submit("s1a", "sizing")
        self.assertEqual(r.returncode, 0, r.stderr)
        for part in ("--submission-id ch14-s1-sizing-s1a", "--entrypoint-num-gpus 1", "--entrypoint-num-cpus 8",
                     "--entrypoint-memory 17179869184", "AOS_GPU_NAME=NVIDIA_Campaign_GPU",
                     "/code/bench/ch14-flowkpt/node/job.sh s1a sizing"):
            self.assertIn(part, r.stdout)

    def test_submit_build_is_a_cpu_job(self):
        r = self.submit("b1", "build", "flowkpt", AOS_CH14_BASE_PYTHON="/x/envs/tet/bin/python")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("num-gpus", r.stdout)
        self.assertIn('--entrypoint-resources {"host_x":0.001}', r.stdout)
        self.assertIn("AOS_CH14_BASE_PYTHON=/x/envs/tet/bin/python", r.stdout)
        self.assertEqual(self.submit("b1", "build", "flowkpt").returncode, 2, "needs the base python")

    def test_submit_refusals(self):
        self.assertEqual(self.submit("s1a", "sizing", AOS_CH14_NOW=NEAR_WINDOW).returncode, 3)
        self.assertEqual(self.submit("s1a", "sizing", AOS_RAY_RESOURCES='{"vram_mib":4000,"host_x":0.001}').returncode, 2)
        self.assertEqual(self.submit("s1a", "sizing", "extra").returncode, 2)
        self.assertEqual(self.submit("s1a", "train").returncode, 2)

    def test_build_env_dry_runs(self):
        env = self.env(AOS_ENV_DRY_RUN="1", AOS_CH14_BASE_PYTHON="/x/envs/tet/bin/python")
        script = os.path.join(ROOT, "env", "build_env.sh")
        r = subprocess.run(["bash", script, "flowkpt"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("/x/envs/tet/bin/python -m venv --system-site-packages", r.stdout)
        self.assertIn("transformers==4.53.2", r.stdout)
        self.assertIn("constraints: torch==2.7.1+cu128", r.stdout)
        r = subprocess.run(["bash", script, "dino"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("f9e44c814b77203eaa57a6bdbbd535f21ede1415", r.stdout)
        self.assertIn("HF_HUB_OFFLINE=1", r.stdout)
        self.assertIn("dino_flat.py --record", r.stdout)
        self.assertIn("/hf/dinov2-base", r.stdout)
        r = subprocess.run(["bash", script, "dino-flat"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("dino_flat.py --record", r.stdout)
        self.assertNotIn("snapshot_download", r.stdout, "dino-flat downloads nothing")
        r = subprocess.run(["bash", script, "lpips"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)

    def test_entrypoints_are_executable_in_git(self):
        for rel in ("node/job.sh", "node/submit.sh", "node/sync.sh", "env/build_env.sh"):
            path = os.path.join(ROOT, rel)
            self.assertTrue(os.stat(path).st_mode & stat.S_IXUSR, rel)
            ls = subprocess.run(["git", "-C", ROOT, "ls-files", "-s", rel], capture_output=True, text=True).stdout
            if ls:  # once committed, the index must say 100755
                self.assertTrue(ls.startswith("100755"), rel)


if __name__ == "__main__":
    unittest.main()
