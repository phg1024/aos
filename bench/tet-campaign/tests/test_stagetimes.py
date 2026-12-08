"""reference/stagetimes.py (AOS_TET_STAGE_TIMES: the gate checks' stage times, beside their reports) and
campaign/stagerun.py (the serial stage-time run's job script). With test_renderqual's and test_bench's stub pythons:
no torch, no card.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_stagetimes.py'
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "campaign"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402
import prepare  # noqa: E402
import renderqual  # noqa: E402
import stagerun  # noqa: E402
import stagetimes  # noqa: E402
import test_bench  # noqa: E402
import test_renderqual  # noqa: E402

ON = {stagetimes.ENV: "1"}


def without_env():
    env = {k: v for k, v in os.environ.items() if k != stagetimes.ENV}
    return mock.patch.dict(os.environ, env, clear=True)


def stages(part: str, scene: str | None = None, **labels) -> list:
    return [r["stage"] for r in stagetimes.rows() if r.get("part") == part and r.get("scene") == scene
            and all(r.get(k) == v for k, v in labels.items())]


# The fields that move with timing, not with what was judged.
TIMING = ("prepare_seconds",)


def stripped(report: dict) -> dict:
    out = {k: v for k, v in report.items() if k not in TIMING}
    if isinstance(out.get("prepare"), dict):
        out["prepare"] = {k: v for k, v in out["prepare"].items() if k != "seconds"}
    return out


class StageTimesTest(unittest.TestCase):
    def setUp(self):
        stagetimes.reset()

    def test_off_records_and_writes_nothing(self):
        with without_env():
            lap = stagetimes.laps(part="x")
            lap("a")
            self.assertEqual(stagetimes.rows(), [])
            self.assertIsNone(stagetimes.write("/nonexistent/r.json"))
        with mock.patch.dict(os.environ, {stagetimes.ENV: "yes"}):
            self.assertFalse(stagetimes.enabled())  # only "1" turns it on

    def test_on_records_laps_beside_the_report(self):
        import tempfile
        with mock.patch.dict(os.environ, ON), tempfile.TemporaryDirectory() as d:
            lap = stagetimes.laps(part="check", scene="lego")
            lap("one")
            lap("two")
            rows = stagetimes.rows()
            self.assertEqual([(r["stage"], r["part"], r["scene"]) for r in rows],
                             [("one", "check", "lego"), ("two", "check", "lego")])
            self.assertEqual(rows[0]["end"], rows[1]["start"])  # each stage runs from the previous lap
            self.assertTrue(all(r["seconds"] >= 0 and r["end"] >= r["start"] for r in rows))
            path = stagetimes.write(Path(d) / "prepare-lego.json")
            self.assertEqual(path, Path(d) / "prepare-lego.stages.json")
            data = json.loads(path.read_text())
            self.assertEqual((data["pid"], len(data["rows"])), (os.getpid(), 2))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["prepare-lego.stages.json"])
            self.assertIsNone(stagetimes.write(None))  # a check with no report writes none


class GateChecksTest(test_renderqual.Fixture):
    def setUp(self):
        super().setUp()
        stagetimes.reset()

    def prepare_reports(self, tag: str) -> dict:
        reports = {}
        for name, mesh, model in self.scenes:
            reports[name] = prepare.check(self.cand, self.build, self.frozen, (name, mesh, model),
                                          self.base / tag / name, "cpu", test_renderqual.no_confinement([]),
                                          str(self.stub()), health=lambda: True)
        return reports

    def test_the_prepare_check_is_the_same_with_stage_times(self):
        with without_env():
            off = self.prepare_reports("off")
        self.assertEqual(stagetimes.rows(), [])
        with mock.patch.dict(os.environ, ON):
            on = self.prepare_reports("on")
        for name in off:
            self.assertTrue(off[name]["passed"], off[name]["reason"])
            a, b = stripped(off[name]), stripped(on[name])
            self.assertEqual(a.pop("artifact_dir"), str(self.base / "off" / name))
            self.assertEqual(b.pop("artifact_dir"), str(self.base / "on" / name))
            self.assertEqual(a, b)  # the artifact's hash among them
            self.assertEqual(stages("check", name), ["frozen_inputs", "build_verify", "nvml"])
            self.assertEqual(stages("prepare_scene", name),
                             ["binding", "child", "check", "resave", "check_again", "tree_hash", "cleanup"])

    def test_prepared_and_renderqual_record_their_stages(self):
        prepared = self.prepared()
        stagetimes.reset()
        with mock.patch.dict(os.environ, ON):
            report = self.run_check(quick=False, prepared=prepared)
        self.assertTrue(report["passed"], report.get("reason"))
        self.assertEqual(stages("check"), ["setup", "nvml", "scene_lego", "scene_ficus"])
        for name in ("lego", "ficus"):
            self.assertEqual(stages("check_scene", name),
                             ["frozen_inputs", "mesh_load", "poses", "test_split", "artifact", "child_candidate",
                              "child_reference", "compare_fresh", "repeats", "test_views"])
            self.assertEqual(stages("prepared", name), ["read_report", "binding", "tree_hash", "check"])
        # The report is the one an unmeasured run writes: no stage in it.
        self.assertNotIn("stage", json.dumps(report))

    def test_the_mains_write_beside_the_report(self):
        for script, module in (("prepare", prepare), ("renderqual", renderqual)):
            with self.subTest(script=script):
                for env, want in ((ON, True), ({}, False)):
                    stagetimes.reset()
                    report = self.base / f"{script}-{bool(env)}.json"
                    with without_env(), mock.patch.dict(os.environ, env), mock.patch("fitrun.subreaper"), \
                            mock.patch("refcommon.stderr_to_log"), contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO())), \
                            mock.patch.object(module, "check", side_effect=lambda *a, **kw: (
                                stagetimes.laps(part="fake")("stage"), {"passed": True})[1]):
                        args = ["--candidate", "/c", "--build", "/b", "--frozen", "/f", "--scene", "lego:/m:/o",
                                "--report", str(report)]
                        module.main(args + (["--out", "/g/prepared/lego"] if script == "prepare" else []))
                    stages_file = report.with_name(report.stem + ".stages.json")
                    self.assertEqual(stages_file.exists(), want)
                    if want:
                        self.assertEqual(json.loads(stages_file.read_text())["rows"][0]["stage"], "stage")


class SpeedGateTest(test_bench.Tmp):
    def setUp(self):
        super().setUp()
        stagetimes.reset()

    def test_speed_records_its_stages(self):
        import build
        b = self.base / "gate-build"
        self.assertTrue(build.build(self.candidate, b)["passed"])
        prepared = test_bench.BenchTest.prepared(self, b)
        rq = test_bench.BenchTest.renderqual_report(self, prepared)
        scenes = [(s["name"], Path(s["mesh"]), Path(s["model"])) for s in self.scenes]
        work = self.base / "gate-work"
        work.mkdir()
        stagetimes.reset()
        with mock.patch.dict(os.environ, ON), mock.patch.object(bench, "DRIFT", 100.0):
            r = bench.gate(self.candidate, b, self.frozen, scenes, prepared, rq, str(self.stub),
                           test_bench.no_confinement, None, lambda: True, "cpu", workdir=work)
        self.assertTrue(r["passed"], r["reason"])
        self.assertEqual(stages("gate"), ["build_verify", "frozen_values_floors", "nvml"])
        for name in ("lego", "ficus"):
            self.assertEqual(stages("scene_speed", name, spot=True),
                             ["inputs", "artifact", "frames_child", "spot_child", "spot_compare", "reference_child",
                              "reference_compare"])
        self.assertEqual(stages("measure"), ["start_build", "drift_scene"])
        # The drift check: the start package on the first scene, timed with no spot check.
        self.assertEqual(stages("scene_speed", "lego", spot=False), ["inputs", "artifact", "frames_child"])
        # The drift check's own prepare (the start package) records its stages too.
        self.assertIn("child", stages("prepare_scene", "lego"))


class StageRunTest(unittest.TestCase):
    def test_mount_of(self):
        info = ("22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n"
                "30 22 259:1 / /scratch rw,relatime shared:2 - xfs /dev/nvme0n1p1 rw\n"
                "31 22 0:40 / /scratch/tmp\\040x rw - tmpfs tmpfs rw\n")
        self.assertEqual(stagerun.mount_of(Path("/scratch/run/out"), info),
                         {"mount_point": "/scratch", "fstype": "xfs", "source": "/dev/nvme0n1p1"})
        self.assertEqual(stagerun.mount_of(Path("/home/x"), info)["source"], "/dev/sda2")
        self.assertEqual(stagerun.mount_of(Path("/scratch/tmp x/y"), info)["fstype"], "tmpfs")
        self.assertEqual(stagerun.mount_of(Path("/scratchy"), info)["mount_point"], "/")

    def test_proc_readings(self):
        self.assertEqual(stagerun.meminfo_total_kb("MemTotal:       65843560 kB\nMemFree: 1 kB\n"), 65843560)
        before = stagerun.cpu_times("cpu  9 0 9 9 0 0 0 0 0 0\ncpu0 10 0 10 80 0 0 0 0 0 0\ncpu1 0 0 0 100 0 0 0 0 0 0\n")
        after = stagerun.cpu_times("cpu  9 0 9 9 0 0 0 0 0 0\ncpu0 60 0 10 130 0 0 0 0 0 0\ncpu1 0 0 0 100 0 0 0 0 0 0\n")
        self.assertEqual(stagerun.cpu_shares(before, after), {"cpu0": 0.5, "cpu1": 0.0})
        self.assertEqual(stagerun.proc_stat("41 (python3 (x) y) S 7 41 41 0 -1 0 0 0 0 0 120 30 0 0 20 0 1 0"),
                         ("python3 (x) y", 7, 150))
        self.assertEqual(stagerun.descendants(1, {1: 0, 2: 1, 3: 2, 4: 9, 5: 3}), {1, 2, 3, 5})
        self.assertEqual(stagerun.io_bytes("rchar: 5\nread_bytes: 4096\nwrite_bytes: 8192\n"),
                         {"read_bytes": 4096, "write_bytes": 8192})
        self.assertEqual((stagerun.io_bytes(None), stagerun.rss_kb("VmRSS:\t  2048 kB\n"), stagerun.rss_kb(None)),
                         ({}, 2048, None))

    def test_a_sample_from_a_fake_proc(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            proc = Path(d)
            (proc / "stat").write_text("cpu0 10 0 10 80 0 0 0 0 0 0\n")
            for pid, ppid, comm in ((100, 1, "stagerun"), (101, 100, "python3"), (200, 1, "other")):
                (proc / str(pid)).mkdir()
                (proc / str(pid) / "stat").write_text(f"{pid} ({comm}) S {ppid} 0 0 0 0 0 0 0 0 0 100 0 0 0")
                (proc / str(pid) / "status").write_text("VmRSS:\t 512 kB\n")
            (proc / "101" / "io").write_text("read_bytes: 1\nwrite_bytes: 2\n")
            sampler = stagerun.Sampler(proc / "samples.jsonl", 0.01, 100, proc=str(proc), clock=lambda: 5.0)
            first = sampler.sample()
            (proc / "stat").write_text("cpu0 60 0 10 130 0 0 0 0 0 0\n")
            (proc / "101" / "stat").write_text("101 (python3) S 100 0 0 0 0 0 0 0 0 0 300 0 0 0")
            second = sampler.sample()
        self.assertNotIn("cpu", first)
        self.assertEqual(second["cpu"], {"cpu0": 0.5})
        self.assertEqual([p["pid"] for p in second["procs"]], [100, 101])  # this job's, not another's
        child = second["procs"][1]
        self.assertEqual((child["comm"], child["rss_kb"], child["read_bytes"], child["write_bytes"]),
                         ("python3", 512, 1, 2))
        self.assertEqual(child["cpu_s"], round(200 / sampler.hz, 2))

    def test_the_commands_are_the_gates(self):
        scenes = ["lego:/f/meshes/lego.npz:/m/lego.npz", "ship:/h/ship/mesh.npz:/h/ship/model.npz"]
        checks = stagerun.commands("/env/bin/python3", Path("/ref"), Path("/k/candidate"), Path("/k/build"),
                                   Path("/f"), scenes, ["lego=/t/lego", "ship=/t/ship"], "/b/photo.json", Path("/o/gate"))
        self.assertEqual([n for n, _ in checks], ["prepare-lego", "prepare-ship", "renderqual", "speed"])
        built = ["--candidate", "/k/candidate", "--build", "/k/build", "--frozen", "/f"]
        self.assertEqual(checks[0][1], ["/env/bin/python3", "-I", "/ref/prepare.py", *built, "--scene", scenes[0],
                                        "--out", "/o/gate/prepared/lego", "--report", "/o/gate/prepare-lego.json"])
        prepared = ["--prepared", "lego=/o/gate/prepare-lego.json", "--prepared", "ship=/o/gate/prepare-ship.json"]
        scene_args = ["--scene", scenes[0], "--scene", scenes[1]]
        self.assertEqual(checks[2][1], ["/env/bin/python3", "-I", "/ref/renderqual.py", *built, *scene_args, *prepared,
                                        "--photos", "lego=/t/lego", "--photos", "ship=/t/ship",
                                        "--photo-bar", "/b/photo.json", "--report", "/o/gate/renderqual.json"])
        self.assertEqual(checks[3][1], ["/env/bin/python3", "-I", "/ref/bench.py", "--gate", *built, *scene_args,
                                        *prepared, "--renderqual", "/o/gate/renderqual.json",
                                        "--report", "/o/gate/speed.json"])

    def test_the_overlap_commands(self):
        scenes = ["lego:/f/meshes/lego.npz:/m/lego.npz", "ship:/h/ship/mesh.npz:/h/ship/model.npz"]
        serial = stagerun.commands("/py", Path("/ref"), Path("/k/c"), Path("/k/b"), Path("/f"), scenes, ["lego=/t"],
                                   "/b.json", Path("/o/gate"))
        checks = stagerun.commands("/py", Path("/ref"), Path("/k/c"), Path("/k/b"), Path("/f"), scenes, ["lego=/t"],
                                   "/b.json", Path("/o/gate"), overlap=True)
        self.assertEqual([n for n, _ in checks], ["prepare", "renderqual", "speed"])
        self.assertEqual(checks[0][1], ["/py", "-I", "/ref/prepare_all.py", "--candidate", "/k/c", "--build", "/k/b",
                                        "--frozen", "/f", "--scene", scenes[0], "--scene", scenes[1],
                                        "--out", "/o/gate/prepared", "--report", "/o/gate/prepare.json"])
        self.assertEqual(checks[1:], serial[2:])  # renderqual and speed read the same per-scene reports

    def test_main(self):
        import tempfile
        argv = ["--candidate", "/k/c", "--build", "/k/b", "--frozen", "/f", "--scene", "lego:/m:/o",
                "--photos", "lego=/t", "--photo-bar", "/b.json", "--interval", "0.05"]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            calls = []

            def runner(argv, env, **kw):
                calls.append((argv[2].rsplit("/", 1)[1], env.get(stagetimes.ENV)))
                return subprocess.CompletedProcess(argv, 1 if "bench.py" in argv[2] else 0)
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(stagerun.main(argv + ["--out", str(out)], runner=runner, nvml=None), 2)
            self.assertFalse(out.exists())
            printed = io.StringIO()
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-1234"}), contextlib.redirect_stdout(printed), \
                    mock.patch.object(stagerun, "open_nvml", return_value=None):
                self.assertEqual(stagerun.main(argv + ["--out", str(out)], runner=runner), 0)
            self.assertEqual(calls, [("prepare.py", "1"), ("renderqual.py", "1"), ("bench.py", "1")])
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(json.loads(printed.getvalue()), summary)
            self.assertEqual([(c["check"], c["exit"]) for c in summary["checks"]],
                             [("prepare-lego", 0), ("renderqual", 0), ("speed", 1)])
            host = json.loads((out / "host.json").read_text())
            self.assertEqual((host["gpu"], host["card_error"]), ("GPU-1234", "NVML unavailable"))
            self.assertGreaterEqual(len((out / "samples.jsonl").read_text().splitlines()), 2)
            self.assertTrue((out / "gate").is_dir())
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-1234"}), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(stagerun.main(argv + ["--out", str(out)], runner=runner, nvml=None), 2)  # exists


if __name__ == "__main__":
    unittest.main()
