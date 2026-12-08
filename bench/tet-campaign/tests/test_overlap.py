"""The overlap (Ch 15 intervention (a)): childrun's card lock, prepare_all.py's gate check `prepare` over the scenes
at once, and outcome.py and make_workflow's overlap template. No torch, no card: test_renderqual's stub python for
the prepare child, and a stand-in prepare.py that calls prepare.check with it.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_overlap.py'
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(CAMPAIGN / "campaign"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import childrun  # noqa: E402
import make_workflow  # noqa: E402
import outcome  # noqa: E402
import prepare  # noqa: E402
import prepare_all  # noqa: E402
import refcommon  # noqa: E402
import stagetimes  # noqa: E402
import test_renderqual  # noqa: E402

# A process that takes the card lock, holds it for a moment, and prints when it held it.
HOLDER = """
import json, sys, time
sys.path.insert(0, {reference!r})
import childrun
fd = childrun.card_lock("holder")
start = time.time()
time.sleep(0.3)
end = time.time()
childrun.card_unlock(fd)
print(json.dumps([start, end]))
"""

# prepare.py's CLI, run as the gate runs it, with the stub python for the child and no confinement.
STAND_IN = """
import sys
sys.path.insert(0, {reference!r})
sys.path.insert(0, {tests!r})
import prepare, test_renderqual
real = prepare.check
prepare.check = lambda c, b, f, s, o, device: real(c, b, f, s, o, "cpu", test_renderqual.no_confinement([]),
                                                   {stub!r}, health=lambda: True)
sys.exit(prepare.main(sys.argv[1:]))
"""

# Timing fields: the parent's clocks, which differ between any two runs.
TIMING = ("prepare_seconds",)


def stripped(report: dict) -> dict:
    """A prepare report without its timing fields and its paths (each run writes its own directory)."""
    out = {k: v for k, v in report.items() if k not in TIMING + ("artifact_dir",)}
    if isinstance(out.get("prepare"), dict):
        out["prepare"] = {k: v for k, v in out["prepare"].items() if k != "seconds"}
    return out


def locked(path: Path) -> bool:
    """Whether another holder has the lock at path now."""
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


class CardLockTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unset_takes_no_lock(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(childrun.CARD_LOCK, None)
            self.assertIsNone(childrun.card_lock("x"))
            childrun.card_unlock(None)
        self.assertEqual(list(self.base.iterdir()), [])

    def test_holders_never_overlap(self):
        lock = self.base / "card.lock"
        script = self.base / "holder.py"
        script.write_text(HOLDER.format(reference=str(CAMPAIGN / "reference")))
        env = {**os.environ, childrun.CARD_LOCK: str(lock), "PYTHONDONTWRITEBYTECODE": "1"}
        procs = [subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE) for _ in range(4)]
        spans = sorted(json.loads(p.communicate()[0]) for p in procs)
        self.assertEqual(len(spans), 4)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end, start)

    def test_a_piped_child_holds_it_from_before_it_starts_until_it_is_reaped(self):
        fx = test_renderqual.Fixture("setUp")
        fx.setUp()
        self.addCleanup(fx.tearDown)
        lock = self.base / "card.lock"
        lock.touch()
        seen = []
        work = self.base / "work"
        (work / "artifact").mkdir(parents=True)
        name, mesh, model = fx.scenes[0]
        spec = {"build": str(fx.build), "mesh": str(mesh), "params": str(model), "device": "cpu",
                "out": str(work), "artifact": str(work / "artifact")}
        real = childrun.Piped.__init__

        def init(piped, *a, **kw):
            real(piped, *a, **kw)
            seen.append(locked(lock))  # the child started: the lock is held

        with mock.patch.dict(os.environ, {childrun.CARD_LOCK: str(lock)}), \
                mock.patch.object(childrun.Piped, "__init__", init):
            run = childrun.prepare(str(fx.stub()), spec, [], work, None, None, test_renderqual.no_confinement([]),
                                   60.0)
        self.assertEqual((run["status"], run["error"]), (0, None))
        self.assertEqual(seen, [True])
        self.assertFalse(locked(lock))  # released after the reap

    def test_the_lock_waits_outside_the_childs_clock(self):
        fx = test_renderqual.Fixture("setUp")
        fx.setUp()
        self.addCleanup(fx.tearDown)
        lock = self.base / "card.lock"
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        work = self.base / "work"
        (work / "artifact").mkdir(parents=True)
        name, mesh, model = fx.scenes[0]
        spec = {"build": str(fx.build), "mesh": str(mesh), "params": str(model), "device": "cpu",
                "out": str(work), "artifact": str(work / "artifact")}
        import threading
        threading.Timer(0.5, os.close, [fd]).start()
        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {childrun.CARD_LOCK: str(lock)}):
            run = childrun.prepare(str(fx.stub()), spec, [], work, None, None,
                                   test_renderqual.no_confinement([]), 60.0)
        self.assertGreaterEqual(time.monotonic() - t0, 0.5)
        self.assertEqual(run["status"], 0)
        self.assertLess(run["seconds"], time.monotonic() - t0 - 0.4)


class PrepareAllTest(test_renderqual.Fixture):
    def stand_in(self, behaviour: str = "") -> Path:
        path = self.base / f"prepare-stand-in-{behaviour or 'plain'}.py"
        path.write_text(STAND_IN.format(reference=str(CAMPAIGN / "reference"),
                                        tests=str(Path(__file__).resolve().parent), stub=str(self.stub(behaviour))))
        return path

    def specs(self) -> list:
        return [f"{n}:{m}:{o}" for n, m, o in self.scenes]

    def run_all(self, gate: Path, behaviour: str = "", env: dict | None = None) -> dict:
        with mock.patch.dict(os.environ, {"PYTHONDONTWRITEBYTECODE": "1", **(env or {})}):
            return prepare_all.check(str(self.cand), str(self.build), str(self.frozen), self.specs(),
                                     gate / "prepared", gate, "cpu", script=self.stand_in(behaviour))

    def test_the_reports_are_the_serial_gates(self):
        serial = {}
        for name, mesh, model in self.scenes:
            serial[name] = prepare.check(self.cand, self.build, self.frozen, (name, mesh, model),
                                         self.base / "serial" / "prepared" / name, "cpu",
                                         test_renderqual.no_confinement([]), str(self.stub()), health=lambda: True)
        gate = self.base / "gate"
        report = self.run_all(gate, env={stagetimes.ENV: "1"})
        self.assertTrue(report["passed"], report)
        self.assertEqual((report["check"], report["reason"], report["infrastructure"]), ("prepare", "", None))
        self.assertEqual(sorted(report["scenes"]), sorted(serial))
        for name, row in report["scenes"].items():
            path = gate / f"prepare-{name}.json"
            self.assertEqual((row["report"], row["report_sha256"], row["passed"], row["exit_code"]),
                             (str(path), refcommon.file_sha256(path), True, 0))
            got = json.loads(path.read_text())
            self.assertEqual(stripped(got), stripped(serial[name]), name)
            self.assertEqual(got["artifact_dir"], str(gate / "prepared" / name))
            self.assertEqual(refcommon.tree_hash(gate / "prepared" / name), got["artifact_sha256"])
            # Each prepare took the card lock for its child.
            rows = json.loads(stagetimes.path_for(path).read_text())["rows"]
            self.assertEqual([r["stage"] for r in rows if r.get("part") == "card_lock"], ["wait"])
        # The lock file is gone; what is left is the serial gate's: each scene's report, its log and its artifact.
        left = sorted(p.name for p in gate.iterdir())
        self.assertEqual(left, sorted(["prepared", *(f"prepare-{n}{s}" for n in serial
                                                     for s in (".json", ".json.log", ".stages.json"))]))

    def test_a_refused_scene(self):
        report = self.run_all(self.base / "gate", "crash")
        self.assertFalse(report["passed"])
        self.assertTrue(report["reason"].startswith("lego: prepare: "), report["reason"])
        self.assertIsNone(report["infrastructure"])
        self.assertEqual({r["passed"] for r in report["scenes"].values()}, {False})
        self.assertEqual({r["exit_code"] for r in report["scenes"].values()}, {1})

    def test_a_prepare_that_dies_without_a_report(self):
        gate = self.base / "gate"
        script = self.base / "dies.py"
        script.write_text("import sys\nsys.exit(3)\n")
        report = prepare_all.check(str(self.cand), str(self.build), str(self.frozen), self.specs(),
                                   gate / "prepared", gate, "cpu", script=script)
        self.assertFalse(report["passed"])
        self.assertEqual(report["infrastructure"], "prepare-lego wrote no report (exit status 3)")
        self.assertEqual(report["reason"], "lego: prepare-lego wrote no report (exit status 3)")
        self.assertIsNone(report["scenes"]["ficus"]["report_sha256"])

    def test_a_scene_twice(self):
        report = prepare_all.check("c", "b", "f", ["lego:a:b", "lego:c:d"], self.base / "p", self.base / "g")
        self.assertEqual((report["passed"], report["reason"]), (False, "a scene is given twice: ['lego', 'lego']"))

    def test_the_cli(self):
        with mock.patch("fitrun.subreaper") as sub, mock.patch("refcommon.stderr_to_log"), \
                mock.patch.object(prepare_all, "check", return_value={"passed": True}) as check, \
                mock.patch("refcommon.report_to") as to:
            rc = prepare_all.main(["--candidate", "/c", "--build", "/b", "--frozen", "/f", "--scene", "lego:/m:/o",
                                   "--scene", "ficus:/m2:/o2", "--out", "/g/prepared", "--report", "/g/prepare.json"])
        self.assertEqual((rc, sub.call_count), (0, 1))
        self.assertEqual(check.call_args.args, ("/c", "/b", "/f", ["lego:/m:/o", "ficus:/m2:/o2"],
                                                Path("/g/prepared"), Path("/g"), "cuda"))
        self.assertEqual(to.call_args.args[1], "/g/prepare.json")


class OverlapOutcomeTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.rd = Path(self.tmp.name)
        for d in ("state/artifacts/payloads", "verification/gate", "bench", "coordinator"):
            (self.rd / d).mkdir(parents=True)
        (self.rd / "bench" / "record.json").write_text(json.dumps({"status": "measured", "speedup": 2.5}))
        self.gate = self.rd / "verification" / "gate"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name: str, report: dict) -> str:
        data = refcommon.report_bytes(report)
        (self.gate / f"{name}.json").write_bytes(data)
        return data

    def verdict(self, failed_scene: str | None = None, status: str = "pass", infrastructure: tuple = (None, None)):
        import hashlib
        rows = {}
        for scene in outcome.SCENES:
            ok = scene != failed_scene
            cause = infrastructure[1] if scene == infrastructure[0] else None
            data = self.write(f"prepare-{scene}", {"passed": ok, "scene": scene, "prepare_seconds": 1.5,
                                                   "artifact": {"tets": 9}, "artifact_sha256": scene[0] * 64,
                                                   "reason": "" if ok else "prepare: boom", "infrastructure": cause})
            rows[scene] = {"report": str(self.gate / f"prepare-{scene}.json"), "passed": ok, "exit_code": int(not ok),
                           "report_sha256": hashlib.sha256(data).hexdigest(), "reason": "" if ok else "prepare: boom",
                           "infrastructure": None}
        reports = {"archive": {"candidate_sha256": "c1", "work": {"sha256": "w1"}},
                   "prepare": {"check": "prepare", "passed": failed_scene is None, "scenes": rows,
                               "reason": f"{failed_scene}: prepare: boom" if failed_scene else "",
                               "infrastructure": None},
                   "renderqual": {"refused_by": None, "scenes": {}},
                   "speed": {"passed": True, "speedup": 3.0, "scenes": {}}}
        checks = []
        for name in outcome.OVERLAP_CHECKS:
            data = self.write(name, reports.get(name, {"ok": True}))
            passed = not (name == "prepare" and failed_scene)
            checks.append({"name": name, "passed": passed, "exit_code": int(not passed),
                           "output_sha256": refcommon.gate_output_sha256(data)})
        payload = {"status": status, "reason": "r", "checks": checks, "work_at_gate": {"sha256": "w1"}}
        (self.rd / "state" / "artifacts" / "payloads" / "art-000009.json").write_text(json.dumps(payload))
        (self.rd / "state" / "artifacts" / "index.json").write_text(json.dumps({
            "art-000009": {"id": "art-000009", "type": "verification"}}))

    def test_accepted(self):
        self.verdict()
        o = outcome.classify(self.rd, 0, "c1")
        self.assertEqual((o["outcome"], o["speedup"]), ("accepted", 3.0), o.get("cause"))
        self.assertEqual(o["artifacts"], {s: s[0] * 64 for s in outcome.SCENES})
        self.assertEqual(o["prepare"]["ship"], {"passed": True, "prepare_seconds": 1.5, "artifact": {"tets": 9}})

    def test_a_scene_report_not_the_one_bound(self):
        self.verdict()
        path = self.gate / "prepare-ship.json"
        path.write_bytes(path.read_bytes().replace(b"1.5", b"0.5"))
        o = outcome.classify(self.rd, 0, "c1")
        self.assertEqual((o["outcome"], o["cause"]),
                         ("pipeline", "the saved report of prepare-ship is not the one gate check prepare bound"))
        path.unlink()
        self.assertEqual(outcome.classify(self.rd, 0, "c1")["outcome"], "pipeline")

    def test_refused_by_a_scene_as_the_serial_gate_names_it(self):
        self.verdict("ficus", status="fail")
        o = outcome.classify(self.rd, 1, "c1")
        self.assertEqual((o["outcome"], o["refused_by"]), ("refused", "gate check prepare-ficus"))
        self.assertEqual(o["prepare"]["ficus"]["passed"], False)

    def test_an_infrastructure_cause_in_a_scene(self):
        # Read from the scene's own report, as in the serial gate, though the combined report does not repeat it.
        self.verdict(infrastructure=("drums", "card busy: compute process [7]"))
        o = outcome.classify(self.rd, 0, "c1")
        self.assertEqual((o["outcome"], o["cause"]), ("infrastructure", "prepare-drums: card busy: compute process [7]"))


class OverlapTemplateTest(unittest.TestCase):
    def setUp(self):
        self.plain = json.loads(make_workflow.render())
        self.spec = json.loads(make_workflow.render(overlap=True))

    def test_checked_in(self):
        path = refcommon.workflow_template(CAMPAIGN).with_name("tet-round-overlap.json")
        self.assertEqual(path.read_text(), make_workflow.render(overlap=True))

    def test_only_the_prepare_checks_and_the_run_limits_differ(self):
        checks = self.spec["verification"]["checks"]
        self.assertEqual([c["name"] for c in checks], list(outcome.OVERLAP_CHECKS))
        plain = {c["name"]: c for c in self.plain["verification"]["checks"]}
        for c in checks:
            if c["name"] != "prepare":
                self.assertEqual(c, plain[c["name"]])
        one = checks[outcome.OVERLAP_CHECKS.index("prepare")]
        self.assertEqual(one["timeout"], f"{4 * make_workflow.PREPARE_CHECK_SECONDS}s")
        self.assertEqual(one["uses"], plain["prepare-lego"]["uses"])
        self.assertIn("/prepare_all.py ", one["command"])
        self.assertTrue(one["command"].endswith("--out __ROUND_DIR__/verification/gate/prepared "
                                                "--report __ROUND_DIR__/verification/gate/prepare.json"))
        for s in outcome.SCENES:  # each scene as its own check names it
            self.assertIn(f"--scene {make_workflow.SCENE_ARGS[s]} ", one["command"])
        agents = {a["id"]: a for a in self.spec["agents"]}
        limit = agents["verifier"]["capabilities"]["max_run_seconds"]
        self.assertGreater(limit, max(int(c["timeout"][:-1]) for c in checks))
        self.assertEqual(agents["coordinator"]["delegable"]["max_run_seconds"], limit)
        # The template says so (Book's acceptance of 7ed2352): the raised limit and the agents' bound.
        self.assertIn(f"max_run_seconds, and the coordinator's to grant it, are {limit} here (not "
                      f"{make_workflow.VERIFIER_RUN_SECONDS})", self.spec["description"])
        self.assertIn(f"strict {make_workflow.AGENT_BUDGET_SECONDS} s", self.spec["description"])
        # Everything else as the plain round's.
        for a, p in zip(self.spec["agents"], self.plain["agents"]):
            a, p = json.loads(json.dumps(a)), json.loads(json.dumps(p))
            for cap in (a["capabilities"], a.get("delegable") or {}, p["capabilities"], p.get("delegable") or {}):
                cap.pop("max_run_seconds", None)
            self.assertEqual(a, p, a["id"])
        self.assertEqual({k: v for k, v in self.spec["verification"].items() if k != "checks"},
                         {k: v for k, v in self.plain["verification"].items() if k != "checks"})
        self.assertEqual(sum(int(c["timeout"][:-1]) for c in checks),
                         sum(int(c["timeout"][:-1]) for c in self.plain["verification"]["checks"]))


if __name__ == "__main__":
    unittest.main()
