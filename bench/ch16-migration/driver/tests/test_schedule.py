import datetime as dt
import json
import os
import tempfile
import unittest

import helpers
import common
import schedule
from schedule import PT


def pt(*args):
    return dt.datetime(*args, tzinfo=PT)


class Make(unittest.TestCase):
    def test_layout_and_seeding(self):
        s = schedule.make(7, 5)
        smoke = [t for t in s["trials"] if t["phase"] == "smoke"]
        counted = [t for t in s["trials"] if t["phase"] == "counted"]
        self.assertEqual([(t["arm"], t["fixture"], t["repeat"]) for t in smoke],
                         [("S", "fleet-dev", 0), ("F3", "fleet-dev", 0), ("F1", "fleet-dev", 0)])
        self.assertEqual(len(counted), 15)
        for r in range(5):
            block = counted[3 * r:3 * r + 3]
            self.assertEqual(sorted(t["arm"] for t in block), ["F1", "F3", "S"])
            self.assertEqual({t["repeat"] for t in block}, {r + 1})
            self.assertEqual({t["fixture"] for t in block}, {"fleet"})
        for t in s["trials"]:
            self.assertEqual(t["seed"], common.trial_seed(7, t["arm"], t["repeat"]))
            self.assertEqual(t["fault"], common.fault_for(t["arm"], t["seed"]))
        self.assertEqual(len({t["id"] for t in s["trials"]}), 18)
        self.assertEqual(s["master_seed"], 7)

    def test_deterministic_by_seed(self):
        fixed = dt.datetime(2026, 12, 8, tzinfo=dt.timezone.utc)
        self.assertEqual(schedule.make(7, now=fixed), schedule.make(7, now=fixed))
        orders = {tuple(t["arm"] for t in schedule.make(seed)["trials"][3:]) for seed in range(12)}
        self.assertGreater(len(orders), 1, "the block order must depend on the seed")

    def test_faults(self):
        self.assertEqual(common.fault_for("S", 12345), "kill_after_write:1")
        ns = {common.fault_for(arm, common.trial_seed(3, arm, r)) for arm in ("F3", "F1") for r in range(30)}
        self.assertEqual(ns, {f"kill_after_write:{n}" for n in (1, 2, 3)})

    def test_make_writes_once(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "s.json")
            self.assertEqual(schedule.main(["make", "--master-seed", "4", "--out", out]), 0)
            self.assertEqual(schedule.main(["make", "--master-seed", "5", "--out", out]), 2)
            with open(out) as f:
                self.assertEqual(json.load(f)["master_seed"], 4)


class QuietWindows(unittest.TestCase):
    EST = 4500  # 75 minutes

    def test_clear(self):
        self.assertIsNone(schedule.blocking_window(pt(2026, 12, 9, 7, 0), self.EST))  # ends 08:15
        self.assertIsNone(schedule.blocking_window(pt(2026, 12, 9, 9, 10), self.EST))
        self.assertIsNone(schedule.blocking_window(pt(2026, 12, 9, 4, 45), self.EST))  # ends 06:00 exactly

    def test_waits_for_the_window_end(self):
        self.assertEqual(schedule.earliest_start(pt(2026, 12, 9, 5, 0), self.EST), pt(2026, 12, 9, 7, 0))
        self.assertEqual(schedule.earliest_start(pt(2026, 12, 9, 6, 30), self.EST), pt(2026, 12, 9, 7, 0))
        # 07:50 + 75 min crosses 08:55: wait for 09:10.
        self.assertEqual(schedule.earliest_start(pt(2026, 12, 9, 7, 50), self.EST), pt(2026, 12, 9, 9, 10))

    def test_across_midnight_and_from_utc(self):
        self.assertIsNone(schedule.blocking_window(pt(2026, 12, 9, 23, 30), self.EST))
        utc = dt.datetime(2026, 12, 9, 13, 30, tzinfo=dt.timezone.utc)  # 05:30 PST
        self.assertEqual(schedule.earliest_start(utc, self.EST), pt(2026, 12, 9, 7, 0))

    def test_daylight_saving_day(self):
        # 2027-03-14: PDT starts at 02:00. The windows are wall-clock Pacific.
        self.assertEqual(schedule.earliest_start(pt(2027, 3, 14, 5, 30), self.EST), pt(2027, 3, 14, 7, 0))
        self.assertEqual(pt(2027, 3, 14, 7, 0).utcoffset(), dt.timedelta(hours=-7))


class Run(unittest.TestCase):
    def setUp(self):
        self.node = helpers.Node()
        self.cfg = self.node.cfg
        self.sched = schedule.make(9, 2)
        self.calls, self.slept = [], []
        self.now = pt(2026, 12, 9, 10, 0)

    def tearDown(self):
        self.node.close()

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += dt.timedelta(seconds=seconds)

    def fake_trial(self, statuses):
        def run_trial(cfg, arm, fixture, repeat, seed, trial_id):
            self.calls.append(trial_id)
            self.now += dt.timedelta(minutes=70)
            status = statuses.pop(0) if statuses else "done"
            if status == "raise":
                raise RuntimeError("go list failed")
            return {"status": status}
        return run_trial

    def go(self, phase, statuses=(), max_trials=None):
        return schedule.run(self.cfg, self.sched, phase, max_trials, self.fake_trial(list(statuses)),
                            self.clock, self.sleep)

    def test_smoke_runs_each_arm_once(self):
        added = self.go("smoke")
        self.assertEqual(self.calls, ["smoke-S-r0-a1", "smoke-F3-r0-a1", "smoke-F1-r0-a1"])
        self.assertEqual([e["status"] for e in added], ["done"] * 3)
        self.assertEqual(self.go("smoke"), [])  # all done: nothing runs again

    def test_counted_order_waits_and_ledger(self):
        self.now = pt(2026, 12, 9, 4, 0)
        self.go("counted")
        order = [t["id"] + "-a1" for t in self.sched["trials"] if t["phase"] == "counted"]
        self.assertEqual(self.calls, order)
        # 04:00 start ends 05:15; the next would cross 06:00, so it waits for 07:00.
        self.assertEqual(self.slept[0], (pt(2026, 12, 9, 7, 0) - pt(2026, 12, 9, 5, 10)).total_seconds())
        ledger = schedule.read_ledger(schedule.ledger_path(self.cfg))
        self.assertEqual([e["trial"] for e in ledger], order)
        self.assertTrue(all(e["started_pt"].endswith("-08:00") for e in ledger))

    def test_a_failed_trial_stops_and_is_retried_fresh(self):
        added = self.go("smoke", ["done", "precheck_failed"])
        self.assertEqual([e["status"] for e in added], ["done", "precheck_failed"])
        self.assertEqual(len(self.calls), 2)
        added = self.go("smoke", ["raise"])
        self.assertEqual(added[0]["trial"], "smoke-F3-r0-a2")
        self.assertEqual((added[0]["status"], added[0]["error"]), ("infra_error", "RuntimeError: go list failed"))
        self.go("smoke")
        self.assertEqual(self.calls[-2:], ["smoke-F3-r0-a3", "smoke-F1-r0-a1"])

    def test_max(self):
        self.go("counted", max_trials=2)
        self.assertEqual(len(self.calls), 2)


if __name__ == "__main__":
    unittest.main()
