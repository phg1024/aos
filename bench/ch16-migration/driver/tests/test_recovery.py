import json
import os
import shutil
import tempfile
import unittest

import helpers  # noqa: F401
import common
import recovery

KILLED = {"code": 137, "reason": "killed: by fault injection (kill_after_write:1, worker #1, before step 2)",
          "retryable": True}


class State:
    """A state directory and trees, as a run leaves them: start, a final tree, worker copies."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = os.path.realpath(self._tmp.name)
        self.start, self.final, self.state = (os.path.join(root, n) for n in ("start", "final", "state"))
        self.root = root
        for tree in (self.start, self.final):
            os.makedirs(os.path.join(tree, "a"))
            with open(os.path.join(tree, "a", "x.go"), "w") as f:
                f.write("package a\n")
        os.makedirs(os.path.join(self.state, "kernel"))
        os.makedirs(os.path.join(self.state, "artifacts", "payloads"))
        self.events, self.processes, self.index = [], {}, {}

    def copy(self, name, files):
        d = os.path.join(self.root, "workers", name)
        shutil.copytree(self.start, d)
        for rel, body in files.items():
            os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
            with open(os.path.join(d, rel), "w") as f:
                f.write(body)
        return d

    def event(self, pid, kind, **data):
        self.events.append({"id": f"evt-{len(self.events)}", "process_id": pid, "type": kind, "data": data})

    def patch(self, aid, pid, assignment, files):
        """files: {rel: new body}; the patch records their new sha256."""
        import hashlib
        changes = [{"path": rel, "new_sha256": hashlib.sha256(body.encode()).hexdigest()} for rel, body in files.items()]
        with open(os.path.join(self.state, "artifacts", "payloads", f"{aid}.json"), "w") as f:
            json.dump({"assignment": assignment, "worker_pid": pid, "files": changes}, f)
        self.index[aid] = {"id": aid, "type": "patch"}

    def write_final(self, rel, body):
        os.makedirs(os.path.dirname(os.path.join(self.final, rel)), exist_ok=True)
        with open(os.path.join(self.final, rel), "w") as f:
            f.write(body)

    def check(self, arm):
        for name, value in (("events.json", self.events), ("processes.json", self.processes)):
            with open(os.path.join(self.state, "kernel", name), "w") as f:
                json.dump(value, f)
        with open(os.path.join(self.state, "artifacts", "index.json"), "w") as f:
            json.dump(self.index, f)
        return recovery.check(self.state, self.start, self.final, arm)

    def close(self):
        self._tmp.cleanup()


class S(unittest.TestCase):
    def setUp(self):
        self.s = State()

    def tearDown(self):
        self.s.close()

    def test_resumed(self):
        self.s.processes = {"p2": {"exit_status": KILLED, "superseded_by": "p3"}, "p3": {"exit_status": {"code": 0}}}
        self.s.event("p2", "fault.injected", agent_id="migrator", spawn="1", step="4")
        r = self.s.check("S")
        self.assertEqual(r["status"], "pass", r)
        self.assertEqual((r["killed_pid"], r["successor_pid"], r["step"]), ("p2", "p3", "4"))

    def test_not_resumed(self):
        self.s.processes = {"p2": {"exit_status": KILLED}}
        self.s.event("p2", "fault.injected", agent_id="migrator")
        r = self.s.check("S")
        self.assertEqual(r["status"], "fail")
        self.assertIn({"name": "resumed", "ok": False}, r["checks"])

    def test_not_killed(self):
        self.s.processes = {"p2": {"exit_status": {"code": 1, "reason": "gave up"}, "superseded_by": "p3"}, "p3": {}}
        self.s.event("p2", "fault.injected", agent_id="migrator")
        self.assertEqual(self.s.check("S")["status"], "fail")

    def test_never_fired(self):
        r = self.s.check("S")
        self.assertEqual((r["status"], r["fault_fired"]), ("not_exercised", False))


class F(unittest.TestCase):
    def setUp(self):
        self.s = State()

    def tearDown(self):
        self.s.close()

    def killed_worker(self, files):
        dead = self.s.copy("a-1", files)
        self.s.processes["w1"] = {"exit_status": KILLED, "metadata": {"assignment": "a", "workspace": dead}}
        self.s.event("w1", "fault.injected", agent_id="worker", spawn="1", step="2")

    def retry(self, body):
        self.s.copy("a-2", {"a/x.go": body})
        self.s.processes["w2"] = {"exit_status": {"code": 0}, "metadata": {"assignment": "a"}}
        self.s.patch("art-2", "w2", "a", {"a/x.go": body})
        self.s.event("sup", "patch.accepted", assignment="a", patch="art-2")
        self.s.write_final("a/x.go", body)

    def test_retried_and_clean(self):
        self.killed_worker({"a/x.go": "package a // half\n", "a/new.go": "package a\n"})
        self.retry("package a // done\n")
        r = self.s.check("F3")
        self.assertEqual(r["status"], "pass", r)
        self.assertTrue(r["retried"])
        self.assertEqual((r["dead_files"], r["killed_patch"], r["double_applied"]), ([], [], []))

    def test_same_bytes_from_the_retry_are_not_dead(self):
        # The retry wrote the very bytes the killed worker had: an accepted patch explains them.
        self.killed_worker({"a/x.go": "package a // done\n"})
        self.retry("package a // done\n")
        self.assertEqual(self.s.check("F3")["status"], "pass")

    def test_dead_file(self):
        self.killed_worker({"a/new.go": "package a // dead\n"})
        self.retry("package a // done\n")
        self.s.write_final("a/new.go", "package a // dead\n")
        r = self.s.check("F3")
        self.assertEqual((r["status"], r["dead_files"]), ("fail", ["a/new.go"]))

    def test_patch_from_the_killed_worker(self):
        self.killed_worker({"a/x.go": "package a // half\n"})
        self.s.patch("art-1", "w1", "a", {"a/x.go": "package a // half\n"})
        r = self.s.check("F1")
        self.assertEqual((r["status"], r["killed_patch"]), ("fail", ["art-1"]))

    def test_double_application(self):
        self.killed_worker({})
        self.retry("package a // done\n")
        self.s.event("sup", "patch.accepted", assignment="a", patch="art-2")
        r = self.s.check("F3")
        self.assertEqual(r["status"], "fail")
        self.assertEqual(len(r["double_applied"]), 2)  # the assignment and the patch, each twice

    def test_double_application_fails_even_without_a_fault(self):
        self.s.event("sup", "patch.accepted", assignment="a", patch="art-2")
        self.s.event("sup", "patch.accepted", assignment="a", patch="art-3")
        self.assertEqual(self.s.check("F3")["status"], "fail")

    def test_killed_copy_gone(self):
        self.killed_worker({})
        shutil.rmtree(os.path.join(self.s.root, "workers", "a-1"))
        with self.assertRaises(ValueError):
            self.s.check("F3")

    def test_tree_files_refuse_links(self):
        os.symlink("/etc/hosts", os.path.join(self.s.final, "a", "link"))
        with self.assertRaises(common.TreeError):
            common.tree_files(self.s.final)


if __name__ == "__main__":
    unittest.main()
