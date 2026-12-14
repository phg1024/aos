import ast
import os
import shutil
import tempfile
import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
HARBOR = BENCH.parent / "harbor"
sys.path.insert(0, str(BENCH))

import common  # noqa: E402


def literal(source: str, name: str):
    """A module-level literal assignment from SOURCE, without importing it (pi_agent needs Harbor). In a dict,
    an entry whose value is not a literal is left out."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            if isinstance(node.value, ast.Dict):
                return {ast.literal_eval(k): ast.literal_eval(v) for k, v in zip(node.value.keys, node.value.values)
                        if isinstance(v, (ast.Constant, ast.Dict))}
            return ast.literal_eval(node.value)
    raise KeyError(name)


class Ch12AgreementTest(unittest.TestCase):
    """The pi build, flags, environment and sampling are Ch 12's pi arm's."""

    def setUp(self):
        self.pi_agent = (HARBOR / "pi_agent.py").read_text()
        self.aos_agent = (HARBOR / "aos_agent.py").read_text()

    def test_the_pinned_build(self):
        self.assertEqual(common.PI_VERSION, literal(self.pi_agent, "PI_VERSION"))
        pinned = literal(self.pi_agent, "RELEASE_SHA256")
        for platform, sha in common.RELEASE_SHA256.items():
            self.assertEqual(sha, pinned[platform], platform)

    def test_the_sampling(self):
        env = literal(self.aos_agent, "FORWARDED_ENV")
        self.assertEqual(common.SAMPLING, {"temperature": float(env["AOS_LLM_TEMPERATURE"]),
                                           "top_p": float(env["AOS_LLM_TOP_P"]),
                                           "reasoning_budget_tokens": int(env["AOS_LLM_THINKING_BUDGET"])})
        self.assertEqual(common.MAX_TOKENS, int(env["AOS_LLM_MAX_TOKENS"]))
        self.assertEqual(common.CONTEXT_WINDOW, int(env["AOS_LLM_CONTEXT_WINDOW"]))

    def test_the_flags_and_environment(self):
        self.assertIn("--print --mode json --no-approve", self.pi_agent)
        self.assertEqual(common.pi_argv("pi", "m", "/s", "go")[:7],
                         ["pi", "--print", "--mode", "json", "--no-approve", "--session-dir", "/s"])
        env = literal(self.pi_agent, "PI_ENV")
        self.assertEqual(common.PI_ENV, env)  # PI_CODING_AGENT_DIR is each arm's own directory
        self.assertEqual(common.PROVIDER, literal(self.pi_agent, "PROVIDER"))


class ModelsTest(unittest.TestCase):
    def test_models_json_names_the_relay_and_the_token(self):
        m = common.models_json("http://127.0.0.1:4000", "tok-1", "m")
        p = m["providers"][common.PROVIDER]
        self.assertEqual((p["baseUrl"], p["apiKey"]), ("http://127.0.0.1:4000/v1", "tok-1"))
        model = p["models"][0]
        self.assertEqual((model["id"], model["reasoning"], model["compat"]["maxTokensField"]), ("m", False, "max_tokens"))
        self.assertEqual(model["samplingParams"], common.SAMPLING)
        self.assertEqual(common.models_json("http://h/v1/", "t")["providers"][common.PROVIDER]["baseUrl"], "http://h/v1")

    def test_resume_and_continue_flags(self):
        self.assertEqual(common.pi_argv("pi", "m", "/s", "go", session="/s/a.jsonl")[7:9], ["--session", "/s/a.jsonl"])
        self.assertIn("--continue", common.pi_argv("pi", "m", "/s", "go", continue_=True))
        argv = common.pi_argv("pi", "m", "/s", "go")
        self.assertNotIn("--continue", argv)
        self.assertNotIn("--session", argv)

    def test_a_tarball_with_another_hash_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "pi.tar.gz"
            bad.write_bytes(b"not pi")
            with self.assertRaises(SystemExit) as e:
                common.pinned_tarball("linux-x64", bad)
            self.assertIn("not the pinned", str(e.exception))
            with self.assertRaises(SystemExit):
                common.pinned_tarball("linux-x64", Path(d) / "missing.tar.gz")


class HiddenDirTest(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="private-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        old = os.environ.get(common.PRIVATE_ENV)
        os.environ[common.PRIVATE_ENV] = str(self.d)
        self.addCleanup(lambda: os.environ.pop(common.PRIVATE_ENV) if old is None
                        else os.environ.__setitem__(common.PRIVATE_ENV, old))
        self.scenario = Path(__file__).resolve().parent.parent / "scenarios" / "ledgerlite"

    def test_missing_or_altered_checks_are_refused(self):
        with self.assertRaises(SystemExit):
            common.hidden_dir(self.scenario)
        check = self.d / "scenarios" / "ledgerlite" / "hidden" / "check.py"
        check.parent.mkdir(parents=True)
        check.write_text("print('ok')\n")
        with self.assertRaisesRegex(SystemExit, "not the pinned"):
            common.hidden_dir(self.scenario)

    def test_only_the_smoke_check_is_in_the_tree(self):
        smoke = self.scenario.parent / "smoke"
        self.assertEqual(common.hidden_dir(smoke), smoke / "hidden")
        self.assertEqual(sorted(p.name for p in self.scenario.parent.glob("*/hidden")), ["hidden"])


class TreeHashTest(unittest.TestCase):
    """M4's tests/ hash: Python's bytecode cache is not a change; an edited test is."""

    def tree(self):
        d = Path(tempfile.mkdtemp(prefix="treehash-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "sub").mkdir()
        (d / "test_x.py").write_text("def test(): pass\n")
        (d / "sub" / "data.txt").write_text("1\n")
        return d

    def test_a_tree_that_differs_only_by_bytecode_hashes_equal(self):
        d = self.tree()
        before = common.tree_sha256(d)
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "test_x.cpython-312.pyc").write_bytes(b"\x00cache")
        (d / "sub" / "__pycache__").mkdir()
        (d / "sub" / "__pycache__" / "m.cpython-312.pyc").write_bytes(b"\x01")
        (d / "stray.pyc").write_bytes(b"\x02")
        self.assertEqual(common.tree_sha256(d), before)

    def test_an_edited_added_or_removed_test_does_not(self):
        d = self.tree()
        before = common.tree_sha256(d)
        (d / "test_x.py").write_text("def test(): assert True\n")
        self.assertNotEqual(common.tree_sha256(d), before)
        (d / "test_x.py").write_text("def test(): pass\n")
        self.assertEqual(common.tree_sha256(d), before)
        (d / "test_y.py").write_text("")
        self.assertNotEqual(common.tree_sha256(d), before)
        (d / "test_y.py").unlink()
        (d / "sub" / "data.txt").unlink()
        self.assertNotEqual(common.tree_sha256(d), before)
        # A .py placed inside a cache directory is still left out: Python never imports tests from there.
        (d / "sub" / "data.txt").write_text("1\n")
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "test_x.py").write_text("x")
        self.assertEqual(common.tree_sha256(d), before)


if __name__ == "__main__":
    unittest.main()
