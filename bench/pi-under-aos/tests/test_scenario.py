"""The ledgerlite scenario's tests. The ones that need the hidden check or the reference solution, and the
scenario's design, are in the private directory ($PI_AOS_PRIVATE/tests/test_scenario_private.py), never in this
repository; they are loaded from there when it is present and skipped when it is not. Here: only that neither the
check nor the solution is in the tree."""

import importlib.util
import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))

import common  # noqa: E402

PRIVATE_TESTS = common.private_dir() / "tests" / "test_scenario_private.py"

if PRIVATE_TESTS.is_file():
    _spec = importlib.util.spec_from_file_location("test_scenario_private", PRIVATE_TESTS)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    globals().update({k: v for k, v in vars(_mod).items()
                      if isinstance(v, type) and issubclass(v, unittest.TestCase)})


class RepositoryTest(unittest.TestCase):
    def test_the_check_and_the_solution_are_not_in_the_repository(self):
        names = {p.name for p in BENCH.rglob("*")}
        self.assertNotIn("ledgerlite_solution", names)
        self.assertFalse((BENCH / "scenarios" / "ledgerlite" / "hidden").exists())

    @unittest.skipIf(PRIVATE_TESTS.is_file(), "the private tests are present")
    def test_the_private_tests_are_skipped_without_the_private_directory(self):
        self.assertNotIn("ScenarioTest", globals())


if __name__ == "__main__":
    unittest.main()
