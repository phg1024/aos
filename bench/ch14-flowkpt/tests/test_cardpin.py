"""The guard: with more than one card visible and none pinned, every CUDA test helper refuses, and no test runs
on a card it did not resolve by UUID (cardpin.py says why). No card is used here: CUDA is faked or never reached."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sizing"))

import fakes  # noqa: E402

fakes.install()

import cardpin  # noqa: E402
import sizing  # noqa: E402
import test_start_train  # noqa: E402

A, B = "GPU-0123abcd-0000-0000-0000-000000000000", "GPU-99999999-0000-0000-0000-000000000000"
# What CUDA_VISIBLE_DEVICES may say when no card is pinned: unset, every card, an index, several.
UNPINNED = (None, f"{A},{B}", "0", "1", "0,1", "", "all")


class Untouched:
    """A torch.cuda that fails any use: the refusals must come before CUDA is touched."""

    def __getattr__(self, name):
        raise AssertionError(f"torch.cuda.{name} was used")


def fake_torch(n=1, uuid=A[4:]):
    cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: n,
                                 get_device_properties=lambda i: types.SimpleNamespace(uuid=uuid))
    return types.SimpleNamespace(cuda=cuda)


def environ(visible, pin=None):
    """The process's environment with CUDA_VISIBLE_DEVICES and AOS_TEST_GPU_UUID as given (None: unset)."""
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "AOS_TEST_GPU_UUID")}
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    if pin is not None:
        env["AOS_TEST_GPU_UUID"] = pin
    return env


class GuardTest(unittest.TestCase):
    def test_unpinned_cards_are_refused_before_cuda(self):
        for visible in UNPINNED:
            env = environ(visible)
            with self.assertRaises(unittest.SkipTest, msg=visible):
                cardpin.pinned_uuid(env)
            with self.assertRaises(unittest.SkipTest, msg=visible):
                cardpin.cuda_device(types.SimpleNamespace(cuda=Untouched()), env)
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), visible, "an unpinned process is left as it was")

    def test_two_cards_visible_and_none_pinned_says_so(self):
        with self.assertRaises(unittest.SkipTest) as cm:
            cardpin.pinned_uuid(environ(f"{A},{B}"))
        self.assertIn("does not name exactly one card by UUID", str(cm.exception))

    def test_a_pin_that_disagrees_with_the_visible_cards_is_refused(self):
        for visible in (f"{A},{B}", B, "0"):
            with self.assertRaises(unittest.SkipTest, msg=visible):
                cardpin.cuda_device(types.SimpleNamespace(cuda=Untouched()), environ(visible, pin=A))
        with self.assertRaises(unittest.SkipTest):
            cardpin.pinned_uuid(environ(None, pin="0"))

    def test_the_pinned_card_is_confirmed_by_cuda(self):
        for torch, why in ((fake_torch(n=2), "sees 2 CUDA devices"), (fake_torch(uuid=B[4:]), "not the pinned")):
            with self.assertRaises(unittest.SkipTest) as cm:
                cardpin.cuda_device(torch, environ(A))
            self.assertIn(why, str(cm.exception))
        self.assertEqual(cardpin.cuda_device(fake_torch(uuid=A[4:].upper()), environ(A)), "cuda:0")
        self.assertEqual(cardpin.cuda_device(fake_torch(), environ(A, pin=A)), "cuda:0")

    def test_a_pin_alone_narrows_cuda_to_its_card(self):
        env = environ(None, pin=A)
        self.assertEqual(cardpin.cuda_device(fake_torch(), env), "cuda:0")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], A)

    def test_the_resume_tests_never_take_an_unpinned_card(self):
        """test_start_train's CUDA helpers: the load's device falls back to MPS or skips, and the card run skips."""
        for visible in UNPINNED:
            with mock.patch.dict(os.environ, environ(visible), clear=True), \
                    mock.patch.object(test_start_train.torch, "cuda", Untouched()):
                case = test_start_train.ResumeDeviceTest("test_rng_states_loaded_onto_a_device_still_restore")
                try:
                    dev = case.device_for_the_load()
                except unittest.SkipTest:
                    dev = None
                self.assertIn(dev, (None, "mps"), visible)
                result = unittest.TestResult()
                test_start_train.ResumeDeviceTest("test_a_resume_on_the_card_continues_the_run").run(result)
                self.assertEqual((len(result.skipped), result.errors, result.failures), (1, [], []), visible)

    def test_sizing_refuses_unpinned_cards_before_cuda(self):
        for visible in UNPINNED:
            with mock.patch.dict(os.environ, environ(visible), clear=True), \
                    mock.patch.object(sizing, "torch", types.SimpleNamespace(cuda=Untouched())):
                self.assertNotEqual(sizing.one_card(), "", visible)


if __name__ == "__main__":
    unittest.main()
