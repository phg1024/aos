"""The one card a CUDA test may use: named by its UUID, never by an index, and confirmed before use.

The node suite once ran a test on bare "cuda" from a shell with no CUDA_VISIBLE_DEVICES. torch took device 0,
which is the node's other card and not ours. It allocated next to another process's 13.8 GiB and ran out of
memory. Tests resolve a card as trainrun and the gate do:
- one card, named by UUID, from AOS_TEST_GPU_UUID, or from a CUDA_VISIBLE_DEVICES that names exactly one UUID;
- then confirmed: this process must see exactly one CUDA device, and it must have that UUID.
Anything else skips, saying why. With more than one card visible and none pinned, no test picks one.

Set CUDA_VISIBLE_DEVICES to the UUID before the process starts (job.sh suite does, with AOS_TEST_GPU_UUID).
AOS_TEST_GPU_UUID alone pins the card only if nothing in the process has started CUDA yet. Once CUDA has started
with more cards visible, the check sees them and the test skips.
"""

from __future__ import annotations

import os
import re
import unittest

UUID = re.compile(r"GPU-[0-9A-Fa-f-]+")


def pinned_uuid(env=None) -> str:
    """The pinned card's UUID, or SkipTest saying why there is none. Touches no CUDA."""
    env = os.environ if env is None else env
    given = env.get("AOS_TEST_GPU_UUID", "")
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if given:
        if not UUID.fullmatch(given):
            raise unittest.SkipTest(f"AOS_TEST_GPU_UUID={given!r} is not a card UUID (GPU-...)")
        if visible is not None and visible.strip() != given:
            raise unittest.SkipTest(f"AOS_TEST_GPU_UUID is {given} but CUDA_VISIBLE_DEVICES is {visible!r}: "
                                    "no one card is pinned")
        return given
    if visible is None:
        raise unittest.SkipTest("no card pinned: AOS_TEST_GPU_UUID and CUDA_VISIBLE_DEVICES are unset, "
                                "and CUDA would see every card")
    names = [v.strip() for v in visible.split(",")]
    if len(names) != 1 or not UUID.fullmatch(names[0]):
        raise unittest.SkipTest(f"no card pinned: CUDA_VISIBLE_DEVICES={visible!r} does not name exactly one card "
                                "by UUID, and AOS_TEST_GPU_UUID is unset")
    return names[0]


def cuda_device(torch, env=None) -> str:
    """"cuda:0" once this process sees the pinned card and no other; otherwise SkipTest saying why."""
    env = os.environ if env is None else env
    uuid = pinned_uuid(env)
    if env.get("CUDA_VISIBLE_DEVICES") is None:
        env["CUDA_VISIBLE_DEVICES"] = uuid  # too late if CUDA has started: the count below then sees every card
    if not torch.cuda.is_available():
        raise unittest.SkipTest(f"card {uuid} is pinned, but this process has no CUDA")
    n = torch.cuda.device_count()
    if n != 1:
        raise unittest.SkipTest(f"card {uuid} is pinned, but this process sees {n} CUDA devices "
                                "(CUDA started before the pin); no test picks one")
    seen = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    if seen is None:
        raise unittest.SkipTest("this torch does not report a device's UUID, so the card cannot be confirmed")
    if ("GPU-" + str(seen)).lower() != uuid.lower():
        raise unittest.SkipTest(f"CUDA's one device is GPU-{seen}, not the pinned {uuid}")
    return "cuda:0"
