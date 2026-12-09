#!/usr/bin/env python3
"""A fake aos-profile: a summary with model_slot, read from nothing but the state dir it is given."""

import json
import os
import sys

args = sys.argv[1:]
opt = {args[i]: args[i + 1] for i in range(0, len(args) - 1) if args[i].startswith("-") and not args[i + 1].startswith("-")}
assert os.path.isdir(os.path.join(opt["-state"], "kernel")), opt
with open(opt["-summary"], "w") as f:
    json.dump({"round": {"wall_s": 12.5}, "model_slot": {"calls": 9, "queued": 3, "wait_s": 4.5, "max_wait_s": 2.0,
                                              "busy_s": 10.0, "utilization": 0.8}}, f)
