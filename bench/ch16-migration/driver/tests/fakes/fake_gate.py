#!/usr/bin/env python3
"""A fake ch16gate: `check` records its arguments and writes a report and a public verdict of the real shapes;
`graph` writes a package graph of the real shape for the tree it is given."""

import json
import os
import sys

args = sys.argv[1:]
if args[0] == "graph":
    opt = {args[i]: args[i + 1] for i in range(1, len(args), 2)}
    assert os.path.isdir(opt["-tree"]) and os.path.exists(opt["-go"]), opt
    with open(os.path.join(opt["-tree"], "CONTRACT.json")) as f:
        allowed = json.load(f)["allowed"]
    graph = {"module": "m", "rpc": "m/rpc", "deprecated": ["CallTimeout", "CallRetry"], "note": "fake",
             "packages": [{"dir": d, "imports": ["rpc"], "contract": "allowed", "calls": 1, "test_calls": 0}
                          for d in allowed]}
    with open(opt["-out"], "w") as f:
        json.dump(graph, f)
    sys.exit(0)
assert args[0] == "check", args
opt = {args[i]: args[i + 1] for i in range(1, len(args), 2)}
for flag in ("-start", "-hidden", "-tree", "-work", "-report", "-verdict", "-go"):
    assert flag in opt, flag
assert os.path.isdir(opt["-hidden"]), opt["-hidden"]
report = {"module": "fleet.example/fleet", "status": "fail", "failed": ["hidden_tests"],
          "changes": {"changed": ["orders/orders.go"], "added": [], "deleted": []},
          "forbidden_changed": [], "outside_allowed": [], "not_regular": [],
          "hidden_tests": {"total": 7, "passed": 5, "failed": ["p.TestA", "p.TestB"], "package_failures": []},
          "diff": {"lines": 4, "reference_lines": 2, "ratio": 2.0, "widened": True, "by_file": {}, "added_files": []},
          "gate_args": {k: opt[k] for k in ("-start", "-tree", "-hidden")}}
with open(opt["-report"], "w") as f:
    json.dump(report, f)
with open(opt["-verdict"], "w") as f:
    json.dump({"status": report["status"], "failed": report["failed"]}, f)
print(report["status"])
