"""Fills workflows/tet-round.json in for one round, with no hand edit.

    python3 -I render.py TEMPLATE ROUND_DIR --round N --reference DIR --python FILE --env DIR \
        --frozen DIR --models DIR --visible DIR --hidden DIR --tests DIR --bar DIR --gpu UUID

Writes ROUND_DIR/workflow.json, which must not exist, and prints its path.
Every path must be absolute, plain (letters, digits and . _ - / only, since the
instrument rules and the run tool read them as words) and, but the python
file, an existing directory; the round number is 1 to 99 and the card a GPU-
UUID. No two mounted directories may be one another or lie inside one another,
since the sandbox cannot nest mounts. __DATA__ is phase0/data beside the
reference, where renderqual imports unpack from, and must exist too.
Exit status: 0 written, 2 refused.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

PLAIN = re.compile(r"^/[A-Za-z0-9._/-]+$")
UUID = re.compile(r"^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
DIRS = ("reference", "env", "frozen", "models", "visible", "hidden", "tests", "bar")


class Refused(ValueError):
    pass


def nested(a: str, b: str) -> bool:
    a, b = os.path.normpath(a), os.path.normpath(b)
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def fills(args) -> dict:
    round_dir = os.path.normpath(args.round_dir)
    paths = {"round_dir": round_dir, "python": args.python, **{d: os.path.normpath(getattr(args, d)) for d in DIRS}}
    # Not an argument: renderqual finds it beside its own directory (HERE.parent / "phase0" / "data").
    paths["data"] = os.path.join(os.path.dirname(paths["reference"]), "phase0", "data")
    for name, path in paths.items():
        label = "phase0/data beside --reference" if name == "data" else f"--{name.replace('_', '-')}"
        if not PLAIN.match(path) or "/../" in path + "/" or "/./" in path + "/":
            raise Refused(f"{label} must be a plain absolute path: {path!r}")
        if name != "python" and not os.path.isdir(path):
            raise Refused(f"{label} is not a directory: {path}")
    if not (os.path.isfile(args.python) and os.access(args.python, os.X_OK)):
        raise Refused(f"--python is not an executable file: {args.python}")
    if not 1 <= args.round <= 99:
        raise Refused(f"--round must be 1 to 99: {args.round}")
    if not UUID.match(args.gpu):
        raise Refused(f"--gpu must be a card's UUID: {args.gpu!r}")
    mounted = [(name, paths[name]) for name in ("round_dir", *DIRS, "data")]
    for i, (a_name, a) in enumerate(mounted):
        for b_name, b in mounted[i + 1:]:
            if nested(a, b):
                raise Refused(f"{a_name} {a} and {b_name} {b} nest; the sandbox cannot mount one inside another")
    return {
        "__ROUND_DIR__": round_dir, "__ROUND__": str(args.round), "__REFERENCE__": paths["reference"],
        "__PYTHON__": args.python, "__ENV__": paths["env"], "__FROZEN__": paths["frozen"], "__MODELS__": paths["models"],
        "__VISIBLE__": paths["visible"], "__HIDDEN__": paths["hidden"], "__TESTS__": paths["tests"],
        "__BAR__": paths["bar"], "__DATA__": paths["data"],
        "__GPU_UUID__": args.gpu,
    }


def render(template: str, values: dict) -> str:
    # Longest first, so no placeholder is a prefix of another's replacement.
    for placeholder in sorted(values, key=len, reverse=True):
        template = template.replace(placeholder, values[placeholder])
    left = sorted(set(re.findall(r"__[A-Z_]+__", template)))
    if left:
        raise Refused(f"placeholders left unfilled: {', '.join(left)}")
    json.loads(template)
    return template


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("template")
    ap.add_argument("round_dir")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--gpu", required=True)
    for d in DIRS:
        ap.add_argument(f"--{d}", required=True)
    args = ap.parse_args(argv)
    try:
        text = render(Path(args.template).read_text(), fills(args))
    except Refused as e:
        print(f"render: {e}", file=sys.stderr)
        return 2
    out = Path(args.round_dir) / "workflow.json"
    try:
        with open(out, "x") as f:
            f.write(text)
    except FileExistsError:
        print(f"render: {out} exists: this round was rendered before", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
