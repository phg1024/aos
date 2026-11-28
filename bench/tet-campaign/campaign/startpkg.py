"""The round-1 candidate (reference/start): the reference renderer, tetref, packaged as a candidate.

    python3 -I startpkg.py --out DIR      # writes the package into DIR, which must not exist
    python3 -I startpkg.py --check DIR    # exit 0 if DIR is exactly what --out writes, 1 otherwise

campaign.sh starts round 1 from <code>/reference/start (AOS_TET_START), and the preflight's base candidate
is the same package. It is tetref's vectorized.py and spec.py, copied, with one change: the profiling
helper _tick, which imports time (not an import purity allows a candidate), becomes a no-op. tetcand's
__init__ exports prepare and render. So the start passes purity as any candidate must, and renders exactly
as the reference does. reference/start is committed; tests/test_startpkg.py checks that it is what this
writes from the current tetref, so the two cannot drift.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TETREF = Path(__file__).resolve().parents[1] / "reference" / "tetref"

INIT = '''"""The reference renderer, tetref, as a candidate: the round-1 start (campaign/startpkg.py writes this
package; do not edit it by hand in the repository).

    artifact = prepare(model)        # once per scene: the model as it is, the reference's mesh and parameters
    state = load(artifact)           # once per scene: tetref's prepare of the mesh
    image = render(state, camera)    # [H, W, 3] float32, called under torch.no_grad
"""

import torch

from . import vectorized

__all__ = ["prepare", "load", "render"]

# The parameters of either layout (reference/artifact.py LAYOUTS): the reference's per vertex, or per tet.
PARAMS = ("vertex_log_density", "vertex_sh", "density", "sh")


def prepare(model: dict) -> dict:
    """The artifact: the reference's mesh and its parameters, unchanged."""
    return {k: model[k] for k in ("vertices", "tets", "neighbors", *PARAMS) if k in model}


def load(artifact: dict) -> dict:
    mesh = vectorized.prepare(artifact["vertices"], artifact["tets"], dtype=torch.float32,
                              device=artifact["vertices"].device)
    return {"mesh": mesh, "params": {k: artifact[k].float() for k in PARAMS if k in artifact}}


def render(state: dict, camera: dict):
    return vectorized.render(state["mesh"], state["params"], camera)
'''

README = """# The start candidate

The reference renderer (reference/tetref) packaged as a candidate, written by campaign/startpkg.py:
tetref's vectorized.py and spec.py, with the profiling helper `_tick` made a no-op (it imports time, which
purity does not allow a candidate). Round 1 of every campaign starts here.

`tetcand/__init__.py` is the interface (reference/candidate.py): `prepare(model)` returns the artifact, here
the model unchanged; `load(artifact)` runs tetref's prepare; `render(state, camera)` is tetref's render.
"""

TICK_START = "def _tick(profile: dict | None, stage: str) -> None:\n"
TICK_END = "\n\n\ndef render("
NO_TICK = ('def _tick(profile: dict | None, stage: str) -> None:\n'
           '    """The reference\'s profiling helper, a no-op here: it imports time, which purity does not allow."""\n'
           '    return None')


def package(tetref: Path = TETREF) -> dict:
    """{relative path: text} of the start candidate."""
    vectorized = (tetref / "vectorized.py").read_text()
    start = vectorized.find(TICK_START)
    end = vectorized.find(TICK_END, start)
    if start < 0 or end < 0 or vectorized.count(TICK_START) != 1:
        raise ValueError("tetref/vectorized.py has no single _tick before render(); update startpkg.py")
    vectorized = vectorized[:start] + NO_TICK + vectorized[end:]
    return {"tetcand/__init__.py": INIT, "tetcand/vectorized.py": vectorized,
            "tetcand/spec.py": (tetref / "spec.py").read_text(), "README.md": README}


def write(out: Path, files: dict) -> None:
    if out.exists():
        raise FileExistsError(f"{out} exists")
    for rel, text in sorted(files.items()):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text)


def differences(directory: Path, files: dict) -> list:
    have = {str(p.relative_to(directory)) for p in directory.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}
    diff = [f"missing {rel}" for rel in sorted(set(files) - have)]
    diff += [f"extra {rel}" for rel in sorted(have - set(files))]
    diff += [f"differs {rel}" for rel in sorted(set(files) & have) if (directory / rel).read_text() != files[rel]]
    return diff


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--out")
    group.add_argument("--check")
    args = ap.parse_args(argv)
    files = package()
    if args.out:
        write(Path(args.out), files)
        return 0
    diff = differences(Path(args.check), files)
    for line in diff:
        print(f"startpkg: {line}", file=sys.stderr)
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
