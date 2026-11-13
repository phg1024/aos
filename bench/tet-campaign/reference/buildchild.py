"""The build's child: compiles a candidate's extensions with build.py's fixed flags. build.py runs it
confined, in a cleared environment, on its read-only copy of the candidate; it is not run by hand.

    python3 -I buildchild.py SPEC

SPEC is JSON: {"src": the copy, "ext": the directory to build in, "extensions": {name: [sources
relative to src]}, "cxx_flags": [...], "cuda_flags": [...]}. Each extension is built with
torch.utils.cpp_extension.load (ninja) into <ext>/<name>, so its module is <ext>/<name>/<name>.so,
with <src>/csrc on the include path. load() also imports the module, which checks that it links.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list) -> int:
    spec = json.loads(argv[0])
    from torch.utils import cpp_extension

    src, ext = Path(spec["src"]), Path(spec["ext"])
    for name, sources in sorted(spec["extensions"].items()):
        directory = ext / name
        directory.mkdir()
        cpp_extension.load(name=name, sources=[str(src / s) for s in sources], extra_cflags=spec["cxx_flags"],
                           extra_cuda_cflags=spec["cuda_flags"], extra_include_paths=[str(src / "csrc")],
                           build_directory=str(directory), with_cuda=any(s.endswith(".cu") for s in sources),
                           verbose=True)
        print(f"buildchild: built {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
