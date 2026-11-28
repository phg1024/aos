"""The prepare child: runs a candidate's prepare on one scene's model, once, and saves the artifact. The
trusted parents (bench.py, renderqual.py) run it confined, with the card; it is not run by hand.

    python3 -I preparechild.py SPEC

SPEC is JSON: {"build" (build.py's --out), "mesh" (tetmesh .npz), "params" (a model .npz: one layout's
parameters, artifact.LAYOUTS, and its meta), "device",
"out" (this child's own directory), "artifact" (an empty directory for the artifact), "seconds" (the budget the
parent grants prepare)}.

After setup (torch and the candidate imported, the model on the device as candidate.py says, with
model["seconds"] the budget) it writes "ready" and reads one line, the parent's nonce; it calls prepare(model),
synchronizes the device and answers "prepared <nonce>". The parent times prepare from its line to that answer
and kills it past the budget (childrun.GATE_PREPARE_SECONDS at the gate, AGENT_PREPARE_SECONDS in an agent's
run). A re-fit may write scratch files in the child's own directory (out; TMPDIR and HOME point there), which the
parent removes.
Then, trusted code again, it saves the artifact (artifact.save) and answers "saved". The answers go to a
copy of stdout taken before the candidate is imported; fd 1 itself is moved to a file, so nothing the
candidate prints reaches the parent. A failure is written to <out>/error.txt, and the exit status is 1.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import artifact  # noqa: E402
import tetmesh  # noqa: E402


def main(argv: list) -> int:
    spec = json.loads(argv[0])
    out = Path(spec["out"])
    answer = os.fdopen(os.dup(1), "w", buffering=1)
    stray = os.open(out / "stdout.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(stray, 1)
    os.close(stray)
    try:
        import torch
        import candidate
        tetcand = candidate.load(spec["build"])
        device = spec["device"]
        mesh = tetmesh.load(Path(spec["mesh"]))
        with np.load(spec["params"], allow_pickle=False) as z:
            params = {k: z[k] for k in z.files if k in artifact.PARAM_KEYS}
        artifact.layout_of(params)
        model = {"vertices": torch.as_tensor(mesh.vertices, dtype=torch.float32, device=device),
                 "tets": torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
                 "neighbors": torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device),
                 **{k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in params.items()},
                 "seconds": float(spec["seconds"])}
        answer.write("ready\n")
        nonce = sys.stdin.readline().strip()
        result = tetcand.prepare(model)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        answer.write(f"prepared {nonce}\n")
        artifact.save(result, Path(spec["artifact"]))
        answer.write("saved\n")
        return 0
    except Exception:  # noqa: BLE001 - recorded; the parent refuses the candidate
        (out / "error.txt").write_text(traceback.format_exc()[-4000:])
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
