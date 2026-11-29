"""The render child: renders poses with one renderer under torch.no_grad, for bench's render-speed measurement
and the gate's quality check (renderqual.py). The trusted parents run it confined; it is not run by hand.

    python3 -I renderchild.py SPEC

SPEC is JSON: {"device", "out", "poses": null or [camera, ...]} and the renderer:
- a candidate: "build" (build.py's --out) and "artifact" (its prepare's, as preparechild saved it): setup
  loads the artifact onto the device (artifact.load) and calls load(artifact) (candidate.py);
- the reference: "renderer": "tetref", "mesh", "params" (a model .npz: one layout's parameters, artifact.LAYOUTS)
  and "dtype": tetref.prepare and tetref.render on the original model.

With poses (batch), it renders each, saves <out>/pose-<k>.npy and writes <out>/results.json, {"inputs_unchanged":
the artifact's tensors and every camera's arrays as they were before}, and exits. Without (the pipe), after
setup it writes "ready" and then reads one JSON line at a time from stdin: {"i", "nonce", "camera"} is
rendered, the device synchronized, and answered "done <i> <nonce>"; {"end": true} saves every image as
<out>/pose-<i>.npy, writes results.json and answers "saved". The parent times each pose from its line to the
answer. The answers go to a copy of stdout taken before the renderer is imported; fd 1 itself is moved to a
file, so whatever the renderer prints never reaches the parent, and the nonce, the parent's, is in no line
the renderer is given.

On a CUDA device, before the renderer is imported, torch's caching allocator is capped at POOL_MIB (the card's
NVML guard, fitrun.LIMIT_MIB, less CONTEXT_MIB for the CUDA context, cuBLAS and margin; card_start2's rule): at
the cap the allocator frees its cached blocks and retries before it fails, so its pool cannot grow past the guard
across poses. The cap changes where memory comes from, not what is computed: the images are the same. The same in
both modes, and nothing else is added between the timed poses. SPEC's optional "pool_mib" sets another cap (0: none,
for the diagnosis's comparison), and "memlog": true writes <out>/memlog.jsonl, a line before and after each pose
(rendermem.py's diagnosis): the pose, torch's allocated and reserved MiB and their peaks since the pose began, the
card's used MiB (cudaMemGetInfo) and the pose's seconds.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetmesh  # noqa: E402

CONTEXT_MIB = 1000  # kept outside torch's pool: the CUDA context, the extension, cuBLAS, and margin under the guard
POOL_MIB = 8000 - CONTEXT_MIB  # fitrun.LIMIT_MIB's guard less the context (a test holds the two together)
MIB = 2 ** 20


def cap_pool(torch, device: str, pool_mib) -> float | None:
    """The fraction of the card torch's allocator may hold (pool_mib of it), set; None off CUDA or with no cap. The
    device goes to torch as an index: set_per_process_memory_fraction refuses a torch.device without one ("cuda")."""
    if not str(device).startswith("cuda") or not pool_mib:
        return None
    dev = torch.device(device)
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(index).total_memory / MIB
    fraction = float(max(0.05, min(1.0, float(pool_mib) / total)))
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return fraction


def memory(torch, device: str) -> dict:
    """torch's and the card's memory now, in MiB (None off CUDA)."""
    if not str(device).startswith("cuda"):
        return {"allocated": None, "reserved": None, "peak_allocated": None, "peak_reserved": None, "used": None}
    free, total = torch.cuda.mem_get_info(torch.device(device))
    return {"allocated": round(torch.cuda.memory_allocated(device) / MIB, 1),
            "reserved": round(torch.cuda.memory_reserved(device) / MIB, 1),
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / MIB, 1),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / MIB, 1),
            "used": round((total - free) / MIB, 1)}


def main(argv: list) -> int:
    spec = json.loads(argv[0])
    out = Path(spec["out"])
    answer = os.fdopen(os.dup(1), "w", buffering=1)
    stray = os.open(out / "stdout.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(stray, 1)
    os.close(stray)
    import torch
    device = spec["device"]
    cap_pool(torch, device, spec.get("pool_mib", POOL_MIB))
    memlog = open(out / "memlog.jsonl", "w", buffering=1) if spec.get("memlog") else None
    inputs = []
    if spec.get("renderer") == "tetref":
        import tetref
        dtype = {"float32": torch.float32, "float64": torch.float64}[spec["dtype"]]
        mesh = tetmesh.load(Path(spec["mesh"]))
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                                  torch.as_tensor(mesh.tets, dtype=torch.long, device=device), dtype=dtype,
                                  device=device)
        import artifact
        with np.load(spec["params"], allow_pickle=False) as z:
            params = {k: torch.as_tensor(z[k], dtype=dtype, device=device) for k in z.files
                      if k in artifact.PARAM_KEYS}
        artifact.layout_of(params)

        def draw(cam):
            return tetref.render(prepared, params, cam)
    else:
        import artifact
        import candidate
        tetcand = candidate.load(spec["build"])
        arrays = artifact.load(Path(spec["artifact"]))
        loaded = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
        inputs = [t.clone() for t in loaded.values()]
        given = list(loaded.values())
        state = tetcand.load(loaded)

        def draw(cam):
            return tetcand.render(state, cam)
    unchanged = [True]
    drawn = []  # the poses rendered so far (memlog's index)

    def render(camera: dict):
        cam = {"w2c": np.array(camera["w2c"], dtype=np.float64), "K": np.array(camera["K"], dtype=np.float64),
               "width": int(camera["width"]), "height": int(camera["height"])}
        saved = (cam["w2c"].copy(), cam["K"].copy())
        if memlog is not None:
            if str(device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            memlog.write(json.dumps({"pose": len(drawn), "at": "start", **memory(torch, device)}) + "\n")
            began = time.monotonic()
        with torch.no_grad():
            image = draw(cam)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        if memlog is not None:
            memlog.write(json.dumps({"pose": len(drawn), "at": "end", "seconds": round(time.monotonic() - began, 3),
                                     **memory(torch, device)}) + "\n")
        drawn.append(None)
        if not (np.array_equal(cam["w2c"], saved[0]) and np.array_equal(cam["K"], saved[1])):
            unchanged[0] = False
        return image

    def finish() -> None:
        if inputs and not all(torch.equal(a, b) for a, b in zip(inputs, given)):
            unchanged[0] = False
        (out / "results.json").write_text(json.dumps({"inputs_unchanged": unchanged[0]}) + "\n")

    if spec.get("poses") is not None:
        for k, camera in enumerate(spec["poses"]):
            np.save(out / f"pose-{k}.npy", np.asarray(render(camera).detach().cpu()))
        finish()
        return 0
    images = {}
    answer.write("ready\n")
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("end"):
            for i, image in images.items():
                np.save(out / f"pose-{i}.npy", np.asarray(image.detach().cpu()))
            finish()
            answer.write("saved\n")
            return 0
        images[int(request["i"])] = render(request["camera"])
        answer.write(f"done {int(request['i'])} {request['nonce']}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
