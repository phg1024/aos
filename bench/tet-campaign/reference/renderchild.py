"""The render child: renders poses with one renderer under torch.no_grad, for bench's render-speed measurement
and the gate's quality check (renderqual.py). The trusted parents run it confined; it is not run by hand.

    python3 -I renderchild.py SPEC

SPEC is JSON: {"device", "out", "poses": null or [camera, ...]} and the renderer:
- a candidate: "build" (build.py's --out) and "artifact" (its prepare's, as preparechild saved it): setup
  loads the artifact onto the device (artifact.load) and calls load(artifact) (candidate.py);
- the reference: "renderer": "tetref", "mesh", "params" (.npz: density, sh) and "dtype": tetref.prepare and
  tetref.render on the original model.

With poses (batch), it renders each, saves <out>/pose-<k>.npy and writes <out>/results.json, {"inputs_unchanged":
the artifact's tensors and every camera's arrays as they were before}, and exits. Without (the pipe), after
setup it writes "ready" and then reads one JSON line at a time from stdin: {"i", "nonce", "camera"} is
rendered, the device synchronized, and answered "done <i> <nonce>"; {"end": true} saves every image as
<out>/pose-<i>.npy, writes results.json and answers "saved". The parent times each pose from its line to the
answer. The answers go to a copy of stdout taken before the renderer is imported; fd 1 itself is moved to a
file, so whatever the renderer prints never reaches the parent, and the nonce, the parent's, is in no line
the renderer is given.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetmesh  # noqa: E402


def main(argv: list) -> int:
    spec = json.loads(argv[0])
    out = Path(spec["out"])
    answer = os.fdopen(os.dup(1), "w", buffering=1)
    stray = os.open(out / "stdout.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(stray, 1)
    os.close(stray)
    import torch
    device = spec["device"]
    inputs = []
    if spec.get("renderer") == "tetref":
        import tetref
        dtype = {"float32": torch.float32, "float64": torch.float64}[spec["dtype"]]
        mesh = tetmesh.load(Path(spec["mesh"]))
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                                  torch.as_tensor(mesh.tets, dtype=torch.long, device=device), dtype=dtype,
                                  device=device)
        with np.load(spec["params"], allow_pickle=False) as z:
            params = {"density": torch.as_tensor(z["density"], dtype=dtype, device=device),
                      "sh": torch.as_tensor(z["sh"], dtype=dtype, device=device)}

        def draw(cam):
            return tetref.render(prepared, params, cam)
    else:
        import artifact
        import candidate
        tetcand = candidate.load(spec["build"])
        arrays = artifact.load(Path(spec["artifact"]))
        loaded = {k: torch.as_tensor(v, device=device) for k, v in arrays.items() if k != "aux"}
        loaded["aux"] = {k: torch.as_tensor(v, device=device) for k, v in arrays["aux"].items()}
        inputs = [t.clone() for t in [*[v for k, v in loaded.items() if k != "aux"], *loaded["aux"].values()]]
        given = [*[v for k, v in loaded.items() if k != "aux"], *loaded["aux"].values()]
        state = tetcand.load(loaded)

        def draw(cam):
            return tetcand.render(state, cam)
    unchanged = [True]

    def render(camera: dict):
        cam = {"w2c": np.array(camera["w2c"], dtype=np.float64), "K": np.array(camera["K"], dtype=np.float64),
               "width": int(camera["width"]), "height": int(camera["height"])}
        saved = (cam["w2c"].copy(), cam["K"].copy())
        with torch.no_grad():
            image = draw(cam)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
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
