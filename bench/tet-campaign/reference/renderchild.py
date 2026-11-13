"""bench's render child: renders poses with one renderer under torch.no_grad, for the render-speed
measurement and its spot-check. bench.py runs it confined; it is not run by hand.

    python3 -I renderchild.py SPEC

SPEC is JSON: {"renderer": "tetref" or a build directory, "mesh", "params" (an .npz with density and sh),
"device", "dtype", "out", "poses": null or [camera, ...]}.

With poses (batch), it renders each and saves <out>/pose-<k>.npy, and exits. Without (the pipe), after
setup (the renderer imported, the mesh prepared, the params on the device) it writes "ready" and then reads
one JSON line at a time from stdin: {"i", "nonce", "camera"} is rendered, the device synchronized, and
answered "done <i> <nonce>"; {"end": true} saves every image as <out>/pose-<i>.npy and answers "saved".
The parent times each pose from its line to the answer. The answers go to a copy of stdout taken before
the renderer is imported; fd 1 itself is moved to a file, so whatever the renderer prints never reaches
the parent, and the nonce, the parent's, is in no line the renderer is given.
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
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tetloop
    dtype = {"float32": torch.float32, "float64": torch.float64}[spec["dtype"]]
    device = spec["device"]
    if spec["renderer"] == "tetref":
        import tetref as renderer
    else:
        renderer = tetloop.load_renderer(spec["renderer"])
    mesh = tetmesh.load(Path(spec["mesh"]))
    vertices = torch.as_tensor(mesh.vertices, device=device)
    tets = torch.as_tensor(mesh.tets, dtype=torch.long, device=device)
    neighbors = torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device)
    if spec["renderer"] == "tetref":
        prepared = renderer.prepare(vertices, tets, dtype=dtype, device=device, neighbors=neighbors)
    else:
        prepared = renderer.prepare(vertices, tets, neighbors=neighbors, device=device)
    with np.load(spec["params"], allow_pickle=False) as z:
        params = {"density": torch.as_tensor(z["density"], dtype=dtype, device=device),
                  "sh": torch.as_tensor(z["sh"], dtype=dtype, device=device)}

    def render(camera: dict):
        cam = {"w2c": np.asarray(camera["w2c"]), "K": np.asarray(camera["K"]), "width": int(camera["width"]),
               "height": int(camera["height"])}
        with torch.no_grad():
            image = renderer.render(prepared, params, cam)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        return image

    if spec.get("poses") is not None:
        for k, camera in enumerate(spec["poses"]):
            np.save(out / f"pose-{k}.npy", render(camera).detach().cpu().numpy())
        return 0
    images = {}
    answer.write("ready\n")
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("end"):
            for i, image in images.items():
                np.save(out / f"pose-{i}.npy", image.detach().cpu().numpy())
            answer.write("saved\n")
            return 0
        images[int(request["i"])] = render(request["camera"])
        answer.write(f"done {int(request['i'])} {request['nonce']}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
