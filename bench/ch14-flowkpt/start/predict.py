"""The reference predictor: the contract a candidate's predict.py meets, implemented for flowkpt checkpoints.

    python -I predict.py --checkpoint CKPT --inputs INPUTS --out OUT [--device cuda] [--precision fp32] [--batch-size 64]

The contract (what the hidden evaluator runs, confined, with no network):
- **Input:** INPUTS/<set>.npy, uint8, (N, 3, 224, 224). Each is a face crop: the ground-truth box,
  squared, with a 0.2 margin. INPUTS/<set>.keys.json, [{"key", "seed"}], gives each crop's
  sampling-noise seed.
- **Output:** OUT/<set>.npy, float32, (N, 68, 2), the landmarks in crop pixels (x, y), one file for every
  input set.
- It reads nothing else under INPUTS, writes only under OUT, and must finish within the evaluator's time
  and memory limits.
- A missing set, a wrong shape or a non-finite value invalidates the whole score.

An arm may replace this file, for example to average several samples. The contract stays fixed. This
reference draws each crop's starting noise from its seed, so its predictions match flowkpt.evaluate's.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off sys.path

import numpy as np  # noqa: E402
import torch  # noqa: E402

from flowkpt import checkpoint, geometry, precision, processes  # noqa: E402
from flowkpt import encoder as encoder_mod  # noqa: E402
from flowkpt.config import Config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    # cuda: the one card this process sees. The gate runs this with CUDA_VISIBLE_DEVICES set to its card's UUID.
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args(argv)
    ck = checkpoint.load(a.checkpoint)
    d = dict(ck["config"], device=a.device)
    d["paths"] = dict(d["paths"], data_300w="", data_300vw="", manifests="", frames="", feature_cache="")
    cfg = Config.from_dict(d, env={})
    device = torch.device(a.device)
    enc = encoder_mod.build(cfg, device)
    model, process = processes.build(cfg, cfg.data.num_keypoints, enc.dim, device)
    model.load_state_dict(ck["model"])
    model.eval()
    os.makedirs(a.out, exist_ok=True)
    sets = sorted(f[:-len(".keys.json")] for f in os.listdir(a.inputs) if f.endswith(".keys.json"))
    for name in sets:
        images = np.load(os.path.join(a.inputs, name + ".npy"), mmap_mode="r")
        with open(os.path.join(a.inputs, name + ".keys.json")) as f:
            seeds = [k["seed"] for k in json.load(f)]
        size = images.shape[-1]
        out = np.zeros((len(seeds), cfg.data.num_keypoints, 2), np.float32)
        with torch.no_grad():
            for s in range(0, len(seeds), a.batch_size):
                x = torch.from_numpy(np.asarray(images[s:s + a.batch_size], dtype=np.float32) / 255.0).to(device)
                noise = torch.stack([torch.randn((cfg.data.num_keypoints, 2), generator=torch.Generator().manual_seed(sd))
                                     for sd in seeds[s:s + a.batch_size]]).to(device)
                gen = None
                if cfg.model.name == "diffusion" and cfg.model.ddim_eta > 0:
                    gen = torch.Generator().manual_seed(seeds[s])
                with precision.autocast(device, a.precision):
                    pred = processes.predict(cfg, process, enc(x), (x.shape[0], cfg.data.num_keypoints, 2), noise, gen)
                out[s:s + x.shape[0]] = geometry.denormalize(pred.float().cpu().numpy(), size)
        tmp = os.path.join(a.out, name + ".tmp.npy")
        np.save(tmp, out)
        os.replace(tmp, os.path.join(a.out, name + ".npy"))
    print(json.dumps({"sets": sets}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
