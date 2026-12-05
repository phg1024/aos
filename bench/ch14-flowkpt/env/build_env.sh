#!/bin/bash
# Builds the Chapter 14 env in scratch, or fetches the DINOv2-base weights. Both download (PyPI, Hugging
# Face), so each runs only after the user has approved that download. It runs inside a Ray job (node/job.sh),
# never on the host by hand: the host is shared with Strata.
#
#   build_env.sh flowkpt [--from-lock DIR]   a venv over Chapter 13's tet env, plus versions.env's OVERLAY_PIP
#   build_env.sh dino                        DINOv2-base at DINO_REVISION into <scratch>/hf, then loaded offline,
#                                            then copied flat (real files) to <scratch>/hf/dinov2-base
#   build_env.sh dino-flat                   only the flat copy, from the snapshot dino already recorded
#
# AOS_CH14_SCRATCH is the scratch directory. AOS_CH14_BASE_PYTHON is the tet env's python (an absolute path);
# its PyTorch must be BASE_TORCH. The env goes to <scratch>/envs/flowkpt, which must not exist yet; its locks
# to a new directory <scratch>/envs/locks/flowkpt/<UTC time>/, so a rebuild from a lock never overwrites one.
# The weights go to the Hugging Face cache <scratch>/hf/hub, with refs/main naming DINO_REVISION, so the
# source's from_pretrained("facebook/dinov2-base") finds them with HF_HUB_OFFLINE=1 and fetches nothing.
# Needs no GPU. AOS_ENV_DRY_RUN=1 prints each command instead of running it.
# Exit status: 0 done, 1 a step failed, 2 usage or a refused target.
set -u
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=versions.env
. "$here/versions.env"
what=${1:-}
lock_dir=
if [[ ${2:-} == --from-lock ]]; then lock_dir=${3:?--from-lock needs a directory}; fi
: "${AOS_CH14_SCRATCH:?AOS_CH14_SCRATCH is the scratch directory}"
[[ $AOS_CH14_SCRATCH == /* ]] || { echo "build_env: AOS_CH14_SCRATCH must be absolute" >&2; exit 2; }
dry=${AOS_ENV_DRY_RUN:-0}
prefix=$AOS_CH14_SCRATCH/envs/flowkpt
py=$prefix/bin/python

run() {
  if [[ $dry == 1 ]]; then echo "+ $*"; return 0; fi
  "$@" || { echo "build_env: failed: $*" >&2; exit 1; }
}

# The snapshot's files are links into the HF cache's blobs/, which no confinement that grants the snapshot alone
# can follow (Landlock checks the resolved path; preflight p2). Every place that loads DINO reads this flat copy
# of real files instead: <scratch>/hf/dinov2-base, sha-checked against dino.json, then loaded offline from it.
flat_copy() {
  local flat=$AOS_CH14_SCRATCH/hf/dinov2-base
  run "$py" -I -B "$here/dino_flat.py" --record "$AOS_CH14_SCRATCH/hf/dino.json" --out "$flat"
  run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" -I -c '
import sys, torch
from transformers import AutoModel
m = AutoModel.from_pretrained(sys.argv[1]).eval()
with torch.no_grad():
    h = m(pixel_values=torch.zeros(1, 3, 224, 224)).last_hidden_state
assert tuple(h.shape) == (1, 257, 768), tuple(h.shape)
print("build_env: the flat copy loads:", sys.argv[1])
' "$flat"
}

case $what in
  flowkpt) ;;
  dino)
    [[ $dry == 1 || -x $py ]] || { echo "build_env: build the flowkpt env first" >&2; exit 2; }
    hub=$AOS_CH14_SCRATCH/hf/hub
    [[ $DINO_REVISION =~ ^[0-9a-f]{40}$ ]] || { echo "build_env: DINO_REVISION must be a full commit" >&2; exit 2; }
    run mkdir -p "$hub"
    # Only the pinned commit, only DINO_FILES. huggingface_hub checks each file's hash as it downloads.
    run env HF_HOME="$AOS_CH14_SCRATCH/hf" "$py" -I -c '
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[4:], cache_dir=sys.argv[3]))
' "$DINO_REPO" "$DINO_REVISION" "$hub" $DINO_FILES
    cache=$hub/models--${DINO_REPO//\//--}
    run mkdir -p "$cache/refs"
    if [[ $dry != 1 ]]; then printf '%s' "$DINO_REVISION" > "$cache/refs/main"; fi
    # Offline from here: the load must find everything in the cache, and the encoder must give the
    # source's 16 x 16 patch grid (one class token, then the patches) for a 224 x 224 input.
    offline=(env HF_HOME="$AOS_CH14_SCRATCH/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" -I -c '
import hashlib, json, os, sys, torch
from transformers import AutoModel
repo, rev, snap = sys.argv[1], sys.argv[2], sys.argv[3]
m = AutoModel.from_pretrained(repo).eval()
with torch.no_grad():
    h = m(pixel_values=torch.zeros(1, 3, 224, 224)).last_hidden_state
assert tuple(h.shape) == (1, 1 + 16 * 16, 768), tuple(h.shape)
files = {n: hashlib.sha256(open(os.path.join(snap, n), "rb").read()).hexdigest() for n in sys.argv[4:]}
print(json.dumps({"repo": repo, "revision": rev, "snapshot": snap, "files": files, "tokens": list(h.shape)}))
' "$DINO_REPO" "$DINO_REVISION" "$cache/snapshots/$DINO_REVISION" $DINO_FILES)
    if [[ $dry == 1 ]]; then echo "+ ${offline[*]}"; flat_copy; exit 0; fi
    out=$AOS_CH14_SCRATCH/hf/dino.json
    "${offline[@]}" > "$out.tmp" || { echo "build_env: the offline load failed" >&2; exit 1; }
    mv "$out.tmp" "$out"
    flat_copy
    cat "$out"
    exit 0 ;;
  dino-flat)
    # The flat copy alone, from a snapshot `dino` already fetched and recorded: nothing is downloaded.
    [[ $dry == 1 || -s $AOS_CH14_SCRATCH/hf/dino.json ]] || { echo "build_env: run build dino first" >&2; exit 2; }
    flat_copy
    [[ $dry == 1 ]] || cat "$AOS_CH14_SCRATCH/hf/dino.json"
    exit 0 ;;
  *) echo "usage: build_env.sh flowkpt [--from-lock DIR] | dino | dino-flat" >&2; exit 2 ;;
esac

: "${AOS_CH14_BASE_PYTHON:?AOS_CH14_BASE_PYTHON is the tet env python}"
base=$AOS_CH14_BASE_PYTHON
[[ $base == /* ]] || { echo "build_env: AOS_CH14_BASE_PYTHON must be absolute" >&2; exit 2; }
locks=$AOS_CH14_SCRATCH/envs/locks/flowkpt/$(date -u +%Y%m%dT%H%M%SZ)
if [[ -e $prefix ]]; then echo "build_env: $prefix exists; remove it to rebuild" >&2; exit 2; fi
if [[ -e $locks ]]; then echo "build_env: $locks exists" >&2; exit 2; fi
if [[ -n $lock_dir && ! -r $lock_dir/pip.lock ]]; then echo "build_env: no pip.lock in $lock_dir" >&2; exit 2; fi
pip=("$py" -I -m pip install --no-cache-dir --disable-pip-version-check)

# The base must be the tet env as Chapter 13 built it.
run "$base" -I -c 'import sys, torch; v = torch.__version__; sys.exit(0 if v == sys.argv[1] else "base PyTorch is " + v)' "$BASE_TORCH"
run mkdir -p "$locks"
run "$base" -m venv --system-site-packages "$prefix"
if [[ $dry == 1 ]]; then echo "+ constraints: $BASE_CONSTRAINTS"; else
  printf '%s\n' $BASE_CONSTRAINTS > "$locks/constraints.txt"; fi
if [[ -n $lock_dir ]]; then
  run "${pip[@]}" --no-deps -c "$locks/constraints.txt" -r "$lock_dir/pip.lock"
else
  # shellcheck disable=SC2086
  run "${pip[@]}" -c "$locks/constraints.txt" $OVERLAY_PIP
fi
run "$py" -I -m pip check
# Nothing the base provides may be replaced in the overlay: PyTorch and numpy must still load from the base.
run "$py" -I -c '
import sys, numpy, torch, PIL, scipy
for m in (numpy, torch, PIL, scipy):
    if sys.prefix in m.__file__:
        sys.exit(m.__name__ + " was installed into the overlay: " + m.__file__)
import cv2, transformers, hydra, omegaconf, loguru, tensorboard, huggingface_hub
print({m.__name__: m.__version__ for m in (torch, numpy, PIL, scipy, cv2, transformers, hydra, omegaconf, huggingface_hub)})
'
if [[ $dry != 1 ]]; then
  "$py" -I -m pip freeze --local --all > "$locks/pip.lock" || exit 1
  "$base" -I -m pip freeze --all > "$locks/base.lock" || exit 1
  printf '{"base_python": "%s", "base_torch": "%s", "overlay": "%s"}\n' "$base" "$BASE_TORCH" "$prefix" > "$locks/base.json"
  echo "build_env: built $prefix; locks in $locks"
fi
