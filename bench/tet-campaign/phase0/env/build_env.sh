#!/bin/bash
# Builds one of the Chapter 13 envs in scratch, or fetches the LPIPS-VGG backbone. Every part downloads,
# so each runs only after the user approves that download.
#
#   build_env.sh tet [--from-lock DIR]      PyTorch for CUDA 12.8, conda's nvcc 12.8: the campaign's env
#   build_env.sh gsplat [--from-lock DIR]   the same, plus gsplat built for sm_75: Phase 0 only
#   build_env.sh lpips-weights              torchvision's VGG16 weights into <scratch>/torch-home
#
# Envs go to $AOS_CH13_SCRATCH/envs/<name>, which must not exist yet; locks to
# $AOS_CH13_SCRATCH/envs/locks/<name>/. CONDA names a conda or mamba executable. Needs no GPU.
# AOS_ENV_DRY_RUN=1 prints each command instead of running it.
# Exit status: 0 built, 1 a step failed, 2 usage or a refused target.
set -u
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=versions.env
. "$here/versions.env"
what=${1:-}
lock_dir=
if [[ ${2:-} == --from-lock ]]; then lock_dir=${3:?--from-lock needs a directory}; fi
: "${AOS_CH13_SCRATCH:?AOS_CH13_SCRATCH is the scratch directory}"
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "build_env: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
conda=${CONDA:-conda}
dry=${AOS_ENV_DRY_RUN:-0}

run() {
  if [[ $dry == 1 ]]; then echo "+ $*"; return 0; fi
  "$@" || { echo "build_env: failed: $*" >&2; exit 1; }
}

case $what in
  tet|gsplat) ;;
  lpips-weights)
    torch_home=$AOS_CH13_SCRATCH/torch-home
    python=$AOS_CH13_SCRATCH/envs/tet/bin/python
    [[ $dry == 1 || -x $python ]] || { echo "build_env: build the tet env first" >&2; exit 2; }
    run mkdir -p "$torch_home"
    # check_hash compares the file with the hash prefix in its name.
    run env TORCH_HOME="$torch_home" "$python" -I -c \
      "import sys, torch.hub; torch.hub.load_state_dict_from_url(sys.argv[1], check_hash=True, progress=False)" "$VGG16_URL"
    weights=$torch_home/hub/checkpoints/${VGG16_URL##*/}
    if [[ $dry != 1 ]]; then
      printf '{"url": "%s", "file": "%s", "sha256": "%s"}\n' "$VGG16_URL" "${weights#"$AOS_CH13_SCRATCH"/}" \
        "$(sha256sum "$weights" | cut -d' ' -f1)" > "$torch_home/weights.json"
      cat "$torch_home/weights.json"
    fi
    exit 0 ;;
  *) echo "usage: build_env.sh tet|gsplat [--from-lock DIR] | lpips-weights" >&2; exit 2 ;;
esac

prefix=$AOS_CH13_SCRATCH/envs/$what
locks=$AOS_CH13_SCRATCH/envs/locks/$what
if [[ -e $prefix ]]; then echo "build_env: $prefix exists; remove it to rebuild" >&2; exit 2; fi
if [[ -n $lock_dir && ! -r $lock_dir/conda.lock ]]; then echo "build_env: no conda.lock in $lock_dir" >&2; exit 2; fi
py=$prefix/bin/python
pip=("$py" -I -m pip install --no-cache-dir --disable-pip-version-check)
# Extensions build with conda's nvcc for the one card, never for whatever card is present.
export CUDA_HOME=$prefix TORCH_CUDA_ARCH_LIST MAX_JOBS=${MAX_JOBS:-8}

if [[ -n $lock_dir ]]; then
  run "$conda" create -y -p "$prefix" --file "$lock_dir/conda.lock"
  # gsplat builds against torch, so everything else goes in first.
  if [[ $dry != 1 ]]; then grep -v '^gsplat' "$lock_dir/pip.lock" > "$prefix/pip-from-lock.txt"; fi
  run "${pip[@]}" --no-deps --extra-index-url "$TORCH_INDEX_URL" -r "$prefix/pip-from-lock.txt"
  gsplat_pin=$(grep '^gsplat' "$lock_dir/pip.lock" 2>/dev/null || true)
  if [[ $what == gsplat ]]; then
    [[ -n $gsplat_pin || $dry == 1 ]] || { echo "build_env: the lock has no gsplat" >&2; exit 1; }
    run "${pip[@]}" --no-deps --no-build-isolation --no-binary=gsplat "${gsplat_pin:-gsplat}"
  fi
else
  run "$conda" create -y -p "$prefix" --override-channels -c "$CONDA_CHANNEL" \
    "python=$PYTHON_VERSION" "cuda-version=$CUDA_VERSION" $CONDA_CUDA_PKGS
  run "${pip[@]}" --index-url "$TORCH_INDEX_URL" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
  # shellcheck disable=SC2086
  run "${pip[@]}" setuptools==80.9.0 wheel==0.45.1 $COMMON_PIP
  if [[ $what == gsplat ]]; then
    run "${pip[@]}" --no-build-isolation --no-binary=gsplat "$GSPLAT_SOURCE"
  fi
fi
if [[ $what == gsplat ]]; then
  # The compiled extension, not the JIT fallback that would build on first use.
  run "$py" -I -c "from gsplat import csrc; print('gsplat extension:', csrc.__file__)"
fi

run mkdir -p "$locks"
if [[ $dry == 1 ]]; then echo "+ write locks to $locks"; exit 0; fi
"$conda" list -p "$prefix" --explicit --md5 > "$locks/conda.lock" || exit 1
"$py" -I -m pip freeze --all > "$locks/pip.lock" || exit 1
"$py" -I -m pip list --format json > "$locks/pip-list.json" || exit 1
{
  echo "{"
  echo "  \"env\": \"$what\","
  echo "  \"built_utc\": \"$(date -u +%FT%TZ)\","
  echo "  \"from_lock\": $([[ -n $lock_dir ]] && echo true || echo false),"
  echo "  \"versions_env_sha256\": \"$(sha256sum "$here/versions.env" | cut -d' ' -f1)\","
  echo "  \"conda\": \"$("$conda" --version 2>&1 | head -1)\","
  echo "  \"nvcc\": \"$("$prefix/bin/nvcc" --version 2>&1 | grep -m1 release)\","
  echo "  \"host_cxx\": \"$(c++ --version 2>&1 | head -1)\","
  echo "  \"conda_lock_sha256\": \"$(sha256sum "$locks/conda.lock" | cut -d' ' -f1)\","
  echo "  \"pip_lock_sha256\": \"$(sha256sum "$locks/pip.lock" | cut -d' ' -f1)\""
  echo "}"
} > "$locks/build.json"
cat "$locks/build.json"
