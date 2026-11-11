#!/bin/bash
# Builds one of the Chapter 13 envs in scratch, or fetches the LPIPS-VGG backbone. Every part downloads,
# so each runs only after the user approves that download. It runs inside build_job.sh, a Ray job,
# never on the host by hand: the host is shared with Strata.
#
#   build_env.sh tet [--from-lock DIR]      PyTorch for CUDA 12.8, conda's nvcc 12.8: the campaign's env
#   build_env.sh gsplat [--from-lock DIR]   the same, plus gsplat built for sm_75: Phase 0 only
#   build_env.sh lpips-weights              torchvision's VGG16 weights into <scratch>/torch-home
#
# Envs go to $AOS_CH13_SCRATCH/envs/<name>, which must not exist yet; conda's package cache to
# <scratch>/conda-pkgs, never the shared one; locks to a new directory
# $AOS_CH13_SCRATCH/envs/locks/<name>/<UTC time>/, so a rebuild from a lock never overwrites it.
# CONDA names a conda or mamba executable. Needs no GPU. Compiles with MAX_JOBS (default 3) jobs.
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
export CONDA_PKGS_DIRS=$AOS_CH13_SCRATCH/conda-pkgs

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
      [[ -s $weights ]] || { echo "build_env: no weights at $weights after the download" >&2; exit 1; }
      printf '{"url": "%s", "file": "%s", "sha256": "%s"}\n' "$VGG16_URL" "${weights#"$AOS_CH13_SCRATCH"/}" \
        "$(sha256sum "$weights" | cut -d' ' -f1)" > "$torch_home/weights.json"
      cat "$torch_home/weights.json"
    fi
    exit 0 ;;
  *) echo "usage: build_env.sh tet|gsplat [--from-lock DIR] | lpips-weights" >&2; exit 2 ;;
esac

# PyPI only. Any other source, GitHub included, needs its own approval and a change here.
pypi_pin='^gsplat==[0-9]+(\.[0-9]+)*$'
[[ $GSPLAT_SOURCE =~ $pypi_pin ]] || { echo "build_env: GSPLAT_SOURCE must be gsplat==<version> from PyPI: $GSPLAT_SOURCE" >&2; exit 2; }
prefix=$AOS_CH13_SCRATCH/envs/$what
locks=$AOS_CH13_SCRATCH/envs/locks/$what/$(date -u +%Y%m%dT%H%M%SZ)
if [[ -e $prefix ]]; then echo "build_env: $prefix exists; remove it to rebuild" >&2; exit 2; fi
if [[ -e $locks ]]; then echo "build_env: $locks exists" >&2; exit 2; fi
if [[ -n $lock_dir && ! -r $lock_dir/conda.lock ]]; then echo "build_env: no conda.lock in $lock_dir" >&2; exit 2; fi
gsplat_pin=$GSPLAT_SOURCE
if [[ -n $lock_dir && $what == gsplat ]]; then
  gsplat_pin=$(grep '^gsplat' "$lock_dir/pip.lock" 2>/dev/null || true)
  [[ $gsplat_pin =~ $pypi_pin ]] ||
    { echo "build_env: the lock's gsplat is not a PyPI pin: ${gsplat_pin:-none}" >&2; exit 2; }
fi
py=$prefix/bin/python
pip=("$py" -I -m pip install --no-cache-dir --disable-pip-version-check)
# Extensions build with conda's nvcc and headers for the one card, never for whatever card is present,
# with the env's ninja (without it, PyTorch builds one file at a time).
cuda_inc=$prefix/targets/x86_64-linux/include
cuda_lib=$prefix/targets/x86_64-linux/lib
export CUDA_HOME=$prefix CUDA_INC_PATH=$cuda_inc TORCH_CUDA_ARCH_LIST MAX_JOBS=${MAX_JOBS:-3}
export PATH=$prefix/bin:$PATH

if [[ -n $lock_dir ]]; then
  run "$conda" create -y -p "$prefix" --file "$lock_dir/conda.lock"
else
  run "$conda" create -y -p "$prefix" --override-channels -c "$CONDA_CHANNEL" \
    "python=$PYTHON_VERSION" "cuda-version=$CUDA_VERSION" $CONDA_CUDA_PKGS
fi
if [[ $dry != 1 ]]; then
  [[ -r $cuda_inc/cuda_runtime.h ]] || { echo "build_env: no cuda_runtime.h in $cuda_inc" >&2; exit 1; }
  compgen -G "$cuda_lib/libcudart.so*" > /dev/null || { echo "build_env: no libcudart.so in $cuda_lib" >&2; exit 1; }
  [[ -x $prefix/bin/nvcc ]] || { echo "build_env: no nvcc in $prefix/bin" >&2; exit 1; }
fi
if [[ -n $lock_dir ]]; then
  # gsplat builds against torch, so everything else goes in first.
  if [[ $dry != 1 ]]; then grep -v '^gsplat' "$lock_dir/pip.lock" > "$prefix/pip-from-lock.txt"; fi
  run "${pip[@]}" --no-deps --extra-index-url "$TORCH_INDEX_URL" -r "$prefix/pip-from-lock.txt"
else
  run "${pip[@]}" --index-url "$TORCH_INDEX_URL" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
  # shellcheck disable=SC2086
  run "${pip[@]}" --no-deps $BUILD_PIP $COMMON_PIP
fi
if [[ $what == gsplat ]]; then
  run "${pip[@]}" --no-deps --no-build-isolation --no-binary=gsplat "$gsplat_pin"
  # The compiled extension, not the JIT fallback that would build on first use.
  if [[ $dry == 1 ]]; then
    echo "+ $py -I -c from gsplat import csrc"
  elif ! "$py" -I -c "from gsplat import csrc; print('gsplat extension:', csrc.__file__)"; then
    echo "build_env: gsplat's CUDA extension did not build from $gsplat_pin. Stopping: building it from" \
      "GitHub is a separate download that is not approved." >&2
    exit 1
  fi
fi
# Every dependency was pinned and installed without resolution; this says whether any is missing.
run "$py" -I -m pip check

run mkdir -p "$locks"
if [[ $dry == 1 ]]; then echo "+ write locks to $locks"; exit 0; fi
"$conda" list -p "$prefix" --explicit --md5 > "$locks/conda.lock" || exit 1
"$py" -I -m pip freeze --all > "$locks/pip.lock" || exit 1
"$py" -I -m pip list --format json > "$locks/pip-list.json" || exit 1
{
  echo "{"
  echo "  \"env\": \"$what\","
  echo "  \"built_utc\": \"$(date -u +%FT%TZ)\","
  echo "  \"from_lock\": \"$lock_dir\","
  echo "  \"versions_env_sha256\": \"$(sha256sum "$here/versions.env" | cut -d' ' -f1)\","
  echo "  \"conda\": \"$("$conda" --version 2>&1 | head -1)\","
  echo "  \"nvcc\": \"$("$prefix/bin/nvcc" --version 2>&1 | grep -m1 release)\","
  echo "  \"cuda_include\": \"${cuda_inc#"$AOS_CH13_SCRATCH"/}\","
  echo "  \"cuda_lib\": \"${cuda_lib#"$AOS_CH13_SCRATCH"/}\","
  echo "  \"ninja\": \"$("$prefix/bin/ninja" --version 2>&1 | head -1)\","
  echo "  \"max_jobs\": $MAX_JOBS,"
  echo "  \"host_cxx\": \"$(c++ --version 2>&1 | head -1)\","
  echo "  \"conda_lock_sha256\": \"$(sha256sum "$locks/conda.lock" | cut -d' ' -f1)\","
  echo "  \"pip_lock_sha256\": \"$(sha256sum "$locks/pip.lock" | cut -d' ' -f1)\""
  echo "}"
} > "$locks/build.json"
echo "build_env: locks in $locks"
cat "$locks/build.json"
