#!/bin/bash
# One Phase 0 job on the 2080 Ti; Ray runs it as the entrypoint. Usage:
#   job.sh <run name> toolchain                 both envs proved on the card (toolchain_check.py)
#   job.sh <run name> baseline [scene:seed ...]  gsplat fits, by default lego:0 lego:1 lego:2 ficus:0 ship:0 drums:0
# Needs AOS_CH13_SCRATCH (code in <scratch>/code, envs in <scratch>/envs, data in <scratch>/data,
# LPIPS weights in <scratch>/torch-home), AOS_GPU_NAME (spaces as underscores) and AOS_EXPECT_DRIVER.
# Writes everything to <scratch>/phase0/runs/<name> as it happens; a used name is refused untouched.
# Before each fit: the node check (node/health.sh) and the quiet windows (node/windows.py), waiting
# across a window. Each fit runs under a limit, AOS_P0_FIT_SECONDS (default 3600), and a failed fit
# does not stop the rest. No model, no key, no network.
# Exit status: 0 all passed, 2 usage, 3 the node check failed, 5 the run name was used,
# 6 a toolchain check failed, 7 a fit failed.
set -u
name=${1:?run name}; mode=${2:?toolchain or baseline}; shift 2
: "${AOS_CH13_SCRATCH:?}" "${AOS_GPU_NAME:?}" "${AOS_EXPECT_DRIVER:?}"
root=$AOS_CH13_SCRATCH
code=$(cd "$(dirname "$0")/.." && pwd)
fit_limit=${AOS_P0_FIT_SECONDS:-3600}
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "job: bad run name: $name" >&2; exit 2; }
[[ $fit_limit =~ ^[1-9][0-9]*$ ]] || { echo "job: AOS_P0_FIT_SECONDS must be whole seconds" >&2; exit 2; }
case $mode in toolchain|baseline) ;; *) echo "job: mode must be toolchain or baseline" >&2; exit 2 ;; esac

runs=$root/phase0/runs
run_dir=$runs/$name
mkdir -p "$runs"
# mkdir without -p: one of two jobs with the same name wins, and the other touches nothing.
mkdir "$run_dir" 2>/dev/null || { echo "job: $run_dir exists: this run name was used: nothing ran" >&2; exit 5; }

cleanup() {
  local status=$?
  pkill -9 -f -- "$run_dir/" 2>/dev/null
  { date -u +%FT%TZ; echo "exit=$status"; } > "$run_dir/job.ended"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# AOS_P0_EXTRA_PATH is for tests, which put stubs of nvidia-smi and timeout there.
export PATH=${AOS_P0_EXTRA_PATH:+$AOS_P0_EXTRA_PATH:}/usr/bin:/bin
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCH_HOME=$root/torch-home TORCH_EXTENSIONS_DIR=$run_dir/torch-extensions
export AOS_LEFTOVER_PATTERN=$runs/
{ date -u +%FT%TZ; echo "mode=$mode"; echo "args=$*"; echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"; } > "$run_dir/job.started"

health() {
  bash "$code/node/health.sh" >> "$run_dir/health.txt" 2>&1 || {
    echo "job: the node check failed: $(tail -1 "$run_dir/health.txt")" >&2
    exit 3
  }
}

# Waits until work of this many seconds would cross no quiet window.
wait_for_window() {
  local wait
  wait=$(python3 -I "$code/node/windows.py" --seconds "$1" ${AOS_P0_NOW:+--now "$AOS_P0_NOW"} 2>> "$run_dir/windows.txt") || {
    echo "job: no gap between windows fits $1 s" >&2; exit 2; }
  if (( wait > 0 )); then
    echo "job: waiting $wait s for a quiet window to pass" >&2
    sleep "$wait"
  fi
}

if [[ $mode == toolchain ]]; then
  wait_for_window 900
  health
  failed=0
  for env in tet gsplat; do
    extra=()
    [[ $env == gsplat ]] && extra=(--gsplat)
    CUDA_HOME=$root/envs/$env PATH=$root/envs/$env/bin:$PATH timeout --signal=TERM --kill-after=30 600 \
      "$root/envs/$env/bin/python" -I "$code/phase0/env/toolchain_check.py" --gpu-name "$AOS_GPU_NAME" \
      --build-dir "$run_dir/ext-$env" ${extra[@]+"${extra[@]}"} > "$run_dir/toolchain-$env.json" 2> "$run_dir/toolchain-$env.log"
    status=$?
    echo "job: toolchain $env: exit $status"
    (( status == 0 )) || failed=1
  done
  (( failed == 0 )) || exit 6
  exit 0
fi

fits=("$@")
(( ${#fits[@]} )) || fits=(lego:0 lego:1 lego:2 ficus:0 ship:0 drums:0)
for fit in "${fits[@]}"; do
  [[ $fit =~ ^(lego|ficus|ship|drums):[0-9]+$ ]] || { echo "job: bad fit $fit, want scene:seed" >&2; exit 2; }
  [[ -r $root/data/nerf_synthetic/${fit%%:*}/transforms_train.json ]] || { echo "job: no data for ${fit%%:*}" >&2; exit 2; }
done
[[ -r $TORCH_HOME/hub/checkpoints/vgg16-397923af.pth ]] || { echo "job: no LPIPS backbone in $TORCH_HOME" >&2; exit 2; }
py=$root/envs/gsplat/bin/python
failed=0
for fit in "${fits[@]}"; do
  scene=${fit%%:*} seed=${fit##*:}
  wait_for_window "$fit_limit"
  health
  echo "job: fitting $scene seed $seed"
  timeout --signal=TERM --kill-after=60 "$fit_limit" "$py" -I "$code/phase0/gsplat/train_blender.py" \
    --scene-dir "$root/data/nerf_synthetic/$scene" --seed "$seed" --out "$run_dir/$scene-s$seed.json" \
    > "$run_dir/$scene-s$seed.log" 2>&1
  status=$?
  echo "job: $scene seed $seed: exit $status"
  (( status == 0 )) || failed=1
done
"$py" -I "$code/phase0/gsplat/summarize.py" "$run_dir" || failed=1
(( failed == 0 )) || exit 7
