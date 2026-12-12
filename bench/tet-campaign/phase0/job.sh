#!/bin/bash
# One Phase 0 job on the campaign GPU; Ray runs it as the entrypoint. Usage:
#   job.sh <run name> toolchain                 both envs proved on the card (toolchain_check.py)
#   job.sh <run name> baseline [options] [scene:seed ...]  gsplat fits, by default lego:0 lego:1 lego:2 ficus:0
#                                                          ship:0 drums:0
#   job.sh <run name> visuals [options] [scene:seed ...]   the same fits with --visuals (model and pictures), by
#                                                          default lego:0 ficus:0
#   job.sh <run name> sizing smoke|grid-1|grid-2|hull-a|hull-b|color-a|equal-tet|equal-corner                   Phase 1: phase1/sizing.py on lego in the tet env,
#                                                          under AOS_P1_SIZING_SECONDS (default 3600)
#   job.sh <run name> calibrate [seeds [fitted model]]     Phase 1: lego's frozen mesh (hull.py), then
#                                                          gradcheck.py --calibrate and renderdiff.py
#                                                          --calibrate (default 2 seeds each; with a fitted
#                                                          model, a plain absolute path to a file inside the
#                                                          scratch, --fitted to both), together under
#                                                          AOS_P1_CALIBRATE_SECONDS (default: the mesh's 300 s
#                                                          plus 900 s a seed); writes
#                                                          <run>/calibration/ and <run>/renderdiff/, each with
#                                                          its calibration.json; nothing frozen
#   job.sh <run name> graddiag <seeds> <fitted model>|small [calibration]
#                                                          Phase 1: lego's frozen mesh, then graddiag.py: the
#                                                          lego class's diagnosis (Book, after cal-f3), or with
#                                                          small, no mesh, the regular and degenerate classes'
#                                                          (after cal-f4); seeds 1 to 10, fresh or with a
#                                                          gradcheck calibration.json the first of its seeds
#                                                          replayed; paths as calibrate's fitted model; under
#                                                          AOS_P1_GRADDIAG_SECONDS (default 300 s plus 900 s a
#                                                          seed); writes <run>/graddiag/diagnosis.json; nothing
#                                                          frozen
#   job.sh <run name> refspeed <set> <lego model> <ficus model> <ship model> <drums model>
#                                                          Phase 1 (decision 12): the four scenes' meshes
#                                                          (hull.py), then bench.py --reference-speed: the start
#                                                          package measured as a candidate is, REFSPEED_RUNS
#                                                          runs, on those models (plain absolute paths in the
#                                                          scratch), into <scratch>/phase1/freeze/<set>/
#                                                          reference-speed.json; under AOS_P1_REFSPEED_SECONDS
#                                                          (default 3600)
#   job.sh <run name> freeze-fits <set> lego|ficus|ship|drums <seeds> [<short seeds>]
#                                                          Phase 1: the scene's frozen mesh (hull.py), then the
#                                                          reference's fits (gatefit.py --freeze), one at a
#                                                          time, each window-checked, into
#                                                          <scratch>/phase1/freeze/<set>/<scene>.json; seeds are
#                                                          comma lists (0,1,2); for lego it ends with the
#                                                          reference's render speed (10 runs); work a window
#                                                          would cut is left in remaining.txt; a fit that fails
#                                                          for a reason not infrastructure stops it (exit 7)
#   job.sh <run name> preflight <set> [case ...]          Phase 1: campaign/preflight.py, one case (with its
#                                                          independent runs) at a time, each window-checked, into
#                                                          <scratch>/phase1/preflight/<set>/preflight.json (cases
#                                                          already there are skipped); by default every case;
#                                                          cases a window would cut are left in remaining.txt
#   job.sh <run name> preflight-rounds <set> [case ...]   Phase 1: campaign/preflight_rounds.py, layer B: one
#                                                          scripted round (campaign.sh, its own campaign) at a
#                                                          time, each window-checked, into the same set's
#                                                          preflight.json; needs AOS_BIN; never a key
# options, passed to train_blender.py as given (its defaults otherwise): --size 400|800,
# --opacity-reset 3dgs|none, --opacities-lr 0.NNN, --ssim-padding valid|same, --init-colors uniform|3dgs,
# --init-quats random|identity. At --size 800 a fit's limit defaults to 7200 s, at 400 to 3600.
# Needs AOS_CH13_SCRATCH (code in <scratch>/code, envs in <scratch>/envs, data in <scratch>/data,
# LPIPS weights in <scratch>/torch-home), AOS_GPU_NAME (spaces as underscores) and AOS_EXPECT_DRIVER.
# Writes everything to <scratch>/phase0/runs/<name> as it happens; a used name is refused untouched.
#
# Each fit, and each toolchain check, runs under timeout in a process group of its own, whose id is in
# <run>/fit.pgid while it runs, with AOS_CH13_RUN=<run dir> in its environment. Only that group is ever
# killed: when it ends, and from the TERM trap when the job is stopped. Before each one: the node check
# (node/health.sh), and the quiet windows (node/windows.py). Work that would cross a window is not
# started: the job ends and writes the fits left to <run>/remaining.txt for a new submission, so the
# card never sits idle waiting. Each fit's limit is AOS_P0_FIT_SECONDS (default 3600); a failed fit
# does not stop the rest. TORCH_CUDA_ARCH_LIST comes from env/versions.env. No model, no key, no network.
# Exit status: 0 all passed, 2 usage, 3 the node check failed, 5 the run name was used,
# 6 a toolchain check failed, 7 a fit (or the mesh or the calibration) failed, 8 stopped before a quiet
# window, 143 stopped.
set -u
name=${1:?run name}; mode=${2:?toolchain, baseline, visuals, sizing, calibrate, graddiag, refspeed, freeze-fits, preflight or preflight-rounds}; shift 2
: "${AOS_CH13_SCRATCH:?}" "${AOS_GPU_NAME:?}" "${AOS_EXPECT_DRIVER:?}"
root=$AOS_CH13_SCRATCH
code=$(cd "$(dirname "$0")/.." && pwd)
kill_after=60
# What the windows must leave room for beyond a limit: timeout's kill-after, and setup or a slow exit.
margin=120
toolchain_limit=600
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "job: bad run name: $name" >&2; exit 2; }
case $mode in toolchain|baseline|visuals|sizing|calibrate|graddiag|refspeed|freeze-fits|preflight|preflight-rounds) ;; *) echo "job: mode must be toolchain, baseline, visuals, sizing, calibrate, graddiag, refspeed, freeze-fits, preflight or preflight-rounds" >&2; exit 2 ;; esac
# A reference fit and its scoring (gatefit's FIT_LIMIT and SCORE_LIMIT, a resume inside them), and a short fit.
freeze_fit_limit=2400 freeze_short_limit=900 freeze_render_limit=1200 freeze_renders=10
if [[ $mode == freeze-fits ]]; then
  [[ ($# == 3 || $# == 4) && $1 =~ ^[a-z0-9][a-z0-9-]{0,30}$ && $2 =~ ^(lego|ficus|ship|drums)$ && $3 =~ ^[0-9]+(,[0-9]+)*$ &&
     ${4:-0} =~ ^[0-9]+(,[0-9]+)*$ ]] ||
    { echo "job: freeze-fits takes a set name, lego, ficus, ship or drums, seeds (0,1,...) and optionally short-fit seeds" >&2; exit 2; }
fi
# One preflight case: its whole gate (build, gradcheck, renderdiff, both fits, bench) and its independent runs.
preflight_case_limit=7200
# Scripted rounds go through campaign.sh, which refuses a round (exit 8) that would cross a quiet window: one round's
# outer limit (make_workflow.py --limit) and kill-after. The window check before each case is that span with the
# margin, as submit.sh's. A case's own limit is preflight_rounds.LIMIT (two rounds, for both attempts of the leftover
# case, and an hour; must match it) and room for it to write its row. Part 1's 15,000 s was below one HQ round.
if [[ $mode == preflight-rounds ]]; then
  round_limit=$(python3 -I "$code/campaign/make_workflow.py" --limit) && [[ $round_limit =~ ^[1-9][0-9]*$ ]] ||
    { echo "job: make_workflow.py --limit failed" >&2; exit 2; }
  preflight_round_window=$((round_limit + kill_after + margin))
  preflight_round_limit=$((2 * round_limit + 3600 + 600))
fi
if [[ $mode == preflight || $mode == preflight-rounds ]]; then
  [[ $# -ge 1 && $1 =~ ^[a-z0-9][a-z0-9-]{0,30}$ ]] || { echo "job: preflight takes a set name and optionally cases" >&2; exit 2; }
  for c in "${@:2}"; do
    [[ $c =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "job: bad preflight case: $c" >&2; exit 2; }
  done
fi
sizing_limit=${AOS_P1_SIZING_SECONDS:-3600}
# The lego mesh's build: about 10 s on the node. A seed costs about 720 s (cal-2: gradcheck 190 s, renderdiff
# 530 s); the default limit allows 900 s a seed. The calibrations share what the mesh leaves: gradcheck gets
# gradcheck_share percent of it, renderdiff whatever gradcheck left.
mesh_limit=300 seed_seconds=900 gradcheck_share=35
# A file the calibrations or the diagnosis read in their own (unconfined) parents: a plain absolute path to a
# readable file inside the scratch, not a link.
scratch_file() {
  [[ $1 =~ ^/[A-Za-z0-9._/-]+$ && $1 == "$root"/* && ! $1 =~ (^|/)\.\.?(/|$) && -f $1 && ! -L $1 && -r $1 ]]
}
if [[ $mode == calibrate ]]; then
  [[ $# -le 2 && ${1:-2} =~ ^([1-9]|10)$ ]] ||
    { echo "job: calibrate takes a seed count, 1 to 10, and optionally the fitted lego model" >&2; exit 2; }
  # The fitted model both calibrations add to their lego cases, as the gate does once frozen-models/lego.npz
  # exists. Read by the calibrations' own (unconfined) parents, which write its noisy copies into the inputs.
  fitted=()
  if (( $# == 2 )); then
    scratch_file "$2" ||
      { echo "job: the fitted model must be a plain absolute path to a readable file inside the scratch" >&2; exit 2; }
    fitted=(--fitted "$2")
  fi
  calibrate_limit=${AOS_P1_CALIBRATE_SECONDS:-$((mesh_limit + seed_seconds * ${1:-2}))}
  [[ $calibrate_limit =~ ^[1-9][0-9]*$ ]] && (( calibrate_limit > mesh_limit )) ||
    { echo "job: AOS_P1_CALIBRATE_SECONDS must be whole seconds above $mesh_limit" >&2; exit 2; }
fi
refspeed_runs=5
if [[ $mode == refspeed ]]; then
  [[ $# == 5 && $1 =~ ^[a-z0-9][a-z0-9-]{0,30}$ ]] ||
    { echo "job: refspeed takes a set name and the lego, ficus, ship and drums models" >&2; exit 2; }
  for model in "${@:2}"; do
    scratch_file "$model" || { echo "job: a model must be a plain absolute path to a readable file inside the scratch" >&2; exit 2; }
  done
  refspeed_limit=${AOS_P1_REFSPEED_SECONDS:-3600}
  [[ $refspeed_limit =~ ^[1-9][0-9]*$ ]] && (( refspeed_limit > 4 * mesh_limit )) ||
    { echo "job: AOS_P1_REFSPEED_SECONDS must be whole seconds above $((4 * mesh_limit))" >&2; exit 2; }
fi
if [[ $mode == graddiag ]]; then
  [[ ($# == 2 || $# == 3) && $1 =~ ^([1-9]|10)$ ]] ||
    { echo "job: graddiag takes a seed count, 1 to 10, the fitted lego model or small, and optionally a calibration to replay" >&2; exit 2; }
  { [[ $2 == small ]] || scratch_file "$2"; } && { (( $# == 2 )) || scratch_file "$3"; } ||
    { echo "job: the fitted model and the calibration must be plain absolute paths to readable files inside the scratch" >&2; exit 2; }
  replay=()
  (( $# == 3 )) && replay=(--replay "$3")
  graddiag_limit=${AOS_P1_GRADDIAG_SECONDS:-$((mesh_limit + seed_seconds * $1))}
  [[ $graddiag_limit =~ ^[1-9][0-9]*$ ]] && (( graddiag_limit > mesh_limit )) ||
    { echo "job: AOS_P1_GRADDIAG_SECONDS must be whole seconds above $mesh_limit" >&2; exit 2; }
fi
if [[ $mode == sizing ]]; then
  [[ ${1:-} =~ ^(smoke|grid-1|grid-2|hull-a|hull-b|color-a|equal-tet|equal-corner)$ && $# == 1 ]] || { echo "job: sizing takes one plan: smoke, grid-1, grid-2, hull-a, hull-b, color-a, equal-tet or equal-corner" >&2; exit 2; }
  [[ $sizing_limit =~ ^[1-9][0-9]*$ ]] || { echo "job: AOS_P1_SIZING_SECONDS must be whole seconds" >&2; exit 2; }
fi
# The trainer's options, before the fits.
size=400 opts=()
while [[ $mode == baseline || $mode == visuals ]] && [[ ${1:-} == --* ]]; do
  (( $# >= 2 )) || { echo "job: $1 needs a value" >&2; exit 2; }
  case "$1 $2" in
    "--size 400"|"--size 800") size=$2 ;;
    "--opacity-reset 3dgs"|"--opacity-reset none"|"--ssim-padding valid"|"--ssim-padding same") ;;
    "--init-colors uniform"|"--init-colors 3dgs"|"--init-quats random"|"--init-quats identity") ;;
    --opacities-lr\ *) [[ $2 =~ ^0?\.[0-9]+$ ]] || { echo "job: --opacities-lr wants a number below 1: $2" >&2; exit 2; } ;;
    *) echo "job: not an option this job takes: $1 $2" >&2; exit 2 ;;
  esac
  opts+=("$1" "$2")
  shift 2
done
fit_limit=${AOS_P0_FIT_SECONDS:-$([[ $size == 800 ]] && echo 7200 || echo 3600)}
[[ $fit_limit =~ ^[1-9][0-9]*$ ]] || { echo "job: AOS_P0_FIT_SECONDS must be whole seconds" >&2; exit 2; }

runs=$root/phase0/runs
run_dir=$runs/$name
mkdir -p "$runs"
# mkdir without -p: one of two jobs with the same name wins, and the other touches nothing.
mkdir "$run_dir" 2>/dev/null || { echo "job: $run_dir exists: this run name was used: nothing ran" >&2; exit 5; }

group=
# Kills the running group, if any: TERM, then KILL within 2 s, because Ray's own stop sends
# SIGKILL a few seconds after SIGTERM and this must finish first.
stop_group() {
  [[ -n $group ]] || return 0
  kill -TERM -- "-$group" 2>/dev/null
  local i
  for i in 1 2 3 4; do
    pgrep -g "$group" > /dev/null 2>&1 || break
    sleep 0.5
  done
  kill -KILL -- "-$group" 2>/dev/null
  rm -f "$run_dir/fit.pgid"
  group=
}
cleanup() {
  local status=$?
  stop_group
  { date -u +%FT%TZ; echo "exit=$status"; } > "$run_dir/job.ended"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# AOS_P0_EXTRA_PATH is for tests, which put stubs of nvidia-smi and timeout there.
export PATH=${AOS_P0_EXTRA_PATH:+$AOS_P0_EXTRA_PATH:}/usr/bin:/bin
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCH_HOME=$root/torch-home TORCH_EXTENSIONS_DIR=$run_dir/torch-extensions
# The card's arch for every extension build in either mode, from the pins (the plan's 7.5).
TORCH_CUDA_ARCH_LIST=$(sed -n 's/^TORCH_CUDA_ARCH_LIST=//p' "$code/phase0/env/versions.env")
[[ $TORCH_CUDA_ARCH_LIST =~ ^[0-9]+\.[0-9]+$ ]] || { echo "job: no TORCH_CUDA_ARCH_LIST in versions.env" >&2; exit 2; }
export TORCH_CUDA_ARCH_LIST
export AOS_CH13_RUNS=$runs
{ date -u +%FT%TZ; echo "mode=$mode"; echo "args=$*"; echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"; } > "$run_dir/job.started"

health() {
  bash "$code/node/health.sh" >> "$run_dir/health.txt" 2>&1 || {
    echo "job: the node check failed: $(tail -1 "$run_dir/health.txt")" >&2
    exit 3
  }
}

# True when work of this many seconds, started now, crosses no quiet window.
window_clear() {
  local wait
  wait=$(python3 -I "$code/node/windows.py" --seconds "$1" ${AOS_P0_NOW:+--now "$AOS_P0_NOW"} 2>> "$run_dir/windows.txt") || return 1
  [[ $wait == 0 ]]
}

# run_in_group LIMIT OUT ERR COMMAND...: runs COMMAND under timeout in its own process group and waits.
# Returns its status. Whatever is left in the group afterwards is killed.
run_in_group() {
  local limit=$1 out=$2 err=$3 status
  shift 3
  set -m
  env AOS_CH13_RUN="$run_dir" timeout --signal=TERM --kill-after="$kill_after" "$limit" "$@" > "$out" 2> "$err" &
  group=$!
  set +m
  echo "$group" > "$run_dir/fit.pgid"
  wait "$group"
  status=$?
  stop_group
  return $status
}

if [[ $mode == toolchain ]]; then
  if ! window_clear $((2 * (toolchain_limit + kill_after) + margin)); then
    echo "job: the toolchain checks would cross a quiet window: nothing ran" >&2
    echo toolchain > "$run_dir/remaining.txt"
    exit 8
  fi
  health
  failed=0
  for env in tet gsplat; do
    extra=()
    [[ $env == gsplat ]] && extra=(--gsplat)
    prefix=$root/envs/$env
    # ninja from the env, and conda-forge's CUDA 12 layout for headers and libraries.
    CUDA_HOME=$prefix CUDA_INC_PATH=$prefix/targets/x86_64-linux/include PATH=$prefix/bin:$PATH \
      run_in_group "$toolchain_limit" "$run_dir/toolchain-$env.json" "$run_dir/toolchain-$env.log" \
      "$prefix/bin/python" -I "$code/phase0/env/toolchain_check.py" --gpu-name "$AOS_GPU_NAME" \
      --build-dir "$run_dir/ext-$env" ${extra[@]+"${extra[@]}"}
    status=$?
    echo "job: toolchain $env: exit $status"
    (( status == 0 )) || failed=1
  done
  (( failed == 0 )) || exit 6
  exit 0
fi

if [[ $mode == sizing ]]; then
  if ! window_clear $((sizing_limit + kill_after + margin)); then
    echo "job: the sizing run would cross a quiet window: nothing ran" >&2
    echo "sizing $1" > "$run_dir/remaining.txt"
    exit 8
  fi
  [[ -r $root/data/nerf_synthetic/lego/transforms_train.json ]] || { echo "job: no data for lego" >&2; exit 2; }
  health
  # sizing.py stops starting work 120 s before the limit, so it writes its report before timeout's TERM.
  run_in_group "$sizing_limit" "$run_dir/sizing.log" "$run_dir/sizing.err" \
    "$root/envs/tet/bin/python" -I "$code/phase1/sizing.py" --scene-dir "$root/data/nerf_synthetic/lego" \
    --out "$run_dir/sizing" --plan "$1" --seconds $((sizing_limit - 120))
  status=$?
  echo "job: sizing $1: exit $status"
  (( status == 0 )) || exit 7
  exit 0
fi

if [[ $mode == calibrate ]]; then
  if ! window_clear $((calibrate_limit + 2 * kill_after + margin)); then
    echo "job: the calibration would cross a quiet window: nothing ran" >&2
    echo "calibrate ${1:-2}${2:+ $2}" > "$run_dir/remaining.txt"
    exit 8
  fi
  scene=$root/data/nerf_synthetic/lego
  [[ -r $scene/transforms_train.json ]] || { echo "job: no data for lego" >&2; exit 2; }
  health
  py=$root/envs/tet/bin/python
  # The frozen size's defaults (hull.POINTS, PLACEMENT); gradcheck refuses a mesh that is not the frozen
  # lego mesh's hash (freeze-size.json) before anything else runs.
  run_in_group "$mesh_limit" "$run_dir/mesh.log" "$run_dir/mesh.err" \
    "$py" -I "$code/reference/hull.py" "$run_dir/lego.npz" --scene-dir "$scene"
  status=$?
  echo "job: lego mesh: exit $status"
  (( status == 0 )) || exit 7
  started=$SECONDS
  run_in_group $(((calibrate_limit - mesh_limit) * gradcheck_share / 100)) "$run_dir/calibrate.log" \
    "$run_dir/calibrate.err" "$py" -I "$code/reference/gradcheck.py" --calibrate --mesh "$run_dir/lego.npz" \
    --train "$scene" --out "$run_dir/calibration" --seeds "${1:-2}" ${fitted[@]+"${fitted[@]}"}
  status=$?
  echo "job: gradcheck calibration: exit $status"
  (( status == 0 )) || exit 7
  left=$((calibrate_limit - mesh_limit - (SECONDS - started) - kill_after))
  (( left > 60 )) || { echo "job: no time left for renderdiff's calibration" >&2; exit 7; }
  run_in_group "$left" "$run_dir/renderdiff.log" "$run_dir/renderdiff.err" \
    "$py" -I "$code/reference/renderdiff.py" --calibrate --mesh "$run_dir/lego.npz" \
    --out "$run_dir/renderdiff" --seeds "${1:-2}" ${fitted[@]+"${fitted[@]}"}
  status=$?
  echo "job: renderdiff calibration: exit $status"
  (( status == 0 )) || exit 7
  exit 0
fi

if [[ $mode == refspeed ]]; then
  if ! window_clear $((refspeed_limit + 5 * kill_after + margin)); then
    echo "job: the reference speed would cross a quiet window: nothing ran" >&2
    echo "refspeed $*" > "$run_dir/remaining.txt"
    exit 8
  fi
  card=${CUDA_VISIBLE_DEVICES-}
  [[ $card =~ ^GPU-[0-9a-f-]+$ ]] || { echo "job: CUDA_VISIBLE_DEVICES is '$card', want one card's UUID" >&2; exit 3; }
  health
  py=$root/envs/tet/bin/python
  started=$SECONDS
  scenes=(lego ficus ship drums)
  for i in 0 1 2 3; do
    scene=${scenes[$i]}
    run_in_group "$mesh_limit" "$run_dir/mesh-$scene.log" "$run_dir/mesh-$scene.err" \
      "$py" -I "$code/reference/hull.py" "$run_dir/$scene.npz" --scene-dir "$root/data/nerf_synthetic/$scene"
    status=$?
    echo "job: $scene mesh: exit $status"
    (( status == 0 )) || exit 7
  done
  mkdir "$run_dir/bench"
  python3 -I -c 'import json, sys
run, card, models = sys.argv[1], sys.argv[2], sys.argv[3:]
scenes = [{"name": n, "mesh": f"{run}/{n}.npz", "model": m} for n, m in zip(("lego", "ficus", "ship", "drums"), models)]
json.dump({"bench_dir": f"{run}/bench", "gpu": card, "scenes": scenes}, open(f"{run}/refspeed.json", "w"))' \
    "$run_dir" "$card" "${@:2}"
  out=$root/phase1/freeze/$1
  mkdir -p "$out"
  run_in_group $((refspeed_limit - (SECONDS - started))) "$run_dir/refspeed.log" "$run_dir/refspeed.err" \
    "$py" -I "$code/reference/bench.py" --reference-speed "$refspeed_runs" --config "$run_dir/refspeed.json" \
    --out "$out/reference-speed.json"
  status=$?
  echo "job: reference speed: exit $status"
  (( status == 0 )) || exit 7
  exit 0
fi

if [[ $mode == graddiag ]]; then
  if ! window_clear $((graddiag_limit + 2 * kill_after + margin)); then
    echo "job: the diagnosis would cross a quiet window: nothing ran" >&2
    echo "graddiag $*" > "$run_dir/remaining.txt"
    exit 8
  fi
  py=$root/envs/tet/bin/python
  if [[ $2 == small ]]; then
    # The small cases need no lego mesh, data or fitted model.
    health
    which=(--classes regular,degenerate)
  else
    scene=$root/data/nerf_synthetic/lego
    [[ -r $scene/transforms_train.json ]] || { echo "job: no data for lego" >&2; exit 2; }
    health
    run_in_group "$mesh_limit" "$run_dir/mesh.log" "$run_dir/mesh.err" \
      "$py" -I "$code/reference/hull.py" "$run_dir/lego.npz" --scene-dir "$scene"
    status=$?
    echo "job: lego mesh: exit $status"
    (( status == 0 )) || exit 7
    which=(--mesh "$run_dir/lego.npz" --train "$scene" --fitted "$2")
  fi
  run_in_group $((graddiag_limit - mesh_limit)) "$run_dir/graddiag.log" "$run_dir/graddiag.err" \
    "$py" -I "$code/reference/graddiag.py" "${which[@]}" \
    --out "$run_dir/graddiag" --seeds "$1" ${replay[@]+"${replay[@]}"}
  status=$?
  echo "job: graddiag: exit $status"
  (( status == 0 )) || exit 7
  exit 0
fi

if [[ $mode == preflight ]]; then
  set_name=$1
  shift
  known=$(python3 -I "$code/campaign/preflight.py" --list | sed 's/:.*//')
  cases=("$@")
  (( ${#cases[@]} )) || read -r -a cases <<< "$(echo $known)"
  for c in "${cases[@]}"; do
    grep -qx -- "$c" <<< "$known" || { echo "job: preflight has no case $c" >&2; exit 2; }
  done
  card=${CUDA_VISIBLE_DEVICES-}
  [[ $card =~ ^GPU-[0-9a-f-]+$ ]] || { echo "job: CUDA_VISIBLE_DEVICES is '$card', want one card's UUID" >&2; exit 3; }
  out=$root/phase1/preflight/$set_name
  mkdir -p "$out"
  py=$root/envs/tet/bin/python
  left=()
  for c in "${cases[@]}"; do
    if (( ${#left[@]} )) || ! window_clear $((preflight_case_limit + kill_after + margin)); then
      left+=("$c")
      continue
    fi
    health
    run_in_group "$preflight_case_limit" "$run_dir/preflight-$c.log" "$run_dir/preflight-$c.err" "$py" -I \
      "$code/campaign/preflight.py" --scratch "$root" --gpu "$card" --out "$out" --case "$c"
    status=$?
    echo "job: preflight $c: exit $status"
    # 0: as expected; 1: a case not as expected, which is a result for the review, not a failed job.
    (( status <= 1 )) || exit 7
  done
  if (( ${#left[@]} )); then
    echo "preflight $set_name ${left[*]}" > "$run_dir/remaining.txt"
    echo "job: a quiet window: the cases left are in remaining.txt" >&2
    exit 8
  fi
  exit 0
fi

if [[ $mode == preflight-rounds ]]; then
  set_name=$1
  shift
  [[ ${AOS_BIN:-} == /* && -x ${AOS_BIN:-} ]] || { echo "job: preflight-rounds needs AOS_BIN, the absolute path of aos" >&2; exit 2; }
  known=$(python3 -I "$code/campaign/preflight_rounds.py" --list | sed 's/:.*//')
  cases=("$@")
  (( ${#cases[@]} )) || read -r -a cases <<< "$(echo $known)"
  for c in "${cases[@]}"; do
    grep -qx -- "$c" <<< "$known" || { echo "job: preflight-rounds has no case $c" >&2; exit 2; }
  done
  card=${CUDA_VISIBLE_DEVICES-}
  [[ $card =~ ^GPU-[0-9a-f-]+$ ]] || { echo "job: CUDA_VISIBLE_DEVICES is '$card', want one card's UUID" >&2; exit 3; }
  out=$root/phase1/preflight/$set_name
  mkdir -p "$out"
  py=$root/envs/tet/bin/python
  left=()
  for c in "${cases[@]}"; do
    if (( ${#left[@]} )) || ! window_clear $preflight_round_window; then
      left+=("$c")
      continue
    fi
    health
    # campaign.sh's environment, as a campaign job has it (AOS_CH13_SCRATCH, AOS_BIN, AOS_GPU_NAME,
    # AOS_EXPECT_DRIVER, the card); preflight_rounds.py adds the scripted mode and its model's address.
    run_in_group "$preflight_round_limit" "$run_dir/rounds-$c.log" "$run_dir/rounds-$c.err" "$py" -I \
      "$code/campaign/preflight_rounds.py" --scratch "$root" --set "$set_name" --out "$out" --case "$c"
    status=$?
    echo "job: preflight round $c: exit $status"
    if (( status == 8 )); then
      left+=("$c")
      continue
    fi
    (( status <= 1 )) || exit 7
  done
  if (( ${#left[@]} )); then
    echo "preflight-rounds $set_name ${left[*]}" > "$run_dir/remaining.txt"
    echo "job: a quiet window: the rounds left are in remaining.txt" >&2
    exit 8
  fi
  exit 0
fi

if [[ $mode == freeze-fits ]]; then
  set_name=$1 scene=$2
  IFS=, read -r -a seeds <<< "$3"
  shorts=()
  [[ -n ${4:-} ]] && IFS=, read -r -a shorts <<< "$4"
  data=$root/data/nerf_synthetic/$scene
  [[ -r $data/transforms_train.json && -r $data/transforms_test.json ]] || { echo "job: no data for $scene" >&2; exit 2; }
  out=$root/phase1/freeze/$set_name
  mkdir -p "$out"
  health
  py=$root/envs/tet/bin/python
  run_in_group "$mesh_limit" "$run_dir/mesh.log" "$run_dir/mesh.err" "$py" -I "$code/reference/hull.py" \
    "$run_dir/$scene.npz" --scene-dir "$data"
  status=$?
  echo "job: $scene mesh: exit $status"
  (( status == 0 )) || exit 7
  # One fit at a time, so a quiet window costs at most the fit it would cut; gatefit appends each to the set's
  # record and skips seeds already there. A new record gets its plan, these seeds, so its quality is the whole
  # set's; a continuation's record has it already, and its seeds (remaining.txt's) are what is left of it.
  plan=()
  [[ -e $out/$scene.json ]] || plan=(--plan-seeds "$3" "--plan-short=${4:-}")
  done_seeds=() done_shorts=() stopped=0
  for kind in fit short; do
    if [[ $kind == fit ]]; then list=(${seeds[@]+"${seeds[@]}"}) limit=$freeze_fit_limit
    else list=(${shorts[@]+"${shorts[@]}"}) limit=$freeze_short_limit; fi
    for seed in ${list[@]+"${list[@]}"}; do
      if ! window_clear $((limit + kill_after + margin)); then
        stopped=1
        break 2
      fi
      # --short= and --seeds=: no empty argument, which bash 3.2 can turn into a stray byte inside "${a[@]}".
      if [[ $kind == fit ]]; then which=(--seeds "$seed" --short=); else which=(--seeds= --short "$seed"); fi
      run_in_group "$limit" "$run_dir/$kind-$seed.log" "$run_dir/$kind-$seed.err" "$py" -I "$code/reference/gatefit.py" \
        --freeze --scene "$scene" --mesh "$run_dir/$scene.npz" --train "$data" --test "$data" --out "$out" \
        ${plan[@]+"${plan[@]}"} "${which[@]}"
      status=$?
      echo "job: $scene $kind seed $seed: exit $status"
      (( status == 0 )) || exit 7
      if [[ $kind == fit ]]; then done_seeds+=("$seed"); else done_shorts+=("$seed"); fi
    done
  done
  # lego's reference render speed (bench's protocol, freeze_renders runs), once its fits are in: freeze skips
  # the runs already measured, so a continuation finishes it.
  if (( ! stopped )) && [[ $scene == lego ]]; then
    if window_clear $((freeze_render_limit + kill_after + margin)); then
      run_in_group "$freeze_render_limit" "$run_dir/render.log" "$run_dir/render.err" "$py" -I "$code/reference/gatefit.py" \
        --freeze --scene lego --mesh "$run_dir/lego.npz" --train "$data" --test "$data" --out "$out" \
        ${plan[@]+"${plan[@]}"} --seeds= --short= --renders "$freeze_renders"
      status=$?
      echo "job: lego render speed: exit $status"
      (( status == 0 )) || exit 7
    else
      stopped=1
    fi
  fi
  if (( stopped )); then
    left_seeds=$(python3 -I -c 'import sys; a, d = sys.argv[1].split(","), set(sys.argv[2].split(",")); print(",".join(x for x in a if x not in d))' "$3" "$(IFS=,; echo "${done_seeds[*]-}")")
    left_shorts=$(python3 -I -c 'import sys; a, d = [x for x in sys.argv[1].split(",") if x], set(sys.argv[2].split(",")); print(",".join(x for x in a if x not in d))' "${4:-}" "$(IFS=,; echo "${done_shorts[*]-}")")
    echo "freeze-fits $set_name $scene ${left_seeds:-} ${left_shorts:-}" > "$run_dir/remaining.txt"
    echo "job: a quiet window: the fits left are in remaining.txt" >&2
    exit 8
  fi
  exit 0
fi

fits=("$@")
if (( ${#fits[@]} == 0 )); then
  if [[ $mode == visuals ]]; then fits=(lego:0 ficus:0); else fits=(lego:0 lego:1 lego:2 ficus:0 ship:0 drums:0); fi
fi
visual_flag=()
[[ $mode == visuals ]] && visual_flag=(--visuals)
for fit in "${fits[@]}"; do
  [[ $fit =~ ^(lego|ficus|ship|drums):[0-9]+$ ]] || { echo "job: bad fit $fit, want scene:seed" >&2; exit 2; }
  [[ -r $root/data/nerf_synthetic/${fit%%:*}/transforms_train.json ]] || { echo "job: no data for ${fit%%:*}" >&2; exit 2; }
done
[[ -r $TORCH_HOME/hub/checkpoints/vgg16-397923af.pth ]] || { echo "job: no LPIPS backbone in $TORCH_HOME" >&2; exit 2; }
py=$root/envs/gsplat/bin/python
failed=0 stopped=0 done_fits=()
for fit in "${fits[@]}"; do
  scene=${fit%%:*} seed=${fit##*:}
  if ! window_clear $((fit_limit + kill_after + margin)); then
    stopped=1
    echo "job: $fit would cross a quiet window: it and the fits after it are left for a new submission" >&2
    break
  fi
  health
  echo "job: fitting $scene seed $seed"
  out=$run_dir/$scene-s$seed.json
  run_in_group "$fit_limit" "$run_dir/$scene-s$seed.log" "$run_dir/$scene-s$seed.err" \
    "$py" -I "$code/phase0/gsplat/train_blender.py" --scene-dir "$root/data/nerf_synthetic/$scene" \
    --seed "$seed" --out "$out" ${opts[@]+"${opts[@]}"} ${visual_flag[@]+"${visual_flag[@]}"}
  status=$?
  echo "job: $scene seed $seed: exit $status"
  done_fits+=("$fit")
  if (( status != 0 )); then
    failed=1
    # The trainer writes its report after each evaluation; a killed fit keeps what it had, marked failed.
    python3 -I -c '
import json, os, sys
out, status, scene, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
why = {124: "timed out", 137: "killed after the time limit"}.get(status, "exit %d" % status)
report = json.load(open(out)) if os.path.exists(out) else {"scene": scene, "seed": seed, "evals": []}
report.setdefault("error", why + ("" if os.path.exists(out) else ", no report"))
report["exit"] = status
json.dump(report, open(out, "w"), indent=2)' "$out" "$status" "$scene" "$seed"
  fi
done
if (( stopped )); then
  printf '%s\n' "${fits[@]:${#done_fits[@]}}" > "$run_dir/remaining.txt"
fi
python3 -I "$code/phase0/gsplat/summarize.py" "$run_dir" --expect ${done_fits[@]+"${done_fits[@]}"} || failed=1
(( failed == 0 )) || exit 7
(( stopped == 0 )) || exit 8
