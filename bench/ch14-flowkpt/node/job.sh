#!/bin/bash
# The Ray entrypoint for Chapter 14's S1 jobs on the node. submit.sh submits it; never run by hand on the host.
#
#   job.sh <name> build flowkpt|dino|dino-flat   env/build_env.sh in a CPU job (flowkpt and dino download: the user
#                                      approves first; dino-flat only copies the recorded snapshot flat)
#   job.sh <name> sizing               sizing/sizing.py on the card, under sizing/cardrun.py's NVML cap
#   job.sh <name> campaign NAME ROUNDS campaign/campaign.sh for one arm's campaign (live or scripted), with the card resolved
#   job.sh <name> preflight SET [CASE ...]  campaign/preflight.py: scripted rounds of both arms on the card (no key)
#   job.sh <name> suite                the Ch 14 test suite (-v: skip reasons too) on the flowkpt env, its CUDA tests on the job's card only
#   job.sh <name> unpack               node/unpack.py in a CPU job: the sha-checked archives into <scratch>/data
#   job.sh <name> prep                 hidden/prep_300w.py in a CPU job: the IBUG check, then the 300-W tree
#   job.sh <name> frames               hidden/place_frames.py --extract in a CPU job: every annotated 300-VW frame
#                                      as jpg into <scratch>/data/300VW-frames, then linked into the train and
#                                      hidden trees, and the gate's inputs cut again from them
#   job.sh <name> place                hidden/place.py in a CPU job: the splits, the agents' linked data tree,
#                                      the hidden manifests and the gate's inputs and labels (S2)
#   job.sh <name> place --final        hidden/place_frames.py --final in a CPU job, after frames: final.json's
#                                      inputs and labels cut from the jpg frames exactly as gate-frames' were,
#                                      into <scratch>/hidden/final-frames (Book's final grade)
#   job.sh <name> final-grade CAMPAIGN/NN-A:SHA  hidden/final_grade.py on the card: one archived candidate over
#                                      the final cut, into <scratch>/hidden/final-grade/<name>
#   job.sh <name> examples A B R       figures/examples.py on the card: the results-example figure's data from three
#                                      gated rounds, each CAMPAIGN/ROUND:SHA (a-best, b-best, b-refused), into
#                                      <scratch>/runs/examples/<name> (working files in <name>.work)
#
# Code is <scratch>/code (node/sync.sh puts the commit there, laid out as in the repository).
# sizing needs AOS_GPU_NAME (part of the card's name, spaces as underscores, as Ch 13's health.sh) and the env and weights built; its run
# directory is <scratch>/runs/sizing/<name>, which must not exist. Data: AOS_CH14_DATA_300W and
# AOS_CH14_DATA_300VW, by default <scratch>/data/300W-prep (prep's tree; sizing runs without it) and
# <scratch>/data/300VW/300VW_Dataset_2015_12_14 (one directory per video, with vid.avi and annot/*.pts).
# unpack reads <scratch>/data/raw and AOS_CH14_RAW_SUMS (default node/raw.sha256, home lab's shas) and writes
# <scratch>/data/{private,staging,300VW,300VW-extra} (node/unpack.py).
# prep reads AOS_CH14_W3D, AOS_CH14_IBUG and AOS_CH14_PRIVATE (default <scratch>/data/staging/300W-3D,
# <scratch>/data/staging/ibug, <scratch>/data/private/300W: where unpack puts them) and writes AOS_CH14_300W
# (default <scratch>/data/300W-prep), with its report at
# <scratch>/runs/prep/<name>.json. It needs only numpy, scipy and Pillow, so it runs on the flowkpt env if
# that is built, otherwise on AOS_CH14_BASE_PYTHON (the tet env's python).
# place reads AOS_CH14_300W (prep's tree), AOS_CH14_300VW_RAW (default
# <scratch>/data/300VW/300VW_Dataset_2015_12_14, holding the video directories and ReadMe.txt) and the
# excluded test frames from <scratch>/data/300VW-extra (or AOS_CH14_VW_EXCLUDE, a JSON, if set); it needs
# the flowkpt env (opencv, scipy).
# Limits: AOS_CH14_SIZING_SECONDS (default 5400) and AOS_CH14_VRAM_MIB (default 9000).
# Before starting it checks the quiet windows again (the job may have queued). AOS_CH14_DRY_RUN=1 prints
# the command instead of running it. Exit status: cardrun.py's for sizing, build_env.sh's for build,
# 2 usage, 3 a quiet window would be crossed.
set -u
name=${1:?name}; mode=${2:?build or sizing}; shift 2
: "${AOS_CH14_SCRATCH:?}"
S=$AOS_CH14_SCRATCH
code=$S/code
ch14=$code/bench/ch14-flowkpt
kill_after=60
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "job: bad name: $name" >&2; exit 2; }

window() {  # window SECONDS: 0 when work of that span can start now
  local wait
  wait=$(python3 -I "$code/bench/tet-campaign/node/windows.py" --seconds "$1" ${AOS_CH14_NOW:+--now "$AOS_CH14_NOW"}) ||
    { echo "job: a $1 s span fits between no two quiet windows" >&2; exit 3; }
  [[ $wait == 0 ]] || { echo "job: a $1 s span started now would cross a quiet window (wait $wait s)" >&2; exit 3; }
}

resolve_card() {  # sets uuid and gpu_name
  # Ray gives the job one card, by index or (as the node's Ray does) by UUID. It is resolved against
  # nvidia-smi's list of every card: exactly one must match. The cap and the foreign check go by its UUID.
  # Modes that run CUDA themselves (sizing, suite) set CUDA_VISIBLE_DEVICES to that UUID: never an index.
  dev=${CUDA_VISIBLE_DEVICES:-}
  [[ $dev =~ ^[0-9]+$ || $dev =~ ^GPU-[0-9A-Fa-f-]+$ ]] ||
    { echo "job: CUDA_VISIBLE_DEVICES must name exactly one card, by index or UUID: $dev" >&2; exit 2; }
  rows=$(nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader) || { echo "job: nvidia-smi failed" >&2; exit 2; }
  match=() uuid= gpu_name=
  while IFS=, read -r i u n; do
    i=${i// /} u=${u// /} n=${n# }
    if [[ $dev == "$i" || $dev == "$u" ]]; then match+=("$u"); uuid=$u gpu_name=$n; fi
  done <<< "$rows"
  (( ${#match[@]} == 1 )) || { echo "job: CUDA_VISIBLE_DEVICES=$dev matches ${#match[@]} cards" >&2; exit 2; }
  [[ $uuid =~ ^GPU-[0-9A-Fa-f-]+$ ]] || { echo "job: bad card UUID: $uuid" >&2; exit 2; }
  # As Ch 13's node/health.sh: the card's name, spaces as underscores, contains AOS_GPU_NAME.
  [[ ${gpu_name// /_} == *"$AOS_GPU_NAME"* ]] || { echo "job: card is $gpu_name, want $AOS_GPU_NAME" >&2; exit 2; }
  # One line in the job's log: what Ray gave, and what it resolved to.
  echo "job: card: Ray's CUDA_VISIBLE_DEVICES=$dev -> $uuid ($gpu_name)" >&2
}

case $mode in
  build)
    [[ ${1:-} == flowkpt || ${1:-} == dino || ${1:-} == dino-flat ]] || { echo "job: build flowkpt, dino or dino-flat" >&2; exit 2; }
    limit=${AOS_CH14_BUILD_SECONDS:-3600}
    window $((limit + kill_after))
    cmd=(timeout --signal=TERM --kill-after=$kill_after "$limit" "$ch14/env/build_env.sh" "$@")
    ;;
  sizing)
    (( $# == 0 )) || { echo "job: sizing takes no arguments" >&2; exit 2; }
    : "${AOS_GPU_NAME:?AOS_GPU_NAME is the name of the card}"
    limit=${AOS_CH14_SIZING_SECONDS:-5400}
    vram=${AOS_CH14_VRAM_MIB:-9000}
    [[ $limit =~ ^[1-9][0-9]*$ && $vram =~ ^[1-9][0-9]*$ ]] || { echo "job: limits must be whole numbers" >&2; exit 2; }
    window $((limit + 30 + kill_after))
    run=$S/runs/sizing/$name
    [[ -e $run ]] && { echo "job: $run exists" >&2; exit 2; }
    py=$S/envs/flowkpt/bin/python
    [[ -n ${AOS_CH14_DRY_RUN:-} || (-x $py && -s $S/hf/dino.json) ]] ||
      { echo "job: build the flowkpt env and the dino weights first" >&2; exit 2; }
    resolve_card
    [[ -n ${AOS_CH14_DRY_RUN:-} ]] || mkdir -p "$run"
    cmd=(env HF_HOME="$S/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="$uuid"
      AOS_CH14_RUN="$run" OMP_NUM_THREADS=4
      python3 -I -B "$ch14/sizing/cardrun.py" --uuid "$uuid" --limit-mib "$vram" --timeout "$limit"
      --kill-after 30 --out "$run" --
      "$py" -I -B "$ch14/sizing/sizing.py" --out "$run/report.json" --cache-dir "$run/cache"
      --data-300w "${AOS_CH14_DATA_300W:-$S/data/300W-prep}"
      --data-300vw "${AOS_CH14_DATA_300VW:-$S/data/300VW/300VW_Dataset_2015_12_14}"
      --vram-limit-mib "$vram" --deadline $((limit - 60)) --workers 8)
    ;;
  prep)
    (( $# == 0 )) || { echo "job: prep takes no arguments" >&2; exit 2; }
    limit=${AOS_CH14_PREP_SECONDS:-1800}
    window $((limit + kill_after))
    py=$S/envs/flowkpt/bin/python
    [[ -x $py ]] || py=${AOS_CH14_BASE_PYTHON:-}
    [[ -n ${AOS_CH14_DRY_RUN:-} || -x $py ]] || { echo "job: prep needs the flowkpt env or AOS_CH14_BASE_PYTHON" >&2; exit 2; }
    report=$S/runs/prep/$name.json
    [[ -e $report ]] && { echo "job: $report exists" >&2; exit 2; }
    [[ -n ${AOS_CH14_DRY_RUN:-} ]] || mkdir -p "$S/runs/prep"
    cmd=(timeout --signal=TERM --kill-after=$kill_after "$limit" "$py" -I -B "$ch14/hidden/prep_300w.py"
      --w3d "${AOS_CH14_W3D:-$S/data/staging/300W-3D}" --ibug "${AOS_CH14_IBUG:-$S/data/staging/ibug}"
      --private "${AOS_CH14_PRIVATE:-$S/data/private/300W}" --out "${AOS_CH14_300W:-$S/data/300W-prep}" --report "$report")
    ;;
  place)
    [[ $# == 0 || ( $# == 1 && $1 == --final ) ]] || { echo "job: place takes only --final" >&2; exit 2; }
    limit=${AOS_CH14_PLACE_SECONDS:-7200}
    window $((limit + kill_after))
    py=$S/envs/flowkpt/bin/python
    [[ -n ${AOS_CH14_DRY_RUN:-} || -x $py ]] || { echo "job: place needs the flowkpt env" >&2; exit 2; }
    vw=${AOS_CH14_300VW_RAW:-$S/data/300VW/300VW_Dataset_2015_12_14}
    if [[ ${1:-} == --final ]]; then
      # The final grade's inputs: the gate's cut (place_frames.py), over final.json, from the placed jpg frames.
      cmd=(timeout --signal=TERM --kill-after=$kill_after "$limit" "$py" -I -B "$ch14/hidden/place_frames.py"
        --scratch "$S" --final --data-300w "${AOS_CH14_300W:-$S/data/300W-prep}" --data-300vw "$vw")
    else
      if [[ -n ${AOS_CH14_VW_EXCLUDE:-} ]]; then excl=(--vw-exclude "$AOS_CH14_VW_EXCLUDE"); else excl=(--vw-extra "$S/data/300VW-extra"); fi
      cmd=(timeout --signal=TERM --kill-after=$kill_after "$limit" "$py" -I -B "$ch14/hidden/place.py" --scratch "$S"
        --data-300w "${AOS_CH14_300W:-$S/data/300W-prep}" --data-300vw "$vw" --vw-readme "$vw/ReadMe.txt"
        "${excl[@]}")
    fi
    ;;
  frames)
    (( $# == 0 )) || { echo "job: frames takes no arguments" >&2; exit 2; }
    limit=${AOS_CH14_FRAMES_SECONDS:-7200}
    window $((limit + kill_after))
    py=$S/envs/flowkpt/bin/python
    [[ -n ${AOS_CH14_DRY_RUN:-} || -x $py ]] || { echo "job: frames needs the flowkpt env" >&2; exit 2; }
    cmd=(timeout --signal=TERM --kill-after=$kill_after "$limit" "$py" -I -B "$ch14/hidden/place_frames.py"
      --scratch "$S" --frames "$S/data/300VW-frames" --extract
      --data-300w "${AOS_CH14_300W:-$S/data/300W-prep}"
      --data-300vw "${AOS_CH14_300VW_RAW:-$S/data/300VW/300VW_Dataset_2015_12_14}")
    ;;
  campaign)
    (( $# == 2 )) || { echo "job: campaign takes a campaign name and a round count" >&2; exit 2; }
    : "${AOS_GPU_NAME:?AOS_GPU_NAME is part of the name of the card}"
    resolve_card
    # The driver checks each round's span against the windows itself; here the whole job's first round only.
    cmd=(env AOS_CH14_UUID="$uuid" bash "$ch14/campaign/campaign.sh" "$1" "$2")
    ;;
  preflight)
    (( $# >= 1 )) || { echo "job: preflight takes a set name and optionally cases" >&2; exit 2; }
    : "${AOS_GPU_NAME:?AOS_GPU_NAME is part of the name of the card}"
    : "${AOS_BIN:?AOS_BIN is the aos binary}"
    resolve_card
    set_name=$1; shift
    cases=(); for c in "$@"; do cases+=(--case "$c"); done
    cmd=(env AOS_CH14_UUID="$uuid" python3 -I -B "$ch14/campaign/preflight.py" --scratch "$S" --set "$set_name"
      --out "$S/runs/preflight/$set_name" ${cases[@]+"${cases[@]}"})
    ;;
  suite)
    (( $# == 0 )) || { echo "job: suite takes no arguments" >&2; exit 2; }
    : "${AOS_GPU_NAME:?AOS_GPU_NAME is part of the name of the card}"
    : "${AOS_BIN:?AOS_BIN is the aos binary (the node has no Go to build one)}"
    limit=${AOS_CH14_SUITE_SECONDS:-3600}
    window $((limit + kill_after))
    py=$S/envs/flowkpt/bin/python
    [[ -n ${AOS_CH14_DRY_RUN:-} || -x $py ]] || { echo "job: suite needs the flowkpt env" >&2; exit 2; }
    resolve_card
    # tests/cardpin.py: a CUDA test runs only on the card named by both, and confirms CUDA reports that UUID.
    cd "$ch14" || exit 2
    cmd=(env CUDA_VISIBLE_DEVICES="$uuid" AOS_TEST_GPU_UUID="$uuid" PYTHONDONTWRITEBYTECODE=1
      timeout --signal=TERM --kill-after=$kill_after "$limit" "$py" -B -m unittest discover -v -s "$ch14/tests")
    ;;
  unpack)
    (( $# == 0 )) || { echo "job: unpack takes no arguments" >&2; exit 2; }
    limit=${AOS_CH14_UNPACK_SECONDS:-3600}
    window $((limit + kill_after))
    cmd=(timeout --signal=TERM --kill-after=$kill_after "$limit" python3 -I -B "$ch14/node/unpack.py"
      --raw "$S/data/raw" --sums "${AOS_CH14_RAW_SUMS:-$ch14/node/raw.sha256}" --data "$S/data")
    ;;
  examples)
    (( $# == 3 )) || { echo "job: examples takes three CAMPAIGN/ROUND:SHA, for a-best, b-best and b-refused" >&2; exit 2; }
    : "${AOS_GPU_NAME:?AOS_GPU_NAME is part of the name of the card}"
    : "${AOS_BIN:?AOS_BIN is the aos binary, whose socket filter the predictors run under}"
    limit=${AOS_CH14_EXAMPLES_SECONDS:-10800}
    [[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "job: AOS_CH14_EXAMPLES_SECONDS must be whole seconds" >&2; exit 2; }
    window $((limit + kill_after))
    py=$S/envs/flowkpt/bin/python
    [[ -n ${AOS_CH14_DRY_RUN:-} || -x $py ]] || { echo "job: examples needs the flowkpt env" >&2; exit 2; }
    models=()
    for label_spec in "a-best:$1" "b-best:$2" "b-refused:$3"; do
      label=${label_spec%%:*} spec=${label_spec#*:}
      [[ $spec =~ ^([a-z0-9][a-z0-9-]{0,40})/([0-9]{2}-[0-9]+):([0-9a-f]{8,64})$ ]] ||
        { echo "job: $label: want CAMPAIGN/NN-A:SHA, got $spec" >&2; exit 2; }
      models+=(--model "$label" "$S/campaigns/${BASH_REMATCH[1]}/rounds/${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}")
    done
    out=$S/runs/examples/$name
    [[ -e $out || -e $out.work ]] && { echo "job: $out or $out.work exists" >&2; exit 2; }
    resolve_card
    [[ -n ${AOS_CH14_DRY_RUN:-} ]] || mkdir -p "$S/runs/examples"
    # The predictors run as the gate runs them (gate.run_predictor): confined, filtered and capped on this card.
    cmd=(env PYTHONDONTWRITEBYTECODE=1 timeout --signal=TERM --kill-after=$kill_after "$limit"
      "$py" -I -B "$ch14/figures/examples.py" --scratch "$S" --out "$out" --work "$out.work" "${models[@]}"
      --data-300w "${AOS_CH14_300W:-$S/data/300W-prep}"
      --python "$py" --uuid "$uuid" --hf-home "$S/hf" --sockfilter "$AOS_BIN")
    ;;
  final-grade)
    (( $# == 1 )) || { echo "job: final-grade takes one CAMPAIGN/NN-A:SHA" >&2; exit 2; }
    : "${AOS_GPU_NAME:?AOS_GPU_NAME is part of the name of the card}"
    : "${AOS_BIN:?AOS_BIN is the aos binary, whose socket filter the predictor runs under}"
    limit=${AOS_CH14_FINAL_SECONDS:-7200}
    [[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "job: AOS_CH14_FINAL_SECONDS must be whole seconds" >&2; exit 2; }
    [[ $1 =~ ^([a-z0-9][a-z0-9-]{0,40})/([0-9]{2}-[0-9]+):([0-9a-f]{16,64})$ ]] ||
      { echo "job: final-grade: want CAMPAIGN/NN-A:SHA (16 to 64 hex digits), got $1" >&2; exit 2; }
    fg_round=${BASH_REMATCH[1]}/${BASH_REMATCH[2]} fg_sha=${BASH_REMATCH[3]}  # later matches reset BASH_REMATCH
    window $((limit + 600 + kill_after))
    py=$S/envs/flowkpt/bin/python
    [[ -n ${AOS_CH14_DRY_RUN:-} || -x $py ]] || { echo "job: final-grade needs the flowkpt env" >&2; exit 2; }
    out=$S/hidden/final-grade/$name
    [[ -e $out || -e $out.tmp ]] && { echo "job: $out or $out.tmp exists" >&2; exit 2; }
    resolve_card
    # The predictor runs as the gate runs it (gate.run_predictor), its child timed out at the limit; the job's own
    # timeout leaves 600 s more for hashing the inputs and scoring.
    cmd=(env PYTHONDONTWRITEBYTECODE=1 timeout --signal=TERM --kill-after=$kill_after $((limit + 600))
      "$py" -I -B "$ch14/hidden/final_grade.py" --scratch "$S" --round "$fg_round"
      --sha "$fg_sha" --out "$out" --python "$py" --uuid "$uuid" --hf-home "$S/hf"
      --sockfilter "$AOS_BIN" --timeout "$limit")
    ;;
  *) echo "job: mode is build, sizing, prep, place, unpack, frames, campaign, preflight, suite, examples or final-grade" >&2; exit 2 ;;
esac
if [[ -n ${AOS_CH14_DRY_RUN:-} ]]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
exec "${cmd[@]}"
