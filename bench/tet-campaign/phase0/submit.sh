#!/bin/zsh
# Submits one Phase 0 job to Ray. Usage:
#   submit.sh <run name> toolchain
#   submit.sh <run name> baseline [options] [scene:seed ...]
#   submit.sh <run name> visuals [options] [scene:seed ...]   baseline fits with --visuals, by default lego:0 ficus:0
#   submit.sh <run name> sizing smoke|grid-1|grid-2|hull-a|hull-b|color-a|equal-tet|equal-corner         Phase 1's sizing on lego (AOS_P1_SIZING_SECONDS, 3600)
#   submit.sh <run name> freeze-fits <set> lego|ficus|ship|drums <seeds> [<short seeds>]   the reference's freeze fits; the job
#                                            checks each fit against the windows, so the span checked here is the
#                                            mesh and the first fit
#   submit.sh <run name> preflight <set> [case ...]   the preflight (campaign/preflight.py) on the card; the job
#                                            checks each case against the windows, so the span checked here is one
#                                            case
#   submit.sh <run name> preflight-rounds <set> [case ...]   the preflight's layer B: scripted rounds through
#                                            campaign.sh, with AOS_BIN (absolute) passed on and no key; the job
#                                            checks each round against the windows. The network case's places
#                                            the coordinator must not reach go too: AOS_RAY_ADDRESS (the
#                                            dashboard) and, if set, AOS_LLM_BASE_URL (the model endpoint)
#   submit.sh <run name> campaign <campaign name> <rounds>   a live campaign (campaign/campaign.sh) as the entrypoint,
#                                            this job's rounds, against AOS_LLM_BASE_URL and AOS_LLM_MODEL, with
#                                            AOS_BIN and AOS_LLM_KEY_FILE (each the plain absolute path of a file on
#                                            the node; the key itself is never passed) passed on; the driver checks
#                                            each round against the windows, so the span checked here is one round;
#                                            AOS_TET_VARIANT=research runs the research round (tet-5), and is
#                                            passed on
#   submit.sh <run name> calibrate [seeds [fitted model]]
#                                            gradcheck's and renderdiff's calibrations on lego, one job
#                                            (AOS_P1_CALIBRATE_SECONDS for both, by default 300 + 900 s a seed),
#                                            with the fitted model (a plain absolute path in the scratch) if named
#   submit.sh <run name> refspeed <set> <lego model> <ficus model> <ship model> <drums model>
#                                            the reference's frame times on the four scenes (decision 12), the models
#                                            plain absolute paths in the scratch; AOS_P1_REFSPEED_SECONDS, by default 3600
#   submit.sh <run name> graddiag <seeds> <fitted model>|small [calibration]
#                                            the lego class's diagnosis (graddiag.py), or with small the regular and
#                                            degenerate classes', with a gradcheck calibration's seeds replayed if
#                                            named (both plain absolute paths in the scratch);
#                                            AOS_P1_GRADDIAG_SECONDS, by default 300 + 900 s a seed
# options are job.sh's (--size 400|800, --opacity-reset, and the recipe's choices), passed through.
#   submit.sh <run name> build <tet|gsplat|lpips-weights> [--from-lock DIR]
#   submit.sh <run name> data <Drive file id> [--license-id <Drive file id>]
# The submission id is ch13-p0-<mode>-<name>. toolchain, baseline and visuals take the whole campaign GPU: one GPU,
# 8 CPUs and AOS_RAY_RESOURCES, which must hold vram_mib 8500 and one host_* resource of 0.001, or the
# driver could land on the head or beside another job. build takes no GPU, 4 CPUs and only that host
# resource, and needs CONDA, the absolute path of conda or mamba on the node, for tet and gsplat.
# data takes no GPU, 2 CPUs, 4 GiB and only that host resource, and needs AOS_DATASTORE, the absolute
# path of the DataStore on the node. The other jobs reserve AOS_RAY_MEMORY bytes of host memory
# (default 17179869184, 16 GiB; the lab sets entrypoint resources always; jobs must really stay under
# it, since Ray's memory monitor kills workers near full). Each entrypoint is exec'd by Ray directly,
# so each must be executable in git (a test checks). A job whose worst-case span, started now, would cross a quiet
# window is refused here (node/windows.py). Everything about the cluster comes from the environment;
# nothing passed to the job is a key. Only campaign calls a model, and it passes the key's file path, never
# the key. Every value passed is one shell word
# (spaces in the card's name as underscores), because Ray runs the entrypoint as one command line.
set -e
name=${1:?run name}; mode=${2:?toolchain, baseline, visuals, sizing, calibrate, graddiag, refspeed, freeze-fits, preflight, preflight-rounds, campaign, build or data}; shift 2
: ${AOS_RAY:?the ray command}; : ${AOS_RAY_ADDRESS:?}; : ${AOS_RAY_RESOURCES:?entrypoint resources are required}
: ${AOS_CH13_SCRATCH:?}
memory=${AOS_RAY_MEMORY:-17179869184}
build_limit=${AOS_BUILD_SECONDS:-7200}
campaign=${0:A:h:h}
# Must match job.sh and build_job.sh: timeout's kill-after and the margin beyond each limit.
kill_after=60 margin=120 toolchain_limit=600
[[ $name =~ '^[a-z0-9][a-z0-9-]{0,40}$' ]] || { echo "submit: bad run name: $name" >&2; exit 2; }
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "submit: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
# A fit's limit: AOS_P0_FIT_SECONDS, or 3600 s at 400 px and 7200 s at --size 800.
size=400
for (( i = 1; i < $#; i++ )); do [[ ${@[i]} == --size ]] && size=${@[i+1]}; done
fit_limit=${AOS_P0_FIT_SECONDS:-$([[ $size == 800 ]] && echo 7200 || echo 3600)}
for value in $memory $fit_limit $build_limit; do
  [[ $value =~ '^[1-9][0-9]*$' ]] || { echo "submit: not a whole number: $value" >&2; exit 2; }
done
for value in $AOS_CH13_SCRATCH $@; do
  [[ $value =~ '^[A-Za-z0-9._/:,-]+$' ]] || { echo "submit: not one plain word: $value" >&2; exit 2; }
done
# vram_mib 8500 and one host_* of 0.001; prints that host resource alone for a build.
host_only=$(python3 -I -c '
import json, sys
r = json.loads(sys.argv[1])
hosts = [k for k in r if k.startswith("host_")]
if not (r.get("vram_mib") == 8500 and len(r) == 2 and len(hosts) == 1 and r[hosts[0]] == 0.001):
    sys.exit(1)
print(json.dumps({hosts[0]: 0.001}, separators=(",", ":")))' $AOS_RAY_RESOURCES 2>/dev/null) ||
  { echo "submit: AOS_RAY_RESOURCES must be vram_mib 8500 and one host_* of 0.001: $AOS_RAY_RESOURCES" >&2; exit 2; }

case $mode in
  toolchain|baseline|visuals|sizing|calibrate|graddiag|refspeed|freeze-fits|preflight|preflight-rounds)
    : ${AOS_GPU_NAME:?}; : ${AOS_EXPECT_DRIVER:?}
    for value in $AOS_GPU_NAME $AOS_EXPECT_DRIVER; do
      [[ $value =~ '^[A-Za-z0-9._/:-]+$' ]] || { echo "submit: not one plain word: $value" >&2; exit 2; }
    done
    if [[ $mode == toolchain ]]; then
      (( $# == 0 )) || { echo "submit: toolchain takes no arguments" >&2; exit 2; }
      span=$(( 2 * (toolchain_limit + kill_after) + margin ))
    elif [[ $mode == sizing ]]; then
      [[ $# == 1 && $1 == (smoke|grid-1|grid-2|hull-a|hull-b|color-a|equal-tet|equal-corner) ]] || { echo "submit: sizing takes one plan: smoke, grid-1, grid-2, hull-a, hull-b, color-a, equal-tet or equal-corner" >&2; exit 2; }
      sizing_limit=${AOS_P1_SIZING_SECONDS:-3600}
      [[ $sizing_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_P1_SIZING_SECONDS must be whole seconds" >&2; exit 2; }
      span=$(( sizing_limit + kill_after + margin ))
    elif [[ $mode == freeze-fits ]]; then
      [[ ($# == 3 || $# == 4) && $1 =~ '^[a-z0-9][a-z0-9-]{0,30}$' && $2 == (lego|ficus|ship|drums) && $3 =~ '^[0-9]+(,[0-9]+)*$' &&
         ${4:-0} =~ '^[0-9]+(,[0-9]+)*$' ]] ||
        { echo "submit: freeze-fits takes a set name, lego, ficus, ship or drums, seeds (0,1,...) and optionally short-fit seeds" >&2; exit 2; }
      # Must match job.sh: the mesh's 300 s and one reference fit's 2,400 s.
      span=$(( 300 + 2400 + 2 * kill_after + margin ))
    elif [[ $mode == preflight-rounds ]]; then
      [[ $# -ge 1 && $1 =~ '^[a-z0-9][a-z0-9-]{0,30}$' ]] || { echo "submit: preflight-rounds takes a set name and optionally cases" >&2; exit 2; }
      for c in ${@:2}; do
        [[ $c =~ '^[a-z0-9][a-z0-9-]{0,40}$' ]] || { echo "submit: bad preflight round: $c" >&2; exit 2; }
      done
      [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] ||
        { echo "submit: preflight-rounds needs AOS_BIN, the plain absolute path of aos on the node" >&2; exit 2; }
      aos_bin=$AOS_BIN
      # Addresses, not keys; preflight_rounds.py keeps them out of what it writes.
      probe_ray=$AOS_RAY_ADDRESS probe_model=${AOS_LLM_BASE_URL:-}
      for value in $probe_ray $probe_model; do
        [[ $value =~ '^https?://[A-Za-z0-9._:/-]+$' ]] || { echo "submit: not a plain http(s) URL: $value" >&2; exit 2; }
      done
      # Must match campaign.sh, which runs each scripted round and refuses one (exit 8) that would cross a window:
      # one round's outer limit (make_workflow.py --limit) and kill-after, as for a campaign.
      round_limit=$(python3 -I $campaign/campaign/make_workflow.py --limit) ||
        { echo "submit: make_workflow.py --limit failed" >&2; exit 2; }
      span=$(( round_limit + kill_after + margin ))
    elif [[ $mode == preflight ]]; then
      [[ $# -ge 1 && $1 =~ '^[a-z0-9][a-z0-9-]{0,30}$' ]] || { echo "submit: preflight takes a set name and optionally cases" >&2; exit 2; }
      for c in ${@:2}; do
        [[ $c =~ '^[a-z0-9][a-z0-9-]{0,40}$' ]] || { echo "submit: bad preflight case: $c" >&2; exit 2; }
      done
      # Must match job.sh: one case's 7,200 s.
      span=$(( 7200 + kill_after + margin ))
    elif [[ $mode == calibrate ]]; then
      [[ $# -le 2 && ${1:-2} =~ '^([1-9]|10)$' ]] ||
        { echo "submit: calibrate takes a seed count, 1 to 10, and optionally the fitted lego model" >&2; exit 2; }
      # The node's job.sh checks the file itself; here, only its form and that it names the scratch.
      if (( $# == 2 )); then
        [[ $2 =~ '^/[A-Za-z0-9._/-]+$' && $2 == $AOS_CH13_SCRATCH/* && ! $2 =~ '(^|/)\.\.?(/|$)' ]] ||
          { echo "submit: the fitted model must be a plain absolute path inside the scratch" >&2; exit 2; }
      fi
      # Must match job.sh: the mesh's 300 s and 900 s a seed.
      calibrate_limit=${AOS_P1_CALIBRATE_SECONDS:-$((300 + 900 * ${1:-2}))}
      [[ $calibrate_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_P1_CALIBRATE_SECONDS must be whole seconds" >&2; exit 2; }
      span=$(( calibrate_limit + 2 * kill_after + margin ))
    elif [[ $mode == refspeed ]]; then
      [[ $# == 5 && $1 =~ '^[a-z0-9][a-z0-9-]{0,30}$' ]] ||
        { echo "submit: refspeed takes a set name and the lego, ficus, ship and drums models" >&2; exit 2; }
      for value in ${@:2}; do
        [[ $value =~ '^/[A-Za-z0-9._/-]+$' && $value == $AOS_CH13_SCRATCH/* && ! $value =~ '(^|/)\.\.?(/|$)' ]] ||
          { echo "submit: a model must be a plain absolute path inside the scratch" >&2; exit 2; }
      done
      refspeed_limit=${AOS_P1_REFSPEED_SECONDS:-3600}
      [[ $refspeed_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_P1_REFSPEED_SECONDS must be whole seconds" >&2; exit 2; }
      # Must match job.sh: four meshes and the measurement, each with kill-after.
      span=$(( refspeed_limit + 5 * kill_after + margin ))
    elif [[ $mode == graddiag ]]; then
      [[ ($# == 2 || $# == 3) && $1 =~ '^([1-9]|10)$' ]] ||
        { echo "submit: graddiag takes a seed count, 1 to 10, the fitted lego model or small, and optionally a calibration to replay" >&2; exit 2; }
      # The node's job.sh checks the files themselves; here, only their form and that they name the scratch.
      paths=(${@:2})
      [[ $2 == small ]] && paths=(${@:3})
      for value in $paths; do
        [[ $value =~ '^/[A-Za-z0-9._/-]+$' && $value == $AOS_CH13_SCRATCH/* && ! $value =~ '(^|/)\.\.?(/|$)' ]] ||
          { echo "submit: the fitted model and the calibration must be plain absolute paths inside the scratch" >&2; exit 2; }
      done
      # Must match job.sh: the mesh's 300 s and 900 s a seed.
      graddiag_limit=${AOS_P1_GRADDIAG_SECONDS:-$((300 + 900 * $1))}
      [[ $graddiag_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_P1_GRADDIAG_SECONDS must be whole seconds" >&2; exit 2; }
      span=$(( graddiag_limit + 2 * kill_after + margin ))
    else
      # The fits named, not counting the options and their values.
      fits=0
      for (( i = 1; i <= $#; i++ )); do
        # Not (( x++ )): from 0 its status is 1, which set -e takes for a failure.
        if [[ ${@[i]} == --* ]]; then i=$((i + 1)); else fits=$((fits + 1)); fi
      done
      [[ $size == (400|800) ]] || { echo "submit: --size is 400 or 800" >&2; exit 2; }
      (( fits )) || fits=$([[ $mode == visuals ]] && echo 2 || echo 6)
      span=$(( fits * (fit_limit + kill_after + margin) ))
    fi
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES)
    entry=(env AOS_CH13_SCRATCH=$AOS_CH13_SCRATCH AOS_GPU_NAME=$AOS_GPU_NAME AOS_EXPECT_DRIVER=$AOS_EXPECT_DRIVER
      AOS_P0_FIT_SECONDS=$fit_limit ${sizing_limit:+AOS_P1_SIZING_SECONDS=$sizing_limit}
      ${calibrate_limit:+AOS_P1_CALIBRATE_SECONDS=$calibrate_limit}
      ${graddiag_limit:+AOS_P1_GRADDIAG_SECONDS=$graddiag_limit}
      ${refspeed_limit:+AOS_P1_REFSPEED_SECONDS=$refspeed_limit}
      ${aos_bin:+AOS_BIN=$aos_bin}
      ${probe_ray:+AOS_TET_PROBE_RAY_URL=$probe_ray} ${probe_model:+AOS_TET_PROBE_MODEL_URL=$probe_model}
      $AOS_CH13_SCRATCH/code/phase0/job.sh $name $mode $@) ;;
  campaign)
    : ${AOS_GPU_NAME:?}; : ${AOS_EXPECT_DRIVER:?}
    [[ $# == 2 && $1 =~ '^[a-z0-9][a-z0-9-]{0,40}$' && $2 =~ '^[1-9][0-9]?$' ]] ||
      { echo "submit: campaign takes a campaign name and this job's rounds (1 to 99)" >&2; exit 2; }
    for value in $AOS_GPU_NAME $AOS_EXPECT_DRIVER; do
      [[ $value =~ '^[A-Za-z0-9._/:-]+$' ]] || { echo "submit: not one plain word: $value" >&2; exit 2; }
    done
    [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] ||
      { echo "submit: campaign needs AOS_BIN, the plain absolute path of aos on the node" >&2; exit 2; }
    # The key file's path on the node, never a key: campaign.sh reads it (mode 600, the user's) and gives the
    # key to aos alone.
    [[ ${AOS_LLM_KEY_FILE:-} =~ '^/[A-Za-z0-9._/-]+$' && ! ${AOS_LLM_KEY_FILE:-} =~ '(^|/)\.\.?(/|$)' ]] ||
      { echo "submit: campaign needs AOS_LLM_KEY_FILE, the plain absolute path of the key's file on the node (not a key)" >&2; exit 2; }
    # AOS adds /v1/chat/completions to the base (and identity.py /v1/models), so the base has no /v1.
    [[ ${AOS_LLM_BASE_URL:-} =~ '^https?://[A-Za-z0-9._:/-]+$' && ! ${AOS_LLM_BASE_URL%/} =~ '/v1$' ]] ||
      { echo "submit: campaign needs AOS_LLM_BASE_URL, a plain http(s) URL without /v1 (aos adds /v1/chat/completions)" >&2; exit 2; }
    [[ ${AOS_LLM_MODEL:-} =~ '^[A-Za-z0-9._:/-]+$' ]] || { echo "submit: campaign needs AOS_LLM_MODEL, one plain word" >&2; exit 2; }
    [[ ${AOS_TET_VARIANT:-} == (|research) ]] || { echo "submit: AOS_TET_VARIANT must be empty or research" >&2; exit 2; }
    # Must match campaign.sh: one round's outer limit (make_workflow.py --limit) and kill-after.
    round_limit=$(python3 -I $campaign/campaign/make_workflow.py --limit) ||
      { echo "submit: make_workflow.py --limit failed" >&2; exit 2; }
    span=$(( round_limit + kill_after + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES)
    entry=(env AOS_CH13_SCRATCH=$AOS_CH13_SCRATCH AOS_GPU_NAME=$AOS_GPU_NAME AOS_EXPECT_DRIVER=$AOS_EXPECT_DRIVER
      AOS_BIN=$AOS_BIN AOS_LLM_BASE_URL=$AOS_LLM_BASE_URL AOS_LLM_MODEL=$AOS_LLM_MODEL
      AOS_LLM_KEY_FILE=$AOS_LLM_KEY_FILE ${AOS_TET_VARIANT:+AOS_TET_VARIANT=$AOS_TET_VARIANT}
      $AOS_CH13_SCRATCH/code/campaign/campaign.sh $@) ;;
  build)
    [[ ${1:-} == (tet|gsplat|lpips-weights) ]] || { echo "submit: build tet, gsplat or lpips-weights" >&2; exit 2; }
    span=$(( build_limit + kill_after + margin ))
    resources=(--entrypoint-num-cpus 4 --entrypoint-resources $host_only)
    conda=()
    if [[ $1 != lpips-weights ]]; then
      [[ ${CONDA:-} == /* && ${CONDA:-} =~ '^[A-Za-z0-9._/-]+$' ]] ||
        { echo "submit: CONDA must be the absolute path of conda or mamba on the node: ${CONDA:-unset}" >&2; exit 2; }
      conda=(CONDA=$CONDA)
    fi
    entry=(env AOS_CH13_SCRATCH=$AOS_CH13_SCRATCH AOS_BUILD_SECONDS=$build_limit $conda
      $AOS_CH13_SCRATCH/code/phase0/env/build_job.sh $name $@) ;;
  data)
    (( $# == 1 )) || [[ $# == 3 && $2 == --license-id ]] ||
      { echo "submit: data takes the Drive file id, and optionally --license-id <id>" >&2; exit 2; }
    for drive_id in $1 ${3:-}; do
      [[ $drive_id =~ '^[A-Za-z0-9_-]{20,}$' ]] || { echo "submit: not a Drive file id: $drive_id" >&2; exit 2; }
    done
    [[ ${AOS_DATASTORE:-} == /* && ${AOS_DATASTORE:-} =~ '^[A-Za-z0-9._/-]+$' ]] ||
      { echo "submit: AOS_DATASTORE must be the absolute DataStore path on the node: ${AOS_DATASTORE:-unset}" >&2; exit 2; }
    # Must match data_job.sh: fetch 3600 s and unpack 1800 s, each with kill-after, and the margin.
    span=$(( 3600 + 1800 + 2 * kill_after + margin ))
    memory=4294967296
    resources=(--entrypoint-num-cpus 2 --entrypoint-resources $host_only)
    entry=(env AOS_CH13_SCRATCH=$AOS_CH13_SCRATCH AOS_DATASTORE=$AOS_DATASTORE
      $AOS_CH13_SCRATCH/code/phase0/data/data_job.sh $name $@) ;;
  *) echo "submit: mode must be toolchain, baseline, visuals, sizing, calibrate, graddiag, refspeed, freeze-fits, preflight, preflight-rounds, campaign, build or data" >&2; exit 2 ;;
esac
# windows.py prints the planned start on stderr and the seconds to wait, last, on stdout.
planned=$(python3 -I $campaign/node/windows.py --seconds $span ${AOS_P0_NOW:+--now} ${AOS_P0_NOW:-} 2>&1) ||
  { echo "submit: a $span s job fits between no two quiet windows" >&2; exit 3; }
if [[ ${planned##*$'\n'} != 0 ]]; then
  echo "submit: a $span s job started now would cross a quiet window; ${${planned%$'\n'*}#windows: }" >&2
  exit 3
fi
id=ch13-p0-$mode-$name
exec $AOS_RAY job submit --address $AOS_RAY_ADDRESS --submission-id $id --no-wait \
  --metadata-json "{\"name\":\"$name\",\"owner\":\"aos\",\"chapter\":\"13\",\"phase\":\"0\",\"mode\":\"$mode\"}" \
  $resources --entrypoint-memory $memory -- $entry
