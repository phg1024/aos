#!/bin/zsh
# Submits one Chapter 14 S1 job to Ray, from the Mac, as Chapter 13's phase0/submit.sh does. Usage:
#   submit.sh <name> build flowkpt    the env (a CPU job; downloads from PyPI: the user approves first)
#   submit.sh <name> build dino       DINOv2-base at the pinned revision (a CPU job; downloads from Hugging Face)
#   submit.sh <name> sizing           sizing.py on the card (data and the build first)
#   submit.sh <name> campaign NAME ROUNDS   campaign/campaign.sh: one arm's campaign on the card. Needs AOS_BIN, AOS_LLM_BASE_URL,
#                                     AOS_LLM_MODEL and AOS_LLM_KEY_FILE (the key's file path, never the key), or
#                                     AOS_CH14_MODE=scripted; for a new campaign, AOS_CH14_ARM, and any budget that is not
#                                     campaign.sh's default (round GPU 3600 s, agents 5400 s, campaign GPU 36000 s, 10
#                                     rounds). All are passed on; the window check uses the agents' budget.
#   submit.sh <name> preflight SET [CASE ...]   campaign/preflight.py on the card: scripted rounds of both arms, with AOS_BIN
#   submit.sh <name> suite            the Ch 14 test suite on the card (AOS_BIN, AOS_GPU_NAME): the only way it runs on the node
#   submit.sh <name> frames           hidden/place_frames.py --extract, a CPU job: jpg frames, linked into the trees
#   submit.sh <name> unpack           node/unpack.py, a CPU job: the sha-checked archives into <scratch>/data
#   submit.sh <name> prep             hidden/prep_300w.py, a CPU job: the IBUG check and the 300-W tree
#   submit.sh <name> place [--final]  hidden/place.py, a CPU job: splits, the agents' data tree, the hidden tree;
#                                     with --final, hidden/place_frames.py --final: the final grade's inputs, cut as the gate's
#   submit.sh <name> examples A B R   figures/examples.py on the card (AOS_BIN, AOS_GPU_NAME): the results-example
#                                     figure's data; A, B and R are CAMPAIGN/NN-A:SHA for a-best, b-best and b-refused
#   submit.sh <name> final-grade C    hidden/final_grade.py on the card (AOS_BIN, AOS_GPU_NAME): Book's final grade of
#                                     one candidate, C = CAMPAIGN/NN-A:SHA, into <scratch>/hidden/final-grade/<name>
# Needs AOS_RAY, AOS_RAY_ADDRESS, AOS_RAY_RESOURCES (vram_mib 8500 and one host_* of 0.001, as Chapter 13)
# and AOS_CH14_SCRATCH; build flowkpt also AOS_CH14_BASE_PYTHON (the tet env's python on the node);
# sizing also AOS_GPU_NAME. The submission id is ch14-s1-<mode>-<name>. sizing takes the whole card (one GPU,
# 8 CPUs, AOS_RAY_RESOURCES and AOS_RAY_MEMORY bytes, default 16 GiB); build takes 4 CPUs and the host
# resource only. A job whose span, started now, would cross a quiet window is refused (exit 3).
# Nothing passed is a key; every value is one plain word.
set -e
name=${1:?name}; mode=${2:?build or sizing}; shift 2
: ${AOS_RAY:?the ray command}; : ${AOS_RAY_ADDRESS:?}; : ${AOS_RAY_RESOURCES:?entrypoint resources are required}
: ${AOS_CH14_SCRATCH:?}
here=${0:A:h}
repo=${here:h:h:h}
memory=${AOS_RAY_MEMORY:-17179869184}
kill_after=60 margin=120
sizing_limit=${AOS_CH14_SIZING_SECONDS:-5400} build_limit=${AOS_CH14_BUILD_SECONDS:-3600} vram=${AOS_CH14_VRAM_MIB:-9000}
[[ $name =~ '^[a-z0-9][a-z0-9-]{0,40}$' ]] || { echo "submit: bad name: $name" >&2; exit 2; }
[[ $AOS_CH14_SCRATCH =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: AOS_CH14_SCRATCH must be a plain absolute path" >&2; exit 2; }
for value in $memory $sizing_limit $build_limit $vram; do
  [[ $value =~ '^[1-9][0-9]*$' ]] || { echo "submit: not a whole number: $value" >&2; exit 2; }
done
host_only=$(python3 -I -c '
import json, sys
r = json.loads(sys.argv[1])
hosts = [k for k in r if k.startswith("host_")]
if not (r.get("vram_mib") == 8500 and len(r) == 2 and len(hosts) == 1 and r[hosts[0]] == 0.001):
    sys.exit(1)
print(json.dumps({hosts[0]: 0.001}, separators=(",", ":")))' $AOS_RAY_RESOURCES 2>/dev/null) ||
  { echo "submit: AOS_RAY_RESOURCES must be vram_mib 8500 and one host_* of 0.001: $AOS_RAY_RESOURCES" >&2; exit 2; }
entry=(env AOS_CH14_SCRATCH=$AOS_CH14_SCRATCH)
case $mode in
  build)
    [[ $# == 1 && $1 == (flowkpt|dino|dino-flat) ]] || { echo "submit: build flowkpt, dino or dino-flat" >&2; exit 2; }
    if [[ $1 == flowkpt ]]; then
      [[ ${AOS_CH14_BASE_PYTHON:-} =~ '^/[A-Za-z0-9._/-]+$' ]] ||
        { echo "submit: build flowkpt needs AOS_CH14_BASE_PYTHON, the tet env's python on the node" >&2; exit 2; }
      entry+=(AOS_CH14_BASE_PYTHON=$AOS_CH14_BASE_PYTHON)
    fi
    span=$(( build_limit + kill_after + margin ))
    resources=(--entrypoint-num-cpus 4 --entrypoint-resources $host_only)
    memory=4294967296
    entry+=(AOS_CH14_BUILD_SECONDS=$build_limit) ;;
  sizing)
    (( $# == 0 )) || { echo "submit: sizing takes no arguments" >&2; exit 2; }
    [[ ${AOS_GPU_NAME:-} =~ '^[A-Za-z0-9._-]+$' ]] || { echo "submit: sizing needs AOS_GPU_NAME, one plain word" >&2; exit 2; }
    span=$(( sizing_limit + 30 + kill_after + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES)
    entry+=(AOS_GPU_NAME=$AOS_GPU_NAME AOS_CH14_SIZING_SECONDS=$sizing_limit AOS_CH14_VRAM_MIB=$vram) ;;
  prep)
    (( $# == 0 )) || { echo "submit: prep takes no arguments" >&2; exit 2; }
    span=$(( 1800 + kill_after + margin ))
    resources=(--entrypoint-num-cpus 2 --entrypoint-resources $host_only)
    memory=4294967296
    for var in AOS_CH14_BASE_PYTHON AOS_CH14_W3D AOS_CH14_IBUG AOS_CH14_PRIVATE AOS_CH14_300W; do
      [[ -z ${(P)var:-} ]] && continue
      [[ ${(P)var} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: $var must be a plain absolute path" >&2; exit 2; }
      entry+=($var=${(P)var})
    done ;;
  place)
    [[ $# == 0 || ( $# == 1 && $1 == --final ) ]] || { echo "submit: place takes only --final" >&2; exit 2; }
    span=$(( 7200 + kill_after + margin ))
    resources=(--entrypoint-num-cpus 4 --entrypoint-resources $host_only)
    memory=8589934592
    for var in AOS_CH14_300W AOS_CH14_300VW_RAW AOS_CH14_VW_EXCLUDE; do
      [[ -z ${(P)var:-} ]] && continue
      [[ ${(P)var} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: $var must be a plain absolute path" >&2; exit 2; }
      entry+=($var=${(P)var})
    done ;;
  campaign)
    [[ $# == 2 && $1 =~ '^[a-z0-9][a-z0-9-]{0,40}$' && $2 =~ '^[1-9][0-9]*$' ]] ||
      { echo "submit: campaign takes a campaign name and a round count" >&2; exit 2; }
    [[ ${AOS_GPU_NAME:-} =~ '^[A-Za-z0-9._-]+$' ]] || { echo "submit: campaign needs AOS_GPU_NAME, one plain word" >&2; exit 2; }
    agent_budget=${AOS_CH14_AGENT_BUDGET_SECONDS:-5400}  # the default the driver uses (2026-12-05)
    [[ $agent_budget =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_CH14_AGENT_BUDGET_SECONDS must be whole seconds" >&2; exit 2; }
    [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: campaign needs AOS_BIN, a plain absolute path" >&2; exit 2; }
    [[ ${AOS_LLM_BASE_URL:-} =~ '^https?://[A-Za-z0-9._:/-]+$' ]] || { echo "submit: campaign needs AOS_LLM_BASE_URL" >&2; exit 2; }
    [[ ${AOS_LLM_MODEL:-} =~ '^[A-Za-z0-9._:/-]+$' ]] || { echo "submit: campaign needs AOS_LLM_MODEL" >&2; exit 2; }
    if [[ ${AOS_CH14_MODE:-live} == scripted ]]; then
      entry+=(AOS_CH14_MODE=scripted)
    else
      [[ ${AOS_LLM_KEY_FILE:-} =~ '^/[A-Za-z0-9._/-]+$' ]] ||
        { echo "submit: a live campaign needs AOS_LLM_KEY_FILE, the key's file path (never the key)" >&2; exit 2; }
      entry+=(AOS_LLM_KEY_FILE=$AOS_LLM_KEY_FILE)
    fi
    entry+=(AOS_GPU_NAME=$AOS_GPU_NAME AOS_BIN=$AOS_BIN AOS_LLM_BASE_URL=$AOS_LLM_BASE_URL AOS_LLM_MODEL=$AOS_LLM_MODEL)
    for var in AOS_CH14_ARM AOS_CH14_ROUND_GPU_SECONDS AOS_CH14_AGENT_BUDGET_SECONDS AOS_CH14_CAMPAIGN_GPU_SECONDS \
               AOS_CH14_MAX_ROUNDS AOS_CH14_DRY_ROUNDS AOS_CH14_FAULT_ROUND AOS_CH14_FAULT_FRACTION; do
      [[ -z ${(P)var:-} ]] && continue
      [[ ${(P)var} =~ '^[A-Za-z0-9.]+$' ]] || { echo "submit: $var must be one plain word" >&2; exit 2; }
      entry+=($var=${(P)var})
    done
    span=$(( agent_budget + 300 + kill_after + 3600 + 600 + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES) ;;
  preflight)
    (( $# >= 1 )) || { echo "submit: preflight takes a set name and optionally cases" >&2; exit 2; }
    for c in $@; do [[ $c =~ '^[a-z0-9][a-z0-9-]{0,40}$' ]] || { echo "submit: bad preflight argument: $c" >&2; exit 2; }; done
    [[ ${AOS_GPU_NAME:-} =~ '^[A-Za-z0-9._-]+$' ]] || { echo "submit: preflight needs AOS_GPU_NAME" >&2; exit 2; }
    [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: preflight needs AOS_BIN, a plain absolute path" >&2; exit 2; }
    entry+=(AOS_GPU_NAME=$AOS_GPU_NAME AOS_BIN=$AOS_BIN)
    # Seven scripted rounds of up to an hour each, run one after another; campaign.sh checks each round's window.
    span=$(( 2400 + 300 + kill_after + 3600 + 600 + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES) ;;
  suite)
    (( $# == 0 )) || { echo "submit: suite takes no arguments" >&2; exit 2; }
    [[ ${AOS_GPU_NAME:-} =~ '^[A-Za-z0-9._-]+$' ]] || { echo "submit: suite needs AOS_GPU_NAME" >&2; exit 2; }
    [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: suite needs AOS_BIN, a plain absolute path" >&2; exit 2; }
    suite_limit=${AOS_CH14_SUITE_SECONDS:-3600}
    [[ $suite_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_CH14_SUITE_SECONDS must be whole seconds" >&2; exit 2; }
    entry+=(AOS_GPU_NAME=$AOS_GPU_NAME AOS_BIN=$AOS_BIN AOS_CH14_SUITE_SECONDS=$suite_limit)
    span=$(( suite_limit + kill_after + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES) ;;
  frames)
    (( $# == 0 )) || { echo "submit: frames takes no arguments" >&2; exit 2; }
    span=$(( 7200 + kill_after + margin ))
    resources=(--entrypoint-num-cpus 4 --entrypoint-resources $host_only)
    memory=8589934592
    for var in AOS_CH14_300W AOS_CH14_300VW_RAW; do
      [[ -z ${(P)var:-} ]] && continue
      [[ ${(P)var} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: $var must be a plain absolute path" >&2; exit 2; }
      entry+=($var=${(P)var})
    done ;;
  unpack)
    (( $# == 0 )) || { echo "submit: unpack takes no arguments" >&2; exit 2; }
    span=$(( 3600 + kill_after + margin ))
    resources=(--entrypoint-num-cpus 2 --entrypoint-resources $host_only)
    memory=4294967296
    if [[ -n ${AOS_CH14_RAW_SUMS:-} ]]; then
      [[ $AOS_CH14_RAW_SUMS =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: AOS_CH14_RAW_SUMS must be a plain absolute path" >&2; exit 2; }
      entry+=(AOS_CH14_RAW_SUMS=$AOS_CH14_RAW_SUMS)
    fi ;;
  examples)
    (( $# == 3 )) || { echo "submit: examples takes three CAMPAIGN/NN-A:SHA (a-best, b-best, b-refused)" >&2; exit 2; }
    for spec in $@; do
      [[ $spec =~ '^[a-z0-9][a-z0-9-]{0,40}/[0-9]{2}-[0-9]+:[0-9a-f]{8,64}$' ]] || { echo "submit: bad round: $spec" >&2; exit 2; }
    done
    [[ ${AOS_GPU_NAME:-} =~ '^[A-Za-z0-9._-]+$' ]] || { echo "submit: examples needs AOS_GPU_NAME" >&2; exit 2; }
    [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: examples needs AOS_BIN, a plain absolute path" >&2; exit 2; }
    examples_limit=${AOS_CH14_EXAMPLES_SECONDS:-10800}
    [[ $examples_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_CH14_EXAMPLES_SECONDS must be whole seconds" >&2; exit 2; }
    entry+=(AOS_GPU_NAME=$AOS_GPU_NAME AOS_BIN=$AOS_BIN AOS_CH14_EXAMPLES_SECONDS=$examples_limit)
    if [[ -n ${AOS_CH14_300W:-} ]]; then
      [[ $AOS_CH14_300W =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: AOS_CH14_300W must be a plain absolute path" >&2; exit 2; }
      entry+=(AOS_CH14_300W=$AOS_CH14_300W)
    fi
    span=$(( examples_limit + kill_after + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES) ;;
  final-grade)
    (( $# == 1 )) || { echo "submit: final-grade takes one CAMPAIGN/NN-A:SHA" >&2; exit 2; }
    [[ $1 =~ '^[a-z0-9][a-z0-9-]{0,40}/[0-9]{2}-[0-9]+:[0-9a-f]{16,64}$' ]] || { echo "submit: bad candidate: $1" >&2; exit 2; }
    [[ ${AOS_GPU_NAME:-} =~ '^[A-Za-z0-9._-]+$' ]] || { echo "submit: final-grade needs AOS_GPU_NAME" >&2; exit 2; }
    [[ ${AOS_BIN:-} =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "submit: final-grade needs AOS_BIN, a plain absolute path" >&2; exit 2; }
    final_limit=${AOS_CH14_FINAL_SECONDS:-7200}
    [[ $final_limit =~ '^[1-9][0-9]*$' ]] || { echo "submit: AOS_CH14_FINAL_SECONDS must be whole seconds" >&2; exit 2; }
    entry+=(AOS_GPU_NAME=$AOS_GPU_NAME AOS_BIN=$AOS_BIN AOS_CH14_FINAL_SECONDS=$final_limit)
    span=$(( final_limit + 600 + kill_after + margin ))
    resources=(--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES) ;;
  *) echo "submit: mode is build, sizing, prep, place, unpack, frames, campaign, preflight, suite, examples or final-grade" >&2; exit 2 ;;
esac
planned=$(python3 -I $repo/bench/tet-campaign/node/windows.py --seconds $span ${AOS_CH14_NOW:+--now} ${AOS_CH14_NOW:-} 2>&1) ||
  { echo "submit: a $span s job fits between no two quiet windows" >&2; exit 3; }
if [[ ${planned##*$'\n'} != 0 ]]; then
  echo "submit: a $span s job started now would cross a quiet window; ${${planned%$'\n'*}#windows: }" >&2
  exit 3
fi
entry+=($AOS_CH14_SCRATCH/code/bench/ch14-flowkpt/node/job.sh $name $mode $@)
exec $AOS_RAY job submit --address $AOS_RAY_ADDRESS --submission-id ch14-s1-$mode-$name --no-wait \
  --metadata-json "{\"name\":\"$name\",\"owner\":\"aos\",\"chapter\":\"14\",\"step\":\"S1\",\"mode\":\"$mode\"}" \
  $resources --entrypoint-memory $memory -- $entry
