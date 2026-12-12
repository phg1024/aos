#!/bin/bash
# The campaign driver; Ray runs it as the entrypoint, on the campaign GPU. Usage:
#   campaign.sh <campaign name> [rounds for this job]
# Each round is its own gated `aos run` of workflows/tet-round.json. The ledger
# (<scratch>/campaigns/<name>/ledger.jsonl, campaign/ledger.py) is written before and after each
# round, so a new job for the same campaign resumes it: a round a dead job left open is recorded
# as infrastructure and rerun. Per round:
#   1. the ledger says the next round, or that the campaign stops (its stop rules);
#   2. the round would not cross a quiet window (node/windows.py, the round's outer limit), the
#      node is healthy (node/health.sh), the freeze holds (freezepkg.py --check), the staged data are
#      unchanged (stage.py --verify), and, live,
#      the model endpoint is the one recorded (identity.py);
#   3. a fresh round directory: the workspace seeded with the best accepted candidate (the start
#      candidate, AOS_TET_START, in round 1), its tree hash checked; the ledger's markdown,
#      read-only; the bench's configuration in trusted/, read-only, named in AOS_TET_BENCH_CONFIG;
#      the workflow rendered (render.py);
#   4. aos run, with the agents' strict time budget (make_workflow.py --budget), under the round's outer limit (the budget, the
#      gate checks' timeouts and 5 minutes: make_workflow.py --limit), in a systemd scope of its own,
#      ch13-round-<campaign>-<round>-<attempt>: required live, optional scripted (scope.txt says),
#      and in a process group of its own whose id is in the round's fit.pgid, with AOS_CH13_RUN
#      set, so health.sh finds a leftover;
#   5. the group, then the scope, is stopped, and anything else still carrying the round's marker is
#      killed; leftovers.txt records each process found in the scope outside aos's group, before and
#      after the group is stopped, and each the marker found; the candidate the gate judged, the archive check's copy (else
#      the workspace), is kept, read-only, as <campaign>/candidates/<tree hash>; the node check runs again
#      (health-after.txt), outside AOS, where it can;
#      outcome.py reads the verdict, the gate's reports, the bench record and that check; the ledger records it.
# A round a killed job left open has its scope stopped, by name, before anything else.
# Waiting is never done here: a round that would cross a window is not started, and the job ends
# (exit 8) for eval to resubmit after it. The model's settings are the plan's, set here.
#
# Environment: AOS_CH13_SCRATCH (code in <scratch>/code, the env in envs/tet, frozen/, frozen-models/, visible/,
# frozen-hidden/, hidden/<scene>-test, staged.json), AOS_BIN (aos, absolute), AOS_GPU_NAME and AOS_EXPECT_DRIVER (as health.sh),
# AOS_LLM_BASE_URL, AOS_LLM_MODEL, and AOS_TET_MODE: live (the default) needs AOS_LLM_KEY_FILE, the
# key alone in a file of mode 600, which is read here and given only to aos (whose sandbox keeps it
# from every command); scripted runs a scripted model for the preflight, with no key and no identity
# check. AOS_TET_START names the round-1 candidate (default <code>/reference/start2, Part 2's start: tet-2 r10,
# which must hash to freeze.json start.sha256); AOS_TET_TIME_CAP_SECONDS the counted rounds' time cap (ten rounds'
# outer limits by default, and at least that).
# AOS_TET_VARIANT=research runs
# workflows/tet-round-research.json, the round with web research for the coordinator alone (tet-5), instead of
# workflows/tet-round.json; AOS_TET_VARIANT=overlap runs workflows/tet-round-overlap.json, whose gate prepares the
# four scenes at once (prepare_all.py; for a new freeze set); a campaign runs the template its first job ran, and a
# job given another runs nothing.
# Exit status: 0 the campaign stopped by its rules or this job's rounds are done, 2 usage, 3 the node
# check failed, 5 setup failed (live, no systemd scope among them), 6 the staged data changed (pause: tell Book), 7 the model endpoint is
# unreachable, 8 stopped before a quiet window, 9 the model's identity changed (pause: tell Book),
# 143 stopped.
set -u
name=${1-}; rounds=${2:-99}
mode=${AOS_TET_MODE:-live}
needs=(AOS_CH13_SCRATCH AOS_BIN AOS_GPU_NAME AOS_EXPECT_DRIVER AOS_LLM_BASE_URL AOS_LLM_MODEL)
[[ $mode == live ]] && needs+=(AOS_LLM_KEY_FILE)
for var in "${needs[@]}"; do
  [[ -n ${!var-} ]] || { echo "campaign: $var is not set" >&2; exit 2; }
done
root=$AOS_CH13_SCRATCH
code=$(cd "$(dirname "$0")/.." && pwd)
camp=$code/campaign
ref=$code/reference
case ${AOS_TET_VARIANT-} in
  '') template_name=tet-round.json ;;
  research) template_name=tet-round-research.json ;;
  overlap) template_name=tet-round-overlap.json ;;
  *) echo "campaign: AOS_TET_VARIANT must be empty, research or overlap" >&2; exit 2 ;;
esac
if [[ -n ${AOS_TET_TEMPLATE-} ]]; then
  template=$AOS_TET_TEMPLATE template_name=${AOS_TET_TEMPLATE##*/}
else
  template=$code/workflows/$template_name
  [[ -r $template ]] || template=$code/../../workflows/$template_name
fi
# Never another template in its place: a research campaign that silently ran the plain round would be no control.
[[ -r $template ]] || { echo "campaign: no workflow template $template" >&2; exit 2; }
start=${AOS_TET_START:-$ref/start2}
env_dir=$root/envs/tet
py=$env_dir/bin/python3
# The freeze's (decision 12): lego's mesh in frozen/meshes and its model in frozen-models/, which the agents
# read; ficus, ship and drums in frozen-hidden/<scene>/{mesh,model}.npz, which only the gate and the bench do.
frozen=$root/frozen models=$root/frozen-models visible=$root/visible hidden=$root/frozen-hidden
# Part 2: each scene's test split (stage.py), the photo bar's and the guard's; the verifier and the gate only.
tests=$root/hidden
# Part 2's photo bar (freezepkg --part2): outside freeze.json, which every agent reads; the verifier and the gate only.
bar=$root/frozen-gate
scenes=(lego ficus ship drums)
campaign=$root/campaigns/$name
kill_after=60
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "campaign: bad campaign name: $name" >&2; exit 2; }
[[ $rounds =~ ^[1-9][0-9]*$ ]] || { echo "campaign: rounds must be a positive number" >&2; exit 2; }
[[ $AOS_BIN == /* && -x $AOS_BIN ]] || { echo "campaign: AOS_BIN must be the absolute path of aos" >&2; exit 2; }
[[ $root == /* ]] || { echo "campaign: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
case $mode in
  live|scripted) ;;
  *) echo "campaign: AOS_TET_MODE must be live or scripted" >&2; exit 2 ;;
esac

# AOS_P0_EXTRA_PATH is for tests, which put stubs of nvidia-smi and timeout there.
export PATH=${AOS_P0_EXTRA_PATH:+$AOS_P0_EXTRA_PATH:}/usr/bin:/bin
# The card's arch for every extension a round builds, from the pins (the plan's 7.5).
TORCH_CUDA_ARCH_LIST=$(sed -n 's/^TORCH_CUDA_ARCH_LIST=//p' "$code/phase0/env/versions.env")
[[ $TORCH_CUDA_ARCH_LIST =~ ^[0-9]+\.[0-9]+$ ]] || { echo "campaign: no TORCH_CUDA_ARCH_LIST in versions.env" >&2; exit 2; }
export TORCH_CUDA_ARCH_LIST
# No agent's Python leaves bytecode caches: a __pycache__ in the candidate is not source, purity refuses it, and
# a round's change is lost with it (smoke-1 round 2). aos passes its environment to every run; python -I ignores
# it, which is why the writer's prompt asks for -B as well.
export PYTHONDONTWRITEBYTECODE=1
# The gate's measurement settings, the ones its children run under (fitrun.child_env with childrun.ALLOC_CONF:
# the CUDA allocator's configuration, the thread count and numpy's huge-page advice), for every agent process too,
# and for the gate's own parents, which this driver starts: aos passes its
# environment to every run, so a verifier's own measurement sees what the gate's will. tet-5 round 6's verifier
# measured peak memory without expandable_segments and failed a correct candidate on it; round 7's set it by
# hand and passed the same buffers. Read from the gate's code, never copied here.
gate_env=$(python3 -I -c 'import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import childrun, fitrun
env = fitrun.child_env(Path("/nonexistent"), childrun.ALLOC_CONF)
for k in ("PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "NUMPY_MADVISE_HUGEPAGE"):
    print(f"{k}={env[k]}")' "$ref") || { echo "campaign: cannot read the gate's settings from $ref" >&2; exit 5; }
while IFS== read -r key value; do
  [[ $key =~ ^(PYTORCH_CUDA_ALLOC_CONF|OMP_NUM_THREADS|NUMPY_MADVISE_HUGEPAGE)$ && $value =~ ^[A-Za-z0-9_:.,]+$ ]] ||
    { echo "campaign: a gate setting not as expected: $key=$value" >&2; exit 5; }
  export "$key=$value"
done <<< "$gate_env"
# The plan's model settings, fixed for every round.
export AOS_LLM_TEMPERATURE=0.6 AOS_LLM_TOP_P=0.95 AOS_LLM_THINKING_BUDGET=2048 AOS_LLM_MAX_TOKENS=12000 \
  AOS_LLM_CONTEXT_WINDOW=262144 AOS_LLM_BASE_URL AOS_LLM_MODEL

mkdir -p "$campaign/rounds" "$campaign/candidates" "$campaign/jobs" || exit 5
# One driver per campaign. flock is util-linux's, on the node; without it (macOS tests) this is skipped.
# aos never inherits the lock's descriptor: a round's scope can outlive a killed driver, and must not hold
# the lock the next driver needs to clear it.
exec 9> "$campaign/driver.lock"
if command -v flock > /dev/null && ! flock -n 9; then
  echo "campaign: another driver holds $campaign/driver.lock: nothing ran" >&2
  exit 5
fi
job_dir=$campaign/jobs/$(date -u +%Y%m%dT%H%M%SZ)-$$
mkdir "$job_dir" || exit 5

group= round_dir= unit=
# The round's scope (systemd-run --user --scope, where it works): a process cannot leave its cgroup, so
# stopping the unit stops everything the round started, whatever it did to its group or environment.
stop_unit() {
  [[ -n $unit ]] || return 0
  # The unit is a scope; a name without a suffix would mean a .service.
  systemctl --user stop "$unit.scope" 2>/dev/null
  unit=
}
stop_group() {
  [[ -n $group ]] || return 0
  kill -TERM -- "-$group" 2>/dev/null
  local i
  for i in 1 2 3 4; do
    pgrep -g "$group" > /dev/null 2>&1 || break
    sleep 0.5
  done
  kill -KILL -- "-$group" 2>/dev/null
  [[ -n $round_dir ]] && rm -f "$round_dir/fit.pgid"
  group=
}
# scope_members GROUP: the processes in this round's scope (its cgroup's cgroup.procs, under
# AOS_TET_CGROUP_ROOT, default /sys/fs/cgroup) outside aos's group GROUP, one "<pid> <cmdline>" line each.
# Nothing without a scope or its cgroup. Commands run under aos's sandbox cannot see a sibling's leftover
# (Landlock: bench's leftovers() is blind to it), but nothing leaves the scope (b-r1e).
scope_members() {
  [[ -n $unit ]] || return 0
  local cg procs pid pgid
  cg=$(systemctl --user show -p ControlGroup --value "$unit.scope" 2>/dev/null)
  procs=${AOS_TET_CGROUP_ROOT:-/sys/fs/cgroup}$cg/cgroup.procs
  [[ -n $cg && -r $procs ]] || return 0
  while read -r pid; do
    [[ $pid =~ ^[0-9]+$ ]] || continue
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    [[ -n $pgid && $pgid != "$1" ]] || continue
    echo "$pid $(ps -o args= -p "$pid" 2>/dev/null)"
  done < "$procs"
}
# record_scope WHEN GROUP: appends this round's scope members (scope_members GROUP) to leftovers.txt,
# each pid once, as when it was first found.
record_scope() {
  [[ -n $round_dir ]] || return 0
  local pid cmd
  while read -r pid cmd; do
    grep -q "^pid=$pid " "$round_dir/leftovers.txt" 2>/dev/null && continue
    echo "pid=$pid found=$1 cmd=$cmd" >> "$round_dir/leftovers.txt"
  done < <(scope_members "$2")
}
# kill_marked DIR: kills this user's processes whose environment names the round DIR (AOS_CH13_RUN), such
# as a command an agent left running outside aos's group; health.sh would find them before the next round.
# The driver's own environment never holds the variable. Needs /proc (AOS_TET_PROC_ROOT, default /proc); prints
# what it killed. A process of ours whose environ cannot be read (non-dumpable, as after a setuid exec) is
# passed over quietly: tet-4's log carried a "Permission denied" for each.
kill_marked() {
  local proc=${AOS_TET_PROC_ROOT:-/proc}
  [[ -d $proc/self ]] || return 0
  local p pids=()
  for p in "$proc"/[0-9]*; do
    [[ -O $p ]] || continue
    { tr '\0' '\n' < "$p/environ"; } 2>/dev/null | grep -qxF "AOS_CH13_RUN=$1" && pids+=("${p#"$proc"/}")
  done
  (( ${#pids[@]} )) || return 0
  kill -KILL "${pids[@]}" 2>/dev/null
  echo "${pids[*]}"
}
cleanup() {
  local status=$? aos_group=$group
  record_scope before-stop_group "$aos_group"
  stop_group
  record_scope after-stop_group "$aos_group"
  stop_unit
  [[ -n $round_dir ]] && kill_marked "$round_dir" > /dev/null
  { date -u +%FT%TZ; echo "exit=$status"; } > "$job_dir/job.ended"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
{ date -u +%FT%TZ; echo "campaign=$name rounds=$rounds mode=$mode"; } > "$job_dir/job.started"

ledger() { python3 -I "$camp/ledger.py" "$@"; }
say() { echo "campaign: $*"; }

card=${CUDA_VISIBLE_DEVICES-}
[[ $card =~ ^GPU-[0-9a-f-]+$ ]] || { echo "campaign: CUDA_VISIBLE_DEVICES is '$card', want one card's UUID" >&2; exit 3; }
[[ -x $py ]] || { echo "campaign: no tet env at $env_dir" >&2; exit 5; }
limit=${AOS_TET_ROUND_LIMIT:-$(python3 -I "$camp/make_workflow.py" --limit)} || exit 5
# The agents' strict budget, which the limit holds: the workflow's prompts give the agents its minutes.
budget=$(python3 -I "$camp/make_workflow.py" --budget) || exit 5
[[ $budget =~ ^[1-9][0-9]*$ ]] || { echo "campaign: bad agent budget: $budget" >&2; exit 5; }
# A round's outer limit as the ledger counts it: the run's timeout and the kill's grace. The counted rounds' time
# cap is ten of them at least (ledger.py refuses less), so the cap never stops a campaign before its ten rounds.
round_bound=$((limit + kill_after))
time_cap=${AOS_TET_TIME_CAP_SECONDS:-$((10 * round_bound))}
[[ $time_cap =~ ^[1-9][0-9]*$ ]] || { echo "campaign: bad time cap: $time_cap" >&2; exit 5; }
[[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "campaign: bad round limit: $limit" >&2; exit 5; }
if [[ ! -e $campaign/ledger.jsonl ]]; then
  min_improvement=$(python3 -I -c 'import json, sys; print(float(json.load(open(sys.argv[1]))["reference"]["min_improvement"]))' \
    "$frozen/freeze.json") || { echo "campaign: $frozen/freeze.json has no reference.min_improvement" >&2; exit 5; }
  # Part 2's start (tet-2 r10): its tree hash and the speedup the freeze measured, the first best to beat.
  start_fields=$(python3 -I -c 'import json, sys
s = json.load(open(sys.argv[1]))["start"]
print(s["sha256"], float(s["speedup"]))' "$frozen/freeze.json") || { echo "campaign: $frozen/freeze.json has no start" >&2; exit 5; }
  read -r start_sha start_speedup <<< "$start_fields"
  ledger init "$campaign" --round-limit-seconds "$round_bound" --round-time-cap-seconds "$time_cap" \
    --min-improvement "$min_improvement" --start-sha256 "$start_sha" --start-speedup "$start_speedup" > /dev/null || exit 5
fi
# A campaign runs one template throughout: its first job records the template's name, and a later job given
# another (tet-5 resubmitted after a quiet window without AOS_TET_VARIANT, say) runs nothing.
if [[ -e $campaign/template ]]; then
  [[ $(< "$campaign/template") == "$template_name" ]] ||
    { echo "campaign: $name runs $(< "$campaign/template"), not $template_name: nothing ran" >&2; exit 2; }
else
  echo "$template_name" > "$campaign/template" || exit 5
fi

# identity_check WHEN: the endpoint's identity, live; returns identity.py's status.
identity_check() {
  [[ $mode == live ]] || return 0
  python3 -I "$camp/identity.py" "$campaign" --base-url "$AOS_LLM_BASE_URL" --model "$AOS_LLM_MODEL" \
    --key-file "$AOS_LLM_KEY_FILE" > "$job_dir/identity-$1.txt" 2>&1
  local status=$?
  sed "s/^/campaign: identity $1: /" "$job_dir/identity-$1.txt"
  return $status
}

# seed DEST BEST_FROM BEST_SHA: copies the round's starting candidate and prints its tree hash.
seed() {
  local dest=$1 from=$2 want=$3 src
  if [[ $from == reference ]]; then src=$start; else src=$campaign/candidates/$want; fi
  [[ -d $src && ! -L $src ]] || { echo "campaign: no candidate at $src" >&2; return 1; }
  cp -R "$src" "$dest" && chmod -R u+w "$dest" || return 1
  local got
  got=$(python3 -I "$camp/treehash.py" "$dest") || return 1
  if [[ $want != none && $got != "$want" ]]; then
    echo "campaign: the best candidate's copy hashes to $got, not $want" >&2
    return 1
  fi
  echo "$got"
}

# A round a killed job left open (Ray's SIGKILL skips the TERM trap) may have left its scope running,
# which would fail every later node check. Its name is known from the ledger: stop that unit, and only it.
open_round=$(ledger open "$campaign") || exit 5
if [[ -n $open_round ]]; then
  stale_n= stale_attempt=
  while IFS== read -r key value; do
    case $key in round) stale_n=$value ;; attempt) stale_attempt=$value ;; esac
  done <<< "$open_round"
  [[ $stale_n =~ ^[0-9]+$ && $stale_attempt =~ ^[0-9]+$ ]] || { echo "campaign: bad open round: $open_round" >&2; exit 5; }
  stale=ch13-round-$name-$stale_n-$stale_attempt.scope
  if command -v systemctl > /dev/null && systemctl --user is-active --quiet "$stale" 2>/dev/null; then
    systemctl --user stop "$stale" 2>/dev/null
    say "stopped $stale, left running by the job that ran round $stale_n attempt $stale_attempt"
    ledger note "$campaign" "stopped the scope $stale, left running by the job that ran round $stale_n attempt $stale_attempt"
  fi
fi

# node_ready WHAT REMAINING SECONDS: what runs next (a round, a re-gate) may start: it fits before the next quiet
# window, the node check passes, the freeze is as the manifest says, the staged data unchanged. Exits otherwise.
node_ready() {
  local wait_seconds
  wait_seconds=$(python3 -I "$code/node/windows.py" --seconds "$3" \
    ${AOS_P0_NOW:+--now "$AOS_P0_NOW"} 2>> "$job_dir/windows.txt") || wait_seconds=1
  if [[ $wait_seconds != 0 ]]; then
    say "$1 would cross a quiet window: ending the job for a resubmission after it"
    echo "campaign $name: $2 not started; resubmit after the window" > "$job_dir/remaining.txt"
    exit 8
  fi
  if ! AOS_CH13_RUNS=$campaign/rounds bash "$code/node/health.sh" > "$job_dir/health.txt" 2>&1; then
    ledger note "$campaign" "$1 not started: the node check failed: $(grep -m1 '^health=' "$job_dir/health.txt")"
    cat "$job_dir/health.txt" >&2
    exit 3
  fi
  # The freeze: the code, frozen/ and frozen-models/ as the manifest says, read-only, the measured code
  # unchanged (freezepkg.py --check). Anything else is a pipeline failure.
  if ! python3 -I "$ref/freezepkg.py" --check --scratch "$root" --code "$code" > "$job_dir/freeze-check.json" 2>&1; then
    ledger note "$campaign" "$1 not started: the freeze check failed: $(head -c 400 "$job_dir/freeze-check.json")"
    cat "$job_dir/freeze-check.json" >&2
    exit 5
  fi
  if ! python3 -I "$camp/stage.py" --verify "$root" 2> "$job_dir/stage.txt"; then
    ledger note "$campaign" "$1 not started: the staged data changed"
    cat "$job_dir/stage.txt" >&2
    exit 6
  fi
}

# regate_best ROUND AFTER DIR SHA ARTIFACTS: the best (round ROUND, kept as candidates/SHA, its round's prepared
# artifacts kept as artifacts/<hash>, ARTIFACTS "scene:hash,...") re-gated after round AFTER, its verifier's refusal
# (ledger.py), and the result recorded: a best that fails is dethroned.
regate_best() {
  local rg=$campaign/regates/$1-after-$2 result pair kept=()
  for pair in ${5//,/ }; do kept+=(--artifact "${pair%%:*}=${pair#*:}"); done  # four: ledger next is checked
  node_ready "re-gating round $1" "the re-gate of round $1 after round $2" "$regate_seconds"
  if [[ -e $rg ]]; then
    chmod -R u+w "$rg" 2>/dev/null
    mv "$rg" "$rg.abandoned-$(date -u +%Y%m%dT%H%M%SZ)" || exit 5
  fi
  mkdir -p "$rg" || exit 5
  say "re-gating round $1, the best, after round $2's verifier refused it"
  python3 -I "$camp/regate.py" --round "$1" --after "$2" --candidate "$campaign/candidates/$4" --sha256 "$4" \
    --python "$py" --reference "$ref" --frozen "$frozen" --scene "lego:$frozen/meshes/lego.npz:$models/lego.npz" \
    --scene "ficus:$hidden/ficus/mesh.npz:$hidden/ficus/model.npz" --scene "ship:$hidden/ship/mesh.npz:$hidden/ship/model.npz" \
    --scene "drums:$hidden/drums/mesh.npz:$hidden/drums/model.npz" \
    --photos "lego=$tests/lego-test" --photos "ficus=$tests/ficus-test" --photos "ship=$tests/ship-test" \
    --photos "drums=$tests/drums-test" --photo-bar "$bar/photo.json" --artifacts-dir "$campaign/artifacts" "${kept[@]}" \
    --ledger "$campaign" --node-check-runs "$campaign/rounds" \
    --out "$rg" > "$rg/regate.json" 2> "$rg/regate.err" ||
    { cat "$rg/regate.err" >&2; exit 5; }
  result=$(ledger regate "$campaign" "$rg/regate.json") || exit 5
  say "re-gate of round $1: $result"
}
regate_seconds=7800  # regate.py's build and renderqual, with room

done_rounds=0
while (( done_rounds < rounds )); do
  next=$(ledger next "$campaign" --shell 2> "$job_dir/next.err") || { cat "$job_dir/next.err" >&2; exit 5; }
  if [[ $next == stop=1* ]]; then
    ledger markdown "$campaign" "$campaign/ledger.md"
    say "$(cat "$job_dir/next.err")"
    exit 0
  fi
  n= attempt= dir= best_from= best_sha256= regate= after= regate_sha256= regate_artifacts=
  while IFS== read -r key value; do
    case $key in round) n=$value ;; attempt) attempt=$value ;; dir) dir=$value ;;
      best_from) best_from=$value ;; best_sha256) best_sha256=$value ;;
      regate) regate=$value ;; after) after=$value ;; candidate_sha256) regate_sha256=$value ;;
      artifacts) regate_artifacts=$value ;; esac
  done <<< "$next"
  if [[ -n $regate ]]; then
    [[ $regate =~ ^[0-9]+$ && $after =~ ^[0-9]+$ && $regate_sha256 =~ ^[0-9a-f]{64}$ &&
       $regate_artifacts =~ ^[a-z]+:[0-9a-f]{64}(,[a-z]+:[0-9a-f]{64}){3}$ ]] ||
      { echo "campaign: bad re-gate: $next" >&2; exit 5; }
    regate_best "$regate" "$after" "$dir" "$regate_sha256" "$regate_artifacts"
    continue
  fi
  say "next: round $n attempt $attempt, from $best_from"

  node_ready "round $n" "round $n attempt $attempt" "$((limit + kill_after))"
  identity_check before; status=$?
  case $status in
    0) ;;
    1) ledger note "$campaign" "round $n not started: the model's identity changed"; exit 9 ;;
    *) ledger note "$campaign" "round $n not started: the model endpoint did not answer"; exit 7 ;;
  esac

  round_dir=$campaign/$dir
  if [[ -e $round_dir ]]; then
    # Made by a job that died before the ledger recorded the start: nothing of it counts.
    mv "$round_dir" "$round_dir.abandoned-$(date -u +%Y%m%dT%H%M%SZ)" || exit 5
  fi
  mkdir -p "$round_dir"/{workspace,bench,verification/gate,ledger,trusted,coordinator,state} || exit 5
  seed_sha=$(seed "$round_dir/workspace/candidate" "$best_from" "$best_sha256") || exit 5
  ledger markdown "$campaign" "$round_dir/ledger/ledger.md" || exit 5
  python3 -I -c 'import json, sys
n, cand, bench, frozen, models, hidden, env, card = sys.argv[1:]
# The visible scene alone: the benchmarker run cannot read the hidden ones; the gate check speed times all four.
scenes = [{"name": "lego", "mesh": f"{frozen}/meshes/lego.npz", "model": f"{models}/lego.npz"}]
print(json.dumps({"round": int(n), "candidate": cand, "bench_dir": bench, "frozen": frozen, "env": env, "gpu": card,
                  "scenes": scenes}))' "$n" "$round_dir/workspace/candidate" "$round_dir/bench" "$frozen" "$models" "$hidden" \
    "$env_dir" "$card" > "$round_dir/trusted/bench.json" || exit 5
  # The aos binary this round runs: its sha256, and the commit ship-aos.sh built it from.
  python3 -I "$camp/aosbin.py" "$AOS_BIN" > "$round_dir/trusted/aos.json" || exit 5
  chmod -R a-w "$round_dir/ledger" "$round_dir/trusted"
  python3 -I "$camp/render.py" "$template" "$round_dir" --round "$n" --reference "$ref" --python "$py" \
    --env "$env_dir" --frozen "$frozen" --models "$models" --visible "$visible" --hidden "$hidden" --tests "$tests" \
    --bar "$bar" --gpu "$card" > /dev/null || exit 5
  # The round's scope, decided before the ledger records a start. Live, a round never runs without one: the
  # cgroup is what stops everything the round started. Scripted runs and tests may go without.
  scope=() round_unit=ch13-round-$name-$n-$attempt
  if command -v systemd-run > /dev/null &&
     systemd-run --user -q --scope --unit="$round_unit-probe" true > /dev/null 2>&1; then
    scope=(systemd-run --user -q --scope --unit="$round_unit" --)
    echo "unit=$round_unit" > "$round_dir/scope.txt"
  else
    echo "unit=none" > "$round_dir/scope.txt"
    if [[ $mode == live ]]; then
      ledger note "$campaign" "round $n not started: systemd-run --user --scope does not work here"
      echo "campaign: a live round needs a systemd scope, and systemd-run --user --scope failed: nothing started" >&2
      exit 5
    fi
    round_unit=
  fi
  ledger start "$campaign" "$n" "$attempt" --from "$best_from" --candidate-sha256 "$seed_sha" || exit 5

  goal="Run round $n of the campaign: choose one optimization of the renderer or of the model it renders, have it written, measured and verified, then write the summary."
  key=
  [[ $mode == live ]] && { key=$(< "$AOS_LLM_KEY_FILE") || exit 5; }
  began=$(date +%s)
  unit=$round_unit
  set -m
  AOS_CH13_RUN=$round_dir AOS_TET_BENCH_CONFIG=$round_dir/trusted/bench.json AOS_LLM_API_KEY=$key \
    ${scope[@]+"${scope[@]}"} timeout --signal=TERM --kill-after="$kill_after" "$limit" "$AOS_BIN" run \
    --workflow "$round_dir/workflow.json" --state-dir "$round_dir/state" --output "$round_dir/coordinator/final.txt" \
    --report "$round_dir/report.html" --time-budget "${budget}s" --strict-time-budget "$goal" > "$round_dir/run.log" 2>&1 9>&- &
  group=$!
  set +m
  key=
  echo "$group" > "$round_dir/fit.pgid"
  wait "$group"
  aos_exit=$?
  aos_group=$group
  record_scope before-stop_group "$aos_group"
  stop_group
  record_scope after-stop_group "$aos_group"
  stop_unit
  for p in $(kill_marked "$round_dir"); do echo "pid=$p found=marker-after-stop_unit cmd=" >> "$round_dir/leftovers.txt"; done
  [[ -s $round_dir/leftovers.txt ]] &&
    say "leftovers of the round, stopped: $(cut -d' ' -f1 "$round_dir/leftovers.txt" | tr '\n' ' ')(leftovers.txt)"
  seconds=$(( $(date +%s) - began ))
  say "round $n attempt $attempt: aos exited $aos_exit after $seconds s"
  # The node check after the round, here, outside AOS: no role's confinement lets health.sh run inside it, so
  # there every child's plain failure reads as the node's. outcome.py takes such a failure as the candidate's
  # when this check passed (p2-smoke-1's review).
  node_after=fail
  AOS_CH13_RUNS=$campaign/rounds bash "$code/node/health.sh" > "$round_dir/health-after.txt" 2>&1 && node_after=pass

  # The candidate kept is the one the gate judged: the archive check's copy, which no agent could write.
  # Without one (the run died, or the archive failed), the workspace as the run left it.
  judged=$round_dir/verification/gate/archive/candidate
  keep_from=$round_dir/workspace/candidate
  [[ -d $judged ]] && keep_from=$judged
  sha_arg=()
  if kept=$(python3 -I "$camp/treehash.py" --keep "$keep_from" "$campaign/candidates" 2>> "$round_dir/keep.err"); then
    sha_arg=(--candidate-sha256 "$kept")
  fi
  if workspace=$(python3 -I "$camp/treehash.py" "$round_dir/workspace/candidate" 2>> "$round_dir/keep.err"); then
    sha_arg+=(--workspace-sha256 "$workspace")
  fi
  # The artifacts the gate prepared, kept by their hashes: a re-gate and the post-hoc grade judge these, never a
  # new prepare. outcome.py holds an accepted round to having all four kept.
  for s in "${scenes[@]}"; do
    [[ -d $round_dir/verification/gate/prepared/$s ]] &&
      python3 -I "$camp/treehash.py" --keep-artifact "$round_dir/verification/gate/prepared/$s" "$campaign/artifacts" \
        >> "$round_dir/artifacts.txt" 2>> "$round_dir/keep.err"
  done
  python3 -I "$camp/outcome.py" "$round_dir" --round "$n" --attempt "$attempt" --aos-exit "$aos_exit" \
    --seconds "$seconds" --artifacts-dir "$campaign/artifacts" --node-check-after "$node_after" \
    ${sha_arg[@]+"${sha_arg[@]}"} > "$round_dir/outcome.json" || exit 5
  identity_check after; status=$?
  if (( status != 0 )); then
    python3 -I "$camp/outcome.py" --infrastructure "model endpoint after the round: $(head -1 "$job_dir/identity-after.txt")" \
      "$round_dir/outcome.json" || exit 5
  fi
  ledger end "$campaign" "$round_dir/outcome.json" || exit 5
  ledger markdown "$campaign" "$campaign/ledger.md"
  round_dir=
  case $status in 0) ;; 1) exit 9 ;; *) exit 7 ;; esac
  done_rounds=$((done_rounds + 1))
done
say "this job's $rounds rounds are done"
exit 0
