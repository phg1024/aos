#!/bin/bash
# The Chapter 14 campaign driver: up to ROUNDS rounds of one arm, each an `aos run` of the arm's workflow, then the
# hidden gate, outside aos. Adapted from Ch 13's campaign/campaign.sh. Usage:
#   campaign.sh NAME ROUNDS
# A new campaign needs its rules first (they go into the ledger's init and the arm's workflow template):
#   AOS_CH14_ARM (A or B), and the budgets, whose defaults are the user's (2026-12-05: one campaign per arm, 10
#   rounds each) and Book's: AOS_CH14_ROUND_GPU_SECONDS 3600 (about 15 fp16 epochs), AOS_CH14_CAMPAIGN_GPU_SECONDS
#   36000, AOS_CH14_AGENT_BUDGET_SECONDS 5400 (the hidden gate's time is outside it), AOS_CH14_MAX_ROUNDS 10;
#   optionally AOS_CH14_DRY_ROUNDS, AOS_CH14_FAULT_ROUND, AOS_CH14_FAULT_FRACTION, and AOS_CH14_KEEP_CHECKPOINTS
#   (default 3: the newest checkpoints kept per run by trainrun, and per round by prune.py after the gate).
# Optionally NAME/inject.json, {"mode": "supp", "min_age_s": A, "max_age_s": B} (Book, after ch14-b2): the
#   fault round's injector is then campaign/inject.py, which kills a training trainrun with a checkpoint at the
#   campaign's trigger or once it has run half its own timeout, clamped to [A, B]. Without the file the injector
#   is the campaign's own (below). A file, not the environment: aos's environment, and the command lines of the
#   job's processes, are what every agent can see; NAME itself, apart from public/ and best/, is not.
# Always: AOS_CH14_SCRATCH, AOS_BIN, AOS_CH14_UUID (the card, resolved by node/job.sh), AOS_LLM_BASE_URL,
# AOS_LLM_MODEL, and AOS_LLM_KEY_FILE unless AOS_CH14_MODE=scripted (the preflight's scripted model, no key).
#
# Per round n, attempt a (the ledger decides which: ledger.py next):
#   1. the window check for the round's whole span (node/windows.py; exit 8 if it would cross a quiet window);
#   2. <S>/campaigns/NAME/rounds/<nn>-<a>/: workspace/candidate, a copy of the best accepted predictor (best/) or of
#      start/; workspace/runs; budget/ and budget-eval/, the round's GPU budget files (trainrun's); workflow.json,
#      the arm's template rendered for the round;
#   3. aos run under the agents' strict time budget, in a systemd user scope of its own (live rounds never run
#      without one), under timeout. In the fault round (ledger: inject=1) a watcher SIGKILLs the trainer
#      named in any trainrun.pid under the workspace (trainrun then stops the rest of its run) once the round has spent fault_fraction of its GPU budget:
#      what the budget files say plus the running trainruns' elapsed seconds;
#   4. the scope stopped, so nothing of the round outlives it; then the hidden gate (campaign/gate.py), which
#      writes the public verdict to NAME/public/verdicts/ and the scores to <S>/hidden/campaigns/NAME/;
#      While aos runs, cardwatch.py samples the card every 5 s from outside every scope: what the round's processes
#      really ran on it, and any that no trainrun started (AOS_CH14_CARDWATCH=off only for tests without a card);
#   5. ledger end: GPU seconds from the budget files (claimed) and the sampler (observed; a breach refuses the
#      round), the injection, aos's exit (arm B's evaluator's pass);
#      a new best is copied, from the gate's read-only archive, to NAME/best/ (predictor/ and checkpoint);
#   6. NAME/public/ledger.md rewritten. Agents read NAME/public and NAME/best, never the hidden directory.
# A round whose job was stopped from outside (by hand, or by the disk guard) stays open in the ledger, and the
# driver refuses to go on until the operator closes it: ledger.py close, as void (the same round again as attempt
# K+1) or refused (a failed round). Its directory stays as it was; the next attempt gets a new one.
# Exit status: 0 the job's rounds ran or the campaign stopped; 5 setup refused; 8 a quiet window is in the way.
set -u
name=${1:?campaign name}; rounds=${2:?rounds for this job}
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "campaign: bad name: $name" >&2; exit 5; }
[[ $rounds =~ ^[1-9][0-9]*$ ]] || { echo "campaign: rounds must be a positive whole number" >&2; exit 5; }
mode=${AOS_CH14_MODE:-live}
needs=(AOS_CH14_SCRATCH AOS_BIN AOS_CH14_UUID AOS_LLM_BASE_URL AOS_LLM_MODEL)
[[ $mode == live ]] && needs+=(AOS_LLM_KEY_FILE)
for v in "${needs[@]}"; do [[ -n ${!v:-} ]] || { echo "campaign: $v is required" >&2; exit 5; }; done
[[ $mode == live || $mode == scripted ]] || { echo "campaign: AOS_CH14_MODE is live or scripted" >&2; exit 5; }
S=$AOS_CH14_SCRATCH
here=$(cd "$(dirname "$0")" && pwd)
ch14=$(dirname "$here")
code_root=$(cd "$ch14/../.." && pwd)
py=${AOS_CH14_PYTHON:-$S/envs/flowkpt/bin/python}
base_env=${AOS_CH14_BASE_ENV:-$(dirname "$(dirname "$(readlink -f "$S/envs/flowkpt/bin/python" 2>/dev/null || echo /nonexistent/bin/python)")")}
camp=$S/campaigns/$name
hidden_c=$S/hidden/campaigns/$name
gate_cmd=${AOS_CH14_GATE:-$ch14/campaign/gate.py}
kill_after=60
export PYTHONDONTWRITEBYTECODE=1
export AOS_LLM_BASE_URL AOS_LLM_MODEL
ledger() { python3 -I -B "$here/ledger.py" "$@"; }
say() { echo "campaign: $*"; }
mkdir -p "$camp/rounds" "$camp/public/verdicts" "$camp/best" "$hidden_c/scores" || exit 5
exec 9> "$camp/driver.lock"
if command -v flock > /dev/null && ! flock -n 9; then
  echo "campaign: another driver holds $camp/driver.lock" >&2; exit 5
fi

# A new campaign: its rules into the ledger, and the arm's workflow template made from them.
if [[ ! -s $camp/ledger.jsonl ]]; then
  arm=${AOS_CH14_ARM:?a new campaign needs AOS_CH14_ARM}
  AOS_CH14_ROUND_GPU_SECONDS=${AOS_CH14_ROUND_GPU_SECONDS:-3600}
  AOS_CH14_AGENT_BUDGET_SECONDS=${AOS_CH14_AGENT_BUDGET_SECONDS:-5400}
  AOS_CH14_CAMPAIGN_GPU_SECONDS=${AOS_CH14_CAMPAIGN_GPU_SECONDS:-36000}
  init=(init "$camp" --arm "$arm" --round-gpu-seconds "$AOS_CH14_ROUND_GPU_SECONDS"
        --agent-budget-seconds "$AOS_CH14_AGENT_BUDGET_SECONDS" --campaign-gpu-seconds "$AOS_CH14_CAMPAIGN_GPU_SECONDS"
        --max-rounds "${AOS_CH14_MAX_ROUNDS:-10}" --keep-checkpoints "${AOS_CH14_KEEP_CHECKPOINTS:-3}")
  [[ -n ${AOS_CH14_DRY_ROUNDS:-} ]] && init+=(--dry-rounds "$AOS_CH14_DRY_ROUNDS")
  [[ -n ${AOS_CH14_FAULT_ROUND:-} ]] && init+=(--fault-round "$AOS_CH14_FAULT_ROUND")
  [[ -n ${AOS_CH14_FAULT_FRACTION:-} ]] && init+=(--fault-fraction "$AOS_CH14_FAULT_FRACTION")
  ledger "${init[@]}" > /dev/null || exit 5
  python3 -I -B "$here/make_workflow.py" template --arm "$arm" --round-gpu-seconds "$AOS_CH14_ROUND_GPU_SECONDS" \
    --agent-budget-seconds "$AOS_CH14_AGENT_BUDGET_SECONDS" --keep-last "${AOS_CH14_KEEP_CHECKPOINTS:-3}" \
    --out "$camp/workflow-template.json" || exit 5
  ledger md "$camp" > /dev/null && cp "$camp/ledger.md" "$camp/public/ledger.md"
fi
rules=$(python3 -I -B -c 'import json, sys
r = json.loads(open(sys.argv[1]).readline())
print(r["arm"], int(r["rules"]["round_gpu_seconds"]), int(r["rules"]["agent_budget_seconds"]), r["rules"]["fault_fraction"],
      int(r["rules"].get("keep_checkpoints", 3)))' \
  "$camp/ledger.jsonl") || exit 5
read -r arm round_gpu budget fault_fraction keep_last <<< "$rules"
gate_timeout=3600
# paths.dino is the flat copy (build dino or dino-flat): real files, no links into the HF cache's blobs/, which a
# confinement granting the snapshot alone cannot follow (preflight p2).
dino=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["flat"])' "$S/hf/dino.json" 2>/dev/null) ||
  { say "no flat DINOv2 copy in $S/hf/dino.json: run build dino-flat"; exit 5; }
span=$(( budget + 300 + kill_after + gate_timeout + 600 ))
inject_mode=fraction
if [[ -e $camp/inject.json ]]; then
  supp=$(python3 -I -B -c 'import json, sys
s = json.load(open(sys.argv[1]))
lo, hi = float(s["min_age_s"]), float(s["max_age_s"])
assert s["mode"] == "supp" and 0 < lo <= hi, "mode supp, 0 < min_age_s <= max_age_s"
print(lo, hi)' "$camp/inject.json") || { say "$camp/inject.json is not a supp injector's settings"; exit 5; }
  read -r inject_min inject_max <<< "$supp"
  inject_mode=supp
fi

# Fault injection: SIGKILL a running trainrun's trainer once the round has spent its share of the GPU budget;
# trainrun then stops the rest of its run (the run has no group of its own: AOS refuses setsid to confined commands).
injector() {  # injector ROUND_DIR THRESHOLD_SECONDS
  local r=$1 threshold=$2 spent pid
  while :; do
    sleep "${AOS_CH14_INJECT_POLL:-5}"
    spent=$(python3 -I -B - "$r" "$threshold" <<'PY'
import glob, json, os, sys, time
r, threshold = sys.argv[1], float(sys.argv[2])
total = 0.0
for f in (os.path.join(r, "budget", "gpu.jsonl"), os.path.join(r, "budget-eval", "gpu.jsonl")):
    if os.path.exists(f):
        total += sum(float(json.loads(l).get("gpu_seconds", 0)) for l in open(f) if l.strip())
live = []
for p in glob.glob(os.path.join(r, "workspace", "**", "trainrun.pid"), recursive=True):
    if os.path.exists(os.path.join(os.path.dirname(p), "exit.json")):
        continue
    try:
        rec = json.load(open(p))
        os.kill(int(rec["pid"]), 0)
    except (OSError, ValueError, KeyError):
        continue
    total += time.time() - os.path.getmtime(p)
    live.append(int(rec["pid"]))
print(f"{total:.1f} {live[0] if live else 0}")
PY
)
    read -r total pid <<< "$spent"
    if [[ $pid != 0 ]] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "$total" "$threshold"; then
      kill -KILL -- "$pid" 2> /dev/null
      printf '{"injected": "yes", "pid": %s, "spent_s": %s, "threshold_s": %s, "at": "%s"}\n' "$pid" "$total" "$threshold" \
        "$(date -u +%FT%TZ)" > "$r/fault.json"
      return 0
    fi
  done
}

for (( job_round = 1; job_round <= rounds; job_round++ )); do
  state=$(ledger next "$camp" --shell) || exit 5
  eval "$state"   # n attempt inject stop open
  if [[ -n $open ]]; then
    # A round whose job was stopped from outside: a start record and no end. The operator closes it first.
    say "round ${open%-*} attempt ${open#*-} is open (its job was stopped): close it with" \
      "ledger.py close $camp --round ${open%-*} --attempt ${open#*-} --as void|refused --reason TEXT"
    exit 5
  fi
  if [[ -n $stop ]]; then
    ledger md "$camp" > /dev/null && cp "$camp/ledger.md" "$camp/public/ledger.md"
    say "the campaign stopped ($stop)"; exit 0
  fi
  wait_s=$(python3 -I "$code_root/bench/tet-campaign/node/windows.py" --seconds "$span" ${AOS_CH14_NOW:+--now "$AOS_CH14_NOW"} 2>/dev/null) ||
    { say "a ${span} s round fits between no two quiet windows"; exit 8; }
  [[ $wait_s == 0 ]] || { say "round $n would cross a quiet window (wait $wait_s s): stopping this job"; exit 8; }
  r=$(printf '%s/rounds/%02d-%d' "$camp" "$n" "$attempt")
  [[ -e $r ]] && { say "$r exists: refusing to reuse a round directory"; exit 5; }
  # Every role's write directory, before aos starts: a role may write inside its own, not create it (p8: the
  # evaluator could not make workspace/eval). make_workflow render refuses a round where one is missing.
  mkdir -p "$r/workspace/runs" "$r/workspace/plan" "$r/workspace/audit" "$r/workspace/eval/runs" "$r/workspace/analysis" \
    "$r/budget" "$r/budget-eval" "$r/trusted" || exit 5
  if [[ -f $camp/best/predictor/predict.py ]]; then
    cp -R "$camp/best/predictor" "$r/workspace/candidate"; from=best
  else
    cp -R "$ch14/start" "$r/workspace/candidate"; from=start
  fi
  chmod -R u+w "$r/workspace/candidate"
  python3 -I -B "$here/make_workflow.py" render "$camp/workflow-template.json" --out "$r/workflow.json" --round-dir "$r" \
    --code "$ch14/trusted" --memcap "$code_root/bench/tet-campaign/reference" --python "$py" --env "$S/envs/flowkpt" \
    --base-env "$base_env" --dino "$dino" \
    --data "$S/data/train" --manifests "$S/data/manifests" --best "$camp/best" --public "$camp/public" \
    --gpu "$AOS_CH14_UUID" || exit 5
  scope=()
  unit=ch14-round-$name-$n-$attempt
  if command -v systemd-run > /dev/null && systemd-run --user -q --scope --unit="$unit-probe" true > /dev/null 2>&1; then
    scope=(systemd-run --user -q --scope --unit="$unit" --)
  elif [[ $mode == live ]]; then
    say "a live round needs a systemd user scope: nothing started"; exit 5
  fi
  # What agents read, current before the round: an attempt the operator closed shows in it from the next round on.
  ledger md "$camp" > /dev/null && cp "$camp/ledger.md" "$camp/public/ledger.md" || exit 5
  ledger start "$camp" "$n" "$attempt" > /dev/null || exit 5
  say "round $n attempt $attempt (arm $arm) from $from; inject=$inject$([[ $inject_mode == supp ]] && echo " (supp)")"
  key=
  [[ $mode == live ]] && { key=$(< "$AOS_LLM_KEY_FILE") || exit 5; }
  goal="Run round $n of the campaign: train the facial-landmark model within the round's GPU budget and leave CANDIDATE.json."
  began=$(date +%s)
  # aos's TMPDIR, short and the round's own: each agent's scratch, and so its TMPDIR, is made under it, and a
  # DataLoader's workers listen on Unix sockets there (Python's pymp-*/listener-*; torch's shm manager on macOS),
  # whose path must fit 107 bytes (104 on macOS). Removed once the round's scope is stopped.
  atmp=$(mktemp -d /tmp/ch14-aos.XXXXXX) || exit 5
  TMPDIR=$atmp AOS_LLM_API_KEY=$key ${scope[@]+"${scope[@]}"} timeout --signal=TERM --kill-after="$kill_after" "$(( budget + 300 ))" \
    "$AOS_BIN" run --workflow "$r/workflow.json" --state-dir "$r/state" --output "$r/final.txt" --report "$r/report.html" \
    --time-budget "${budget}s" --strict-time-budget "$goal" > "$r/run.log" 2>&1 9>&- &
  aos_pid=$!
  key=
  watch_pid= watch_arg=()
  if [[ ${AOS_CH14_CARDWATCH:-on} != off ]]; then
    python3 -I -B "$here/cardwatch.py" --uuid "$AOS_CH14_UUID" --round-dir "$r" --root-pid "$aos_pid" \
      --trainrun "$ch14/trusted/trainrun.py" --scope-unit "$([[ ${#scope[@]} -gt 0 ]] && echo "$unit")" \
      --interval "${AOS_CH14_CARDWATCH_INTERVAL:-5}" --out "$r/cardwatch.json" > "$r/cardwatch.log" 2>&1 9>&- &
    watch_pid=$!
    watch_arg=(--cardwatch "$r/cardwatch.json")
  fi
  inj_pid=
  if [[ $inject == 1 ]]; then
    threshold=$(python3 -c "import sys; print(float(sys.argv[1]) * float(sys.argv[2]))" "$round_gpu" "$fault_fraction")
    if [[ $inject_mode == supp ]]; then
      # Its settings in the round directory, which no agent reads; the code from standard input.
      python3 -I -B -c 'import json, sys
r, t, lo, hi, poll = sys.argv[1:]
json.dump({"round_dir": r, "threshold_s": float(t), "min_age_s": float(lo), "max_age_s": float(hi), "poll_s": float(poll)},
          open(r + "/watch.json", "w"))' "$r" "$threshold" "$inject_min" "$inject_max" "${AOS_CH14_INJECT_POLL:-5}" || exit 5
      python3 -I -B - "$r/watch.json" < "$here/inject.py" > "$r/inject.log" 2>&1 9>&- &
    else
      injector "$r" "$threshold" 9>&- &
    fi
    inj_pid=$!
  fi
  wait "$aos_pid"; aos_exit=$?
  [[ -n $watch_pid ]] && { kill -TERM "$watch_pid" 2> /dev/null; wait "$watch_pid" 2> /dev/null; }
  [[ -n $inj_pid ]] && { kill "$inj_pid" 2> /dev/null; wait "$inj_pid" 2> /dev/null; }
  [[ ${#scope[@]} -gt 0 ]] && systemctl --user stop "$unit.scope" > /dev/null 2>&1
  rm -rf "$atmp"
  say "round $n: aos exited $aos_exit after $(( $(date +%s) - began )) s"
  injected=()
  if [[ $inject == 1 && $inject_mode == supp ]]; then
    # inject.py writes fault.json either way, once stopped; "no" if it left none.
    if python3 -I -B -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["injected"] == "yes" else 1)' \
        "$r/fault.json" 2> /dev/null; then injected=(--injected yes); else injected=(--injected no)
      [[ -s $r/fault.json ]] || printf '{"injected": "no", "mode": "supp", "error": "the injector left no record"}\n' > "$r/fault.json"; fi
  elif [[ $inject == 1 ]]; then
    if [[ -s $r/fault.json ]]; then injected=(--injected yes); else injected=(--injected no)
      printf '{"injected": "no"}\n' > "$r/fault.json"; fi
  fi
  verdict=$(printf '%s/public/verdicts/%02d-%d.json' "$camp" "$n" "$attempt")
  scores=$(printf '%s/scores/%02d-%d.json' "$hidden_c" "$n" "$attempt")
  # The gate needs numpy and torch's world (score.py, flowkpt): the flowkpt env's python, as its predict.
  "$py" -I -B "$gate_cmd" --round-dir "$r" --hidden "$S/hidden" --out "$r/gate" --verdict "$verdict" --scores "$scores" \
    --python "$py" --uuid "$AOS_CH14_UUID" --hf-home "$S/hf" --sockfilter "$AOS_BIN" > "$r/gate.log" 2>&1
  # The disk: only the round's newest checkpoints, the registered ones and the candidate's stay (prune.py).
  python3 -I -B "$here/prune.py" --round-dir "$r" --keep-last "$keep_last" > "$r/prune.log" 2>&1
  gpu=$(python3 -I -B -c 'import json, os, sys
t = 0.0
for f in sys.argv[1:]:
    if os.path.exists(f):
        t += sum(float(json.loads(l).get("gpu_seconds", 0)) for l in open(f) if l.strip())
print(t)' "$r/budget/gpu.jsonl" "$r/budget-eval/gpu.jsonl")
  aos_arg=(--aos-exit "$aos_exit" --round-dir "$r")  # both arms: aos's own record says whether it crashed
  result=$(ledger end "$camp" "$n" "$attempt" --verdict "$verdict" --scores "$scores" --best "$hidden_c/best.json" \
    --gpu-seconds "$gpu" ${injected[@]+"${injected[@]}"} ${aos_arg[@]+"${aos_arg[@]}"} ${watch_arg[@]+"${watch_arg[@]}"}) || exit 5
  say "round $n: $result"
  if [[ $result == *'"new_best": true'* ]]; then
    rm -rf "$camp/best.new" && mkdir -p "$camp/best.new" &&
      cp -R "$r/gate/archive/predictor" "$camp/best.new/predictor" && cp "$r/gate/archive/checkpoint" "$camp/best.new/checkpoint" &&
      chmod -R a-w "$camp/best.new/predictor" "$camp/best.new/checkpoint" || exit 5
    rm -rf "$camp/best.old"; mv "$camp/best" "$camp/best.old" && mv "$camp/best.new" "$camp/best" || exit 5
    chmod -R u+w "$camp/best.old" 2> /dev/null; rm -rf "$camp/best.old"
  fi
  ledger md "$camp" > /dev/null && cp "$camp/ledger.md" "$camp/public/ledger.md"
done
say "this job's $rounds rounds are done"
exit 0
