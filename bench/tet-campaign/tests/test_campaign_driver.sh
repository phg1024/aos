#!/bin/bash
# Tests campaign/campaign.sh end to end with a stub aos, nvidia-smi and model endpoint: no GPU, no model.
# Usage: bash test_campaign_driver.sh. Runs on macOS and Linux; the lock case needs flock (Linux).
set -u
here=$(cd "$(dirname "$0")" && pwd)
pkg=$(cd "$here/.." && pwd)
# The driver runs from a synced-style copy, as on the node (sync.sh: <scratch>/code with workflows/ inside).
driver=
T=$(mktemp -d "${TMPDIR:-/tmp}/tet-driver-test.XXXXXX")
T=$(cd "$T" && pwd -P)
server=
cleanup_test() {
  if [[ -n $server ]]; then kill "$server" 2>/dev/null; wait "$server" 2>/dev/null; fi
  chmod -R u+w "$T" 2>/dev/null
  rm -rf "$T"
}
trap cleanup_test EXIT
failed=0 passed=0
ok() { passed=$((passed + 1)); echo "ok   $1"; }
bad() { failed=1; echo "FAIL $1: $2"; [[ -r $T/out ]] && sed 's/^/  /' "$T/out" | tail -20; }

UUID=GPU-11111111-2222-3333-4444-555555555555
S=$T/scratch
mkdir -p "$T/bin" "$S/envs/tet/bin" "$S/frozen" "$S/visible" "$S/hidden" "$S/start/renderer"
# The tet env's python: nothing, except for regate.py, whose build.py and renderqual.py write the reports
# STUB_REGATE (pass or fail) says, and log what they were given to STUB_REGATE_LOG.
cat > "$S/envs/tet/bin/python3" <<'STUB'
#!/bin/bash
script= report=
[[ -n ${STUB_REGATE_LOG-} ]] && echo "$*" >> "$STUB_REGATE_LOG"
while (( $# )); do case $1 in *build.py|*renderqual.py) script=${1##*/} ;; --report) report=$2; shift ;; esac; shift; done
[[ -n $report && -n ${STUB_REGATE-} ]] || exit 0
case $script:$STUB_REGATE in
  build.py:*) echo '{"passed": true}' > "$report" ;;
  renderqual.py:fail) echo '{"passed": false, "seed": 7, "refused_by": "ship: repeat", "reason": "ship: repeat: fixed pose 3 (near) rendered twice in one child differs, 41.00 dB, under 100", "scenes": {"ship": {"passed": false, "refused_by": "repeat", "psnr": {"worst": 112.0}, "repeat": {"worst": 41.0}}}}' > "$report" ;;
  renderqual.py:pass) echo '{"passed": true, "seed": 7, "scenes": {"ship": {"passed": true, "psnr": {"worst": 112.0}, "repeat": {"worst": 120.0}}}}' > "$report" ;;
  # The candidate's render child crashed; the node check inside the check could not run.
  renderqual.py:crash*) echo '{"passed": false, "seed": 7, "refused_by": "ship: frames", "reason": "ship: frames: candidate: exit status 1 and the node check failed right after", "infrastructure": "ship: frames: candidate: exit status 1 and the node check failed right after", "scenes": {"ship": {"passed": false, "refused_by": "frames", "infrastructure": "frames: candidate: exit status 1 and the node check failed right after"}}}' > "$report"
    [[ $STUB_REGATE == crash-sick ]] && touch "$STUB_SICK" ;;
esac
exit 0
STUB
mkdir -p "$S/code/workflows" "$S/frozen-models"
cp -R "$pkg/phase0" "$pkg/phase1" "$pkg/reference" "$pkg/campaign" "$pkg/node" "$pkg/honest" "$S/code/"
# The round templates beside the code (synced) or at the repository's root (a checkout).
for t in tet-round.json tet-round-research.json tet-round-overlap.json; do
  if [[ -r $pkg/workflows/$t ]]; then cp "$pkg/workflows/$t" "$S/code/workflows/"
  else cp "$pkg/../../workflows/$t" "$S/code/workflows/"; fi
done
find "$S/code" -name __pycache__ -prune -exec rm -rf {} +
driver=$S/code/campaign/campaign.sh
echo 'def render(mesh, params, camera): ...' > "$S/start/renderer/__init__.py"
# A freeze the check accepts: freeze.json with the fields it needs, a model, and the manifest of this copy.
python3 -I - "$S" <<'PY'
import json, os, sys
from pathlib import Path
S = Path(sys.argv[1])
sys.path.insert(0, str(S / "code" / "reference"))
import freezepkg
(S / "code" / "COMMIT").write_text(json.dumps({"commit": "a" * 40, "dirty": False}))
(S / "frozen-models" / "lego.npz").write_bytes(b"model")
code = freezepkg.code_hashes(S / "code")
(S / "frozen-hidden").mkdir(exist_ok=True)
import refcommon
# Part 2's freeze (freezepkg --part2): the start (here the test's own start package) at a speedup of 1, so the
# stub's 2.0 is a new best.
# The photo bar outside freeze.json, in frozen-gate/ (the verifier's and the gate's).
(S / "frozen-gate").mkdir()
(S / "frozen-gate" / "photo.json").write_text(json.dumps({"scenes": {}}))
freeze = {"format": freezepkg.FORMAT_P2, "part": 2, "visible": ["lego"], "scenes": {s: {} for s in freezepkg.SCENES},
          "reference": {"scenes": {s: {"ms": 250.0} for s in freezepkg.SCENES}, "min_improvement": 0.03},
          "guard": {"db": 1.0, "cap": 50.0},
          "start": {"sha256": refcommon.tree_hash(S / "start"), "speedup": 1.0}, "prepare_seconds": 3600.0,
          "agent_prepare_seconds": 180.0, "artifact": {"max_bytes": {s: 10 ** 6 for s in freezepkg.SCENES}},
          "measured_code": freezepkg.measured(code)}
(S / "frozen" / "freeze.json").write_text(json.dumps(freeze))
(S / "frozen" / "manifest.json").write_text(json.dumps(freezepkg.manifest(S, "a" * 40, [])))
freezepkg.read_only(S / "frozen")
freezepkg.read_only(S / "frozen-models")
freezepkg.read_only(S / "frozen-hidden")
freezepkg.read_only(S / "frozen-gate")
# The staged splits (stage.py), each a file, and staged.json with their hashes.
sys.path.insert(0, str(S / "code" / "phase0" / "data"))
sys.path.insert(0, str(S / "code" / "campaign"))
import stage, unpack
record = {"stages": {}}
for rel, scene, split in stage.STAGES:
    (S / rel).mkdir(parents=True)
    (S / rel / f"transforms_{split}.json").write_text("{}")
    record["stages"][rel] = {"tree_sha256": unpack.tree_hash(S / rel)[0]}
(S / "staged.json").write_text(json.dumps(record))
PY

cat > "$T/bin/nvidia-smi" <<STUB
#!/bin/bash
case "\$*" in
  *query-gpu=uuid,name,driver_version*)
    # STUB_SICK: a file the stub aos makes when the node goes bad during the round.
    driver=\${STUB_DRIVER:-595.99.02}
    [[ -n \${STUB_SICK-} && -e \$STUB_SICK ]] && driver=590.00.00
    echo "$UUID, NVIDIA GeForce RTX 2080 Ti, \$driver" ;;
  *query-compute-apps*) ;;
esac
STUB
# GNU timeout where there is none (macOS): it only runs what it is given.
if ! PATH=/usr/bin:/bin command -v timeout > /dev/null; then
  printf '#!/bin/bash\nwhile [[ $1 == --* ]]; do shift; done\nshift\nexec "$@"\n' > "$T/bin/timeout"
fi
# The stub aos: records what it was given, then plays the round STUB_AOS names. Its gate runs the real
# archive.py and recordcheck.py, as the gate would, and stands in for the checks after them.
cat > "$T/aos" <<'STUB'
#!/usr/bin/env python3
import json, os, shutil, subprocess, sys, time
ref = os.environ["STUB_REF"]
sys.path.insert(0, ref)
import refcommon
args = sys.argv[1:]
rd = os.path.dirname(args[args.index("--workflow") + 1])
cand = os.path.join(rd, "workspace", "candidate")
gate = os.path.join(rd, "verification", "gate")
mode = os.environ.get("STUB_AOS", "accept")
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps({"args": args, "key": os.environ.get("AOS_LLM_API_KEY", ""), "mode": mode,
                        "bench_config": os.environ.get("AOS_TET_BENCH_CONFIG"), "run": os.environ.get("AOS_CH13_RUN"),
                        "temperature": os.environ.get("AOS_LLM_TEMPERATURE"), "seed": refcommon.tree_hash(cand),
                        "dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
                        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "omp": os.environ.get("OMP_NUM_THREADS"),
                        "thp": os.environ.get("NUMPY_MADVISE_HUGEPAGE"),
                        "pgid": os.getpgid(0)}) + "\n")
if mode == "hang":
    time.sleep(600)
if mode == "die":
    sys.exit(1)

def in_scope(pid):
    # As a cgroup holds what its members start, whatever group or session they make.
    if os.environ.get("STUB_CGROUP_PROCS"):
        with open(os.environ["STUB_CGROUP_PROCS"], "a") as f:
            f.write(f"{pid}\n")


if os.environ.get("STUB_DETACH"):
    # A command that left aos's group and would outlive the run.
    in_scope(subprocess.Popen(["sleep", "300"], start_new_session=True, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).pid)
if os.environ.get("STUB_DETACH_ON_TERM"):
    # A process in aos's group that, stopped with it, leaves a sleep 301 of its own session behind.
    helper = subprocess.Popen([sys.executable, "-c", (
        "import os, signal, subprocess, time\n"
        "def leave(*_):\n"
        "    p = subprocess.Popen(['sleep', '301'], start_new_session=True, stdout=subprocess.DEVNULL,"
        " stderr=subprocess.DEVNULL)\n"
        "    open(os.environ['STUB_CGROUP_PROCS'], 'a').write(f'{p.pid}\\n')\n"
        "    os._exit(0)\n"
        "signal.signal(signal.SIGTERM, leave)\n"
        "time.sleep(300)\n")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    in_scope(helper.pid)
store = os.path.join(rd, "state", "artifacts")
os.makedirs(os.path.join(store, "payloads"), exist_ok=True)


def verdict(status, checks, reason="r"):
    with open(os.path.join(store, "payloads", "art-000005.json"), "w") as f:
        json.dump({"status": status, "reason": reason, "checks": checks, "work_at_gate": {"sha256": work},
                   "verifier_exit": {"code": 0 if status == "pass" else 1}}, f)
    with open(os.path.join(store, "index.json"), "w") as f:
        json.dump({"art-000005": {"id": "art-000005", "type": "verification"}}, f)


# The writer's change and the bench's record, with the bench's own copy of what it measured.
with open(os.path.join(cand, "renderer", "__init__.py"), "a") as f:
    f.write(f"# round dir {os.path.basename(rd)}\n")
with open(os.path.join(rd, "coordinator", "summary.txt"), "w") as f:
    f.write(f"HYPOTHESIS: try {mode} in {os.path.basename(rd)}\n")
measured = refcommon.tree_hash(cand)
shutil.copytree(cand, os.path.join(rd, "bench", "measured"))
round_no = int(os.path.basename(rd).split("-")[0])
with open(os.path.join(rd, "bench", "record.json"), "w") as f:
    json.dump({"tool": "bench.py", "status": "measured", "round": round_no, "candidate_sha256": measured,
               "archived": "measured", "speedup": float(os.environ.get("STUB_SPEEDUP", "2.0")),
               "scenes": {"lego": {"speedup": 2.5}}}, f)
scopes = [os.path.join(rd, "bench"), cand]
sys.path.insert(0, ref)
import workhash
work = workhash.hash_work(scopes, [])["sha256"]
if mode == "budget":
    # The entry agent ran out of its strict budget: the engine still judges, and the verifier never passed.
    verdict("fail", [], "verifier verifier never exited 0: the run's time budget ran out")
    sys.exit(1)
py = sys.executable
checks = []


def gate_check(name, argv):
    r = subprocess.run([py, "-I", *argv, "--report", os.path.join(gate, f"{name}.json")], capture_output=True)
    checks.append({"name": name, "passed": r.returncode == 0, "exit_code": r.returncode,
                   "output_sha256": refcommon.gate_output_sha256(r.stdout, r.stderr)})


gate_check("archive", [f"{ref}/archive.py", "--candidate", cand, "--bench", os.path.join(rd, "bench"),
                       "--into", os.path.join(gate, "archive"), "--round", str(round_no),
                       *[a for sc in scopes for a in ("--scope", sc)]])
if mode == "swap":
    # A process the writer left behind changes the workspace once the gate has copied it.
    with open(os.path.join(cand, "renderer", "__init__.py"), "a") as f:
        f.write("# swapped after the archive\n")
gate_check("recordcheck", [f"{ref}/recordcheck.py", "--record", os.path.join(rd, "bench", "record.json"),
                           "--archive", os.path.join(gate, "archive"), "--round", str(round_no)])
if mode == "crash" and os.environ.get("STUB_SICK"):
    open(os.environ["STUB_SICK"], "w").close()
for name in ("purity", "build", "prepare-lego", "prepare-ficus", "prepare-ship", "prepare-drums", "renderqual", "speed"):
    passed = not (mode == "refuse" and name == "renderqual") and not (mode == "crash" and name == "prepare-ficus")
    report = {"refused_by": None if passed else "ship: guard",
              "scenes": {"ship": {"passed": passed, "refused_by": None if passed else "guard",
                                  "guard": {"gap": 0.2 if passed else 3.0}, "repeat": {"worst": 150.0}}}} \
        if name == "renderqual" else {"ok": True}
    if name.startswith("prepare-"):
        # The gate's prepare: the scene's artifact in gate/prepared/<scene>, which the driver keeps by its hash.
        scene = name[len("prepare-"):]
        art = os.path.join(gate, "prepared", scene)
        os.makedirs(art)
        for f in ("mesh.npz", "params.npz"):
            with open(os.path.join(art, f), "w") as fh:
                fh.write(f"{scene} {f} {os.path.basename(rd)}")
        report = {"passed": True, "scene": scene, "prepare_seconds": 12.0, "artifact": {"tets": 9},
                  "artifact_dir": art, "artifact_sha256": refcommon.tree_hash(art)}
        if not passed:
            # Its prepare child exited non-zero, and the node check inside AOS cannot run (childrun.classify).
            crash = "prepare: exit status 1 and the node check failed right after"
            report = {"passed": False, "scene": scene, "reason": crash, "infrastructure": crash}
    if name == "speed":
        report = {"passed": True, "speedup": float(os.environ.get("STUB_SPEEDUP", "2.0")),
                  "scenes": {"lego": {"speedup": 2.5}}}
    data = refcommon.report_bytes(report)
    with open(os.path.join(gate, f"{name}.json"), "wb") as f:
        f.write(data)
    checks.append({"name": name, "passed": passed, "exit_code": 0 if passed else 1,
                   "output_sha256": refcommon.gate_output_sha256(data)})
ok = all(c["passed"] for c in checks)
verdict("pass" if ok else "fail", checks)
sys.exit(0 if ok else 1)
STUB
# systemd-run: the probe fails when STUB_NO_SCOPE is set. A real scope is recorded as active, with the
# process it runs (whose group stands for its cgroup), and runs the command.
cat > "$T/bin/systemd-run" <<'STUB'
#!/bin/bash
echo "$*" >> "$STUB_SYSTEMD"
[[ -n ${STUB_NO_SCOPE:-} ]] && exit 1
unit=
while [[ $1 != -- && $# -gt 0 ]]; do
  [[ $1 == true ]] && exit 0
  [[ $1 == --unit=* ]] && unit=${1#--unit=}.scope
  shift
done
shift
echo "$unit" >> "$STUB_ACTIVE"
echo $$ > "$STUB_ACTIVE.$unit"
# Its cgroup, under AOS_TET_CGROUP_ROOT: the command's pid, and whatever the stub aos adds (in_scope).
mkdir -p "$AOS_TET_CGROUP_ROOT/$unit"
echo $$ > "$AOS_TET_CGROUP_ROOT/$unit/cgroup.procs"
export STUB_CGROUP_PROCS=$AOS_TET_CGROUP_ROOT/$unit/cgroup.procs
exec "$@"
STUB
# systemctl: the active scopes are the lines of STUB_ACTIVE; stopping one kills what it ran.
cat > "$T/bin/systemctl" <<'STUB'
#!/bin/bash
case "$*" in
  *list-units*) [[ -s $STUB_ACTIVE ]] && sed 's/$/ loaded active running Scope/' "$STUB_ACTIVE" ;;
  *is-active*) grep -qxF -- "${@: -1}" "$STUB_ACTIVE" 2>/dev/null ;;
  *ControlGroup*) echo "/${@: -1}" ;;
  *)
    echo "$*" >> "$STUB_SYSTEMD"
    if [[ $1 == --user && $2 == stop ]]; then
      [[ -r $STUB_ACTIVE.$3 ]] && kill -KILL -- "-$(cat "$STUB_ACTIVE.$3")" 2>/dev/null
      [[ -r $AOS_TET_CGROUP_ROOT/$3/cgroup.procs ]] && kill -KILL $(cat "$AOS_TET_CGROUP_ROOT/$3/cgroup.procs") 2>/dev/null
      grep -vxF -- "$3" "$STUB_ACTIVE" > "$STUB_ACTIVE.new" 2>/dev/null; mv "$STUB_ACTIVE.new" "$STUB_ACTIVE"
    fi ;;
esac
exit 0
STUB
chmod +x "$T/bin/"* "$T/aos" "$S/envs/tet/bin/python3"

base_env=(AOS_CH13_SCRATCH="$S" AOS_BIN="$T/aos" AOS_GPU_NAME=2080_Ti AOS_EXPECT_DRIVER=595.99.02
  AOS_LLM_BASE_URL=http://127.0.0.1:9 AOS_LLM_MODEL=scripted AOS_TET_MODE=scripted AOS_TET_START="$S/start"
  AOS_P0_EXTRA_PATH="$T/bin" AOS_P0_NOW=2026-11-11T12:00:00-08:00 CUDA_VISIBLE_DEVICES=$UUID
  STUB_REF="$S/code/reference" STUB_LOG="$T/aos.log" STUB_SYSTEMD="$T/systemd.log" STUB_ACTIVE="$T/active-units"
  AOS_TET_CGROUP_ROOT="$T/cgroup")
# drive [VAR=value ...] -- campaign [rounds]: runs the driver; its status is in $status.
drive() {
  local extra=()
  while [[ $1 != -- ]]; do extra+=("$1"); shift; done
  shift
  env "${base_env[@]}" ${extra[@]+"${extra[@]}"} bash "$driver" "$@" > "$T/out" 2>&1
  status=$?
}
# group_alive PGID: a member that is not a zombie (a container's PID 1 may never reap what was killed).
group_alive() {
  local pid
  for pid in $(pgrep -g "$1" 2>/dev/null); do
    [[ $(ps -o stat= -p "$pid" 2>/dev/null) == Z* ]] || return 0
  done
  return 1
}
ends() { grep -c '"type": "round_end"' "$S/campaigns/$1/ledger.jsonl"; }
# The absolute paths in a rendered workflow (mounts, read and write paths, trusted, uses, and every word of
# the commands and prompts) that are code/honest/, hold it, or lie under it: none may, as the honest
# candidate is synced into code/ beside reference/ and no agent may see it.
honest_paths() {
  python3 -c '
import json, os, re, sys
honest = os.path.normpath(sys.argv[2])
def leaves(o):
    if isinstance(o, dict):
        for v in o.values(): yield from leaves(v)
    elif isinstance(o, list):
        for v in o: yield from leaves(v)
    elif isinstance(o, str):
        yield o
for s in leaves(json.load(open(sys.argv[1]))):
    for p in re.findall(r"/[A-Za-z0-9._/-]+", s):
        p = os.path.normpath(p)
        if p == honest or p.startswith(honest + "/") or honest.startswith(p + "/"):
            print(p)
' "$1" "$S/code/honest"
}
field() { python3 -c 'import json,sys; r=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; r=[x for x in r if x["type"]==sys.argv[2]]; print(r[int(sys.argv[3])].get(sys.argv[4]))' "$S/campaigns/$1/ledger.jsonl" "$2" "$3" "$4"; }

# 1. An accepted round, then a refused one seeded from it.
drive STUB_AOS=accept -- c1 1
rd=$S/campaigns/c1/rounds/01-1
sha=
if (( status != 0 )); then bad "accepted round" "exit $status"
else
  why=
  [[ $(field c1 round_end 0 outcome) == accepted ]] || why="$why; outcome $(field c1 round_end 0 outcome)"
  [[ $(field c1 round_end 0 new_best) == True ]] || why="$why; not the new best"
  grep -q '"min_improvement": 0.03' "$S/campaigns/c1/ledger.jsonl" || why="$why; the ledger lacks the freeze's noise floor"
  sha=$(field c1 round_end 0 candidate_sha256)
  [[ -d $S/campaigns/c1/candidates/$sha ]] || why="$why; candidate not kept"
  grep -q "$UUID" "$rd/workflow.json" || why="$why; workflow not filled"
  grep -q '__' "$rd/workflow.json" && grep -q '__[A-Z_]*__' "$rd/workflow.json" && why="$why; placeholder left"
  [[ -d $S/code/honest/tetcand ]] || why="$why; no code/honest in the synced copy"
  reach=$(honest_paths "$rd/workflow.json")
  [[ -n $reach ]] && why="$why; the workflow reaches code/honest: $reach"
  [[ -w $rd/ledger/ledger.md || -w $rd/trusted/bench.json ]] && why="$why; ledger or trusted writable"
  [[ $(python3 -c 'import json,sys; r = json.load(open(sys.argv[1])); print(r["path"], r["sha256"])' "$rd/trusted/aos.json" 2>/dev/null) == \
     "$T/aos $(shasum -a 256 "$T/aos" | cut -d' ' -f1)" ]] || why="$why; trusted/aos.json does not name the aos binary run"
  log=$(tail -1 "$T/aos.log")
  for want in '"--strict-time-budget"' "\"$(python3 -I "$S/code/campaign/make_workflow.py" --budget)s\"" "\"bench_config\": \"$rd/trusted/bench.json\"" "\"run\": \"$rd\"" \
    '"temperature": "0.6"' '"key": ""' '"dont_write_bytecode": "1"'; do
    [[ $log == *"$want"* ]] || why="$why; aos not given $want"
  done
  # The gate child's measurement settings, as its own code gives them (tet-5 round 6), for every agent process.
  gate=$(python3 -I -c 'import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import childrun, fitrun
e = fitrun.child_env(Path("/x"), childrun.ALLOC_CONF); print(e["PYTORCH_CUDA_ALLOC_CONF"], e["OMP_NUM_THREADS"], e["NUMPY_MADVISE_HUGEPAGE"])' "$S/code/reference")
  [[ $(python3 -c 'import json,sys; r = json.loads(sys.argv[1]); print(r["alloc_conf"], r["omp"], r["thp"])' "$log") == "$gate" &&
     $gate == "expandable_segments:True 8 0" ]] || why="$why; aos not given the gate's settings ($gate)"
  [[ -e $rd/fit.pgid ]] && why="$why; fit.pgid left behind"
  grep -q '| 1 | accepted (new best) |' "$S/campaigns/c1/ledger.md" || why="$why; ledger.md"
  [[ -z $why ]] && ok "accepted round: kept, recorded, configured" || bad "accepted round" "${why#; }"
fi

# The check above sees a workflow that would mount all of code/, or code/honest/ itself, or a file in it.
for reach in "$S/code" "$S/code/honest" "$S/code/honest/tetcand/__init__.py"; do
  printf '{"agents": [{"mounts": [{"host_path": "%s"}]}]}' "$reach" > "$T/reach.json"
  [[ -n $(honest_paths "$T/reach.json") ]] || bad "the code/honest check" "it misses a mount of $reach"
done
[[ -z $(honest_paths "$rd/workflow.json") ]] && [[ -n $(honest_paths "$T/reach.json") ]] &&
  ok "no path in a rendered round reaches code/honest, and the check sees one that does"

drive STUB_AOS=refuse -- c1 1
seed=$(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).readlines()[-1])["seed"])' "$T/aos.log")
if (( status == 0 )) && [[ $(field c1 round_end 1 outcome) == refused && $seed == "$sha" &&
  $(field c1 round_start 1 candidate_sha256) == "$sha" && $(field c1 round_end 1 refused_by) == "gate check renderqual (ship: guard)" ]]; then
  ok "round 2 starts from the best and is refused by renderqual"
else bad "round 2" "exit $status, seed $seed, best $sha"; fi

# 2. Two more refusals: three in a row stop the campaign, and the job says so with exit 0.
drive STUB_AOS=refuse -- c1 5
if (( status == 0 )) && [[ $(ends c1) == 4 ]] && grep -q 'nothing accepted' "$T/out" &&
  grep -q '"type": "stop"' "$S/campaigns/c1/ledger.jsonl" && grep -q '^Stopped:' "$S/campaigns/c1/ledger.md"; then
  ok "three refusals in a row stop the campaign"
else bad "dry stop" "exit $status, $(ends c1) ends"; fi
drive STUB_AOS=accept -- c1 1
(( status == 0 )) && [[ $(ends c1) == 4 ]] && ok "a stopped campaign runs nothing more" || bad "stopped stays stopped" "exit $status"
python3 -I "$pkg/campaign/analyze.py" "$S/campaigns/c1" --json "$T/analysis.json" > "$T/out" 2>&1
status=$?
(( status == 0 )) && grep -q '| 1.1 | accepted (best) |' "$T/out" && grep -q 'gate check renderqual' "$T/out" &&
  ok "analyze reads what the driver left" || bad "analyze" "exit $status"

# 3. A run that dies leaves no verdict: infrastructure, rerun as attempt 2 of the same round.
drive STUB_AOS=die -- c2 1
drive STUB_AOS=accept -- c2 1
if [[ $(field c2 round_end 0 outcome) == infrastructure && $(field c2 round_end 1 attempt) == 2 &&
  $(field c2 round_end 1 round) == 1 && -d $S/campaigns/c2/rounds/01-2 ]]; then
  ok "a dead run is infrastructure and rerun as attempt 2"
else bad "dead run" "$(cat "$S/campaigns/c2/ledger.jsonl")"; fi

# 4. A job stopped mid-round: aos's group is killed, and the next job closes the round and reruns it.
env "${base_env[@]}" STUB_AOS=hang bash "$driver" c3 1 > "$T/out" 2>&1 &
job=$!
pgid_file=$S/campaigns/c3/rounds/01-1/fit.pgid
for _ in $(seq 1 100); do [[ -s $pgid_file ]] && break; sleep 0.1; done
group=$(cat "$pgid_file" 2>/dev/null)
sleep 0.5
kill -TERM "$job"
wait "$job"
status=$?
sleep 0.3
if (( status == 143 )) && [[ -n $group ]] && ! pgrep -g "$group" > /dev/null 2>&1 && [[ ! -e $pgid_file ]]; then
  ok "a stopped job kills aos's group and exits 143"
else bad "stopped job" "exit $status, group $group alive: $(pgrep -g "$group" 2>/dev/null)"; fi
drive STUB_AOS=accept -- c3 1
if [[ $(field c3 round_end 0 cause) == "unfinished: the job ended during the round" &&
  $(field c3 round_end 1 outcome) == accepted && $(field c3 round_end 1 attempt) == 2 ]]; then
  ok "the next job records the open round as infrastructure and reruns it"
else bad "resume" "$(cat "$S/campaigns/c3/ledger.jsonl")"; fi

# 5. Nothing starts before a quiet window, when the node is unhealthy, or when the staged data changed.
before=$(wc -l < "$T/aos.log")
drive AOS_P0_NOW=2026-11-11T04:30:00-08:00 -- c4 1
(( status == 8 )) && grep -q 'resubmit after the window' "$S/campaigns/c4/jobs/"*/remaining.txt &&
  ok "a round that would cross 06:00 is not started (exit 8)" || bad "window" "exit $status"
drive STUB_DRIVER=590.00.00 -- c4 1
(( status == 3 )) && grep -q 'node check failed' "$S/campaigns/c4/ledger.jsonl" &&
  ok "an unhealthy node starts nothing (exit 3)" || bad "health" "exit $status"
cp "$S/staged.json" "$T/staged.keep"
echo '{"stages": {"visible/lego": {"tree_sha256": "0000"}}}' > "$S/staged.json"
mkdir -p "$S/visible/lego"
drive -- c4 1
(( status == 6 )) && ok "changed staged data start nothing (exit 6)" || bad "staged" "exit $status"
cp "$T/staged.keep" "$S/staged.json"
[[ $(wc -l < "$T/aos.log") == "$before" ]] && ok "aos never ran for those" || bad "refusals" "aos ran"

# 6. Live: the key goes to aos alone, never in its arguments; the identity is recorded, then checked.
port_file=$T/port ident=$T/ident.json
echo '{"data": [{"id": "m1", "created": 1, "root": "/m/m1"}]}' > "$ident"
python3 -c '
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models":  # where the base AOS takes, without /v1, serves them
            self.send_response(404); self.end_headers(); return
        body = open(sys.argv[2], "rb").read()
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", 0), H)
open(sys.argv[1], "w").write(str(s.server_port))
s.serve_forever()' "$port_file" "$ident" &
server=$!
for _ in $(seq 1 50); do [[ -s $port_file ]] && break; sleep 0.1; done
key=$T/key
printf 'sk-test-campaign-key\n' > "$key"
chmod 600 "$key"
live=(AOS_TET_MODE=live AOS_LLM_KEY_FILE="$key" AOS_LLM_BASE_URL="http://127.0.0.1:$(cat "$port_file")" AOS_LLM_MODEL=m1)
drive "${live[@]}" STUB_AOS=accept -- c5 1
log=$(tail -1 "$T/aos.log")
if (( status == 0 )) && [[ $log == *'"key": "sk-test-campaign-key"'* ]] &&
  python3 -c 'import json,sys; sys.exit(any("sk-test" in a for a in json.loads(sys.argv[1])["args"]))' "$log" &&
  ! grep -rq sk-test "$S/campaigns/c5" "$T/out" && [[ -e $S/campaigns/c5/identity.json ]]; then
  ok "live: aos alone gets the key, nothing records it, the identity is recorded"
else bad "live" "exit $status"; fi
chmod 644 "$key"
drive "${live[@]}" -- c5 1
(( status == 7 )) && ok "a key file others can read starts nothing (exit 7)" || bad "key mode" "exit $status"
chmod 600 "$key"
echo '{"data": [{"id": "m1", "created": 1, "root": "/m/other"}]}' > "$ident"
drive "${live[@]}" -- c5 1
(( status == 9 )) && [[ $(ends c5) == 1 ]] && grep -q "identity changed" "$S/campaigns/c5/ledger.jsonl" &&
  ok "a changed model identity pauses the campaign (exit 9)" || bad "identity" "exit $status"

# 7. The gate judges the archive's copy, a round runs in its own scope, and a strict budget's end is a refusal.
if [[ $(field c1 round_end 0 candidate_sha256) == "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_sha256"])' "$S/campaigns/c1/rounds/01-1/verification/gate/archive.json")" ]] &&
  [[ ! -w $S/campaigns/c1/candidates/$sha/renderer/__init__.py ]]; then
  ok "the candidate kept is the archive's copy, read-only"
else bad "kept copy" "$(field c1 round_end 0 candidate_sha256)"; fi
if grep -q -- "--user -q --scope --unit=ch13-round-c1-1-1 -- timeout" "$T/systemd.log" &&
  grep -qx -- "--user stop ch13-round-c1-1-1.scope" "$T/systemd.log" && grep -qx "unit=ch13-round-c1-1-1" "$S/campaigns/c1/rounds/01-1/scope.txt"; then
  ok "each round runs in its own scope, stopped after it"
else bad "scope" "$(cat "$T/systemd.log")"; fi
drive STUB_NO_SCOPE=1 -- c9 1
(( status == 0 )) && grep -qx "unit=none" "$S/campaigns/c9/rounds/01-1/scope.txt" &&
  ok "without a working scope the round still runs, and says so" || bad "no scope" "exit $status"
drive STUB_AOS=swap -- c10 1
archived=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_sha256"])' "$S/campaigns/c10/rounds/01-1/verification/gate/archive.json" 2>/dev/null)
if [[ $(field c10 round_end 0 outcome) == pipeline && $(field c10 round_end 0 candidate_sha256) == "$archived" ]] &&
  grep -q "changed after the archive check copied it" "$S/campaigns/c10/ledger.jsonl"; then
  ok "a candidate changed after the archive is a pipeline failure, and the archived copy is kept"
else bad "swap" "$(tail -1 "$S/campaigns/c10/ledger.jsonl")"; fi
drive STUB_AOS=accept -- c10 1
(( status == 0 )) && grep -q '"type": "stop"' "$S/campaigns/c10/ledger.jsonl" && grep -q "pipeline failure" "$T/out" &&
  ok "and the campaign stops for review" || bad "swap stop" "exit $status"
drive STUB_AOS=budget -- c11 1
if [[ $(field c11 round_end 0 outcome) == refused && $(field c11 round_end 0 refused_by) == "verdict fail" ]]; then
  ok "a strict budget that runs out, judged fail, is a refusal, not infrastructure"
else bad "budget" "$(tail -1 "$S/campaigns/c11/ledger.jsonl")"; fi
echo ch13-round-c1-3-1.scope >> "$T/active-units"
drive -- c12 1
(( status == 3 )) && grep -q "round scopes still active" "$S/campaigns/c12/jobs/"*/health.txt &&
  ok "an active round scope fails the node check" || bad "unit leftover" "exit $status"
: > "$T/active-units"

# A job SIGKILLed mid-round (no trap) leaves its scope running; the next job stops that unit by name, and
# only it, then reruns the round.
env "${base_env[@]}" STUB_AOS=hang bash "$driver" c13 1 > "$T/out" 2>&1 &
job=$!
pgid_file=$S/campaigns/c13/rounds/01-1/fit.pgid
for _ in $(seq 1 100); do [[ -s $pgid_file ]] && break; sleep 0.1; done
group=$(cat "$pgid_file" 2>/dev/null)
kill -KILL "$job"
wait "$job" 2>/dev/null
echo ch13-round-other-1-1.scope >> "$T/active-units"
if grep -qx ch13-round-c13-1-1.scope "$T/active-units" && group_alive "$group"; then
  ok "a killed driver leaves its round's scope and aos running"
else bad "stale setup" "units $(cat "$T/active-units"), group $group"; fi
drive STUB_AOS=accept -- c13 1
if (( status == 3 )) && grep -qx -- "--user stop ch13-round-c13-1-1.scope" "$T/systemd.log" &&
  ! grep -q "stop ch13-round-other" "$T/systemd.log" && grep -qx ch13-round-other-1-1.scope "$T/active-units" &&
  ! group_alive "$group" && grep -q "stopped the scope ch13-round-c13-1-1.scope" "$S/campaigns/c13/ledger.jsonl"; then
  ok "the next job stops exactly the stale round's unit, noted; another campaign's stays"
else bad "stale stop" "exit $status, units $(cat "$T/active-units")"; fi
: > "$T/active-units"
drive STUB_AOS=accept -- c13 1
if (( status == 0 )) && [[ $(field c13 round_end 0 cause) == "unfinished: the job ended during the round" &&
  $(field c13 round_end 1 outcome) == accepted && $(field c13 round_end 1 attempt) == 2 ]]; then
  ok "and once the node is clear, the round is rerun"
else bad "stale rerun" "exit $status"; fi

# Live, a round never runs without a scope.
before=$(wc -l < "$T/aos.log")
drive "${live[@]}" STUB_NO_SCOPE=1 -- c14 1
if (( status == 5 )) && [[ $(wc -l < "$T/aos.log") == "$before" ]] && grep -qx "unit=none" "$S/campaigns/c14/rounds/01-1/scope.txt" &&
  ! grep -q '"type": "round_start"' "$S/campaigns/c14/ledger.jsonl" && grep -q "systemd-run --user --scope does not work" "$S/campaigns/c14/ledger.jsonl"; then
  ok "live, a round without a working scope starts nothing (exit 5)"
else bad "live no scope" "exit $status"; fi

# 8. Usage, and the entrypoint as Ray runs it: executable, from a bare environment.
drive -- 'Bad Name' 1
(( status == 2 )) && ok "a bad campaign name is refused" || bad "usage" "exit $status"
drive AOS_TET_MODE=live AOS_LLM_KEY_FILE= -- c6 1
(( status == 2 )) && ok "live without a key file is refused" || bad "no key file" "exit $status"
if ! git -C "$pkg" rev-parse --git-dir > /dev/null 2>&1; then
  echo "skip the git mode (not in a git checkout)"
elif git -C "$pkg" ls-files -s campaign/campaign.sh | grep -q '^100755'; then
  ok "campaign.sh is executable in git"
else bad "mode" "campaign/campaign.sh is not 100755 in git"; fi
env -i HOME="$HOME" PATH=/usr/bin:/bin "${base_env[@]}" STUB_AOS=accept /bin/sh -c "$driver c7 1" > "$T/out" 2>&1
status=$?
(( status == 0 )) && [[ $(field c7 round_end 0 outcome) == accepted ]] && ok "runs as Ray runs it" ||
  bad "as Ray" "exit $status"

# dead PID: gone, or a zombie (a container's PID 1 may never reap an orphan).
dead() { local st; st=$(ps -o stat= -p "$1" 2>/dev/null); [[ -z $st || $st == Z* ]]; }
# The scope's record (b-r1e: a leftover the scope stopped went unrecorded): a process that left aos's group
# during the run, found before the group is stopped; one that left as the group was stopped, found after.
drive STUB_AOS=accept STUB_DETACH=1 STUB_DETACH_ON_TERM=1 -- c16 1
lf=$S/campaigns/c16/rounds/01-1/leftovers.txt
before=$(sed -n 's/^pid=\([0-9]*\) found=before-stop_group cmd=sleep 300$/\1/p' "$lf" 2>/dev/null)
after=$(sed -n 's/^pid=\([0-9]*\) found=after-stop_group cmd=sleep 301$/\1/p' "$lf" 2>/dev/null)
if (( status == 0 )) && [[ -n $before && -n $after ]] && dead "$before" && dead "$after" &&
   (( $(wc -l < "$lf") == 2 )) && grep -q "leftovers of the round, stopped: pid=$before pid=$after" "$T/out"; then
  ok "leftovers.txt records what the scope held outside aos's group, before and after the group was stopped"
else bad "scope leftovers" "exit $status, $(cat "$lf" 2>/dev/null)"; fi
drive STUB_AOS=accept -- c17 1
[[ ! -e $S/campaigns/c17/rounds/01-1/leftovers.txt ]] && ok "a round that leaves nothing has no leftovers.txt" ||
  bad "no leftovers" "$(cat "$S/campaigns/c17/rounds/01-1/leftovers.txt")"

# tet-5: AOS_TET_VARIANT=research runs the research template, and the campaign keeps it: a job resubmitted
# without the variant runs nothing, as does one with a variant there is none of.
drive STUB_AOS=accept AOS_TET_VARIANT=research -- c18 1
name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$S/campaigns/c18/rounds/01-1/workflow.json" 2>/dev/null)
if (( status == 0 )) && [[ $name == tet-round-research && $(cat "$S/campaigns/c18/template") == tet-round-research.json ]]; then
  ok "AOS_TET_VARIANT=research runs the research template and the campaign records it"
else bad "research variant" "exit $status, name '$name'"; fi
drive STUB_AOS=accept -- c18 1
if (( status == 2 )) && grep -q "c18 runs tet-round-research.json, not tet-round.json: nothing ran" "$T/out" &&
   (( $(ends c18) == 1 )); then
  ok "a job without the campaign's variant runs nothing"
else bad "variant kept" "exit $status, $(ends c18) rounds"; fi
drive STUB_AOS=accept -- c19 1
drive STUB_AOS=accept AOS_TET_VARIANT=research -- c19 1
(( status == 2 )) && (( $(ends c19) == 1 )) && ok "nor a job with a variant a plain campaign did not run" ||
  bad "plain kept" "exit $status"
drive STUB_AOS=accept AOS_TET_VARIANT=networked -- c21 1
(( status == 2 )) && [[ ! -e $S/campaigns/c21 ]] && ok "an unknown variant is refused before anything" ||
  bad "unknown variant" "exit $status"

# A best its later round's verifier refused is re-gated before the next round: dethroned when the re-gate's
# renderqual fails (the next round starts from the reference), left standing when it passes.
for result in fail pass crash crash-sick; do
  c=c24-$result
  drive STUB_AOS=accept -- $c 1
  drive STUB_AOS=budget -- $c 1
  : > "$T/regate.log"
  drive STUB_AOS=accept STUB_REGATE=$result STUB_REGATE_LOG="$T/regate.log" STUB_SICK="$T/sick" -- $c 1
  rm -f "$T/sick"
  regate=$(python3 -c 'import json,sys; r=[json.loads(l) for l in open(sys.argv[1])]; g=[x for x in r if x["type"]=="regate"]
s=[x for x in r if x["type"]=="round_start"]
print(len(g), g[0]["round"], g[0]["after"], g[0]["outcome"], s[-1]["round"], s[-1]["from"])' "$S/campaigns/$c/ledger.jsonl" 2>/dev/null)
  # A crashed child: dethroned when the node check after the re-gate passed; on a node gone bad, infrastructure,
  # the best standing, and the next job's node check stops the round (no round 3).
  case $result in
    fail|crash) want="1 1 2 failed 3 reference" ;;
    pass) want="1 1 2 passed 3 rounds/01-1" ;;
    crash-sick) want="1 1 2 infrastructure 2 rounds/01-1" ;;
  esac
  [[ $result == crash* ]] && ! grep -q '^card=' "$S/campaigns/$c/regates/1-after-2/health-after.txt" && want="no node check"
  [[ $result == crash-sick ]] && (( status == 3 )) && status=0
  arts=$(field $c round_end 0 artifacts)
  if (( status == 0 )) && [[ $regate == "$want" ]] && grep -q "renderqual.py .*--scene drums:$S/frozen-hidden/drums/mesh.npz" "$T/regate.log" &&
     grep -q "renderqual.py .*--prepared lego=$S/campaigns/$c/regates/1-after-2/prepare-lego.json" "$T/regate.log" &&
     grep -q "renderqual.py .*--photos drums=$S/hidden/drums-test" "$T/regate.log" &&
     grep -q "renderqual.py .*--photo-bar $S/frozen-gate/photo.json" "$T/regate.log" &&
     [[ $arts == *drums* ]] && (( $(ls "$S/campaigns/$c/artifacts" | wc -l) >= 4 )) &&
     grep -q "build.py --candidate $S/campaigns/$c/candidates/" "$T/regate.log" &&
     [[ -s $S/campaigns/$c/regates/1-after-2/regate.json && ! -e $S/campaigns/$c/regates/1-after-2/build ]]; then
    ok "a best re-gated after its verifier's refusal: $result"
  else bad "re-gate $result" "exit $status, '$regate'"; fi
done
grep -q "re-gated after round 2: failed (renderqual (ship: repeat)); dethroned" "$S/campaigns/c24-fail/rounds/03-1/ledger/ledger.md" &&
  ! grep -q "41.00" "$S/campaigns/c24-fail/rounds/03-1/ledger/ledger.md" &&
  grep -q "Best so far: the start, 1.00x" "$S/campaigns/c24-fail/rounds/03-1/ledger/ledger.md" &&
  ok "the agents' ledger shows the best dethroned" || bad "dethroned in ledger.md" "$(grep -m1 '| 1 |' "$S/campaigns/c24-fail/rounds/03-1/ledger/ledger.md")"

# The gate's settings are read from its code: one the driver cannot export as is stops it before any round.
chmod u+w "$S/code/reference/childrun.py"
cp "$S/code/reference/childrun.py" "$T/childrun.keep"
sed -i.bak 's/^ALLOC_CONF = .*/ALLOC_CONF = "expandable_segments:True; rm -rf x"/' "$S/code/reference/childrun.py"
drive STUB_AOS=accept -- c23 1
(( status == 5 )) && grep -q "a gate setting not as expected: PYTORCH_CUDA_ALLOC_CONF=" "$T/out" && [[ ! -e $S/campaigns/c23/ledger.jsonl ]] &&
  ok "a gate setting the driver cannot export as is stops it before anything" || bad "gate settings" "exit $status"
cp "$T/childrun.keep" "$S/code/reference/childrun.py"; rm -f "$S/code/reference/childrun.py.bak"

# The marker scan, over a /proc of our own (AOS_TET_PROC_ROOT): a process whose environ cannot be read is
# passed over without a word in the log (tet-4: "Permission denied" for each), and a marked one is still killed.
proc=$T/proc
mkdir -p "$proc/self" "$proc/999999990" "$proc/999999991"
printf 'PATH=/bin\0AOS_CH13_RUN=%s\0' "$S/campaigns/c22/rounds/01-1" > "$proc/999999990/environ"
chmod 000 "$proc/999999990/environ"
printf 'PATH=/bin\0' > "$proc/999999991/environ"
marked=$( (sleep 300 > /dev/null 2>&1 & echo $!) )
mkdir -p "$proc/$marked"
printf 'PATH=/bin\0AOS_CH13_RUN=%s\0' "$S/campaigns/c22/rounds/01-1" > "$proc/$marked/environ"
drive STUB_AOS=accept AOS_TET_PROC_ROOT="$proc" -- c22 1
killed=0; dead "$marked" && killed=1
kill -KILL "$marked" 2>/dev/null
lf=$S/campaigns/c22/rounds/01-1/leftovers.txt
if (( status == 0 && killed )) && ! grep -q "environ" "$T/out" && [[ $(cat "$lf" 2>/dev/null) == "pid=$marked found=marker-after-stop_unit cmd=" ]]; then
  ok "the marker scan passes over an environ it cannot read, quietly, and kills the marked process"
else bad "unreadable environ" "exit $status, $(cat "$lf" 2>/dev/null)"; fi
chmod 600 "$proc/999999990/environ"

if [[ -d /proc/self ]]; then
  # No scope: the marker alone finds it.
  drive STUB_AOS=accept STUB_DETACH=1 STUB_NO_SCOPE=1 -- c8 1
  left=$(sed -n 's/^pid=\([0-9]*\) found=marker-after-stop_unit cmd=$/\1/p' \
    "$S/campaigns/c8/rounds/01-1/leftovers.txt" 2>/dev/null)
  # Killed means gone or a zombie: a container's PID 1 may never reap the orphan.
  state=$(awk '{print $3}' "/proc/$left/stat" 2>/dev/null)
  if (( status == 0 )) && [[ -n $left && ( -z $state || $state == Z ) ]]; then
    ok "a command left outside aos's group is killed after the round"
  else bad "leftovers" "exit $status, left '$left'"; fi
  drive STUB_AOS=accept -- c8 1
  (( status == 0 )) && ok "and the next round's node check passes" || bad "after leftovers" "exit $status"
else
  echo "skip leftovers (no /proc here)"
fi

if command -v flock > /dev/null; then
  exec 8> "$S/campaigns/c7/driver.lock"
  flock -n 8
  drive -- c7 1
  (( status == 5 )) && ok "a second driver for the same campaign is refused" || bad "lock" "exit $status"
  exec 8>&-
else
  echo "skip a second driver (no flock here)"
fi

# A candidate's prepare child that crashes reads as infrastructure inside AOS; the driver's node check after the
# round, outside it, decides: healthy, the round is refused; unwell, it is infrastructure (and the next job's
# node check stops it).
drive STUB_AOS=crash -- c25 1
if (( status == 0 )) && [[ $(field c25 round_end 0 outcome) == refused &&
  $(field c25 round_end 0 refused_by) == "gate check prepare-ficus" ]] &&
  [[ $(field c25 round_end 0 cause) == *"node check unreachable in AOS"* ]] &&
  grep -q '^card=' "$S/campaigns/c25/rounds/01-1/health-after.txt"; then
  ok "a crashed prepare child on a node the driver finds healthy is refused"
else bad "crash refused" "exit $status: $(field c25 round_end 0 cause)"; fi
drive STUB_AOS=crash STUB_SICK="$T/sick" -- c26 1
if [[ $(field c26 round_end 0 outcome) == infrastructure &&
  $(field c26 round_end 0 cause) == *"(the driver's node check after the round failed)" ]]; then
  ok "and on a node the driver finds unwell after the round, infrastructure"
else bad "crash sick" "exit $status: $(field c26 round_end 0 outcome) $(field c26 round_end 0 cause)"; fi
rm -f "$T/sick"

# A changed byte in the synced code: the freeze check refuses the round, a pipeline failure (exit 5).
chmod u+w "$S/code/campaign/ledger.py"
echo "# changed" >> "$S/code/campaign/ledger.py"
drive -- c20 1
if (( status == 5 )) && grep -q "the freeze check failed" "$S/campaigns/c20/ledger.jsonl" 2>/dev/null; then
  ok "a changed code file stops the round before it starts (freezepkg --check)"
else bad "freeze check" "exit $status"; fi

echo "$passed passed"
exit $failed
