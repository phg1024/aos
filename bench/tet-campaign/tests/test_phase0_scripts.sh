#!/bin/bash
# Tests job.sh, build_job.sh, submit.sh, node/health.sh, build_env.sh and data_job.sh with stubs of
# nvidia-smi, the envs' pythons, Ray, conda, systemd-run, systemctl and ionice. Nothing here touches
# a GPU or the network. Where GNU timeout and /proc exist (Linux), the stop, timeout and leftover cases
# run against them; elsewhere a stub timeout stands in and the /proc-only cases are skipped, by name.
# Usage: test_phase0_scripts.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
campaign=$(dirname "$here")
T=$(mktemp -d "${TMPDIR:-/tmp}/aos-p0-test.XXXXXX")
bystanders=()
trap 'for p in ${bystanders[@]+"${bystanders[@]}"}; do kill -KILL -- "$p" 2>/dev/null; done; rm -rf "$T"' EXIT
failed=0 n=0 skipped=0
outcome() {
  n=$((n + 1))
  if [[ -n $2 ]]; then echo "FAIL $1: $2"; sed 's/^/  /' "$T/out" 2>/dev/null; failed=1; else echo "ok   $1"; fi
}
skip() { skipped=$((skipped + 1)); echo "skip $1"; }
REAL_PY=$(command -v python3)
REAL_TIMEOUT=$(timeout --version > /dev/null 2>&1 && command -v timeout || true)
HAVE_PROC=0
[[ -r /proc/self/environ ]] && HAVE_PROC=1
# Starts a process in a group of its own; prints its pid, which is the group id.
in_group() { set -m; "$@" > /dev/null 2>&1 & local pid=$!; set +m; echo "$pid"; }
# True while the group has a member that is not a zombie (a container's PID 1 may never reap them).
group_alive() {
  local pid state
  for pid in $(pgrep -g "$1" 2>/dev/null); do
    state=$(ps -o stat= -p "$pid" 2>/dev/null)
    [[ -n $state && $state != Z* ]] && return 0
  done
  return 1
}

# The node: code in <scratch>/code as sync.sh lays it out, data and LPIPS weights in place.
S=$T/scratch
mkdir -p "$S/code" "$T/bin" "$S/torch-home/hub/checkpoints"
cp -R "$campaign/phase0" "$campaign/node" "$campaign/reference" "$campaign/campaign" "$S/code/"
touch "$S/torch-home/hub/checkpoints/vgg16-397923af.pth"
for scene in lego ficus ship drums; do
  mkdir -p "$S/data/nerf_synthetic/$scene"
  echo '{}' > "$S/data/nerf_synthetic/$scene/transforms_train.json"
  echo '{}' > "$S/data/nerf_synthetic/$scene/transforms_test.json"
done
cat > "$T/bin/nvidia-smi" <<'STUB'
#!/bin/bash
case "$*" in
  *query-gpu=uuid,name,driver_version*)
    [[ ${STUB_SMI_FAIL:-} == 1 ]] && { echo "NVIDIA-SMI has failed"; exit 9; }
    echo "${STUB_UUID:-GPU-aaaa}, ${STUB_NAME:-NVIDIA GeForce RTX 2080 Ti}, ${STUB_DRIVER:-595.99.02}" ;;
  *query-compute-apps*) [[ -n ${STUB_APPS:-} ]] && echo "$STUB_APPS" ;;
esac
exit 0
STUB
if [[ -z $REAL_TIMEOUT ]]; then
  cat > "$T/bin/timeout" <<'STUB'
#!/bin/bash
echo "$*" >> "$STUB_LOG/timeout"
while [[ $1 == --* ]]; do shift; done
shift
exec "$@"
STUB
fi
cat > "$T/bin/ionice" <<'STUB'
#!/bin/bash
shift 2
exec "$@"
STUB
# systemd-run: the probe fails when STUB_NO_SCOPE is set; a real scope records its unit and runs the command.
cat > "$T/bin/systemd-run" <<'STUB'
#!/bin/bash
echo "$*" >> "$STUB_LOG/systemd-run"
[[ -n ${STUB_NO_SCOPE:-} ]] && exit 1
while [[ $1 != -- && $# -gt 0 ]]; do [[ $1 == true ]] && exit 0; shift; done
shift
exec "$@"
STUB
cat > "$T/bin/systemctl" <<'STUB'
#!/bin/bash
echo "$*" >> "$STUB_LOG/systemctl"
STUB
# Both envs' python: records each call with its marker; fakes the toolchain check and the fits.
for env in tet gsplat; do
  mkdir -p "$S/envs/$env/bin"
  cat > "$S/envs/$env/bin/python" <<STUB
#!/bin/bash
script=\$(basename "\$2")
echo "$env \$script CUDA_HOME=\${CUDA_HOME-} CUDA_INC_PATH=\${CUDA_INC_PATH-} RUN=\${AOS_CH13_RUN-} ARCH=\${TORCH_CUDA_ARCH_LIST-} \${*:3}" >> "\$STUB_LOG/calls"
case \$script in
  sizing.py)
    [[ \${STUB_SIZING_FAIL:-} == 1 ]] && exit 1
    exit 0 ;;
  hull.py)
    [[ \${STUB_MESH_FAIL:-} == 1 ]] && exit 1
    : > "\$3"
    exit 0 ;;
  gradcheck.py)
    [[ \${STUB_CALIBRATE_FAIL:-} == 1 ]] && exit 1
    exit 0 ;;
  renderdiff.py)
    [[ \${STUB_RENDERDIFF_FAIL:-} == 1 ]] && exit 1
    exit 0 ;;
  graddiag.py)
    [[ \${STUB_GRADDIAG_FAIL:-} == 1 ]] && exit 1
    exit 0 ;;
  bench.py)
    [[ \${STUB_BENCH_FAIL:-} == 1 ]] && exit 1
    exit 0 ;;
  gatefit.py)
    [[ \${STUB_GATEFIT_FAIL:-} == 1 ]] && exit 1
    exit 0 ;;
  preflight.py)
    exit \${STUB_PREFLIGHT_STATUS:-0} ;;
  preflight_rounds.py)
    echo "AOS_BIN=\${AOS_BIN-} KEY=\${AOS_LLM_KEY_FILE-}" >> "\$STUB_LOG/rounds-env"
    # STUB_ROUNDS_HEALTH: the node check from inside the job's group, as campaign.sh makes it, with a
    # process of this run beside it (as the scripted model is). Started here, after job.sh's own check:
    # "earlier", a live group of another run, recorded; "other", a process with another run's marker;
    # "setsid", one of this run's that left the session. Their pids go to extra.pid.
    if [[ -n \${STUB_ROUNDS_HEALTH:-} ]]; then
      sleep 30 < /dev/null > /dev/null 2>&1 &
      case \$STUB_ROUNDS_HEALTH in
        earlier)
          mkdir -p "\$AOS_CH13_RUNS/earlier"
          set -m
          env AOS_CH13_RUN="\$AOS_CH13_RUNS/earlier" sleep 30 < /dev/null > /dev/null 2>&1 &
          set +m
          echo \$! > "\$AOS_CH13_RUNS/earlier/fit.pgid"
          echo \$! > "\$STUB_LOG/extra.pid" ;;
        other)
          env AOS_CH13_RUN=/elsewhere sleep 30 < /dev/null > /dev/null 2>&1 &
          echo \$! > "\$STUB_LOG/extra.pid" ;;
        setsid)
          setsid bash -c 'echo \$\$ > "\$STUB_LOG/extra.pid"; exec sleep 30' < /dev/null > /dev/null 2>&1 &
          for _ in 1 2 3 4 5 6 7 8 9 10; do [[ -s \$STUB_LOG/extra.pid ]] && break; sleep 0.2; done ;;
      esac
      bash "$S/code/node/health.sh" > "\$STUB_LOG/rounds-health" 2>&1 || exit 2
    fi
    exit \${STUB_ROUNDS_STATUS:-0} ;;
  toolchain_check.py)
    echo '{"passed": true}'
    [[ \${STUB_TOOLCHAIN_FAIL:-} == $env ]] && exit 1
    exit 0 ;;
  train_blender.py)
    while (( \$# )); do case \$1 in --out) out=\$2 ;; --scene-dir) scene=\$(basename "\$2") ;; --seed) seed=\$2 ;; esac; shift; done
    steps=7000,30000
    [[ \${STUB_FIT_PARTIAL:-} == \$scene ]] && steps=7000
    "$REAL_PY" -I -c '
import json, sys
scene, seed, out, steps = sys.argv[1], int(sys.argv[2]), sys.argv[3], [int(s) for s in sys.argv[4].split(",")]
ev = {"psnr": 30.0 + seed, "ssim": 0.95, "lpips_vgg": 0.05, "lpips_vgg_3dgs": 0.06, "train_seconds": 300.0,
      "render_ms_median": 2.5, "gaussians": 200000, "train_peak_reserved_mib": 3000.0, "eval_peak_reserved_mib": 2000.0}
v = {"gsplat": "1.5.3", "torch": "2.7.1", "torch_cuda": "12.8", "lpips": "0.1.4", "driver": "595.99.02", "gpu": "card"}
json.dump({"scene": scene, "seed": seed, "versions": v, "nvml_peak_mib": 3500, "complete": len(steps) == 2,
           "evals": [dict(ev, step=s) for s in steps]}, open(out, "w"))' "\$scene" "\$seed" "\$out" "\$steps"
    [[ \${STUB_FIT_SLEEP_SCENE:-} == \$scene ]] && sleep "\${STUB_FIT_SLEEP:-30}"
    [[ \${STUB_FIT_PARTIAL:-} == \$scene ]] && exit 1
    [[ \${STUB_FIT_FAIL:-} == \$scene ]] && { rm -f "\$out"; exit 1; }
    exit 0 ;;
  *) exec "$REAL_PY" "\$@" ;;
esac
STUB
done
chmod +x "$T/bin/"* "$S/envs/"*/bin/python
ln -s "$REAL_PY" "$T/bin/python3"
export STUB_LOG=$T/log
mkdir -p "$STUB_LOG"

job_env=(AOS_CH13_SCRATCH="$S" AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 AOS_P0_EXTRA_PATH="$T/bin")
job() {
  rm -f "$STUB_LOG/calls"
  env "${job_env[@]}" CUDA_VISIBLE_DEVICES=${CVD-GPU-aaaa} AOS_P0_NOW=${NOW:-2026-11-11T10:00:00-08:00} \
    "$@" bash "$S/code/phase0/job.sh" "${args[@]}" > "$T/out" 2>&1
}
# expect_job <title> <exit> <run name> [env assignments...] -- <job args...>
expect_job() {
  local title=$1 want=$2 name=$3 status bad=
  shift 3
  local envs=()
  while [[ $1 != -- ]]; do envs+=("$1"); shift; done
  shift
  args=("$name" "$@")
  job ${envs[@]+"${envs[@]}"}
  status=$?
  (( status == want )) || bad="exit $status, wanted $want"
  if [[ -d $S/phase0/runs/$name && $want != 5 ]]; then
    [[ $(sed -n 2p "$S/phase0/runs/$name/job.ended" 2>/dev/null) == "exit=$want" ]] || bad="$bad; job.ended lacks exit=$want"
    [[ -e $S/phase0/runs/$name/fit.pgid ]] && bad="$bad; fit.pgid left behind"
  fi
  outcome "job.sh: $title" "$bad"
}

expect_job "toolchain passes in both envs" 0 tc1 -- toolchain
bad=
grep -q "^tet toolchain_check.py CUDA_HOME=$S/envs/tet CUDA_INC_PATH=$S/envs/tet/targets/x86_64-linux/include RUN=$S/phase0/runs/tc1 ARCH=7.5 --gpu-name RTX_2080_Ti --build-dir $S/phase0/runs/tc1/ext-tet\$" "$STUB_LOG/calls" || bad="tet call: $(cat "$STUB_LOG/calls")"
grep -q "^gsplat toolchain_check.py CUDA_HOME=$S/envs/gsplat .* --gsplat\$" "$STUB_LOG/calls" || bad="$bad; gsplat call"
[[ -s $S/phase0/runs/tc1/toolchain-tet.json && -s $S/phase0/runs/tc1/toolchain-gsplat.json ]] || bad="$bad; no reports"
grep -q "health=ok" "$S/phase0/runs/tc1/health.txt" || bad="$bad; no health record"
outcome "job.sh: toolchain runs each env with its own CUDA_HOME and include path, TORCH_CUDA_ARCH_LIST=7.5, marked, gsplat with --gsplat" "$bad"
expect_job "a failed toolchain check fails the job" 6 tc2 STUB_TOOLCHAIN_FAIL=gsplat -- toolchain
NOW=2026-11-11T05:45:00-08:00 expect_job "toolchain at 05:45 is not started" 8 tc3 -- toolchain
[[ ! -e $STUB_LOG/calls ]] && grep -qx toolchain "$S/phase0/runs/tc3/remaining.txt"
outcome "job.sh: toolchain that would cross 06:00 runs nothing and is listed as remaining" "$([[ $? == 0 ]] || echo "it ran")"

expect_job "the default baseline" 0 b1 -- baseline
bad=
fits=$(grep -o 'train_blender.py.*' "$STUB_LOG/calls" | sed -E 's/.*nerf_synthetic\/([a-z]+) --seed ([0-9]+).*/\1:\2/' | tr '\n' ' ')
[[ $fits == "lego:0 lego:1 lego:2 ficus:0 ship:0 drums:0 " ]] || bad="fits were: $fits"
[[ $(grep -c "RUN=$S/phase0/runs/b1 ARCH=7.5 " "$STUB_LOG/calls") == 6 ]] || bad="$bad; a fit lacked the run marker or the arch list"
grep -qF "| lego | 7000 | 0,1,2 | 31.00 ± 1.00 |" "$S/phase0/runs/b1/summary.md" || bad="$bad; summary.md: $(head -3 "$S/phase0/runs/b1/summary.md")"
[[ $(grep -c "health=ok" "$S/phase0/runs/b1/health.txt") == 6 ]] || bad="$bad; not one node check per fit"
outcome "job.sh: the default baseline fits lego three times and the others once, marked, node checked, summarized" "$bad"

expect_job "failed fits fail the job but not the other fits" 7 b2 STUB_FIT_FAIL=ficus STUB_FIT_PARTIAL=ship -- baseline lego:0 ficus:0 ship:0 drums:0
bad=
[[ -s $S/phase0/runs/b2/drums-s0.json ]] || bad="the fit after the failures did not run"
grep -q '"error": "exit 1, no report"' "$S/phase0/runs/b2/ficus-s0.json" || bad="$bad; no error stub for a fit with no report"
grep -q '"error": "exit 1"' "$S/phase0/runs/b2/ship-s0.json" || bad="$bad; the partial report is not marked failed"
grep -q "FAILED ficus-s0.json" "$S/phase0/runs/b2/summary.md" || bad="$bad; the summary lacks ficus"
grep -qF "| ship | 7000 | 0 |" "$S/phase0/runs/b2/summary.md" || bad="$bad; ship's 7k numbers were lost"
grep -qF "| ship | 30000 |" "$S/phase0/runs/b2/summary.md" && bad="$bad; ship has a 30k row"
outcome "job.sh: a fit with no report gets an error stub; a killed fit keeps its 7k numbers, marked failed" "$bad"
expect_job "fits named on the command line" 0 b3 -- baseline drums:4
[[ $(grep -c train_blender "$STUB_LOG/calls") == 1 ]] && grep -q "drums --seed 4" "$STUB_LOG/calls"
outcome "job.sh: only the named fit runs" "$([[ $? == 0 ]] || echo "calls: $(cat "$STUB_LOG/calls")")"
grep -q -- "--visuals" "$STUB_LOG/calls"
outcome "job.sh: a baseline fit is not given --visuals" "$([[ $? != 0 ]] || echo "calls: $(cat "$STUB_LOG/calls")")"
expect_job "visuals by default" 0 v1 -- visuals
bad=
fits=$(grep -o 'train_blender.py.*' "$STUB_LOG/calls" | sed -E 's/.*nerf_synthetic\/([a-z]+) --seed ([0-9]+).*/\1:\2/' | tr '\n' ' ')
[[ $fits == "lego:0 ficus:0 " ]] || bad="fits were: $fits"
[[ $(grep -c -- "--out $S/phase0/runs/v1/[a-z]*-s0.json --visuals\$" "$STUB_LOG/calls") == 2 ]] || bad="$bad; calls: $(cat "$STUB_LOG/calls")"
[[ -s $S/phase0/runs/v1/summary.md ]] || bad="$bad; no summary"
outcome "job.sh: visuals fits lego:0 and ficus:0 with --visuals, and summarizes them" "$bad"
expect_job "visuals with named fits" 0 v2 -- visuals ship:1
grep -q -- "ship --seed 1 --out $S/phase0/runs/v2/ship-s1.json --visuals\$" "$STUB_LOG/calls"
outcome "job.sh: visuals runs only the named fit, with --visuals" "$([[ $? == 0 ]] || echo "calls: $(cat "$STUB_LOG/calls")")"
expect_job "a fit that is not scene:seed" 2 b4 -- baseline chair:0
expect_job "an 800 px fit with the recipe's choices" 0 sz1 -- baseline --size 800 --opacity-reset none --opacities-lr 0.025 --ssim-padding same --init-colors 3dgs --init-quats identity ficus:0
grep -q -- "ficus --seed 0 --out $S/phase0/runs/sz1/ficus-s0.json --size 800 --opacity-reset none --opacities-lr 0.025 --ssim-padding same --init-colors 3dgs --init-quats identity\$" "$STUB_LOG/calls"
outcome "job.sh: the options go to the trainer as given, before the fits" "$([[ $? == 0 ]] || echo "calls: $(cat "$STUB_LOG/calls")")"
# 04:00 leaves 2 h before 06:00: a 400 px fit (3,780 s) fits, an 800 px one (7,380 s) does not.
NOW=2026-11-11T04:00:00-08:00 expect_job "400 px at 04:00" 0 sz2 -- baseline lego:0
NOW=2026-11-11T04:00:00-08:00 expect_job "800 px at 04:00 is not started: its limit is 7200 s" 8 sz3 -- baseline --size 800 lego:0
expect_job "an unknown size" 2 sz4 -- baseline --size 600 lego:0
expect_job "an option it does not take" 2 sz5 -- baseline --frobnicate x lego:0
expect_job "an opacities lr of 2" 2 sz6 -- baseline --opacities-lr 2 lego:0
expect_job "an option with no value" 2 sz7 -- baseline --size
expect_job "sizing smoke" 0 si1 -- sizing smoke
grep -q "^tet sizing.py .*RUN=$S/phase0/runs/si1 ARCH=7.5 --scene-dir $S/data/nerf_synthetic/lego --out $S/phase0/runs/si1/sizing --plan smoke --seconds 3480\$" "$STUB_LOG/calls"
outcome "job.sh: sizing runs phase1/sizing.py in the tet env on lego, marked, 120 s inside its limit" "$([[ $? == 0 ]] || echo "calls: $(cat "$STUB_LOG/calls" 2>/dev/null)")"
expect_job "a failed sizing run" 7 si2 STUB_SIZING_FAIL=1 -- sizing smoke
expect_job "sizing hull-a" 0 si7 -- sizing hull-a
grep -q -- "--plan hull-a --seconds 3480\$" "$STUB_LOG/calls"
outcome "job.sh: the hull plans are sizing plans" "$([[ $? == 0 ]] || echo "calls: $(cat "$STUB_LOG/calls" 2>/dev/null)")"
expect_job "sizing with no plan" 2 si3 -- sizing
expect_job "sizing with an unknown plan" 2 si4 -- sizing everything
NOW=2026-11-11T05:30:00-08:00 expect_job "sizing at 05:30 is not started" 8 si5 -- sizing grid-1
AOS_P1_SIZING_SECONDS=600 NOW=2026-11-11T05:30:00-08:00 expect_job "a 10 min sizing run at 05:30" 0 si6 -- sizing smoke
expect_job "gradcheck calibration" 0 gc1 -- calibrate
bad=
grep -q "^tet hull.py .*RUN=$S/phase0/runs/gc1 ARCH=7.5 $S/phase0/runs/gc1/lego.npz --scene-dir $S/data/nerf_synthetic/lego\$" "$STUB_LOG/calls" || bad="no mesh build"
grep -q "^tet gradcheck.py .*RUN=$S/phase0/runs/gc1 ARCH=7.5 --calibrate --mesh $S/phase0/runs/gc1/lego.npz --train $S/data/nerf_synthetic/lego --out $S/phase0/runs/gc1/calibration --seeds 2\$" "$STUB_LOG/calls" || bad="$bad; no gradcheck calibration"
grep -q "^tet renderdiff.py .*RUN=$S/phase0/runs/gc1 ARCH=7.5 --calibrate --mesh $S/phase0/runs/gc1/lego.npz --out $S/phase0/runs/gc1/renderdiff --seeds 2\$" "$STUB_LOG/calls" || bad="$bad; no renderdiff calibration"
[[ $(grep -o 'hull.py\|gradcheck.py\|renderdiff.py' "$STUB_LOG/calls" | tr '\n' ' ') == "hull.py gradcheck.py renderdiff.py " ]] || bad="$bad; not mesh, gradcheck, renderdiff in that order"
outcome "job.sh: calibrate builds lego's mesh, then both calibrations against it, 2 seeds each, marked" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
expect_job "calibration with 5 seeds" 0 gc2 -- calibrate 5
grep -q -- "--seeds 5\$" "$STUB_LOG/calls"
outcome "job.sh: the seed count passes through" "$([[ $? == 0 ]] || cat "$STUB_LOG/calls")"
outcome "job.sh: calibrate without a fitted model passes no --fitted" "$(grep -- "--fitted" "$STUB_LOG/calls")"
mkdir -p "$S/phase1/freeze/f2" && echo model > "$S/phase1/freeze/f2/lego-model.npz"
expect_job "calibration with the fitted model" 0 gc9 -- calibrate 3 "$S/phase1/freeze/f2/lego-model.npz"
bad=
grep -q "^tet gradcheck.py .* --seeds 3 --fitted $S/phase1/freeze/f2/lego-model.npz\$" "$STUB_LOG/calls" || bad="gradcheck has no --fitted"
grep -q "^tet renderdiff.py .* --seeds 3 --fitted $S/phase1/freeze/f2/lego-model.npz\$" "$STUB_LOG/calls" || bad="$bad; renderdiff has no --fitted"
outcome "job.sh: calibrate passes the fitted model to both calibrations" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
ln -s "$S/phase1/freeze/f2/lego-model.npz" "$S/phase1/freeze/f2/link.npz"
echo model > "$T/outside.npz"
for bad_model in "$T/outside.npz" "$S/phase1/freeze/f2/missing.npz" "$S/phase1/freeze/f2/link.npz" \
    "$S/phase1/freeze/../freeze/f2/lego-model.npz" "phase1/freeze/f2/lego-model.npz" "$S/phase1/freeze/f2/lego model.npz"; do
  expect_job "a fitted model at $bad_model" 2 gcx -- calibrate 3 "$bad_model"
  rm -rf "$S/phase0/runs/gcx"
done
NOW=2026-11-11T05:30:00-08:00 expect_job "a calibration with a fitted model at 05:30" 8 gc10 -- calibrate 3 "$S/phase1/freeze/f2/lego-model.npz"
[[ $(cat "$S/phase0/runs/gc10/remaining.txt" 2>/dev/null) == "calibrate 3 $S/phase1/freeze/f2/lego-model.npz" ]]
outcome "job.sh: a window leaves the calibration and its fitted model in remaining.txt" "$([[ $? == 0 ]] || cat "$S/phase0/runs/gc10/remaining.txt")"
expect_job "a failed mesh build" 7 gc3 STUB_MESH_FAIL=1 -- calibrate
outcome "job.sh: no calibration after a failed mesh build" "$(grep -q gradcheck.py "$STUB_LOG/calls" && echo "it calibrated")"
expect_job "a failed calibration" 7 gc4 STUB_CALIBRATE_FAIL=1 -- calibrate
outcome "job.sh: no renderdiff calibration after a failed gradcheck one" "$(grep -q renderdiff.py "$STUB_LOG/calls" && echo "it ran")"
expect_job "a failed renderdiff calibration" 7 gc8 STUB_RENDERDIFF_FAIL=1 -- calibrate
expect_job "eleven seeds" 2 gc5 -- calibrate 11
expect_job "two seed counts" 2 gc6 -- calibrate 2 3
NOW=2026-11-11T05:30:00-08:00 expect_job "a calibration at 05:30 is not started" 8 gc7 -- calibrate
model=$S/phase1/freeze/f2/lego-model.npz
expect_job "the lego diagnosis" 0 gd1 -- graddiag 2 "$model"
bad=
grep -q "^tet hull.py .*RUN=$S/phase0/runs/gd1 ARCH=7.5 $S/phase0/runs/gd1/lego.npz --scene-dir $S/data/nerf_synthetic/lego\$" "$STUB_LOG/calls" || bad="no mesh build"
grep -q "^tet graddiag.py .*RUN=$S/phase0/runs/gd1 ARCH=7.5 --mesh $S/phase0/runs/gd1/lego.npz --train $S/data/nerf_synthetic/lego --fitted $model --out $S/phase0/runs/gd1/graddiag --seeds 2\$" "$STUB_LOG/calls" || bad="$bad; no diagnosis"
[[ $(grep -o 'hull.py\|graddiag.py\|gradcheck.py\|renderdiff.py' "$STUB_LOG/calls" | tr '\n' ' ') == "hull.py graddiag.py " ]] || bad="$bad; not mesh, then the diagnosis alone"
outcome "job.sh: graddiag builds lego's mesh, then runs the diagnosis on the fitted model, fresh seeds, marked" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
mkdir -p "$S/phase0/runs/cal-f3/calibration" && echo '{}' > "$S/phase0/runs/cal-f3/calibration/calibration.json"
cal=$S/phase0/runs/cal-f3/calibration/calibration.json
expect_job "the lego diagnosis replaying a calibration" 0 gd2 -- graddiag 3 "$model" "$cal"
grep -q -- "^tet graddiag.py .* --fitted $model --out $S/phase0/runs/gd2/graddiag --seeds 3 --replay $cal\$" "$STUB_LOG/calls"
outcome "job.sh: graddiag passes the calibration to replay" "$([[ $? == 0 ]] || cat "$STUB_LOG/calls")"
for bad_args in "2" "11 $model" "0 $model" "x $model" "2 $model $cal extra" "2 $T/outside.npz" "2 $model $T/outside.npz" \
    "2 $model $S/phase1/freeze/f2/link.npz" "2 $model $S/phase0/runs/cal-f3/../cal-f3/calibration/calibration.json" \
    "2 $model $S/phase0/runs/cal-f3/missing.json"; do
  read -r -a bad_list <<< "$bad_args"
  expect_job "graddiag $bad_args" 2 gdx -- graddiag "${bad_list[@]}"
  [[ -e $STUB_LOG/calls ]] && outcome "job.sh: nothing ran for graddiag $bad_args" "$(cat "$STUB_LOG/calls")"
  rm -rf "$S/phase0/runs/gdx"
done
NOW=2026-11-11T05:30:00-08:00 expect_job "a diagnosis at 05:30" 8 gd3 -- graddiag 2 "$model" "$cal"
[[ $(cat "$S/phase0/runs/gd3/remaining.txt" 2>/dev/null) == "graddiag 2 $model $cal" ]]
outcome "job.sh: a window leaves the diagnosis, its model and calibration in remaining.txt" "$([[ $? == 0 ]] || cat "$S/phase0/runs/gd3/remaining.txt")"
AOS_P1_GRADDIAG_SECONDS=600 NOW=2026-11-11T05:30:00-08:00 expect_job "a 10 min diagnosis at 05:30" 0 gd4 -- graddiag 2 "$model"
expect_job "a failed diagnosis" 7 gd5 STUB_GRADDIAG_FAIL=1 -- graddiag 2 "$model"
expect_job "a diagnosis after a failed mesh build" 7 gd6 STUB_MESH_FAIL=1 -- graddiag 2 "$model"
outcome "job.sh: no diagnosis after a failed mesh build" "$(grep -q graddiag.py "$STUB_LOG/calls" && echo "it ran")"
expect_job "the small classes' diagnosis" 0 gd7 -- graddiag 3 small "$cal"
bad=
grep -q "^tet graddiag.py .*RUN=$S/phase0/runs/gd7 ARCH=7.5 --classes regular,degenerate --out $S/phase0/runs/gd7/graddiag --seeds 3 --replay $cal\$" "$STUB_LOG/calls" || bad="no small diagnosis"
grep -q "hull.py" "$STUB_LOG/calls" && bad="$bad; it built lego's mesh"
outcome "job.sh: graddiag small runs the regular and degenerate classes, no mesh, the calibration replayed" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
expect_job "the small classes' diagnosis, fresh seeds" 0 gd8 -- graddiag 1 small
grep -q -- "--classes regular,degenerate --out $S/phase0/runs/gd8/graddiag --seeds 1\$" "$STUB_LOG/calls"
outcome "job.sh: graddiag small without a calibration draws fresh seeds" "$([[ $? == 0 ]] || cat "$STUB_LOG/calls")"
expect_job "graddiag small with a bad calibration" 2 gd9 -- graddiag 1 small "$T/outside.npz"
expect_job "graddiag smaller" 2 gd10 -- graddiag 1 smaller
expect_job "freeze fits" 0 ff1 -- freeze-fits f1 lego 0,1 0
bad=
grep -q "^tet hull.py .*RUN=$S/phase0/runs/ff1 ARCH=7.5 $S/phase0/runs/ff1/lego.npz --scene-dir $S/data/nerf_synthetic/lego\$" "$STUB_LOG/calls" || bad="no mesh build"
calls=$("$REAL_PY" -I -c '
import re, sys
for line in open(sys.argv[1]):
    m = re.search(r"gatefit\.py .*--seeds[ =](\d*) +--short[ =](\d*)\s*$", line)
    if m:
        print(f"{m.group(1)}:{m.group(2)}", end=" ")' "$STUB_LOG/calls")
[[ $calls == "0: 1: :0 " ]] || bad="$bad; the fits were $calls"
grep -q -- "--seeds= --short= --renders 10" "$STUB_LOG/calls" || bad="$bad; no render-speed run for lego"
grep -qF -- "--freeze --scene lego --mesh $S/phase0/runs/ff1/lego.npz --train $S/data/nerf_synthetic/lego --test $S/data/nerf_synthetic/lego --out $S/phase1/freeze/f1 --plan-seeds 0,1 --plan-short=0 --seeds 0 --short=" "$STUB_LOG/calls" || bad="$bad; the first fit's arguments"
(( $(grep -c -- "gatefit\.py .*--plan-seeds 0,1 --plan-short=0 " "$STUB_LOG/calls") == 4 )) || bad="$bad; not every call names the plan"
outcome "job.sh: freeze-fits builds the mesh, then one gatefit --freeze per fit, then per short fit, into the set" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
# A continuation: the set's record (with its plan) is there, so the seeds left are passed without one.
mkdir -p "$S/phase1/freeze/f7" && echo '{}' > "$S/phase1/freeze/f7/ficus.json"
expect_job "continued freeze fits" 0 ff7 -- freeze-fits f7 ficus 2
bad=
grep -q -- "gatefit\.py .*--seeds 2 --short=$" "$STUB_LOG/calls" || bad="no fit for seed 2"
grep -q -- "--plan-" "$STUB_LOG/calls" && bad="$bad; a plan passed to a record that has one"
outcome "job.sh: a continuation passes no plan" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
expect_job "a failed freeze fit" 7 ff2 STUB_GATEFIT_FAIL=1 -- freeze-fits f2 lego 0,1
outcome "job.sh: a failed freeze fit stops the job at once" "$( (( $(grep -c "gatefit\.py" "$STUB_LOG/calls") == 1 )) || cat "$STUB_LOG/calls")"
expect_job "ficus freeze fits" 0 ff6 -- freeze-fits f6 ficus 0
outcome "job.sh: ficus has no render-speed run" "$(grep -q -- "--renders" "$STUB_LOG/calls" && echo "it ran one")"
expect_job "freeze-fits with bad seeds" 2 ff3 -- freeze-fits f3 lego 0,x
models=()
for scene in lego ficus ship drums; do echo model > "$S/phase1/freeze/f2/$scene-model.npz"; models+=("$S/phase1/freeze/f2/$scene-model.npz"); done
expect_job "the reference speed (decision 12)" 0 rs1 -- refspeed r1 "${models[@]}"
bad=
for scene in lego ficus ship drums; do
  grep -q "^tet hull.py .* $S/phase0/runs/rs1/$scene.npz --scene-dir $S/data/nerf_synthetic/$scene\$" "$STUB_LOG/calls" || bad="$bad; no $scene mesh"
done
grep -q "^tet bench.py .* --reference-speed 5 --config $S/phase0/runs/rs1/refspeed.json --out $S/phase1/freeze/r1/reference-speed.json\$" "$STUB_LOG/calls" || bad="$bad; no reference speed"
[[ $(python3 -c 'import json,sys; c = json.load(open(sys.argv[1])); print(c["gpu"], [s["name"] for s in c["scenes"]], c["scenes"][2]["model"])' "$S/phase0/runs/rs1/refspeed.json") == \
   "GPU-aaaa ['lego', 'ficus', 'ship', 'drums'] $S/phase1/freeze/f2/ship-model.npz" ]] || bad="$bad; the config"
outcome "job.sh: refspeed meshes the four scenes, then measures the start package on their models" "${bad#; }"
expect_job "refspeed with three models" 2 rs2 -- refspeed r1 "${models[@]:0:3}"
expect_job "refspeed with a model outside the scratch" 2 rs3 -- refspeed r1 "${models[@]:0:3}" "$T/outside.npz"
expect_job "a failed reference speed" 7 rs4 STUB_BENCH_FAIL=1 -- refspeed r1 "${models[@]}"
NOW=2026-11-11T05:30:00-08:00 expect_job "the reference speed at 05:30" 8 rs5 -- refspeed r1 "${models[@]}"
expect_job "freeze-fits on chair" 2 ff4 -- freeze-fits f4 chair 0
expect_job "ship freeze fits (decision 12)" 0 ff8 -- freeze-fits f8 ship 0
grep -q "^tet gatefit.py .* --freeze --scene ship --mesh $S/phase0/runs/ff8/ship.npz --train $S/data/nerf_synthetic/ship --test $S/data/nerf_synthetic/ship " "$STUB_LOG/calls"
outcome "job.sh: freeze-fits fits ship on its own mesh and data" "$([[ $? == 0 ]] || cat "$STUB_LOG/calls")"
expect_job "drums freeze fits (decision 12)" 0 ff9 -- freeze-fits f9 drums 0
# 05:20 leaves 40 min before 06:00, less than one fit's 2,580 s (the stub's clock does not move, so every
# fit sees 05:20: the first is not started, and all of the work is left).
NOW=2026-11-11T05:20:00-08:00 expect_job "freeze fits stopped by a window" 8 ff5 -- freeze-fits f5 lego 0,1,2 0
[[ $(cat "$S/phase0/runs/ff5/remaining.txt" 2>/dev/null) == "freeze-fits f5 lego 0,1,2 0" ]]
outcome "job.sh: a window leaves the fits not run in remaining.txt" "$([[ $? == 0 ]] || cat "$S/phase0/runs/ff5/remaining.txt" "$T/out")"
expect_job "preflight, two cases" 0 pf1 -- preflight p1 start photo-bar
bad=
[[ $(grep -c "^tet preflight.py " "$STUB_LOG/calls") == 2 ]] || bad="not two preflight runs"
grep -qF -- "RUN=$S/phase0/runs/pf1 ARCH=7.5 --scratch $S --gpu GPU-aaaa --out $S/phase1/preflight/p1 --case start" \
  "$STUB_LOG/calls" || bad="$bad; the first run's arguments"
grep -qF -- "--case photo-bar" "$STUB_LOG/calls" || bad="$bad; no photo-bar run"
outcome "job.sh: preflight runs one case at a time, on the job's card, into the set" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
expect_job "preflight, every case by default" 0 pf2 -- preflight p2
(( $(grep -c "^tet preflight.py " "$STUB_LOG/calls") == $("$REAL_PY" -I "$campaign/campaign/preflight.py" --list | wc -l) ))
outcome "job.sh: preflight with no cases runs every case preflight.py lists" "$([[ $? == 0 ]] || cat "$STUB_LOG/calls")"
expect_job "a preflight case not as expected is a result" 0 pf3 STUB_PREFLIGHT_STATUS=1 -- preflight p3 scheduling
expect_job "a preflight run that crashed" 7 pf4 STUB_PREFLIGHT_STATUS=2 -- preflight p4 scheduling
expect_job "an unknown preflight case" 2 pf5 -- preflight p5 no-such-case
CVD=0 expect_job "a preflight on another card" 3 pf6 -- preflight p6 start
NOW=2026-11-11T05:20:00-08:00 expect_job "preflight stopped by a window" 8 pf7 -- preflight p7 start ring-only
[[ $(cat "$S/phase0/runs/pf7/remaining.txt" 2>/dev/null) == "preflight p7 start ring-only" ]]
outcome "job.sh: a window leaves the preflight cases not run in remaining.txt" "$([[ $? == 0 ]] || cat "$S/phase0/runs/pf7/remaining.txt" "$T/out")"
expect_job "preflight-rounds, two cases" 0 pr1 AOS_BIN=/bin/sh -- preflight-rounds p1 reference stale
bad=
[[ $(grep -c "^tet preflight_rounds.py " "$STUB_LOG/calls") == 2 ]] || bad="not two rounds"
grep -qF -- "RUN=$S/phase0/runs/pr1 ARCH=7.5 --scratch $S --set p1 --out $S/phase1/preflight/p1 --case reference" \
  "$STUB_LOG/calls" || bad="$bad; the first round's arguments"
grep -q "^AOS_BIN=/bin/sh KEY=\$" "$STUB_LOG/rounds-env" || bad="$bad; aos not passed on, or a key: $(cat "$STUB_LOG/rounds-env")"
outcome "job.sh: preflight-rounds runs one scripted round at a time, with aos and no key" "${bad:+$bad: $(cat "$STUB_LOG/calls")}"
expect_job "preflight-rounds without aos" 2 pr2 -- preflight-rounds p2 reference
expect_job "an unknown preflight round" 2 pr3 AOS_BIN=/bin/sh -- preflight-rounds p3 no-such-round
expect_job "a preflight round whose driver crashed" 7 pr4 AOS_BIN=/bin/sh STUB_ROUNDS_STATUS=2 -- preflight-rounds p4 stale
expect_job "a preflight round stopped by the driver's window check" 8 pr5 AOS_BIN=/bin/sh STUB_ROUNDS_STATUS=8 -- preflight-rounds p5 reference stale
[[ $(cat "$S/phase0/runs/pr5/remaining.txt" 2>/dev/null) == "preflight-rounds p5 reference stale" ]]
outcome "job.sh: a round the driver stopped for a window is left in remaining.txt, with the rest" "$([[ $? == 0 ]] || cat "$S/phase0/runs/pr5/remaining.txt" "$T/out")"
NOW=2026-11-11T05:20:00-08:00 expect_job "preflight-rounds stopped by a window" 8 pr6 AOS_BIN=/bin/sh -- preflight-rounds p6 reference
# The span campaign.sh checks before a scripted round, one round's outer limit (8.2 h with the margins), not Part 1's
# 4.2 h: from 00:46 the case is left for a later job without running.
NOW=2026-11-11T00:46:00-08:00 expect_job "preflight-rounds at 00:46, whose round would cross 06:00" 8 pr12 AOS_BIN=/bin/sh -- preflight-rounds p12 reference
outcome "job.sh: that case is left in remaining.txt and preflight_rounds.py never ran" \
  "$([[ $(cat "$S/phase0/runs/pr12/remaining.txt" 2>/dev/null) == "preflight-rounds p12 reference" && ! -e $STUB_LOG/calls ]] ||
     cat "$S/phase0/runs/pr12/remaining.txt" "$T/out")"
# A case's own limit: preflight_rounds.LIMIT (two rounds and an hour) and 600 s for its row, from make_workflow.
if [[ -z $REAL_TIMEOUT ]]; then
  rm -f "$STUB_LOG/timeout"
  expect_job "preflight-rounds, one case" 0 pr13 AOS_BIN=/bin/sh -- preflight-rounds p13 reference
  want=$(( 2 * $(python3 -I "$campaign/campaign/make_workflow.py" --limit) + 3600 + 600 ))
  outcome "job.sh: a scripted case's limit is preflight_rounds.LIMIT and its row's room ($want s)" \
    "$(grep -q -- "--kill-after=60 $want .*preflight_rounds.py" "$STUB_LOG/timeout" || cat "$STUB_LOG/timeout")"
else
  skip "job.sh: a scripted case's limit (GNU timeout is real here)"
fi
# pb-r1b: the node check inside the job's group (campaign.sh's, under preflight_rounds.py) took the job's own
# group and processes, which carry its AOS_CH13_RUN, for an earlier run's. They are the caller's own run.
expect_job "the node check inside a preflight round passes: its own group and run are not leftovers" 0 pr7 \
  AOS_BIN=/bin/sh STUB_ROUNDS_HEALTH=1 -- preflight-rounds p7 reference
outcome "health.sh inside the round says ok" "$(grep -q '^health=ok' "$STUB_LOG/rounds-health" || cat "$STUB_LOG/rounds-health")"
# Still leftovers from inside a round: another run's live group, recorded; with /proc, a process with
# another run's marker, and one of this run's that left its session (setsid).
inside_leftover() {
  local kind=$1 name=$2 extra
  rm -f "$STUB_LOG/extra.pid"
  expect_job "the node check inside a preflight round finds $3" 7 "$name" \
    AOS_BIN=/bin/sh STUB_ROUNDS_HEALTH="$kind" -- preflight-rounds "p-$name" reference
  extra=$(cat "$STUB_LOG/extra.pid" 2>/dev/null)
  outcome "health.sh inside the round names it ($kind)" \
    "$([[ -n $extra ]] && grep -q "processes from an earlier run survive:.* $extra" "$STUB_LOG/rounds-health" || cat "$STUB_LOG/rounds-health")"
  [[ -n $extra ]] && { kill -KILL -- "-$extra" 2>/dev/null; kill -KILL "$extra" 2>/dev/null; }
  rm -f "$S/phase0/runs/earlier/fit.pgid"
}
inside_leftover earlier pr8 "an earlier run's recorded group"
if (( HAVE_PROC )) && command -v setsid > /dev/null; then
  inside_leftover other pr9 "another run's marked process"
  inside_leftover setsid pr10 "this run's process in another session"
else
  skip "health.sh inside a round: another run's marked process, and this run's in another session (need /proc and setsid)"
fi
expect_job "a scene with no data" 2 b5 -- baseline lego:0 lego
mv "$S/torch-home/hub/checkpoints/vgg16-397923af.pth" "$T/vgg"
expect_job "no LPIPS backbone" 2 b6 -- baseline lego:0
mv "$T/vgg" "$S/torch-home/hub/checkpoints/vgg16-397923af.pth"
NOW=2026-11-11T05:30:00-08:00 expect_job "a baseline at 05:30 is not started" 8 w1 -- baseline lego:0 ficus:0
bad=
grep -q train_blender "$STUB_LOG/calls" 2>/dev/null && bad="a fit ran"
[[ $(tr '\n' ' ' < "$S/phase0/runs/w1/remaining.txt") == "lego:0 ficus:0 " ]] || bad="$bad; remaining: $(cat "$S/phase0/runs/w1/remaining.txt")"
outcome "job.sh: fits that would cross a window wait for a new submission, listed in remaining.txt" "$bad"
expect_job "a bad run name" 2 Bad_Name -- baseline
expect_job "a bad mode" 2 m1 -- train
before=$(cat "$S/phase0/runs/b1/job.ended")
expect_job "a used run name" 5 b1 -- baseline
[[ $(cat "$S/phase0/runs/b1/job.ended") == "$before" ]]
outcome "job.sh: a used run name is refused and its run is untouched" "$([[ $? == 0 ]] || echo "job.ended changed")"

# Stopping the job: the fit's group dies, a `tail -f` of its log does not, and job.ended says 143.
run_dir=$S/phase0/runs/stop1
mkdir -p "$run_dir"
touch "$run_dir/lego-s0.log"
tailer=$(in_group bash -c 'exec -a "tail -f $0" sleep 60' "$run_dir/lego-s0.log")
bystanders+=("$tailer")
rmdir "$run_dir" 2>/dev/null || rm -rf "$run_dir"
(env "${job_env[@]}" CUDA_VISIBLE_DEVICES=GPU-aaaa AOS_P0_NOW=2026-11-11T10:00:00-08:00 STUB_FIT_SLEEP_SCENE=lego STUB_FIT_SLEEP=60 \
  bash "$S/code/phase0/job.sh" stop1 baseline lego:0 > "$T/out" 2>&1; echo $? > "$T/stop-status") &
for _ in $(seq 1 100); do [[ -s $run_dir/fit.pgid ]] && break; sleep 0.1; done
pgid=$(cat "$run_dir/fit.pgid" 2>/dev/null)
sleep 0.5
jobpid=$(pgrep -f "phase0/job.sh stop1 baseline" | head -1)
t0=$SECONDS
kill -TERM "$jobpid" 2>/dev/null
wait
bad=
[[ -n $pgid ]] || bad="no fit.pgid while the fit ran"
[[ $(cat "$T/stop-status" 2>/dev/null) == 143 ]] || bad="$bad; exit $(cat "$T/stop-status" 2>/dev/null)"
(( SECONDS - t0 <= 5 )) || bad="$bad; it took $((SECONDS - t0)) s to stop"
[[ -n $pgid ]] && group_alive "$pgid" && bad="$bad; the fit's group survived: $(ps -eo pid,ppid,pgid,stat,args 2>/dev/null | awk -v g="$pgid" '$3 == g')"
[[ -e $run_dir/fit.pgid ]] && bad="$bad; fit.pgid left behind"
[[ $(sed -n 2p "$run_dir/job.ended" 2>/dev/null) == exit=143 ]] || bad="$bad; job.ended: $(cat "$run_dir/job.ended" 2>/dev/null)"
kill -0 "$tailer" 2>/dev/null || bad="$bad; the tail -f of the log was killed"
outcome "job.sh: TERM to the job kills the fit's group within 5 s, spares a tail -f of its log, writes job.ended 143 ($([[ -n $REAL_TIMEOUT ]] && echo "real timeout" || echo "stub timeout"))" "$bad"
# The tail -f is no leftover for the next job either.
expect_job "a tail -f of an old run's log does not fail the node check" 0 after-stop -- baseline drums:0
kill -KILL "$tailer" 2>/dev/null

if [[ -n $REAL_TIMEOUT ]]; then
  expect_job "a fit over its limit" 7 lim1 AOS_P0_FIT_SECONDS=2 STUB_FIT_SLEEP_SCENE=lego STUB_FIT_SLEEP=30 -- baseline lego:0
  bad=
  grep -q '"error": "timed out"' "$S/phase0/runs/lim1/lego-s0.json" || bad="the report does not say it timed out"
  grep -q '"exit": 124' "$S/phase0/runs/lim1/lego-s0.json" || bad="$bad; no exit 124"
  outcome "job.sh: with GNU timeout, a fit over its limit is killed and its report says timed out" "$bad"
else
  skip "job.sh: a fit over its limit (needs GNU timeout)"
fi

# The node check, through job.sh: each failure stops before anything runs on the card.
health_case() {
  local title=$1; shift
  expect_job "node check: $title" 3 "h$((n + 1))" "$@" -- baseline lego:0
  [[ -e $STUB_LOG/calls ]] && grep -q train_blender "$STUB_LOG/calls" && outcome "job.sh: $title: nothing ran" "a fit ran"
}
CVD= health_case "Ray gave no card"
CVD=0 health_case "the card is an index, not a UUID"
CVD=GPU-aaaa,GPU-bbbb health_case "two cards"
health_case "another driver" STUB_DRIVER=590.0
health_case "another card" "STUB_NAME=NVIDIA GeForce RTX 3080"
health_case "nvidia-smi fails" STUB_SMI_FAIL=1
health_case "a process on the card" "STUB_APPS=1234, python, 900 MiB"
# A live group recorded by an earlier run, marked as ours.
mkdir -p "$S/phase0/runs/old"
old=$(in_group env AOS_CH13_RUN="$S/phase0/runs/old" sleep 60)
bystanders+=("$old")
echo "$old" > "$S/phase0/runs/old/fit.pgid"
health_case "a recorded group from an earlier run survives"
grep -q "processes from an earlier run survive: $old" "$S/phase0/runs/h$n/health.txt"
outcome "health.sh names the leftover and its run" "$([[ $? == 0 ]] || echo "$(tail -1 "$S/phase0/runs/h$n/health.txt")")"
kill -KILL -- "-$old" 2>/dev/null
if (( HAVE_PROC )); then
  # The group id now belongs to an unmarked process: not ours.
  reused=$(in_group sleep 60)
  bystanders+=("$reused")
  echo "$reused" > "$S/phase0/runs/old/fit.pgid"
  expect_job "a recorded group id reused by an unmarked process is not a leftover" 0 "h$((n + 1))" -- baseline drums:0
  kill -KILL -- "-$reused" 2>/dev/null
  rm -f "$S/phase0/runs/old/fit.pgid"
  stray=$(in_group env AOS_CH13_RUN=/elsewhere sleep 60)
  bystanders+=("$stray")
  health_case "a marked process with no recorded group"
  kill -KILL -- "-$stray" 2>/dev/null
else
  rm -f "$S/phase0/runs/old/fit.pgid"
  skip "health.sh: a reused group id, and a marked process with no recorded group (need /proc)"
fi

# build_job.sh: in a systemd scope of its own when it can be, stopped by its unit name.
build_job() {
  rm -f "$STUB_LOG/systemd-run" "$STUB_LOG/systemctl"
  env AOS_CH13_SCRATCH="$T/bscratch" AOS_P0_EXTRA_PATH="$T/bin" AOS_P0_NOW=${NOW:-2026-11-11T10:00:00-08:00} \
    "$@" > "$T/out" 2>&1
}
mkdir -p "$T/bscratch/code" "$T/abs"
printf '#!/bin/bash\nexit 0\n' > "$T/abs/conda"
chmod +x "$T/abs/conda"
cp -R "$campaign/phase0" "$campaign/node" "$T/bscratch/code/"
bj=$T/bscratch/code/phase0/env/build_job.sh
build_job AOS_ENV_DRY_RUN=1 bash "$bj" bt0 tet
outcome "build_job.sh refuses tet with no CONDA" "$([[ $? == 2 ]] && grep -q "CONDA must be the absolute path" "$T/out" || echo "it did not")"
build_job AOS_ENV_DRY_RUN=1 CONDA=conda bash "$bj" bt0b tet
outcome "build_job.sh refuses a CONDA that is not an absolute path" "$([[ $? == 2 ]] || echo "it did not")"
build_job AOS_ENV_DRY_RUN=1 CONDA="$T/abs/conda" bash "$bj" bt1 tet
status=$? bad=
(( status == 0 )) || bad="exit $status"
grep -q "^--user -q --scope -p MemoryMax=14G --unit=ch13-build-tet-[0-9t]*-probe true$" "$STUB_LOG/systemd-run" || bad="$bad; probe: $(cat "$STUB_LOG/systemd-run")"
grep -q "^--user -q --scope -p MemoryMax=14G --unit=ch13-build-tet-[0-9t]* -- nice -n 10 ionice -c 3 timeout --signal=TERM --kill-after=60 7200 bash .*/build_env.sh tet$" "$STUB_LOG/systemd-run" || bad="$bad; scope: $(cat "$STUB_LOG/systemd-run")"
grep -q "scoped=1 memory_max=14G" "$T/bscratch/phase0/builds/bt1/build.started" || bad="$bad; not recorded as scoped"
grep -q "max_jobs=3" "$T/bscratch/phase0/builds/bt1/build.started" || bad="$bad; MAX_JOBS"
grep -q "conda create" "$T/bscratch/phase0/builds/bt1/build.log" || bad="$bad; build_env did not run"
outcome "build_job.sh: builds in its own scope (MemoryMax=14G), niced, under timeout, recorded" "$bad"
build_job AOS_ENV_DRY_RUN=1 STUB_NO_SCOPE=1 CONDA="$T/abs/conda" bash "$bj" bt2 gsplat
status=$? bad=
(( status == 0 )) || bad="exit $status"
grep -q "scoped=0 memory_max=none" "$T/bscratch/phase0/builds/bt2/build.started" || bad="$bad; not recorded as unscoped"
[[ $(wc -l < "$STUB_LOG/systemd-run") -eq 1 ]] || bad="$bad; it used a scope anyway"
outcome "build_job.sh: with no user scope, builds anyway and records that it was not scoped" "$bad"
# A build that hangs, stopped: its unit is stopped by name, its group killed.
cat > "$T/slowconda" <<'STUB'
#!/bin/bash
sleep 60
STUB
chmod +x "$T/slowconda"
(build_job CONDA="$T/slowconda" bash "$bj" bt3 tet; echo $? > "$T/bt3-status") &
for _ in $(seq 1 100); do pgrep -f "$T/slowconda" > /dev/null && break; sleep 0.1; done
kill -TERM "$(pgrep -f "build_job.sh bt3 tet" | head -1)" 2>/dev/null
wait
bad=
[[ $(cat "$T/bt3-status") == 143 ]] || bad="exit $(cat "$T/bt3-status")"
unit=$(sed -n 's/^unit=//p' "$T/bscratch/phase0/builds/bt3/build.started")
[[ $(cat "$STUB_LOG/systemctl" 2>/dev/null) == "--user stop $unit.scope" ]] || bad="$bad; systemctl: $(cat "$STUB_LOG/systemctl" 2>/dev/null)"
pgrep -f "$T/slowconda" > /dev/null && bad="$bad; the build survived"
[[ $(sed -n 2p "$T/bscratch/phase0/builds/bt3/job.ended") == exit=143 ]] || bad="$bad; job.ended"
outcome "build_job.sh: TERM stops its own unit by name, and nothing else, and kills the build" "$bad"
pkill -KILL -f "$T/slowconda" 2>/dev/null
NOW=2026-11-11T07:30:00-08:00 build_job AOS_ENV_DRY_RUN=1 CONDA="$T/abs/conda" bash "$bj" bt4 tet
status=$?
[[ $status == 8 && ! -e $STUB_LOG/systemd-run ]]
outcome "build_job.sh: a two-hour build at 07:30 would cross 08:55: not started" "$([[ $? == 0 ]] || echo "exit $status")"
build_job AOS_ENV_DRY_RUN=1 CONDA="$T/abs/conda" bash "$bj" bt1 tet
outcome "build_job.sh: a used run name is refused" "$([[ $? == 5 ]] || echo "it was not")"
build_job AOS_ENV_DRY_RUN=1 bash "$bj" bt5 lpips-weights
outcome "build_job.sh: lpips-weights needs no CONDA" "$([[ $? == 0 ]] || echo "exit $?")"

# data_job.sh: fetch, then unpack, on the node. The zip is already in the DataStore with its record,
# so nothing is downloaded.
"$REAL_PY" -I - "$T/ds" <<'PY'
import io, json, hashlib, sys, zipfile
from pathlib import Path
d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
z = d / "nerf_synthetic.zip"
with zipfile.ZipFile(z, "w") as zf:
    for scene in ("lego", "ficus", "ship", "drums"):
        for split, n in (("train", 100), ("test", 200)):
            frames = [{"file_path": f"./{split}/r_{i}", "transform_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 4], [0, 0, 0, 1]]} for i in range(n)]
            zf.writestr(f"nerf_synthetic/{scene}/transforms_{split}.json", json.dumps({"camera_angle_x": 0.69, "frames": frames}))
            for i in range(n):
                zf.writestr(f"nerf_synthetic/{scene}/{split}/r_{i}.png", b"png")
(d / "nerf_synthetic.json").write_text(json.dumps({"sha256": hashlib.sha256(z.read_bytes()).hexdigest()}))
PY
mkdir -p "$T/dscratch/code"
cp -R "$campaign/phase0" "$campaign/node" "$T/dscratch/code/"
dj=$T/dscratch/code/phase0/data/data_job.sh
data_job() {
  env AOS_CH13_SCRATCH="$T/dscratch" AOS_DATASTORE="$T/ds" AOS_P0_EXTRA_PATH="$T/bin" \
    AOS_P0_NOW=${NOW:-2026-11-11T10:00:00-08:00} "$@" > "$T/out" 2>&1
}
data_job bash "$dj" d1 1AbCdEfGhIjKlMnOpQrStUvWx
status=$? bad=
(( status == 0 )) || bad="exit $status"
[[ -r $T/dscratch/data/nerf_synthetic/drums/transforms_test.json ]] || bad="$bad; not unpacked"
grep -q '"lego"' "$T/dscratch/phase0/runs/d1/manifest.json" 2>/dev/null || bad="$bad; no manifest in the run"
grep -q "already in place" "$T/dscratch/phase0/runs/d1/fetch.log" || bad="$bad; fetch.log"
[[ $(sed -n 2p "$T/dscratch/phase0/runs/d1/job.ended") == exit=0 ]] || bad="$bad; job.ended"
outcome "data_job.sh: fetches (here, finds the zip in place), unpacks to scratch, logs in the run" "$bad"
data_job bash "$dj" d2 1AbCdEfGhIjKlMnOpQrStUvWx
outcome "data_job.sh: scenes already unpacked from this zip are not unpacked again, and the job passes" "$([[ $? == 0 ]] && grep -q "the unpack is skipped" "$T/dscratch/phase0/runs/d2/unpack.log" && [[ -r $T/dscratch/phase0/runs/d2/manifest.json ]] || echo "exit $?: $(cat "$T/dscratch/phase0/runs/d2/unpack.log")")"
cp "$T/dscratch/data/nerf_synthetic/manifest.json" "$T/manifest.keep"
"$REAL_PY" -I -c 'import json, sys; m = json.load(open(sys.argv[1])); m["zip_sha256"] = "0" * 64; json.dump(m, open(sys.argv[1], "w"))' \
  "$T/dscratch/data/nerf_synthetic/manifest.json"
data_job bash "$dj" d2b 1AbCdEfGhIjKlMnOpQrStUvWx
outcome "data_job.sh: scenes unpacked from another zip fail the job" "$([[ $? == 1 ]] && grep -q "unpacked from a zip with sha256 0000" "$T/dscratch/phase0/runs/d2b/unpack.log" || echo "it did not")"
cp "$T/manifest.keep" "$T/dscratch/data/nerf_synthetic/manifest.json"
data_job bash "$dj" d3 ../evil
outcome "data_job.sh: a bad Drive id fails the fetch, and nothing is unpacked" "$([[ $? == 1 && ! -e $T/dscratch/phase0/runs/d3/unpack.log ]] || echo "it went on")"
NOW=2026-11-11T07:30:00-08:00 data_job bash "$dj" d4 1AbCdEfGhIjKlMnOpQrStUvWx
outcome "data_job.sh: at 07:30 it would cross 08:55: not started" "$([[ $? == 8 && ! -e $T/dscratch/phase0/runs/d4/fetch.log ]] || echo "it ran")"
data_job AOS_DATASTORE=ds bash "$dj" d5 1AbCdEfGhIjKlMnOpQrStUvWx
outcome "data_job.sh refuses a relative DataStore" "$([[ $? == 2 ]] || echo "it did not")"
# The license, in place with its record, so nothing is downloaded; the scenes are unpacked already.
printf 'Creative Commons Attribution\n' > "$T/ds/license_CC_BY.txt"
"$REAL_PY" -I -c 'import hashlib, json, sys; d = open(sys.argv[1], "rb").read(); print(json.dumps({"sha256": hashlib.sha256(d).hexdigest()}))' \
  "$T/ds/license_CC_BY.txt" > "$T/ds/license_CC_BY.json"
data_job bash "$dj" d6 1AbCdEfGhIjKlMnOpQrStUvWx --license-id 1PHCpUEbjsrSyDEqXk2kzBMqL7tuSU7t0
bad=
grep -q "license_CC_BY.txt already in place" "$T/dscratch/phase0/runs/d6/fetch.log" || bad="the license was not checked"
grep -q "license=1PHCpUEbjsrSyDEqXk2kzBMqL7tuSU7t0" "$T/dscratch/phase0/runs/d6/job.started" || bad="$bad; job.started"
[[ $(sed -n 2p "$T/dscratch/phase0/runs/d6/job.ended") == exit=0 ]] || bad="$bad; job.ended: $(cat "$T/dscratch/phase0/runs/d6/job.ended")"
outcome "data_job.sh passes --license-id to the fetch, and a job for the license alone ends 0" "$bad"
data_job bash "$dj" d7 1AbCdEfGhIjKlMnOpQrStUvWx --other x
outcome "data_job.sh refuses anything but --license-id after the id" "$([[ $? == 2 ]] || echo "it did not")"
data_job bash "$dj" d1 1AbCdEfGhIjKlMnOpQrStUvWx
outcome "data_job.sh: a used run name is refused" "$([[ $? == 5 ]] || echo "it was not")"

# submit.sh: what Ray is asked to run.
if ! command -v zsh > /dev/null; then
  skip "submit.sh: every case (needs zsh)"
else
cat > "$T/ray" <<'STUB'
#!/bin/bash
printf '%s\n' "$@" > "$STUB_LOG/ray-args"
STUB
chmod +x "$T/ray"
submit() {
  rm -f "$STUB_LOG/ray-args"
  env AOS_RAY="$T/ray" AOS_RAY_ADDRESS=http://ray.invalid:8265 AOS_RAY_RESOURCES='{"host_x":0.001,"vram_mib":8500}' \
    AOS_CH13_SCRATCH="$S" AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 AOS_P0_NOW=${NOW:-2026-11-11T10:00:00-08:00} \
    CONDA=/node/anaconda3/bin/conda AOS_DATASTORE=/node/datastore "$@" > "$T/out" 2>&1
}
ray_args() { tr '\n' ' ' < "$STUB_LOG/ray-args" 2>/dev/null; }
# Defined before its first use: three refusals below once ran before it existed and never ran.
refuse_submit() {
  local title=$1 want=$2; shift 2
  submit "$@"
  local status=$? bad=
  (( status == want )) || bad="exit $status"
  [[ -e $STUB_LOG/ray-args ]] && bad="$bad; Ray was called"
  outcome "submit.sh refuses $title" "$bad"
}
submit zsh "$campaign/phase0/submit.sh" p1 baseline lego:0 ficus:0
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-baseline-p1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources {\"host_x\":0.001,\"vram_mib\":8500} --entrypoint-memory 17179869184 "* ]] || bad="$bad; resources"
[[ $args == *'"name":"p1","owner":"aos","chapter":"13","phase":"0","mode":"baseline"'* ]] || bad="$bad; metadata"
[[ $args == *"-- env AOS_CH13_SCRATCH=$S AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 AOS_P0_FIT_SECONDS=3600 $S/code/phase0/job.sh p1 baseline lego:0 ficus:0 " ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CUDA_VISIBLE* ]] && bad="$bad; passes a key or a card"
outcome "submit.sh baseline: one GPU, 8 CPUs, 16 GiB, the resources, a readable id and metadata, plain words only" "${bad:+$bad: $args}"
submit zsh "$campaign/phase0/submit.sh" v1 visuals
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-visuals-v1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources {\"host_x\":0.001,\"vram_mib\":8500} --entrypoint-memory 17179869184 "* ]] || bad="$bad; resources"
[[ $args == *'"mode":"visuals"'* ]] || bad="$bad; metadata"
[[ $args == *"-- env AOS_CH13_SCRATCH=$S AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 AOS_P0_FIT_SECONDS=3600 $S/code/phase0/job.sh v1 visuals " ]] || bad="$bad; entrypoint"
outcome "submit.sh visuals: the baseline's GPU, CPUs, memory and resources, its own id" "${bad:+$bad: $args}"
# 03:00 Pacific leaves 3 h before 06:00: two fits (2 x 3,780 s) fit, the baseline's six do not.
NOW=2026-11-11T03:00:00-08:00 submit zsh "$campaign/phase0/submit.sh" v3 visuals
outcome "submit.sh visuals: two fits' span, so it starts at 03:00" "$([[ $? == 0 ]] || cat "$T/out")"
NOW=2026-11-11T03:00:00-08:00 submit zsh "$campaign/phase0/submit.sh" p3 baseline
outcome "submit.sh baseline: six fits' span, refused at 03:00" "$([[ $? == 3 ]] || echo "it was not")"
submit zsh "$campaign/phase0/submit.sh" a1 baseline --size 800 --opacity-reset 3dgs lego:0 ficus:0 ship:0 drums:0
bad= args=$(ray_args)
[[ $args == *"AOS_P0_FIT_SECONDS=7200 $S/code/phase0/job.sh a1 baseline --size 800 --opacity-reset 3dgs lego:0 ficus:0 ship:0 drums:0 " ]] || bad="entrypoint"
outcome "submit.sh: --size 800 passes through, with a 7200 s limit a fit" "${bad:+$bad: $args}"
# 4 fits x 7,380 s = 8.2 h: from 22:00 that crosses 06:00; from 10:00 it does not.
NOW=2026-11-11T22:00:00-08:00 submit zsh "$campaign/phase0/submit.sh" a2 baseline --size 800 lego:0 ficus:0 ship:0 drums:0
outcome "submit.sh: four 800 px fits at 22:00 are refused (options are not counted as fits)" "$([[ $? == 3 ]] || echo "exit $?: $(cat "$T/out")")"
NOW=2026-11-11T22:00:00-08:00 submit zsh "$campaign/phase0/submit.sh" a3 baseline --size 800 --opacity-reset 3dgs lego:0
outcome "submit.sh: one 800 px fit at 22:00 is accepted" "$([[ $? == 0 ]] || cat "$T/out")"
refuse_submit "an unknown size" 2 zsh "$campaign/phase0/submit.sh" a4 baseline --size 600 lego:0
submit zsh "$campaign/phase0/submit.sh" s1 sizing smoke
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-sizing-s1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 "* ]] || bad="$bad; resources"
[[ $args == *"AOS_P0_FIT_SECONDS=3600 AOS_P1_SIZING_SECONDS=3600 $S/code/phase0/job.sh s1 sizing smoke " ]] || bad="$bad; entrypoint"
outcome "submit.sh sizing: the card, its own limit, the plan passed through" "${bad:+$bad: $args}"
refuse_submit "sizing with an unknown plan" 2 zsh "$campaign/phase0/submit.sh" s2 sizing everything
refuse_submit "sizing with two plans" 2 zsh "$campaign/phase0/submit.sh" s3 sizing smoke grid-1
submit zsh "$campaign/phase0/submit.sh" c1 calibrate 2
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-calibrate-c1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources {\"host_x\":0.001,\"vram_mib\":8500} --entrypoint-memory 17179869184 "* ]] || bad="$bad; resources"
[[ $args == *'"mode":"calibrate"'* ]] || bad="$bad; metadata"
[[ $args == *"AOS_P0_FIT_SECONDS=3600 AOS_P1_CALIBRATE_SECONDS=2100 $S/code/phase0/job.sh c1 calibrate 2 " ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CUDA_VISIBLE* ]] && bad="$bad; passes a key or a card"
outcome "submit.sh calibrate: the card, one limit for both (300 + 900 s a seed), the seeds passed through, no key" "${bad:+$bad: $args}"
refuse_submit "calibration with eleven seeds" 2 zsh "$campaign/phase0/submit.sh" c2 calibrate 11
submit zsh "$campaign/phase0/submit.sh" c5 calibrate 10 "$S/phase1/freeze/f2/lego-model.npz"
[[ $(ray_args) == *"$S/code/phase0/job.sh c5 calibrate 10 $S/phase1/freeze/f2/lego-model.npz "* ]]
outcome "submit.sh calibrate: the fitted model passed through" "$([[ $? == 0 ]] || ray_args)"
refuse_submit "calibration with a fitted model outside the scratch" 2 zsh "$campaign/phase0/submit.sh" c6 calibrate 10 /etc/lego-model.npz
refuse_submit "calibration with a relative fitted model" 2 zsh "$campaign/phase0/submit.sh" c7 calibrate 10 phase1/lego-model.npz
refuse_submit "calibration with a .. in the fitted model" 2 zsh "$campaign/phase0/submit.sh" c8 calibrate 10 "$S/phase1/../x.npz"
refuse_submit "calibration with three arguments" 2 zsh "$campaign/phase0/submit.sh" c9 calibrate 10 "$S/a.npz" x
submit zsh "$campaign/phase0/submit.sh" d1 graddiag 2 "$S/phase1/freeze/f2/lego-model.npz" "$S/phase0/runs/cal-f3/calibration/calibration.json"
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-graddiag-d1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 "* ]] || bad="$bad; no card"
[[ $args == *"AOS_P0_FIT_SECONDS=3600 AOS_P1_GRADDIAG_SECONDS=2100 $S/code/phase0/job.sh d1 graddiag 2 $S/phase1/freeze/f2/lego-model.npz $S/phase0/runs/cal-f3/calibration/calibration.json " ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CALIBRATE_SECONDS* ]] && bad="$bad; a key or the calibration's limit"
outcome "submit.sh graddiag: the card, 300 + 900 s a seed, the model and calibration passed through" "${bad:+$bad: $args}"
AOS_P1_GRADDIAG_SECONDS=5000 submit zsh "$campaign/phase0/submit.sh" d2 graddiag 1 "$S/m.npz"
[[ $(ray_args) == *"AOS_P1_GRADDIAG_SECONDS=5000 $S/code/phase0/job.sh d2 graddiag 1 $S/m.npz "* ]]
outcome "submit.sh graddiag: AOS_P1_GRADDIAG_SECONDS passes through" "$([[ $? == 0 ]] || ray_args)"
refuse_submit "graddiag without a fitted model" 2 zsh "$campaign/phase0/submit.sh" d3 graddiag 2
refuse_submit "graddiag with eleven seeds" 2 zsh "$campaign/phase0/submit.sh" d4 graddiag 11 "$S/m.npz"
refuse_submit "graddiag with a model outside the scratch" 2 zsh "$campaign/phase0/submit.sh" d5 graddiag 2 /etc/m.npz
refuse_submit "graddiag with a relative calibration" 2 zsh "$campaign/phase0/submit.sh" d6 graddiag 2 "$S/m.npz" c.json
refuse_submit "graddiag with a .. in the calibration" 2 zsh "$campaign/phase0/submit.sh" d7 graddiag 2 "$S/m.npz" "$S/a/../c.json"
refuse_submit "graddiag with four arguments" 2 zsh "$campaign/phase0/submit.sh" d8 graddiag 2 "$S/m.npz" "$S/c.json" x
submit zsh "$campaign/phase0/submit.sh" d9 graddiag 10 small "$S/phase0/runs/cal-f4/calibration/calibration.json"
[[ $(ray_args) == *"AOS_P1_GRADDIAG_SECONDS=9300 $S/code/phase0/job.sh d9 graddiag 10 small $S/phase0/runs/cal-f4/calibration/calibration.json "* ]]
outcome "submit.sh graddiag small: the word and the calibration passed through" "$([[ $? == 0 ]] || ray_args)"
submit zsh "$campaign/phase0/submit.sh" d10 graddiag 1 small
[[ $(ray_args) == *"$S/code/phase0/job.sh d10 graddiag 1 small "* ]]
outcome "submit.sh graddiag small without a calibration" "$([[ $? == 0 ]] || ray_args)"
refuse_submit "graddiag small with a calibration outside the scratch" 2 zsh "$campaign/phase0/submit.sh" d11 graddiag 1 small /etc/c.json
refuse_submit "graddiag small twice" 2 zsh "$campaign/phase0/submit.sh" d12 graddiag 1 small small
submit zsh "$campaign/phase0/submit.sh" fz1 freeze-fits f1 lego 0,1,2,3,4,5,6,7,8,9 0,1,2,3,4,5,6,7,8,9
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-freeze-fits-fz1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources {\"host_x\":0.001,\"vram_mib\":8500} --entrypoint-memory 17179869184 "* ]] || bad="$bad; resources"
[[ $args == *"$S/code/phase0/job.sh fz1 freeze-fits f1 lego 0,1,2,3,4,5,6,7,8,9 0,1,2,3,4,5,6,7,8,9 "* ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CUDA_VISIBLE* ]] && bad="$bad; passes a key or a card"
outcome "submit.sh freeze-fits: the card, the set, scene and seeds passed through, no key" "${bad:+$bad: $args}"
refuse_submit "freeze-fits on chair" 2 zsh "$campaign/phase0/submit.sh" fz2 freeze-fits f1 chair 0
submit zsh "$campaign/phase0/submit.sh" rs1 refspeed r1 "$S/a.npz" "$S/b.npz" "$S/c.npz" "$S/d.npz"
[[ $(ray_args) == *"AOS_P1_REFSPEED_SECONDS=3600 $S/code/phase0/job.sh rs1 refspeed r1 $S/a.npz $S/b.npz $S/c.npz $S/d.npz "* ]]
outcome "submit.sh refspeed: the set and the four models passed through, its limit" "$([[ $? == 0 ]] || ray_args)"
refuse_submit "refspeed with a model outside the scratch" 2 zsh "$campaign/phase0/submit.sh" rs2 refspeed r1 "$S/a.npz" "$S/b.npz" "$S/c.npz" /etc/d.npz
submit zsh "$campaign/phase0/submit.sh" fz3 freeze-fits f1 drums 0
[[ $(ray_args) == *"$S/code/phase0/job.sh fz3 freeze-fits f1 drums 0 "* ]]
outcome "submit.sh freeze-fits: drums passed through (decision 12)" "$([[ $? == 0 ]] || ray_args)"
submit zsh "$campaign/phase0/submit.sh" pf1 preflight p1 reference fp16
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-preflight-pf1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 "* ]] || bad="$bad; no GPU"
[[ $args == *"$S/code/phase0/job.sh pf1 preflight p1 reference fp16 "* ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CUDA_VISIBLE* ]] && bad="$bad; passes a key or a card"
outcome "submit.sh preflight: the card, the set and the cases passed through, no key" "${bad:+$bad: $args}"
refuse_submit "a bad preflight case" 2 zsh "$campaign/phase0/submit.sh" pf2 preflight p1 'x;y'
submit AOS_BIN=/opt/aos/bin/aos zsh "$campaign/phase0/submit.sh" pr1 preflight-rounds p1 reference
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-preflight-rounds-pr1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 "* ]] || bad="$bad; no GPU"
[[ $args == *"AOS_BIN=/opt/aos/bin/aos AOS_TET_PROBE_RAY_URL=http://ray.invalid:8265 $S/code/phase0/job.sh pr1 preflight-rounds p1 reference "* ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CUDA_VISIBLE* ]] && bad="$bad; passes a key or a card"
outcome "submit.sh preflight-rounds: the card, aos, the set and the rounds passed through, no key" "${bad:+$bad: $args}"
# The network case's places the coordinator must not reach: the dashboard, and the model endpoint when given.
submit AOS_BIN=/opt/aos/bin/aos AOS_LLM_BASE_URL=http://model.invalid:8000 zsh "$campaign/phase0/submit.sh" pr3 preflight-rounds p1 network
[[ $(ray_args) == *"AOS_BIN=/opt/aos/bin/aos AOS_TET_PROBE_RAY_URL=http://ray.invalid:8265 AOS_TET_PROBE_MODEL_URL=http://model.invalid:8000 $S/code/phase0/job.sh pr3 preflight-rounds p1 network "* ]]
outcome "submit.sh preflight-rounds: the dashboard's and the endpoint's addresses passed on for the network case" "$([[ $? == 0 ]] || ray_args)"
refuse_submit "preflight-rounds with an endpoint that is not one URL" 2 AOS_BIN=/opt/aos/bin/aos AOS_LLM_BASE_URL='http://x y' \
  zsh "$campaign/phase0/submit.sh" pr4 preflight-rounds p1 network
refuse_submit "preflight-rounds without aos" 2 zsh "$campaign/phase0/submit.sh" pr2 preflight-rounds p1
# The span campaign.sh checks before each scripted round (one round's outer limit, 8.2 h with the margins), not Part
# 1's 4.2 h: from 00:46 it crosses 06:00 (a preflight submitted then exited 8 in campaign.sh within a second).
NOW=2026-11-11T00:46:00-08:00 refuse_submit "preflight-rounds whose round would cross a window" 3 \
  AOS_BIN=/opt/aos/bin/aos zsh "$campaign/phase0/submit.sh" pr5 preflight-rounds p1 reference
# A live campaign: campaign.sh is the entrypoint, with aos, the endpoint and the key's file path; never a key.
live=(AOS_BIN=/opt/aos/bin/aos AOS_LLM_BASE_URL=http://model.invalid:8000 AOS_LLM_MODEL=org/model-x
      AOS_LLM_KEY_FILE=/node/keys/model.key)
submit "${live[@]}" zsh "$campaign/phase0/submit.sh" c1 campaign smoke-1 3
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-campaign-c1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources {\"host_x\":0.001,\"vram_mib\":8500} --entrypoint-memory 17179869184 "* ]] || bad="$bad; resources"
[[ $args == *"-- env AOS_CH13_SCRATCH=$S AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 AOS_BIN=/opt/aos/bin/aos AOS_LLM_BASE_URL=http://model.invalid:8000 AOS_LLM_MODEL=org/model-x AOS_LLM_KEY_FILE=/node/keys/model.key $S/code/campaign/campaign.sh smoke-1 3 " ]] || bad="$bad; entrypoint"
[[ $args == *AOS_LLM_API_KEY* || $args == *CUDA_VISIBLE* || $args == *AOS_TET_MODE* ]] && bad="$bad; passes a key, a card or a mode"
outcome "submit.sh campaign: campaign.sh with aos, the endpoint and the key's file path, live, no key" "${bad:+$bad: $args}"
submit "${live[@]}" AOS_TET_VARIANT=research zsh "$campaign/phase0/submit.sh" c9 campaign tet-5 3
[[ $(ray_args) == *" AOS_LLM_KEY_FILE=/node/keys/model.key AOS_TET_VARIANT=research $S/code/campaign/campaign.sh tet-5 3 " ]]
outcome "submit.sh campaign: AOS_TET_VARIANT=research passed on (tet-5)" "$([[ $? == 0 ]] || ray_args)"
refuse_submit "a campaign with an unknown variant" 2 "${live[@]}" AOS_TET_VARIANT=networked \
  zsh "$campaign/phase0/submit.sh" c10 campaign tet-5 3
refuse_submit "a campaign without aos" 2 env AOS_LLM_BASE_URL=http://model.invalid AOS_LLM_MODEL=m \
  AOS_LLM_KEY_FILE=/node/keys/model.key zsh "$campaign/phase0/submit.sh" c2 campaign smoke-1 3
refuse_submit "a campaign given a key instead of its file" 2 env AOS_BIN=/opt/aos/bin/aos \
  AOS_LLM_BASE_URL=http://model.invalid AOS_LLM_MODEL=m AOS_LLM_KEY_FILE=sk-not-a-path \
  zsh "$campaign/phase0/submit.sh" c3 campaign smoke-1 3
refuse_submit "a campaign's key file path with .." 2 env AOS_BIN=/opt/aos/bin/aos \
  AOS_LLM_BASE_URL=http://model.invalid AOS_LLM_MODEL=m AOS_LLM_KEY_FILE=/node/../etc/key \
  zsh "$campaign/phase0/submit.sh" c4 campaign smoke-1 3
refuse_submit "a campaign with no endpoint" 2 env AOS_BIN=/opt/aos/bin/aos AOS_LLM_MODEL=m \
  AOS_LLM_KEY_FILE=/node/keys/model.key zsh "$campaign/phase0/submit.sh" c5 campaign smoke-1 3
refuse_submit "a campaign whose base URL ends in /v1" 2 AOS_BIN=/opt/aos/bin/aos AOS_LLM_BASE_URL=http://model.invalid:8000/v1/ \
  AOS_LLM_MODEL=m AOS_LLM_KEY_FILE=/node/keys/model.key zsh "$campaign/phase0/submit.sh" c8 campaign smoke-1 3
refuse_submit "a campaign with no rounds" 2 "${live[@]}" zsh "$campaign/phase0/submit.sh" c6 campaign smoke-1
# One round's span, 9,840 s and the margins (2.8 h): from 03:30 Pacific it crosses 06:00; from 10:00 it does not.
NOW=2026-11-11T03:30:00-08:00 refuse_submit "a campaign round that would cross a window" 3 "${live[@]}" \
  zsh "$campaign/phase0/submit.sh" c7 campaign smoke-1 3
# sync.sh, in a throwaway git repository laid out as the real one (bench/tet-campaign beside workflows/), with
# ssh run here and rsync copying here (the host stripped): COMMIT names HEAD and the synced tree is HEAD, an
# untracked file left behind; a tracked change is refused; AOS_SYNC_DIRTY=1 copies the working tree, marked.
R=$T/syncrepo
for d in phase0 phase1 node reference campaign honest hqref tests; do
  mkdir -p "$R/bench/tet-campaign/$d"
  echo "# $d" > "$R/bench/tet-campaign/$d/keep.py"
done
mkdir -p "$R/workflows" "$T/syncbin" "$T/synced/code"
cp "$campaign/phase0/sync.sh" "$R/bench/tet-campaign/phase0/"
echo '{}' > "$R/workflows/tet-round.json"
echo '{"name": "research"}' > "$R/workflows/tet-round-research.json"
echo '{"name": "overlap"}' > "$R/workflows/tet-round-overlap.json"
echo "x = 1" > "$R/bench/tet-campaign/campaign/tracked.py"
git -C "$R" init -q && git -C "$R" add -A &&
  git -C "$R" -c user.name=t -c user.email=t@example.invalid commit -q -m init
head=$(git -C "$R" rev-parse HEAD)
echo "draft = 1" > "$R/bench/tet-campaign/campaign/draft.py"  # untracked
printf '#!/bin/bash\nshift\nexec bash -c "$1"\n' > "$T/syncbin/ssh"
printf '#!/bin/bash\necho "$*" >> "%s/rsync.log"\nexec /usr/bin/rsync "${@/#node:/}"\n' "$T" > "$T/syncbin/rsync"
chmod +x "$T/syncbin/"*
sync_run() { PATH="$T/syncbin:$PATH" AOS_CH13_HOST=node AOS_CH13_SCRATCH="$T/synced" "$@" zsh "$R/bench/tet-campaign/phase0/sync.sh" > "$T/out" 2>&1; }
sync_run env
got=$(cat "$T/synced/code/COMMIT" 2>/dev/null)
[[ $got == "{\"commit\": \"$head\", \"dirty\": false}" ]]
outcome "sync.sh: a clean tree's COMMIT names HEAD, not dirty" "$([[ $? == 0 ]] || echo "COMMIT: $got $(cat "$T/out")")"
bad=
[[ -f $T/synced/code/campaign/tracked.py && -f $T/synced/code/honest/keep.py && -f $T/synced/code/hqref/keep.py &&
   -f $T/synced/code/workflows/tet-round.json &&
   -f $T/synced/code/workflows/tet-round-research.json &&
   -f $T/synced/code/workflows/tet-round-overlap.json ]] ||
  bad="the tracked files did not arrive: $(cd "$T/synced/code" && find . -type f | sort | tr '\n' ' ')"
[[ -e $T/synced/code/campaign/draft.py ]] && bad="$bad; the untracked campaign/draft.py was synced"
[[ -x $T/synced/code/phase0/sync.sh ]] || bad="$bad; an executable lost its mode"
outcome "sync.sh: the synced tree is HEAD's, an untracked file left behind" "$bad"
echo "x = 2" > "$R/bench/tet-campaign/campaign/tracked.py"
rm -f "$T/synced/code/COMMIT"
sync_run env
outcome "sync.sh: a tracked change is refused without AOS_SYNC_DIRTY" "$([[ $? == 2 && ! -e $T/synced/code/COMMIT ]] || echo "it synced")"
sync_run env AOS_SYNC_DIRTY=1
got=$(cat "$T/synced/code/COMMIT" 2>/dev/null)
[[ $got == "{\"commit\": \"$head\", \"dirty\": true}" && $(cat "$T/synced/code/campaign/tracked.py") == "x = 2" &&
   -e $T/synced/code/campaign/draft.py ]]
outcome "sync.sh: AOS_SYNC_DIRTY=1 syncs the working tree, marked dirty" "$([[ $? == 0 ]] || echo "COMMIT: $got $(cat "$T/out")")"
NOW=2026-11-11T05:30:00-08:00 submit zsh "$campaign/phase0/submit.sh" c3 calibrate
outcome "submit.sh calibrate: refused at 05:30, the 2-seed limit's 39 min do not fit before 06:00" "$([[ $? == 3 ]] || echo "exit $?: $(cat "$T/out")")"
submit zsh "$campaign/phase0/submit.sh" c4 calibrate 10
[[ $(ray_args) == *"AOS_P1_CALIBRATE_SECONDS=9300 $S/code/phase0/job.sh c4 calibrate 10 "* ]]
outcome "submit.sh calibrate: 10 seeds get 300 + 9,000 s" "$([[ $? == 0 ]] || ray_args)"
submit zsh "$campaign/phase0/submit.sh" e1 build gsplat
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-build-e1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-cpus 4 --entrypoint-resources {\"host_x\":0.001} --entrypoint-memory 17179869184 "* ]] || bad="$bad; resources"
[[ $args == *num-gpus* ]] && bad="$bad; asks for a GPU"
[[ $args == *"-- env AOS_CH13_SCRATCH=$S AOS_BUILD_SECONDS=7200 CONDA=/node/anaconda3/bin/conda $S/code/phase0/env/build_job.sh e1 gsplat " ]] || bad="$bad; entrypoint"
outcome "submit.sh build: no GPU, 4 CPUs, 16 GiB, the host resource alone" "${bad:+$bad: $args}"
submit AOS_RAY_MEMORY=8589934592 zsh "$campaign/phase0/submit.sh" e2 build tet
[[ $(ray_args) == *"--entrypoint-memory 8589934592 "* ]]
outcome "submit.sh: AOS_RAY_MEMORY overrides the 16 GiB default" "$([[ $? == 0 ]] || echo "$(ray_args)")"
refuse_submit "more VRAM" 2 AOS_RAY_RESOURCES='{"host_x":0.001,"vram_mib":9000}' zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "no host resource" 2 AOS_RAY_RESOURCES='{"vram_mib":8500}' zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "an extra resource" 2 AOS_RAY_RESOURCES='{"host_x":0.001,"vram_mib":8500,"other":1}' zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a card name with a space" 2 "AOS_GPU_NAME=RTX 2080 Ti" zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a relative scratch" 2 AOS_CH13_SCRATCH=scratch zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a bad mode" 2 zsh "$campaign/phase0/submit.sh" p2 live
refuse_submit "a quoted fit" 2 zsh "$campaign/phase0/submit.sh" p2 baseline 'lego:0;rm'
refuse_submit "memory that is not a number" 2 AOS_RAY_MEMORY=16G zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a build of something else" 2 zsh "$campaign/phase0/submit.sh" p2 build everything
refuse_submit "toolchain with arguments" 2 zsh "$campaign/phase0/submit.sh" p2 toolchain lego:0
refuse_submit "a tet build with no CONDA" 2 CONDA= zsh "$campaign/phase0/submit.sh" p2 build tet
refuse_submit "a gsplat build with a relative CONDA" 2 CONDA=conda zsh "$campaign/phase0/submit.sh" p2 build gsplat
submit CONDA= zsh "$campaign/phase0/submit.sh" e3 build lpips-weights
[[ $(ray_args) == *"AOS_BUILD_SECONDS=7200 $S/code/phase0/env/build_job.sh e3 lpips-weights "* ]]
outcome "submit.sh: lpips-weights needs no CONDA" "$([[ $? == 0 ]] || echo "$(ray_args)")"
submit zsh "$campaign/phase0/submit.sh" dd1 data 1AbCdEfGhIjKlMnOpQrStUvWx
bad= args=$(ray_args)
[[ $args == *"--submission-id ch13-p0-data-dd1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-cpus 2 --entrypoint-resources {\"host_x\":0.001} --entrypoint-memory 4294967296 "* ]] || bad="$bad; resources"
[[ $args == *num-gpus* ]] && bad="$bad; asks for a GPU"
[[ $args == *"-- env AOS_CH13_SCRATCH=$S AOS_DATASTORE=/node/datastore $S/code/phase0/data/data_job.sh dd1 1AbCdEfGhIjKlMnOpQrStUvWx " ]] || bad="$bad; entrypoint"
outcome "submit.sh data: no GPU, 2 CPUs, 4 GiB, the host resource alone, the DataStore on the node" "${bad:+$bad: $args}"
refuse_submit "data with no DataStore" 2 AOS_DATASTORE= zsh "$campaign/phase0/submit.sh" p2 data 1AbCdEfGhIjKlMnOpQrStUvWx
refuse_submit "data with no Drive id" 2 zsh "$campaign/phase0/submit.sh" p2 data
NOW=2026-11-11T07:30:00-08:00 refuse_submit "data at 07:30, which would cross 08:55" 3 zsh "$campaign/phase0/submit.sh" p2 data 1AbCdEfGhIjKlMnOpQrStUvWx
submit zsh "$campaign/phase0/submit.sh" dd2 data 1AbCdEfGhIjKlMnOpQrStUvWx --license-id 1PHCpUEbjsrSyDEqXk2kzBMqL7tuSU7t0
[[ $(ray_args) == *"data_job.sh dd2 1AbCdEfGhIjKlMnOpQrStUvWx --license-id 1PHCpUEbjsrSyDEqXk2kzBMqL7tuSU7t0 " ]]
outcome "submit.sh data: --license-id goes to data_job.sh" "$([[ $? == 0 ]] || echo "$(ray_args)")"
refuse_submit "data with --license-id and no id" 2 zsh "$campaign/phase0/submit.sh" p2 data 1AbCdEfGhIjKlMnOpQrStUvWx --license-id
refuse_submit "data with a license id that is not a Drive id" 2 zsh "$campaign/phase0/submit.sh" p2 data 1AbCdEfGhIjKlMnOpQrStUvWx --license-id ../x
refuse_submit "data with something else after the id" 2 zsh "$campaign/phase0/submit.sh" p2 data 1AbCdEfGhIjKlMnOpQrStUvWx extra arg

# Each entrypoint as Ray runs it: the command line after --, run by a shell with a clean environment
# and PATH=/usr/bin:/bin. No bash prefix, no conda on PATH. Only GNU timeout (and, on a Mac, sha256sum),
# which the node has in /usr/bin, come from a directory of their own.
R=$T/ray-node
mkdir -p "$R/code" "$R/gnu" "$R/home"
cp -R "$campaign/phase0" "$campaign/node" "$campaign/reference" "$R/code/"
[[ -z $REAL_TIMEOUT ]] && cp "$T/bin/timeout" "$R/gnu/timeout"
command -v sha256sum > /dev/null && [[ ! -x /usr/bin/sha256sum ]] && ln -s "$(command -v sha256sum)" "$R/gnu/sha256sum"
mkdir -p "$R/conda/bin"
cat > "$R/conda/bin/conda" <<'STUB'
#!/bin/bash
case "$1" in --version) echo conda 24.0.0; exit 0 ;; list) echo @EXPLICIT; exit 0 ;; esac
while [[ $1 != -p ]]; do shift; done
p=$2
mkdir -p "$p/bin" "$p/targets/x86_64-linux/include" "$p/targets/x86_64-linux/lib"
touch "$p/targets/x86_64-linux/include/cuda_runtime.h" "$p/targets/x86_64-linux/lib/libcudart.so.12"
printf '#!/bin/bash
echo release 12.8
' > "$p/bin/nvcc"
printf '#!/bin/bash
echo 1.11.1
' > "$p/bin/ninja"
printf '#!/bin/bash
exit 0
' > "$p/bin/python"
chmod +x "$p/bin/"*
STUB
chmod +x "$R/conda/bin/conda"
as_ray() {
  local args
  args=$(awk 'found { printf "%s ", $0 } $0 == "--" { found = 1 }' "$STUB_LOG/ray-args")
  env -i HOME="$R/home" PATH=/usr/bin:/bin AOS_P0_EXTRA_PATH="$R/gnu" /bin/sh -c "$args" > "$T/out" 2>&1
}
for target in lpips-weights tet; do
  submit AOS_CH13_SCRATCH="$R" CONDA="$R/conda/bin/conda" AOS_P0_NOW= zsh "$campaign/phase0/submit.sh" "ray-$target" build "$target"
  if [[ ! -e $STUB_LOG/ray-args ]]; then skip "as Ray runs it: build $target (refused now: $(tail -1 "$T/out"))"; continue; fi
  as_ray
  status=$?
  if [[ $target == tet ]]; then
    bad=
    (( status == 0 )) || bad="exit $status"
    compgen -G "$R/envs/locks/tet/*/build.json" > /dev/null || bad="$bad; no locks"
    outcome "as Ray runs it: build_job.sh starts, finds conda by CONDA alone, builds the tet env" "$bad"
  else
    # No tet env here, so build_env.sh refuses: what matters is that the entrypoint ran.
    outcome "as Ray runs it: build_job.sh lpips-weights starts without CONDA" "$([[ $status == 2 ]] && grep -q "build the tet env first" "$R/phase0/builds/ray-lpips-weights/build.log" || echo "exit $status")"
  fi
done
submit AOS_CH13_SCRATCH="$R" AOS_DATASTORE="$T/ds" AOS_P0_NOW= zsh "$campaign/phase0/submit.sh" ray-data data 1AbCdEfGhIjKlMnOpQrStUvWx
if [[ -e $STUB_LOG/ray-args ]]; then
  as_ray
  outcome "as Ray runs it: data_job.sh starts and unpacks" "$([[ $? == 0 && -r $R/data/nerf_synthetic/lego/transforms_train.json ]] || echo "exit; $(tail -2 "$T/out")")"
else
  skip "as Ray runs it: data (refused now: $(tail -1 "$T/out"))"
fi
for mode in toolchain baseline; do
  submit AOS_CH13_SCRATCH="$R" AOS_P0_NOW= zsh "$campaign/phase0/submit.sh" "ray-$mode" $mode
  if [[ ! -e $STUB_LOG/ray-args ]]; then skip "as Ray runs it: $mode (refused now)"; continue; fi
  as_ray
  status=$?
  # With no card, the job.sh that starts stops at the node check (3), or for baseline at the missing
  # data (2); 126 or 127 would mean it never started.
  outcome "as Ray runs it: job.sh $mode starts (exit $status)" "$([[ $status == 2 || $status == 3 || $status == 8 ]] || echo "exit $status: $(tail -2 "$T/out")")"
done
# Ray execs each entrypoint, so git must record it as executable.
if git -C "$campaign" rev-parse --git-dir > /dev/null 2>&1; then
  bad=
  for script in phase0/job.sh phase0/env/build_job.sh phase0/data/data_job.sh; do
    mode=$(git -C "$campaign" ls-files -s "$script" | cut -d' ' -f1)
    [[ $mode == 100755 ]] || bad="$bad $script is ${mode:-not in git}"
  done
  outcome "every script submit.sh hands to Ray is 100755 in git" "$bad"
else
  skip "git modes of the entrypoints (not a git checkout)"
fi
NOW=2026-11-11T05:40:00-08:00 refuse_submit "a toolchain job at 05:40, which would cross 06:00" 3 zsh "$campaign/phase0/submit.sh" p2 toolchain
NOW=2026-11-12T00:30:00-08:00 refuse_submit "six fits (6.3 h) at 00:30, which would cross 06:00" 3 zsh "$campaign/phase0/submit.sh" p2 baseline
grep -q "start 2026-11-12 09:10:00 PST" "$T/out"
outcome "submit.sh says when the refused job could start" "$([[ $? == 0 ]] || echo "no start given")"
NOW=2026-11-11T23:00:00-08:00 submit zsh "$campaign/phase0/submit.sh" p3 baseline lego:0
outcome "submit.sh: one fit at 23:00 is fine" "$([[ -e $STUB_LOG/ray-args ]] || echo "refused")"
fi

# build_env.sh, dry: the commands it would run.
build() { env AOS_CH13_SCRATCH="$T/benv" AOS_ENV_DRY_RUN=1 CONDA=conda "$@" > "$T/out" 2>&1; }
build bash "$campaign/phase0/env/build_env.sh" gsplat
status=$? bad=
(( status == 0 )) || bad="exit $status"
grep -q "conda create -y -p $T/benv/envs/gsplat --override-channels -c conda-forge python=3.11 cuda-version=12.8 cuda-nvcc" "$T/out" || bad="$bad; conda"
grep -q "install --no-cache-dir --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1" "$T/out" || bad="$bad; torch"
grep -q "install --no-cache-dir --disable-pip-version-check --no-deps setuptools==80.9.0 wheel==0.45.1 numpy==2.2.6 .* jaxtyping==0.2.36 typeguard==2.13.3 rich==13.9.4" "$T/out" || bad="$bad; pinned deps without resolution"
grep -q -- "--no-deps --no-build-isolation --no-binary=gsplat gsplat==1.5.3" "$T/out" || bad="$bad; gsplat"
grep -q "from gsplat import csrc" "$T/out" || bad="$bad; no check of the compiled extension"
grep -q "pip check" "$T/out" || bad="$bad; no pip check"
grep -q "write locks to $T/benv/envs/locks/gsplat/[0-9]*T[0-9]*Z" "$T/out" || bad="$bad; locks not in a dated directory"
outcome "build_env.sh gsplat: CUDA 12.8, torch from cu128, every other package pinned with --no-deps, gsplat built and checked" "$bad"
build bash "$campaign/phase0/env/build_env.sh" tet
grep -q gsplat "$T/out"
outcome "build_env.sh tet: no gsplat" "$([[ $? != 0 ]] || echo "gsplat in the tet env")"
mkdir -p "$T/benv/envs/tet"
build bash "$campaign/phase0/env/build_env.sh" tet
outcome "build_env.sh refuses an existing env" "$([[ $? == 2 ]] || echo "it did not refuse")"
build bash "$campaign/phase0/env/build_env.sh" gsplat --from-lock "$T/nolock"
outcome "build_env.sh refuses a missing lock" "$([[ $? == 2 ]] || echo "it did not refuse")"
build bash "$campaign/phase0/env/build_env.sh" lpips-weights
grep -q "TORCH_HOME=$T/benv/torch-home .*load_state_dict_from_url.*check_hash=True.* https://download.pytorch.org/models/vgg16-397923af.pth" "$T/out"
outcome "build_env.sh lpips-weights: into scratch's TORCH_HOME, hash checked" "$([[ $? == 0 ]] || echo missing)"
build bash "$campaign/phase0/env/build_env.sh" everything
outcome "build_env.sh refuses an unknown target" "$([[ $? == 2 ]] || echo "it did not refuse")"
mkdir -p "$T/envcopy"
cp "$campaign/phase0/env/build_env.sh" "$T/envcopy/"
sed 's|^GSPLAT_SOURCE=.*|GSPLAT_SOURCE=git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3|' \
  "$campaign/phase0/env/versions.env" > "$T/envcopy/versions.env"
rm -rf "$T/benv/envs"
build bash "$T/envcopy/build_env.sh" gsplat
status=$?
grep -q "from PyPI" "$T/out"
outcome "build_env.sh refuses gsplat from GitHub" "$([[ $status == 2 && $? == 0 ]] || echo "exit $status")"

# build_env.sh for real, with a conda that lays out conda-forge's CUDA 12 and a python that records pip.
cat > "$T/conda" <<STUB
#!/bin/bash
case "\$1" in
  --version) echo "conda 24.0.0"; exit 0 ;;
  list) echo "@EXPLICIT"; echo "https://conda.invalid/pkg-\${STUB_LOCK_TAG:-1}.conda"; exit 0 ;;
esac
echo "CONDA_PKGS_DIRS=\${CONDA_PKGS_DIRS-}" >> "\$STUB_LOG/conda"
while [[ \$1 != -p ]]; do shift; done
p=\$2
mkdir -p "\$p/bin" "\$p/targets/x86_64-linux/include" "\$p/targets/x86_64-linux/lib"
[[ -z \${STUB_NO_HEADERS:-} ]] && touch "\$p/targets/x86_64-linux/include/cuda_runtime.h"
touch "\$p/targets/x86_64-linux/lib/libcudart.so.12"
printf '#!/bin/bash\necho "Cuda compilation tools, release 12.8, V12.8.93"\n' > "\$p/bin/nvcc"
printf '#!/bin/bash\necho 1.11.1\n' > "\$p/bin/ninja"
cat > "\$p/bin/python" <<'PY'
#!/bin/bash
echo "\$* PATH=\$PATH MAX_JOBS=\${MAX_JOBS-} CUDA_INC_PATH=\${CUDA_INC_PATH-}" >> "\$STUB_LOG/pip"
case "\$*" in
  *"from gsplat import csrc"*) [[ -n \${STUB_NO_EXT:-} ]] && exit 1; echo ok ;;
  *"pip freeze"*) echo "torch==2.7.1+cu128"; echo "gsplat==1.5.3" ;;
  *"pip list"*) echo "[]" ;;
esac
exit 0
PY
chmod +x "\$p/bin/"*
STUB
chmod +x "$T/conda"
real_build() { rm -f "$STUB_LOG/pip" "$STUB_LOG/conda"; env AOS_CH13_SCRATCH="$1" CONDA="$T/conda" "${@:2}" > "$T/out" 2>&1; }
real_build "$T/r1" bash "$campaign/phase0/env/build_env.sh" gsplat
status=$? bad=
(( status == 0 )) || bad="exit $status"
lock=$(ls -d "$T/r1/envs/locks/gsplat/"*/ 2>/dev/null | head -1)
[[ -s $lock/pip.lock && -s $lock/conda.lock && -s $lock/build.json ]] || bad="$bad; no locks"
grep -q "no-binary=gsplat gsplat==1.5.3 PATH=$T/r1/envs/gsplat/bin:.* MAX_JOBS=3 CUDA_INC_PATH=$T/r1/envs/gsplat/targets/x86_64-linux/include" "$STUB_LOG/pip" || bad="$bad; gsplat built without the env's PATH, MAX_JOBS=3 or CUDA_INC_PATH"
grep -qx "CONDA_PKGS_DIRS=$T/r1/conda-pkgs" "$STUB_LOG/conda" || bad="$bad; conda's cache is not in scratch"
grep -q '"max_jobs": 3' "$lock/build.json" || bad="$bad; build.json"
outcome "build_env.sh gsplat: builds with the env's ninja, conda-forge's CUDA layout, 3 jobs, its own package cache; writes locks" "$bad"
before=$(cat "$lock"/*)
sleep 1
rm -rf "$T/r1/envs/gsplat"
STUB_LOCK_TAG=2 real_build "$T/r1" bash "$campaign/phase0/env/build_env.sh" gsplat --from-lock "$lock"
status=$? bad=
(( status == 0 )) || bad="exit $status"
[[ $(cat "$lock"/*) == "$before" ]] || bad="$bad; the lock it read changed"
[[ $(ls -d "$T/r1/envs/locks/gsplat/"*/ | wc -l) -eq 2 ]] || bad="$bad; no new lock directory"
outcome "build_env.sh --from-lock writes new locks beside the one it read, never over it" "$bad"
real_build "$T/r2" STUB_NO_HEADERS=1 bash "$campaign/phase0/env/build_env.sh" tet
status=$?
grep -q "no cuda_runtime.h" "$T/out" && [[ ! -e $STUB_LOG/pip ]]
outcome "build_env.sh stops before pip when conda's CUDA headers are missing" "$([[ $status == 1 && $? == 0 ]] || echo "exit $status")"
mkdir -p "$T/lock"
printf 'torch==2.7.1\ngsplat @ git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3\n' > "$T/lock/pip.lock"
touch "$T/lock/conda.lock"
real_build "$T/r3" bash "$campaign/phase0/env/build_env.sh" gsplat --from-lock "$T/lock"
status=$?
grep -q "not a PyPI pin" "$T/out" && [[ ! -e $T/r3/envs/gsplat ]]
outcome "build_env.sh refuses a lock whose gsplat comes from GitHub, before building anything" "$([[ $status == 2 && $? == 0 ]] || echo "exit $status")"
real_build "$T/r4" STUB_NO_EXT=1 bash "$campaign/phase0/env/build_env.sh" gsplat
status=$? bad=
(( status == 1 )) || bad="exit $status"
grep -q "did not build from gsplat==1.5.3. Stopping" "$T/out" || bad="$bad; no reason given"
[[ -e $T/r4/envs/locks ]] && bad="$bad; it wrote locks"
outcome "build_env.sh stops when gsplat's extension did not build, and writes no locks" "$bad"

# fetch_dataset.py is tested in test_fetch.py, against a local HTTP server.

echo "$n passed or failed, $skipped skipped"
(( failed == 0 )) && echo "all $n passed"
exit $failed
