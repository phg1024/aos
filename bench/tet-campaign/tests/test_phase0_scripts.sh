#!/bin/bash
# Tests job.sh, submit.sh, node/health.sh, build_env.sh and fetch_dataset.sh with stubs of nvidia-smi,
# timeout, sleep, the envs' pythons, Ray, conda and curl. Nothing here touches a GPU or the network.
# Usage: test_phase0_scripts.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
campaign=$(dirname "$here")
T=$(mktemp -d "${TMPDIR:-/tmp}/aos-p0-test.XXXXXX")
leftover=
trap 'kill $leftover 2>/dev/null; rm -rf "$T"' EXIT
failed=0 n=0
outcome() {
  n=$((n + 1))
  if [[ -n $2 ]]; then echo "FAIL $1: $2"; sed 's/^/  /' "$T/out"; failed=1; else echo "ok   $1"; fi
}

# The node: code in <scratch>/code as sync.sh lays it out, data and LPIPS weights in place.
S=$T/scratch
mkdir -p "$S/code" "$T/bin" "$S/torch-home/hub/checkpoints"
cp -R "$campaign/phase0" "$campaign/node" "$campaign/reference" "$S/code/"
touch "$S/torch-home/hub/checkpoints/vgg16-397923af.pth"
for scene in lego ficus ship drums; do
  mkdir -p "$S/data/nerf_synthetic/$scene"
  echo '{}' > "$S/data/nerf_synthetic/$scene/transforms_train.json"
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
cat > "$T/bin/timeout" <<'STUB'
#!/bin/bash
while [[ $1 == --* ]]; do shift; done
shift
exec "$@"
STUB
cat > "$T/bin/sleep" <<'STUB'
#!/bin/bash
echo "$1" >> "$STUB_LOG/slept"
STUB
# Both envs' python: records each call; fakes the toolchain check and the fits, runs the rest for real.
for env in tet gsplat; do
  mkdir -p "$S/envs/$env/bin"
  cat > "$S/envs/$env/bin/python" <<STUB
#!/bin/bash
script=\$(basename "\$2")
echo "$env \$script CUDA_HOME=\${CUDA_HOME-} \${*:3}" >> "\$STUB_LOG/calls"
case \$script in
  toolchain_check.py)
    echo '{"passed": true}'
    [[ \${STUB_TOOLCHAIN_FAIL:-} == $env ]] && exit 1
    exit 0 ;;
  train_blender.py)
    while (( \$# )); do case \$1 in --out) out=\$2 ;; --scene-dir) scene=\$(basename "\$2") ;; --seed) seed=\$2 ;; esac; shift; done
    if [[ \${STUB_FIT_FAIL:-} == \$scene ]]; then
      printf '{"scene": "%s", "seed": %s, "error": "RuntimeError: stub"}\n' "\$scene" "\$seed" > "\$out"; exit 1
    fi
    /usr/bin/python3 -I -c '
import json, sys
scene, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ev = {"psnr": 30.0 + seed, "ssim": 0.95, "lpips_vgg": 0.05, "lpips_vgg_3dgs": 0.06, "train_seconds": 300.0, "render_ms_median": 2.5,
      "gaussians": 200000, "peak_reserved_mib": 3000.0}
v = {"gsplat": "1.5.3", "torch": "2.7.1", "torch_cuda": "12.8", "lpips": "0.1.4", "driver": "595.99.02", "gpu": "card"}
json.dump({"scene": scene, "seed": seed, "versions": v, "nvml_peak_mib": 3500,
           "evals": [dict(ev, step=7000), dict(ev, step=30000)]}, open(out, "w"))' "\$scene" "\$seed" "\$out" ;;
  *) exec /usr/bin/python3 "\$@" ;;
esac
STUB
done
chmod +x "$T/bin/"* "$S/envs/"*/bin/python
export STUB_LOG=$T/log
mkdir -p "$STUB_LOG"

job() {
  rm -f "$STUB_LOG/calls" "$STUB_LOG/slept"
  env AOS_CH13_SCRATCH="$S" AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 AOS_P0_EXTRA_PATH="$T/bin" \
    CUDA_VISIBLE_DEVICES=${CVD-GPU-aaaa} AOS_P0_NOW=${NOW:-2026-11-11T10:00:00-08:00} \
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
  fi
  outcome "job.sh: $title" "$bad"
}

expect_job "toolchain passes in both envs" 0 tc1 -- toolchain
bad=
grep -q "^tet toolchain_check.py CUDA_HOME=$S/envs/tet --gpu-name RTX_2080_Ti --build-dir $S/phase0/runs/tc1/ext-tet\$" "$STUB_LOG/calls" || bad="tet call: $(cat "$STUB_LOG/calls")"
grep -q "^gsplat toolchain_check.py CUDA_HOME=$S/envs/gsplat .* --gsplat\$" "$STUB_LOG/calls" || bad="$bad; gsplat call"
[[ -s $S/phase0/runs/tc1/toolchain-tet.json && -s $S/phase0/runs/tc1/toolchain-gsplat.json ]] || bad="$bad; no reports"
grep -q "health=ok" "$S/phase0/runs/tc1/health.txt" || bad="$bad; no health record"
outcome "job.sh: toolchain calls each env with its own CUDA_HOME, gsplat with --gsplat" "$bad"
expect_job "a failed toolchain check fails the job" 6 tc2 STUB_TOOLCHAIN_FAIL=gsplat -- toolchain

expect_job "the default baseline" 0 b1 -- baseline
bad=
fits=$(grep -o 'train_blender.py.*' "$STUB_LOG/calls" | sed -E 's/.*nerf_synthetic\/([a-z]+) --seed ([0-9]+).*/\1:\2/' | tr '\n' ' ')
[[ $fits == "lego:0 lego:1 lego:2 ficus:0 ship:0 drums:0 " ]] || bad="fits were: $fits"
grep -q "^gsplat summarize.py" "$STUB_LOG/calls" || bad="$bad; no summary"
grep -qF "| lego | 7000 | 0,1,2 | 31.00 ± 1.00 |" "$S/phase0/runs/b1/summary.md" || bad="$bad; summary.md: $(head -3 "$S/phase0/runs/b1/summary.md")"
[[ $(grep -c "health=ok" "$S/phase0/runs/b1/health.txt") == 6 ]] || bad="$bad; not one node check per fit"
[[ -e $STUB_LOG/slept ]] && bad="$bad; it waited outside any window"
outcome "job.sh: the default baseline fits lego three times and the others once, checks the node before each, summarizes" "$bad"
expect_job "a failed fit fails the job but not the other fits" 7 b2 STUB_FIT_FAIL=ficus -- baseline lego:0 ficus:0 ship:0
bad=
[[ -s $S/phase0/runs/b2/ship-s0.json ]] || bad="the fit after the failure did not run"
grep -q "FAILED ficus-s0.json" "$S/phase0/runs/b2/summary.md" || bad="$bad; the summary lacks the failure"
outcome "job.sh: the fits after a failed one still run, and the summary names it" "$bad"
expect_job "fits named on the command line" 0 b3 -- baseline drums:4
[[ $(grep -c train_blender "$STUB_LOG/calls") == 1 ]] && grep -q "drums --seed 4" "$STUB_LOG/calls"
outcome "job.sh: only the named fit runs" "$([[ $? == 0 ]] || echo "calls: $(cat "$STUB_LOG/calls")")"
expect_job "a fit that is not scene:seed" 2 b4 -- baseline chair:0
expect_job "a scene with no data" 2 b5 -- baseline lego:0 lego
mv "$S/torch-home/hub/checkpoints/vgg16-397923af.pth" "$T/vgg"
expect_job "no LPIPS backbone" 2 b6 -- baseline lego:0
mv "$T/vgg" "$S/torch-home/hub/checkpoints/vgg16-397923af.pth"
NOW=2026-11-11T05:30:00-08:00 expect_job "inside a quiet window" 0 w1 -- baseline lego:0
[[ $(cat "$STUB_LOG/slept" 2>/dev/null) == 5400 ]]
outcome "job.sh: a one-hour fit at 05:30 waits until 07:00" "$([[ $? == 0 ]] || echo "slept: $(cat "$STUB_LOG/slept" 2>/dev/null)")"
expect_job "a bad run name" 2 Bad_Name -- baseline
expect_job "a bad mode" 2 m1 -- train

before=$(cat "$S/phase0/runs/b1/job.ended")
expect_job "a used run name" 5 b1 -- baseline
[[ $(cat "$S/phase0/runs/b1/job.ended") == "$before" ]]
outcome "job.sh: a used run name is refused and its run is untouched" "$([[ $? == 0 ]] || echo "job.ended changed")"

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
mkdir -p "$S/phase0/runs/old"
bash -c 'exec -a "$0" sleep 30' "$S/phase0/runs/old/train" &
leftover=$!
sleep 0.3
health_case "a process from an earlier run survives"
kill "$leftover" 2>/dev/null; wait "$leftover" 2>/dev/null; leftover=
grep -q "processes from an earlier run survive" "$S/phase0/runs/h$n/health.txt" 2>/dev/null ||
  grep -rq "processes from an earlier run survive" "$S/phase0/runs/"h*/health.txt
outcome "health.sh names the leftover process" "$([[ $? == 0 ]] || echo "no reason recorded")"

# submit.sh: what Ray is asked to run.
cat > "$T/ray" <<'STUB'
#!/bin/bash
printf '%s\n' "$@" > "$STUB_LOG/ray-args"
STUB
chmod +x "$T/ray"
submit() {
  rm -f "$STUB_LOG/ray-args"
  env AOS_RAY="$T/ray" AOS_RAY_ADDRESS=http://ray.invalid:8265 AOS_RAY_RESOURCES='{"host_x":0.001,"vram_mib":8500}' \
    AOS_CH13_SCRATCH="$S" AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 "$@" > "$T/out" 2>&1
}
submit zsh "$campaign/phase0/submit.sh" p1 baseline lego:0 ficus:0
bad=
args=$(tr '\n' ' ' < "$STUB_LOG/ray-args" 2>/dev/null)
[[ $args == *"--submission-id ch13-p0-baseline-p1 "* ]] || bad="submission id"
[[ $args == *"--entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources {\"host_x\":0.001,\"vram_mib\":8500} "* ]] || bad="$bad; resources"
[[ $args == *'"name":"p1","owner":"aos","chapter":"13","phase":"0","mode":"baseline"'* ]] || bad="$bad; metadata"
[[ $args == *"-- env AOS_CH13_SCRATCH=$S AOS_GPU_NAME=RTX_2080_Ti AOS_EXPECT_DRIVER=595.99.02 $S/code/phase0/job.sh p1 baseline lego:0 ficus:0 " ]] || bad="$bad; entrypoint"
[[ $args == *KEY* || $args == *CUDA_VISIBLE* ]] && bad="$bad; passes a key or a card"
outcome "submit.sh: one GPU, 8 CPUs, the resources, a readable id and metadata, plain words only" "${bad:+$bad: $args}"
refuse_submit() {
  local title=$1; shift
  submit "$@"
  local status=$? bad=
  (( status == 2 )) || bad="exit $status"
  [[ -e $STUB_LOG/ray-args ]] && bad="$bad; Ray was called"
  outcome "submit.sh refuses $title" "$bad"
}
refuse_submit "more VRAM" AOS_RAY_RESOURCES='{"host_x":0.001,"vram_mib":9000}' zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "no host resource" AOS_RAY_RESOURCES='{"vram_mib":8500}' zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "an extra resource" AOS_RAY_RESOURCES='{"host_x":0.001,"vram_mib":8500,"other":1}' zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a card name with a space" "AOS_GPU_NAME=RTX 2080 Ti" zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a relative scratch" AOS_CH13_SCRATCH=scratch zsh "$campaign/phase0/submit.sh" p2 baseline
refuse_submit "a bad mode" zsh "$campaign/phase0/submit.sh" p2 live
refuse_submit "a quoted fit" zsh "$campaign/phase0/submit.sh" p2 baseline 'lego:0;rm'

# build_env.sh, dry: the commands it would run.
build() { env AOS_CH13_SCRATCH="$T/benv" AOS_ENV_DRY_RUN=1 CONDA=conda "$@" > "$T/out" 2>&1; }
build bash "$campaign/phase0/env/build_env.sh" gsplat
status=$? bad=
(( status == 0 )) || bad="exit $status"
grep -q "conda create -y -p $T/benv/envs/gsplat --override-channels -c conda-forge python=3.11 cuda-version=12.8 cuda-nvcc" "$T/out" || bad="$bad; conda"
grep -q "install --no-cache-dir --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1" "$T/out" || bad="$bad; torch"
grep -q -- "--no-build-isolation --no-binary=gsplat gsplat==1.5.3" "$T/out" || bad="$bad; gsplat"
grep -q "from gsplat import csrc" "$T/out" || bad="$bad; no check of the compiled extension"
outcome "build_env.sh gsplat: conda's CUDA 12.8, torch from cu128, gsplat built and checked" "$bad"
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

# fetch_dataset.sh with a stub curl that writes a sparse file of STUB_BYTES, a zip's end record last unless STUB_NOTZIP.
mkdir -p "$T/curlbin" "$T/store"
cat > "$T/curlbin/curl" <<'STUB'
#!/bin/bash
while (( $# )); do [[ $1 == --output ]] && out=$2; [[ $1 == https://* ]] && echo "$1" > "$STUB_LOG/url"; shift; done
/usr/bin/python3 -I -c '
import os, sys
out, size, notzip = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
with open(out, "wb") as f:
    f.truncate(size - 22)
    f.seek(size - 22)
    f.write(b"\0" * 22 if notzip else b"PK\x05\x06" + b"\0" * 18)' "$out" "$STUB_BYTES" "${STUB_NOTZIP:-0}"
STUB
chmod +x "$T/curlbin/curl"
fetch() { env PATH="$T/curlbin:$PATH" AOS_DATASTORE="$T/store" "$@" bash "$campaign/phase0/data/fetch_dataset.sh" "${id:-1AbCdEfGhIjKlMnOpQrStUvWx}" > "$T/out" 2>&1; }
fetch STUB_BYTES=5000
outcome "fetch_dataset.sh refuses a download of the wrong size" "$([[ $? == 1 && ! -e $T/store/nerf_synthetic.zip ]] || echo "it was accepted")"
fetch STUB_BYTES=1180000000 STUB_NOTZIP=1
outcome "fetch_dataset.sh refuses a file that is not a zip" "$([[ $? == 1 && ! -e $T/store/nerf_synthetic.zip ]] || echo "it was accepted")"
fetch STUB_BYTES=1180000000
status=$? bad=
(( status == 0 )) || bad="exit $status"
grep -q '"bytes": 1180000000' "$T/store/nerf_synthetic.json" 2>/dev/null || bad="$bad; no record"
grep -qx 'https://drive.usercontent.google.com/download?id=1AbCdEfGhIjKlMnOpQrStUvWx&export=download&confirm=t' "$STUB_LOG/url" || bad="$bad; url"
outcome "fetch_dataset.sh keeps a good download and records its hash" "$bad"
rm -f "$STUB_LOG/url"
fetch STUB_BYTES=1180000000
status=$? bad=
(( status == 0 )) || bad="exit $status"
[[ -e $STUB_LOG/url ]] && bad="$bad; it downloaded again"
outcome "fetch_dataset.sh does not download a zip that is in place and matches" "$bad"
printf 'x' >> "$T/store/nerf_synthetic.zip"
fetch STUB_BYTES=1180000000
outcome "fetch_dataset.sh fails on a zip that no longer matches its record" "$([[ $? == 1 ]] || echo "it passed")"
id='../evil' fetch STUB_BYTES=1
outcome "fetch_dataset.sh refuses something that is not a Drive id" "$([[ $? == 2 ]] || echo "it did not refuse")"

(( failed == 0 )) && echo "all $n passed"
exit $failed
