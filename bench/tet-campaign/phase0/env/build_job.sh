#!/bin/bash
# One env build as a Ray job on the node, with no GPU; Ray runs it as the entrypoint. Usage:
#   build_job.sh <run name> <tet|gsplat|lpips-weights> [--from-lock DIR]
# CONDA must name the conda or mamba executable by absolute path for tet and gsplat (it is not on the
# job's PATH), and is passed to build_env.sh. Runs build_env.sh under nice and ionice (where the host
# has ionice; recorded), under timeout (AOS_BUILD_SECONDS, default 7200), and, where
# `systemd-run --user --scope` works, in a scope of its own named ch13-build-<what>-<UTC time> with
# MemoryMax=14G (whether it did is in <run>/build.started). The scope leaves Ray's cgroup, so stopping
# the job stops that unit by its name, and nothing else. A build that would cross a quiet window is not
# started. Logs go to <scratch>/phase0/builds/<name>; a used name is refused untouched.
# Exit status: build_env.sh's, or 2 usage, 5 the run name was used, 8 not started before a window,
# 143 stopped.
set -u
name=${1:?run name}; what=${2:?tet, gsplat or lpips-weights}; shift 2
: "${AOS_CH13_SCRATCH:?}"
root=$AOS_CH13_SCRATCH
code=$(cd "$(dirname "$0")/../.." && pwd)
limit=${AOS_BUILD_SECONDS:-7200}
kill_after=60 margin=120
memory_max=14G
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "build_job: bad run name: $name" >&2; exit 2; }
[[ $limit =~ ^[1-9][0-9]*$ ]] || { echo "build_job: AOS_BUILD_SECONDS must be whole seconds" >&2; exit 2; }
case $what in tet|gsplat|lpips-weights) ;; *) echo "build_job: build tet, gsplat or lpips-weights" >&2; exit 2 ;; esac
if [[ $what != lpips-weights ]]; then
  [[ ${CONDA:-} == /* && -x ${CONDA:-} ]] || { echo "build_job: CONDA must be the absolute path of conda or mamba: ${CONDA:-unset}" >&2; exit 2; }
  export CONDA
fi

builds=$root/phase0/builds
run_dir=$builds/$name
mkdir -p "$builds"
mkdir "$run_dir" 2>/dev/null || { echo "build_job: $run_dir exists: this run name was used: nothing ran" >&2; exit 5; }

unit=ch13-build-$what-$(date -u +%Y%m%dt%H%M%S)
scoped=0 group=
stop_build() {
  # The unit is a scope; a name without a suffix would mean a .service.
  (( scoped )) && systemctl --user stop "$unit.scope" 2>/dev/null
  if [[ -n $group ]]; then
    kill -TERM -- "-$group" 2>/dev/null
    local i
    for i in 1 2 3 4; do
      pgrep -g "$group" > /dev/null 2>&1 || break
      sleep 0.5
    done
    kill -KILL -- "-$group" 2>/dev/null
    group=
  fi
}
cleanup() {
  local status=$?
  stop_build
  { date -u +%FT%TZ; echo "exit=$status"; } > "$run_dir/job.ended"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# AOS_P0_EXTRA_PATH is for tests, which put stubs of systemd-run, systemctl, ionice and timeout there.
export PATH=${AOS_P0_EXTRA_PATH:+$AOS_P0_EXTRA_PATH:}/usr/bin:/bin
export MAX_JOBS=3
wait=$(python3 -I "$code/node/windows.py" --seconds $((limit + kill_after + margin)) \
  ${AOS_P0_NOW:+--now "$AOS_P0_NOW"} 2>> "$run_dir/windows.txt") || wait=1
if [[ $wait != 0 ]]; then
  echo "build_job: the build would cross a quiet window: nothing ran" >&2
  exit 8
fi
if command -v systemd-run > /dev/null &&
   systemd-run --user -q --scope -p MemoryMax=$memory_max --unit="$unit-probe" true > /dev/null 2>&1; then
  scoped=1
fi
{
  date -u +%FT%TZ
  echo "what=$what args=$*"
  echo "unit=$unit"
  echo "scoped=$scoped memory_max=$([[ $scoped == 1 ]] && echo $memory_max || echo none)"
  echo "max_jobs=$MAX_JOBS limit=$limit"
} > "$run_dir/build.started"

io=()
command -v ionice > /dev/null && io=(ionice -c 3)
echo "ionice=${#io[@]}" >> "$run_dir/build.started"
build=(nice -n 10 ${io[@]+"${io[@]}"} timeout --signal=TERM --kill-after="$kill_after" "$limit"
  bash "$code/phase0/env/build_env.sh" "$what" "$@")
set -m
if (( scoped )); then
  systemd-run --user -q --scope -p MemoryMax=$memory_max --unit="$unit" -- "${build[@]}" > "$run_dir/build.log" 2>&1 &
else
  "${build[@]}" > "$run_dir/build.log" 2>&1 &
fi
group=$!
set +m
wait "$group"
status=$?
stop_build
echo "build_job: $what: exit $status (scoped=$scoped)"
exit $status
