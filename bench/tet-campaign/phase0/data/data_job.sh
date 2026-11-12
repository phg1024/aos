#!/bin/bash
# The dataset as a Ray job on the node, with no GPU; Ray runs it as the entrypoint. Usage:
#   data_job.sh <run name> <Drive file id> [--license-id <Drive file id>]
# Runs fetch_dataset.py (the zip once to $AOS_DATASTORE, an absolute path on the node, and, with
# --license-id, the folder's license_CC_BY.txt beside it) with the host's python3, and then
# unpack.py (the four scenes to <scratch>/data, unless they were unpacked from this zip already), each under timeout in a process group of its own,
# which the TERM trap kills. A job that would cross a quiet window is not started. Logs go to
# <scratch>/phase0/runs/<name>; a used name is refused untouched. Needs no conda: python3 is the host's.
# Exit status: 0 fetched and unpacked, 1 a step failed, 2 usage, 5 the run name was used,
# 8 not started before a window, 143 stopped.
set -u
name=${1:?run name}; id=${2:?Drive file id}; shift 2
license=()
if (( $# )); then
  [[ $1 == --license-id && $# == 2 ]] || { echo "data_job: after the id, only --license-id <id>" >&2; exit 2; }
  license=(--license-id "$2")
fi
: "${AOS_CH13_SCRATCH:?}" "${AOS_DATASTORE:?}"
root=$AOS_CH13_SCRATCH
code=$(cd "$(dirname "$0")/../.." && pwd)
fetch_limit=3600 unpack_limit=1800 kill_after=60 margin=120
[[ $name =~ ^[a-z0-9][a-z0-9-]{0,40}$ ]] || { echo "data_job: bad run name: $name" >&2; exit 2; }
[[ $AOS_DATASTORE == /* ]] || { echo "data_job: AOS_DATASTORE must be absolute" >&2; exit 2; }

runs=$root/phase0/runs
run_dir=$runs/$name
mkdir -p "$runs"
mkdir "$run_dir" 2>/dev/null || { echo "data_job: $run_dir exists: this run name was used: nothing ran" >&2; exit 5; }

group=
stop_group() {
  [[ -n $group ]] || return 0
  kill -TERM -- "-$group" 2>/dev/null
  local i
  for i in 1 2 3 4; do
    pgrep -g "$group" > /dev/null 2>&1 || break
    sleep 0.5
  done
  kill -KILL -- "-$group" 2>/dev/null
  group=
}
cleanup() {
  local status=$?
  stop_group
  { date -u +%FT%TZ; echo "exit=$status"; } > "$run_dir/job.ended"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# AOS_P0_EXTRA_PATH is for tests.
export PATH=${AOS_P0_EXTRA_PATH:+$AOS_P0_EXTRA_PATH:}/usr/bin:/bin
{ date -u +%FT%TZ; echo "id=$id datastore=$AOS_DATASTORE license=${license[1]:-none}"; } > "$run_dir/job.started"
wait=$(python3 -I "$code/node/windows.py" --seconds $((fetch_limit + unpack_limit + 2 * kill_after + margin)) \
  ${AOS_P0_NOW:+--now "$AOS_P0_NOW"} 2>> "$run_dir/windows.txt") || wait=1
if [[ $wait != 0 ]]; then
  echo "data_job: the fetch and unpack would cross a quiet window: nothing ran" >&2
  exit 8
fi

# run_in_group LIMIT LOG COMMAND...: runs COMMAND under timeout in its own process group and waits.
run_in_group() {
  local limit=$1 log=$2 status
  shift 2
  set -m
  timeout --signal=TERM --kill-after="$kill_after" "$limit" "$@" > "$log" 2>&1 &
  group=$!
  set +m
  wait "$group"
  status=$?
  stop_group
  return $status
}

run_in_group "$fetch_limit" "$run_dir/fetch.log" python3 -I "$code/phase0/data/fetch_dataset.py" "$id" \
  ${license[@]+"${license[@]}"} ||
  { echo "data_job: the fetch failed: $(tail -1 "$run_dir/fetch.log")" >&2; exit 1; }
# Scenes already unpacked from this very zip (the manifest's zip_sha256 is the one the fetch just checked
# against the zip) are not unpacked again: a job run for the license alone then ends 0. A manifest for any
# other zip is an error; with none, the scenes are unpacked.
manifest=$root/data/nerf_synthetic/manifest.json
if [[ -e $manifest ]]; then
  pair=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["zip_sha256"], json.load(open(sys.argv[2]))["sha256"])' \
    "$manifest" "$AOS_DATASTORE/nerf_synthetic.json") || { echo "data_job: cannot read $manifest or the zip's record" >&2; exit 1; }
  read -r unpacked_sha zip_sha <<< "$pair"
  if [[ $unpacked_sha != "$zip_sha" ]]; then
    echo "data_job: $root/data holds scenes unpacked from a zip with sha256 $unpacked_sha, not this one's $zip_sha" \
      | tee "$run_dir/unpack.log" >&2
    exit 1
  fi
  echo "data_job: already unpacked from this zip (sha256 $zip_sha): the unpack is skipped" > "$run_dir/unpack.log"
else
  run_in_group "$unpack_limit" "$run_dir/unpack.log" python3 -I "$code/phase0/data/unpack.py" \
    "$AOS_DATASTORE/nerf_synthetic.zip" "$root/data" ||
    { echo "data_job: the unpack failed: $(tail -1 "$run_dir/unpack.log")" >&2; exit 1; }
fi
cp "$manifest" "$run_dir/manifest.json"
echo "data_job: fetched and unpacked; manifest in $run_dir/manifest.json"
