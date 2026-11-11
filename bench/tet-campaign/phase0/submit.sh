#!/bin/zsh
# Submits one Phase 0 job to Ray. Usage: submit.sh <run name> <toolchain|baseline> [scene:seed ...]
# The submission id is ch13-p0-<mode>-<name>. The job takes the whole 2080 Ti: one GPU, 8 CPUs and
# the entrypoint resources in AOS_RAY_RESOURCES, which must hold vram_mib 8500 and one host_* resource
# of 0.001, or the driver could land on the head or beside another job. Everything about the cluster
# comes from the environment; nothing passed to the job is a key, and Phase 0 calls no model.
# Every value passed is one shell word (spaces in the card's name as underscores), because Ray runs
# the entrypoint as one command line.
set -e
name=${1:?run name}; mode=${2:?toolchain or baseline}; shift 2
: ${AOS_RAY:?the ray command}; : ${AOS_RAY_ADDRESS:?}; : ${AOS_RAY_RESOURCES:?entrypoint resources are required}
: ${AOS_CH13_SCRATCH:?}; : ${AOS_GPU_NAME:?}; : ${AOS_EXPECT_DRIVER:?}
[[ $name =~ '^[a-z0-9][a-z0-9-]{0,40}$' ]] || { echo "submit: bad run name: $name" >&2; exit 2; }
[[ $mode == toolchain || $mode == baseline ]] || { echo "submit: mode must be toolchain or baseline" >&2; exit 2; }
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "submit: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
for value in $AOS_CH13_SCRATCH $AOS_GPU_NAME $AOS_EXPECT_DRIVER $@; do
  [[ $value =~ '^[A-Za-z0-9._/:-]+$' ]] || { echo "submit: not one plain word: $value" >&2; exit 2; }
done
python3 -I -c '
import json, sys
r = json.loads(sys.argv[1])
hosts = [k for k in r if k.startswith("host_")]
ok = r.get("vram_mib") == 8500 and len(r) == 2 and len(hosts) == 1 and r[hosts[0]] == 0.001
sys.exit(0 if ok else 1)' $AOS_RAY_RESOURCES 2>/dev/null ||
  { echo "submit: AOS_RAY_RESOURCES must be vram_mib 8500 and one host_* of 0.001: $AOS_RAY_RESOURCES" >&2; exit 2; }
id=ch13-p0-$mode-$name
exec $AOS_RAY job submit --address $AOS_RAY_ADDRESS --submission-id $id --no-wait \
  --metadata-json "{\"name\":\"$name\",\"owner\":\"aos\",\"chapter\":\"13\",\"phase\":\"0\",\"mode\":\"$mode\"}" \
  --entrypoint-num-gpus 1 --entrypoint-num-cpus 8 --entrypoint-resources $AOS_RAY_RESOURCES \
  -- env AOS_CH13_SCRATCH=$AOS_CH13_SCRATCH AOS_GPU_NAME=$AOS_GPU_NAME AOS_EXPECT_DRIVER=$AOS_EXPECT_DRIVER \
  $AOS_CH13_SCRATCH/code/phase0/job.sh $name $mode $@
