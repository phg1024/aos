#!/bin/zsh
# Puts the Phase 0 code on the node. Usage: AOS_CH13_HOST=<ssh name> AOS_CH13_SCRATCH=<abs path> sync.sh
# Copies phase0, node, reference and campaign to <scratch>/code, which job.sh and campaign.sh run from,
# and the round template workflows/tet-round.json to <scratch>/code/workflows. Tests stay behind.
set -e
: ${AOS_CH13_HOST:?}; : ${AOS_CH13_SCRATCH:?}
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "sync: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
campaign=${0:A:h:h}
[[ $AOS_CH13_SCRATCH =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "sync: AOS_CH13_SCRATCH must be a plain absolute path" >&2; exit 2; }
# The remote shell reads the path again, so it goes quoted.
ssh $AOS_CH13_HOST "mkdir -p ${(q)AOS_CH13_SCRATCH}/code/workflows"
rsync -a --delete --exclude __pycache__ $campaign/phase0 $campaign/node $campaign/reference $campaign/campaign \
  "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/"
rsync -a ${campaign:h:h}/workflows/tet-round.json "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/workflows/"
echo synced
