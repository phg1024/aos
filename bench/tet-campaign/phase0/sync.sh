#!/bin/zsh
# Puts the Phase 0 code on the node. Usage: AOS_CH13_HOST=<ssh name> AOS_CH13_SCRATCH=<abs path> sync.sh
# Copies phase0, node and reference to <scratch>/code, which job.sh runs from. Tests stay behind.
set -e
: ${AOS_CH13_HOST:?}; : ${AOS_CH13_SCRATCH:?}
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "sync: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
campaign=${0:A:h:h}
ssh $AOS_CH13_HOST "mkdir -p $AOS_CH13_SCRATCH/code"
rsync -a --delete --exclude __pycache__ $campaign/phase0 $campaign/node $campaign/reference "$AOS_CH13_HOST:$AOS_CH13_SCRATCH/code/"
echo synced
