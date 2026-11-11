#!/bin/zsh
# Puts the Phase 0 code on the node. Usage: AOS_CH13_HOST=<ssh name> AOS_CH13_SCRATCH=<abs path> sync.sh
# Copies phase0, node and reference to <scratch>/code, which job.sh runs from. Tests stay behind.
set -e
: ${AOS_CH13_HOST:?}; : ${AOS_CH13_SCRATCH:?}
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "sync: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
campaign=${0:A:h:h}
[[ $AOS_CH13_SCRATCH =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "sync: AOS_CH13_SCRATCH must be a plain absolute path" >&2; exit 2; }
# The remote shell reads the path again, so it goes quoted.
ssh $AOS_CH13_HOST "mkdir -p ${(q)AOS_CH13_SCRATCH}/code"
rsync -a --delete --exclude __pycache__ $campaign/phase0 $campaign/node $campaign/reference \
  "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/"
echo synced
