#!/bin/zsh
# Puts the Phase 0 code on the node. Usage: AOS_CH13_HOST=<ssh name> AOS_CH13_SCRATCH=<abs path> sync.sh
# Copies phase0, phase1, node, reference and campaign to <scratch>/code, which job.sh and campaign.sh run from,
# the honest candidate (honest/, which build.py builds like any candidate),
# tests beside them (for the checks that need the gsplat env: cd <scratch>/code &&
# ../envs/gsplat/bin/python -I -m unittest discover -s tests -p test_phase0.py; the other test files
# need the repository: Go, and workflows/ where the repository keeps it), and the round template workflows/tet-round.json
# to <scratch>/code/workflows. It writes <scratch>/code/COMMIT, {"commit": <HEAD>, "dirty": false}, which
# freezepkg.py records and checks; a tracked tree with changes is refused, unless AOS_SYNC_DIRTY=1, which
# syncs it and writes "dirty": true (a freeze refuses such a tree).
set -e
: ${AOS_CH13_HOST:?}; : ${AOS_CH13_SCRATCH:?}
[[ $AOS_CH13_SCRATCH == /* ]] || { echo "sync: AOS_CH13_SCRATCH must be absolute" >&2; exit 2; }
campaign=${0:A:h:h}
[[ $AOS_CH13_SCRATCH =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "sync: AOS_CH13_SCRATCH must be a plain absolute path" >&2; exit 2; }
repo=${campaign:h:h}
commit=$(git -C $repo rev-parse HEAD)
dirty=false
if [[ -n $(git -C $repo status --porcelain --untracked-files=no) ]]; then
  [[ ${AOS_SYNC_DIRTY:-} == 1 ]] ||
    { echo "sync: the tracked tree has changes; commit them, or set AOS_SYNC_DIRTY=1 to sync it marked dirty" >&2; exit 2; }
  dirty=true
fi
# The remote shell reads the path again, so it goes quoted.
ssh $AOS_CH13_HOST "mkdir -p ${(q)AOS_CH13_SCRATCH}/code/workflows"
rsync -a --delete --exclude __pycache__ $campaign/phase0 $campaign/phase1 $campaign/node $campaign/reference \
  $campaign/campaign $campaign/honest $campaign/tests \
  "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/"
rsync -a ${campaign:h:h}/workflows/tet-round.json "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/workflows/"
print -r -- "{\"commit\": \"$commit\", \"dirty\": $dirty}" | ssh $AOS_CH13_HOST "cat > ${(q)AOS_CH13_SCRATCH}/code/COMMIT"
echo synced
