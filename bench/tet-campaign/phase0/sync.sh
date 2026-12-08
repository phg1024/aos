#!/bin/zsh
# Puts the Phase 0 code on the node. Usage: AOS_CH13_HOST=<ssh name> AOS_CH13_SCRATCH=<abs path> sync.sh
# Copies phase0, phase1, node, reference and campaign to <scratch>/code, which job.sh and campaign.sh run from,
# hqref (the high-quality reference's sizing study, run by hand: hqref/study.py; never part of a freeze),
# the honest candidate (honest/, which build.py builds like any candidate),
# tests beside them (for the checks that need the gsplat env: cd <scratch>/code &&
# ../envs/gsplat/bin/python -I -m unittest discover -s tests -p test_phase0.py; the other test files
# need the repository: Go, and workflows/ where the repository keeps it), and the round templates workflows/tet-round.json,
# workflows/tet-round-research.json and workflows/tet-round-overlap.json to <scratch>/code/workflows. What it copies is HEAD itself, exported with git archive into a temporary
# directory, so the synced tree is the commit by construction: no untracked or changed file goes with it.
# It writes <scratch>/code/COMMIT, {"commit": <HEAD>, "dirty": false}, which freezepkg.py records and
# checks. A tracked tree with changes is refused, unless AOS_SYNC_DIRTY=1, which copies the working tree
# as it is instead (untracked files too) and writes "dirty": true (a freeze refuses such a tree).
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
dirs=(phase0 phase1 node reference campaign honest hqref tests)
templates=(workflows/tet-round.json workflows/tet-round-research.json workflows/tet-round-overlap.json)
if [[ $dirty == true ]]; then
  src=$campaign templates=(${templates/#/$repo/})
else
  export_dir=$(mktemp -d)
  trap 'rm -rf $export_dir' EXIT
  rel=${campaign#$repo/}
  git -C $repo archive --format=tar -o $export_dir/head.tar $commit ${dirs/#/$rel/} $templates
  tar -x -C $export_dir -f $export_dir/head.tar
  src=$export_dir/$rel templates=(${templates/#/$export_dir/})
fi
# The remote shell reads the path again, so it goes quoted.
ssh $AOS_CH13_HOST "mkdir -p ${(q)AOS_CH13_SCRATCH}/code/workflows"
# By content (-c), not size and time: git archive stamps every file with the commit's time, so a file that
# changed without changing size could otherwise look the same as the node's.
rsync -a -c --delete --exclude __pycache__ ${dirs/#/$src/} "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/"
rsync -a -c $templates "$AOS_CH13_HOST:${(q)AOS_CH13_SCRATCH}/code/workflows/"
print -r -- "{\"commit\": \"$commit\", \"dirty\": $dirty}" | ssh $AOS_CH13_HOST "cat > ${(q)AOS_CH13_SCRATCH}/code/COMMIT"
echo synced
