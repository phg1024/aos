#!/bin/zsh
# Puts Chapter 14's S1 code on the node. Usage: AOS_CH14_HOST=<ssh name> AOS_CH14_SCRATCH=<abs path> sync.sh
# Copies HEAD's bench/ch14-flowkpt, and the Chapter 13 files it uses (node/windows.py; reference/memcap.py,
# landlock.py and refcommon.py, for the gate; campaign/scripted_model.py, for the preflight), to <scratch>/code laid out as in the repository, so the same
# relative imports work there and here. What it copies is HEAD itself, exported with git archive, so the
# synced tree is the commit: no untracked or changed file goes with it. A tracked tree with changes under
# those paths is refused. It writes <scratch>/code/COMMIT, {"commit": <HEAD>, "dirty": false}.
set -e
: ${AOS_CH14_HOST:?}; : ${AOS_CH14_SCRATCH:?}
[[ $AOS_CH14_SCRATCH =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "sync: AOS_CH14_SCRATCH must be a plain absolute path" >&2; exit 2; }
repo=${0:A:h:h:h:h}
paths=(bench/ch14-flowkpt bench/tet-campaign/node/windows.py bench/tet-campaign/reference/memcap.py
  bench/tet-campaign/reference/landlock.py bench/tet-campaign/reference/refcommon.py
  bench/tet-campaign/campaign/scripted_model.py)
commit=$(git -C $repo rev-parse HEAD)
if [[ -n $(git -C $repo status --porcelain --untracked-files=no -- $paths) ]]; then
  echo "sync: tracked changes under $paths; commit them first" >&2; exit 2
fi
export_dir=$(mktemp -d)
trap 'rm -rf $export_dir' EXIT
git -C $repo archive --format=tar -o $export_dir/head.tar $commit $paths
mkdir $export_dir/code
tar -x -C $export_dir/code -f $export_dir/head.tar
print -r -- "{\"commit\": \"$commit\", \"dirty\": false}" > $export_dir/code/COMMIT
ssh $AOS_CH14_HOST "mkdir -p ${(q)AOS_CH14_SCRATCH}/code"
# By content (-c): git archive stamps every file with the commit's time. --delete-excluded also removes
# __pycache__ left on the node by an earlier run (the jobs run python with -B, so none is written now).
rsync -a -c --delete --delete-excluded --exclude __pycache__ $export_dir/code/ "$AOS_CH14_HOST:${(q)AOS_CH14_SCRATCH}/code/"
echo "synced $commit"
