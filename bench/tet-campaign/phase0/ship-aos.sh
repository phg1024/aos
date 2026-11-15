#!/bin/zsh
# Puts an aos binary on the node, for AOS_BIN. Usage: AOS_CH13_HOST=<ssh name> AOS_CH13_SCRATCH=<abs path> ship-aos.sh
# Builds cmd/aos at HEAD for the node: HEAD's go.mod, go.sum, cmd/aos and internal/, exported with git archive
# into a temporary directory (so the binary is the commit's by construction, as sync.sh's tree is), built with
# GOOS=linux, the node's GOARCH (uname -m there: x86_64 or aarch64), CGO_ENABLED=0, -trimpath, -buildvcs=false,
# GOTOOLCHAIN=local and GOPROXY=off (nothing is downloaded: cmd/aos needs only the standard library), and a
# temporary GOCACHE, GOMODCACHE and GOPATH, all removed after. Copies it to <scratch>/bin/aos-<12-hex commit>,
# mode 0555, beside <scratch>/bin/aos-<12-hex commit>.json, {"commit", "sha256", "go_version", "goos", "goarch"},
# and prints the binary's path for AOS_BIN last. A tracked tree with changes is refused; so is a binary already
# at that path with another sha256 (the same one is left as it is).
set -e
: ${AOS_CH13_HOST:?}; : ${AOS_CH13_SCRATCH:?}
[[ $AOS_CH13_SCRATCH =~ '^/[A-Za-z0-9._/-]+$' ]] || { echo "ship-aos: AOS_CH13_SCRATCH must be a plain absolute path" >&2; exit 2; }
campaign=${0:A:h:h}
repo=${campaign:h:h}
[[ -z $(git -C $repo status --porcelain --untracked-files=no) ]] ||
  { echo "ship-aos: the tracked tree has changes; commit them first" >&2; exit 2; }
commit=$(git -C $repo rev-parse HEAD)
short=${commit[1,12]}
case $(ssh $AOS_CH13_HOST uname -m) in
  x86_64) goarch=amd64 ;;
  aarch64|arm64) goarch=arm64 ;;
  *) echo "ship-aos: the node's machine is not x86_64 or aarch64" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'chmod -R u+w $work 2> /dev/null; rm -rf $work' EXIT
mkdir $work/src
git -C $repo archive --format=tar -o $work/head.tar $commit go.mod go.sum cmd/aos internal
tar -x -C $work/src -f $work/head.tar
go=$(command -v go) || { echo "ship-aos: no go here" >&2; exit 2; }
build_env=(env -i PATH=/usr/bin:/bin:${go:h} HOME=$work GOCACHE=$work/cache GOMODCACHE=$work/mod GOPATH=$work/gopath
  GOPROXY=off GOTOOLCHAIN=local GOFLAGS=-mod=readonly GOOS=linux GOARCH=$goarch CGO_ENABLED=0)
(cd $work/src && $build_env go build -trimpath -buildvcs=false -o $work/aos ./cmd/aos)
go_version=$(cd $work/src && $build_env go env GOVERSION)
sha=$(shasum -a 256 $work/aos)
sha=${sha%% *}
name=aos-$short
bin=$AOS_CH13_SCRATCH/bin
print -r -- "{\"commit\": \"$commit\", \"sha256\": \"$sha\", \"go_version\": \"$go_version\", \"goos\": \"linux\", \"goarch\": \"$goarch\"}" > $work/$name.json
# The remote shell reads the paths again, so they go quoted.
there=$(ssh $AOS_CH13_HOST "mkdir -p ${(q)bin} && if [ -e ${(q)bin}/$name ]; then sha256sum ${(q)bin}/$name; fi")
if [[ -n $there ]]; then
  [[ ${there%% *} == $sha ]] ||
    { echo "ship-aos: $bin/$name is there with another sha256 (${there[1,12]}), not $sha[1,12]: nothing copied" >&2; exit 3; }
else
  ssh $AOS_CH13_HOST "cat > ${(q)bin}/.$name.tmp && chmod 0555 ${(q)bin}/.$name.tmp && mv ${(q)bin}/.$name.tmp ${(q)bin}/$name" < $work/aos
fi
ssh $AOS_CH13_HOST "cat > ${(q)bin}/$name.json" < $work/$name.json
echo $bin/$name
