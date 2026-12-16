#!/bin/zsh
# Builds the node test set for a release candidate, on the Mac (the node has no Go). Usage:
#   scripts/node-test-set.sh COMMIT OUT
# OUT gets, from COMMIT's tracked tree only (git archive; nothing untracked, no working-tree edits):
#   src.tar          the tree at COMMIT: Go tests read workflows/, bench/ and reports/ relative to their package
#   bin/aos          aos for linux/amd64, version "<describe>"
#   bin/<pkg>.test   one Go test binary per package below, linux/amd64, CGO off
#   run-go.sh        runs every test binary from its package directory in the unpacked src.tar
#   JOBS.md          the jobs, and which need the campaign card
#   SHA256SUMS       every file above
#   BUILD.json       commit, Go version, GOOS/GOARCH, packages
# The build is offline (GOPROXY=off) and uses the local toolchain. Nothing is sent anywhere.
set -euo pipefail
commit=${1:?usage: node-test-set.sh COMMIT OUT}; out=${2:?usage: node-test-set.sh COMMIT OUT}
repo=${0:A:h:h}
pkgs=(internal/cmdgroup internal/kernel internal/statedir internal/agentflow internal/runtime internal/tools
  cmd/aos internal/inspect internal/replay internal/capability internal/framing internal/sandbox)
[[ ! -e $out ]] || { echo "node-test-set: $out exists" >&2; exit 2; }
full=$(git -C $repo rev-parse --verify "$commit^{commit}")
describe=$(git -C $repo describe --tags --always $full)
mkdir -p $out/bin
work=$(mktemp -d)
trap 'chmod -R u+w $work 2> /dev/null; rm -rf $work' EXIT
git -C $repo archive --format=tar -o $out/src.tar $full
mkdir $work/src && tar -x -C $work/src -f $out/src.tar
go=$(command -v go)
build_env=(env -i PATH=/usr/bin:/bin:${go:h} HOME=$work GOCACHE=$work/cache GOMODCACHE=${GOMODCACHE:-$(go env GOMODCACHE)}
  GOPATH=$work/gopath GOPROXY=off GOTOOLCHAIN=local GOFLAGS=-mod=readonly GOOS=linux GOARCH=amd64 CGO_ENABLED=0)
cd $work/src
$build_env go build -trimpath -buildvcs=false -ldflags "-X main.version=$describe" -o $out/bin/aos ./cmd/aos
for p in $pkgs; do
  $build_env go test -c -trimpath -buildvcs=false -o $out/bin/${p:t}.test ./$p
done
goversion=$($build_env go env GOVERSION)
cat > $out/run-go.sh <<'EOF'
#!/bin/bash
# run-go.sh SRC [PKG ...]: each test binary from its package directory in SRC (src.tar unpacked), -count=1 -v.
# AOS_TEST_GPU_UUID, if set, pins the one card a test may use (sandbox's TestGPUNeedsItsGrant); unset, it skips.
set -u
here=$(cd "$(dirname "$0")" && pwd); src=${1:?usage: run-go.sh SRC [PKG ...]}; shift
pkgs=("$@")
(( ${#pkgs[@]} )) || pkgs=(PKGS)
rc=0
for p in "${pkgs[@]}"; do
  echo "=== $p"
  (cd "$src/$p" && "$here/bin/$(basename "$p").test" -test.count=1 -test.v -test.timeout=30m) || { echo "FAIL $p"; rc=1; }
done
exit $rc
EOF
sed -i '' "s|pkgs=(PKGS)|pkgs=(${pkgs[*]})|" $out/run-go.sh
cat > $out/JOBS.md <<EOF
# Node test set: $describe ($full)

The node has no Go: the Go tests are the binaries in bin/, built on the Mac for linux/amd64, each run from its
package directory in src.tar (tests read workflows/, bench/ and reports/ relative to it). Check SHA256SUMS first.
Each job is a Ray job, as every node job is.

| job | what | resources |
|---|---|---|
| go-cpu | \`run-go.sh SRC\` with every package but internal/sandbox | CPU only: no card resources, AOS_TEST_GPU_UUID unset (the GPU tests here use fake cards) |
| go-card | \`AOS_TEST_GPU_UUID=<campaign card> run-go.sh SRC internal/sandbox\` | the campaign card: GPU device nodes are listed by path and opened only confined; TestGPUNeedsItsGrant runs \`nvidia-smi -i <uuid>\` and cuInit on that card only |
| ch14-suite | bench/ch14-flowkpt's suite (test_inject, test_trainrun, test_round_e2e and the rest) through node/submit.sh suite, with the code at this commit and AOS_BIN=bin/aos | the campaign card (job.sh suite pins CUDA_VISIBLE_DEVICES and AOS_TEST_GPU_UUID to it) |
| pi-suite | \`python3 -I -B -m unittest discover -s tests\` in bench/pi-under-aos, and \`python3 -I -B -m unittest discover -s . -p test_node_relay.py\` in bench/harbor (-I keeps the cwd off sys.path, so a bare module name does not import), from SRC, with PI_AOS_PRIVATE unset | CPU only |

Expected skips on the node: pi's Mac end-to-end (darwin only) and its private-check trials (no private directory
there), and any Go test that needs a tool the node lacks (logged by name).
EOF
chmod 0755 $out/run-go.sh $out/bin/*
print -r -- "{\"commit\": \"$full\", \"describe\": \"$describe\", \"go_version\": \"$goversion\", \"goos\": \"linux\", \"goarch\": \"amd64\", \"cgo\": false, \"packages\": [$(printf '"%s", ' $pkgs | sed 's/, $//')]}" > $out/BUILD.json
cd $out && shasum -a 256 src.tar run-go.sh JOBS.md BUILD.json bin/* > SHA256SUMS
cat $out/SHA256SUMS
