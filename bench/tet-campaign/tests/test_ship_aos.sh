#!/bin/bash
# Tests phase0/ship-aos.sh against a throwaway repository (go.mod, a two-line cmd/aos, internal/) with stubs of
# ssh (it runs the remote command here, on a local "scratch") and the node's uname -m. Needs go and git; builds
# for linux with nothing downloaded. Usage: test_ship_aos.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
campaign=$(dirname "$here")
T=$(mktemp -d "${TMPDIR:-/tmp}/aos-ship-test.XXXXXX")
trap 'chmod -R u+w "$T" 2> /dev/null; rm -rf "$T"' EXIT
failed=0 n=0
outcome() {
  n=$((n + 1))
  if [[ -n $2 ]]; then echo "FAIL $1: $2"; sed 's/^/  /' "$T/out" 2> /dev/null; failed=1; else echo "ok   $1"; fi
}
command -v go > /dev/null || { echo "skip: no go"; exit 0; }

repo=$T/repo
mkdir -p "$repo/cmd/aos" "$repo/internal/x" "$repo/bench/tet-campaign/phase0" "$T/bin"
printf 'module aos\n\ngo 1.21\n' > "$repo/go.mod"
: > "$repo/go.sum"
printf 'package main\n\nfunc main() {}\n' > "$repo/cmd/aos/main.go"
printf 'package x\n' > "$repo/internal/x/x.go"
cp "$campaign/phase0/ship-aos.sh" "$repo/bench/tet-campaign/phase0/"
git -C "$repo" init -q
git -C "$repo" -c user.name=t -c user.email=t@t add -A
git -C "$repo" -c user.name=t -c user.email=t@t commit -qm fixture
commit=$(git -C "$repo" rev-parse HEAD)
# An untracked file that would break the build: the binary is HEAD's, so it is never compiled.
printf 'package main\n\nthis is not go\n' > "$repo/cmd/aos/untracked.go"
cat > "$T/bin/ssh" <<'STUB'
#!/bin/bash
shift
echo "$*" >> "$STUB_LOG"
[[ $* == "uname -m" ]] && { echo "${STUB_ARCH:-x86_64}"; exit 0; }
exec bash -c "$*"
STUB
chmod +x "$T/bin/ssh"
ship() {  # ship <scratch> [env...]
  local scratch=$1
  shift
  env PATH="$T/bin:$PATH" STUB_LOG="$T/ssh.log" AOS_CH13_HOST=node AOS_CH13_SCRATCH="$scratch" "$@" \
    zsh "$repo/bench/tet-campaign/phase0/ship-aos.sh" > "$T/out" 2>&1
}
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

S=$T/scratch
ship "$S"; status=$?
bin=$S/bin/aos-${commit:0:12}
why=
(( status == 0 )) || why="exit $status"
[[ $(tail -1 "$T/out") == "$bin" ]] || why="$why; the last line is not $bin"
[[ -f $bin && ! -w $bin && $(stat -f %Lp "$bin" 2> /dev/null || stat -c %a "$bin") == 555 ]] || why="$why; not mode 0555"
head -c 4 "$bin" | od -An -c | grep -q 'E   L   F' || why="$why; not an ELF binary"
[[ $(field "$bin.json" commit) == "$commit" ]] || why="$why; the json's commit"
[[ $(field "$bin.json" sha256) == "$(shasum -a 256 "$bin" | cut -d' ' -f1)" ]] || why="$why; the json's sha256"
[[ $(field "$bin.json" goos)/$(field "$bin.json" goarch) == linux/amd64 ]] || why="$why; not linux/amd64"
[[ $(field "$bin.json" go_version) == go1.* ]] || why="$why; the json's go_version"
[[ -z $(ls -A "$S/bin" | grep -v "^aos-${commit:0:12}\(\.json\)\?\$") ]] || why="$why; something else in bin/: $(ls -A "$S/bin")"
outcome "ship-aos: HEAD's cmd/aos for linux/amd64, at bin/aos-<12 hex>, 0555, with its json, the path printed last" "$why"
before=$(shasum -a 256 "$bin")
ship "$S"; status=$?
(( status == 0 )) && [[ $(shasum -a 256 "$bin") == "$before" && $(tail -1 "$T/out") == "$bin" ]]
outcome "ship-aos: shipping the same commit again leaves the same binary" "$([[ $? == 0 ]] || echo "exit $status")"
chmod u+w "$bin" && echo other > "$bin" && chmod 0555 "$bin"
ship "$S"; status=$?
(( status == 3 )) && [[ $(cat "$bin") == other ]]
outcome "ship-aos: refuses a binary already there with another sha256, untouched" "$([[ $? == 0 ]] || echo "exit $status")"

ship "$T/arm" STUB_ARCH=aarch64; status=$?
(( status == 0 )) && [[ $(field "$T/arm/bin/aos-${commit:0:12}.json" goarch) == arm64 ]]
outcome "ship-aos: an aarch64 node gets arm64" "$([[ $? == 0 ]] || echo "exit $status")"
ship "$T/mips" STUB_ARCH=mips64; status=$?
(( status == 2 )) && [[ ! -e $T/mips/bin ]]
outcome "ship-aos: refuses a node that is neither x86_64 nor aarch64" "$([[ $? == 0 ]] || echo "exit $status")"
ship relative/scratch; status=$?
(( status == 2 ))
outcome "ship-aos: refuses a relative scratch" "$([[ $? == 0 ]] || echo "exit $status")"
env PATH="$T/bin:$PATH" STUB_LOG="$T/ssh.log" AOS_CH13_HOST=node zsh "$repo/bench/tet-campaign/phase0/ship-aos.sh" > "$T/out" 2>&1
(( $? != 0 ))
outcome "ship-aos: refuses without AOS_CH13_SCRATCH" "$([[ $? == 0 ]] || echo "it ran")"
echo '// changed' >> "$repo/cmd/aos/main.go"
: > "$T/ssh.log"
ship "$T/dirty"; status=$?
(( status == 2 )) && [[ ! -e $T/dirty && ! -s $T/ssh.log ]]
outcome "ship-aos: refuses a tracked tree with changes, before reaching the node" "$([[ $? == 0 ]] || echo "exit $status")"

if (( failed )); then echo "$n checks, some failed"; exit 1; fi
echo "all $n passed"
