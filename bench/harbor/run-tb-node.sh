#!/usr/bin/env bash
# Run Terminal-Bench with AOS through Harbor on a Linux node (the Mac path is
# run-tb.sh, unchanged).
#
#   bench/harbor/run-tb-node.sh build DIST [COMMIT]   # aos-linux-amd64 from this clean checkout into DIST;
#                                                     # with COMMIT, refuse a HEAD that does not contain it
#   bench/harbor/run-tb-node.sh smoke SCHEDULE        # the schedule's smoke trial (uncounted)
#   bench/harbor/run-tb-node.sh run SCHEDULE [--parallel N] [--max-trials M]
#                                    [--accept-armcheck-through R] [--accept-streak-through S]
#   bench/harbor/run-tb-node.sh status SCHEDULE
#   bench/harbor/run-tb-node.sh --self-test           # this directory's unit tests
#
# What differs from the Mac:
# - The containers reach the model through node_relay.py, which this script
#   starts on the docker bridge's gateway (TB_BRIDGE, default "bridge", so
#   normally 172.17.0.1) and stops when it exits. The agent host is that
#   address, not host.docker.internal.
# - The relay alone reads the key, from the file AOS_LLM_KEY_FILE names.
#   Harbor, the agents and the containers get no key and no key file.
# - The AOS binary is a prebuilt linux/amd64 dist (the build mode), checked
#   against its BUILD.txt; nothing is built during a run.
# - Trials run from a frozen schedule (tb_node.py), in chunks that never
#   span the node's quiet windows, resumable; the jobs dir is TB_JOBS_DIR.
#
# Required for smoke and run:
#   AOS_LLM_KEY_FILE    path of the node's Strata key file (a path, never the key)
#   TB_STRATA_UPSTREAM  the node's Strata as HOST:PORT, as the node reaches it
#   TB_JOBS_DIR         the jobs directory, on node scratch
#   AOS_HARBOR_DIST     the directory holding aos-linux-amd64 and BUILD.txt
#   AOS_LLM_MODEL       the served model id
# Optional: TB_STRATA_HOST_HEADER, TB_RELAY_PORT (18080), TB_BRIDGE (bridge), HARBOR,
#   TB_HARBOR_HOME (HOME for Harbor and the driver only: Harbor keeps its dataset
#   cache under ~/.cache/harbor).
# (TB_TEST_ROUTE_TABLE and TB_TEST_FIB_TRIE are for test_run_tb_node.py only.)

set -euo pipefail

HARBOR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$HARBOR_DIR/../.." && pwd)"
PY=(python3 -I -B)

die() { echo "run-tb-node: $*" >&2; exit 2; }

sha256() { "${PY[@]}" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }

mode="${1:-}"
shift || true

case "$mode" in
--self-test)
  exec "${PY[@]}" -m unittest discover -s "$HARBOR_DIR" -p 'test_*node*.py' -v
  ;;
build)
  dist="${1:?usage: build DIST [COMMIT]}"
  need="${2:-}"
  cd "$ROOT_DIR"
  [[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "build: the checkout has tracked changes; build from a clean checkout"
  if [[ -n "$need" ]]; then
    git merge-base --is-ancestor "$need" HEAD || die "build: HEAD does not contain $need"
  fi
  mkdir -p "$dist"
  version="$(git describe --tags --always --dirty 2>/dev/null || git rev-parse --short HEAD)"
  CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -buildvcs=false \
    -ldflags "-X main.version=$version" -o "$dist/aos-linux-amd64" ./cmd/aos
  {
    echo "version $version"
    echo "commit $(git rev-parse HEAD)"
    echo "sha256 $(sha256 "$dist/aos-linux-amd64")"
  } > "$dist/BUILD.txt"
  cat "$dist/BUILD.txt"
  exit 0
  ;;
status)
  sched="${1:?usage: status SCHEDULE}"
  [[ -n "${TB_JOBS_DIR:-}" ]] || die "set TB_JOBS_DIR"
  exec "${PY[@]}" "$HARBOR_DIR/tb_node.py" status --schedule "$sched" --jobs-dir "$TB_JOBS_DIR"
  ;;
smoke|run) ;;
*)
  sed -n '2,11p' "${BASH_SOURCE[0]}" >&2
  exit 2
  ;;
esac

sched="${1:?usage: $mode SCHEDULE}"
shift
[[ "$(uname -s)" == Linux ]] || die "node mode is for Linux docker; on the Mac use run-tb.sh"
for v in AOS_LLM_KEY_FILE TB_STRATA_UPSTREAM TB_JOBS_DIR AOS_HARBOR_DIST AOS_LLM_MODEL; do
  [[ -n "${!v:-}" ]] || die "set $v"
done
# A path, never a key: the file must exist. Its content is never read here.
[[ -f "$AOS_LLM_KEY_FILE" ]] || die "AOS_LLM_KEY_FILE must name a file (a path, never the key)"
HARBOR="${HARBOR:-$(command -v harbor || echo "$HOME/.local/bin/harbor")}"
[[ -x "$HARBOR" ]] || die "no harbor at $HARBOR"

# The dist: the amd64 binary, held to its BUILD.txt.
bin="$AOS_HARBOR_DIST/aos-linux-amd64"
[[ -f "$bin" && -f "$AOS_HARBOR_DIST/BUILD.txt" ]] || die "no aos-linux-amd64 and BUILD.txt in $AOS_HARBOR_DIST (use the build mode)"
want="$(awk '$1 == "sha256" {print $2}' "$AOS_HARBOR_DIST/BUILD.txt")"
got="$(sha256 "$bin")"
[[ "$want" == "$got" ]] || die "aos-linux-amd64's sha256 $got is not BUILD.txt's $want"

gw="$(docker network inspect "${TB_BRIDGE:-bridge}" --format '{{range .IPAM.Config}}{{.Gateway}} {{end}}' | awk '{print $1}')"
[[ -n "$gw" ]] || die "no gateway for docker network ${TB_BRIDGE:-bridge}"
port="${TB_RELAY_PORT:-18080}"
mkdir -p "$TB_JOBS_DIR/logs"
jobs="$(cd "$TB_JOBS_DIR" && pwd)"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
{
  echo "$stamp $mode $(basename "$sched") schedule_sha256 $(sha256 "$sched")"
  sed "s/^/$stamp dist /" "$AOS_HARBOR_DIST/BUILD.txt"
  echo "$stamp harbor $("$HARBOR" --version 2>/dev/null || echo unknown) agent_host $gw:$port model $AOS_LLM_MODEL"
} | tee -a "$jobs/chunks.log"

# The relay lives exactly as long as this script.
ready="$jobs/logs/relay-$stamp.ready"
"${PY[@]}" "$HARBOR_DIR/node_relay.py" --listen "$gw" --port "$port" \
  --upstream "$TB_STRATA_UPSTREAM" ${TB_STRATA_HOST_HEADER:+--host-header "$TB_STRATA_HOST_HEADER"} \
  ${TB_TEST_ROUTE_TABLE:+--route-table "$TB_TEST_ROUTE_TABLE"} ${TB_TEST_FIB_TRIE:+--fib-trie "$TB_TEST_FIB_TRIE"} \
  --log "$jobs/relay.jsonl" --ready "$ready" 2>>"$jobs/logs/relay-$stamp.err" &
relay=$!
cleanup() { kill "$relay" 2>/dev/null || true; wait "$relay" 2>/dev/null || true; rm -f "$ready"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for _ in $(seq 1 100); do
  [[ -f "$ready" ]] && break
  kill -0 "$relay" 2>/dev/null || die "relay did not start: $(tail -n 3 "$jobs/logs/relay-$stamp.err")"
  sleep 0.1
done
[[ -f "$ready" ]] || die "relay not ready after 10 s"

# The served model, through the relay, before and after the chunk.
backend() {
  "${PY[@]}" - "http://$gw:$port/v1/models" "$AOS_LLM_MODEL" "$1" <<'PY' | tee -a "$jobs/backend.jsonl"
import datetime, json, sys, urllib.request
url, model, when = sys.argv[1:]
rec = {"t": datetime.datetime.now(datetime.timezone.utc).isoformat(), "when": when}
try:
    ids = [m.get("id") for m in json.load(urllib.request.urlopen(url, timeout=30)).get("data", [])]
    rec.update(models=ids, ok=model in ids)
except Exception as exc:
    rec.update(ok=False, error=type(exc).__name__)
print(json.dumps(rec, sort_keys=True))
sys.exit(0 if rec["ok"] else 1)
PY
}
backend before || die "backend check failed: $AOS_LLM_MODEL is not served through the relay"

# Harbor and the agents: no key, no key file; the endpoint is the relay.
# Arm A's run-wide reasoning budget is Ch 12's 2048; arms B and C override
# it per agent with --ak reasoning=... (see the schedule's arms).
set +e
env -u AOS_LLM_KEY_FILE -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u HOSTED_VLLM_API_KEY -u AOS_TIME_BUDGET \
  AOS_LLM_API_KEY= \
  AOS_LLM_BACKEND=openai-compatible \
  AOS_LLM_BASE_URL="http://$gw:$port" \
  AOS_LLM_THINKING_BUDGET=2048 \
  AOS_HARBOR_DIST="$AOS_HARBOR_DIST" \
  PYTHONPATH="$HARBOR_DIR" \
  HOME="${TB_HARBOR_HOME:-$HOME}" \
  "${PY[@]}" "$HARBOR_DIR/tb_node.py" "$mode" --schedule "$sched" --jobs-dir "$jobs" \
    --agent-host "$gw" --harbor "$HARBOR" "$@"
code=$?
set -e
backend after || echo "run-tb-node: backend check after the chunk failed" >&2
echo "$(date -u +%Y%m%dT%H%M%SZ) $mode exit $code" | tee -a "$jobs/chunks.log"
exit "$code"
