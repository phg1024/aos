"""The Chapter 16 node pre-flight: run once, before the smokes. No counted run starts until it has passed on the node.

    python3 -I -B preflight.py --config C [--log FILE]

Steps, in order, every go command with GOTOOLCHAIN=local, GOCACHE and GOPATH under <S>/go and
XDG_CONFIG_HOME=<S>/go/config (common.go_env), and no key in its environment. Each step logs pass or fail as a
JSON line (default <trials_dir>/preflight.jsonl); the first failure stops it.

1. telemetry_off       `go telemetry off`: writes the mode file in <S>/go/config. GOTELEMETRY in the environment is
                       only reported by go env, never read; the mode file is what turns telemetry off.
2. telemetry_is_off    `go env GOTELEMETRY` prints off.
3. sandbox_tests       `go test -count=1 -v -run 'RunCannotLeaveItsProcessGroup|SocketFilter|NamedDevices'
                       ./internal/tools/ ./internal/sandbox/` in the aos clone: every matched test passes and none is
                       skipped, and the Linux-only REQUIRED_TESTS are among them. No module download: GOPROXY=off.
4. selfcheck_fleet,    ch16gate selfcheck on each fixture with its hidden dir: the start tree fails only the
   selfcheck_fleet-dev search, the reference passes, the mechanical rewrite fails the hidden tests, the gate is
                       deterministic.
5. strata_timings      GET <root>/props, then one tiny chat completion (8 tokens); the reply must carry "timings".
                       Nothing on the server is changed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common  # noqa: E402

TEST_PATTERN = "RunCannotLeaveItsProcessGroup|SocketFilter|NamedDevices"
# Linux-only tests that must be among those passed: a run cannot leave its process group, and a confined command
# reaches only the named devices in /dev while the agents' tools still work.
REQUIRED_TESTS = ("TestRunCannotLeaveItsProcessGroup", "TestDevIsNamedDevicesOnly", "TestConfinedToolsWithNamedDevices")
TEST_PACKAGES = ("./internal/tools/", "./internal/sandbox/")


def _go(cfg: dict) -> str:
    return os.path.join(cfg["goroot"], "bin", "go")


def _env(cfg: dict) -> dict:
    return common.go_env(cfg, cfg["go_config"])


def _run(cmd: list, cfg: dict, cwd: str | None = None, env: dict | None = None, timeout: int = 900):
    return subprocess.run(cmd, cwd=cwd, env=env or _env(cfg), capture_output=True, text=True, timeout=timeout)


def _tail(s: str, n: int = 1500) -> str:
    return s[-n:].strip()


def step_telemetry_off(cfg: dict) -> tuple:
    p = _run([_go(cfg), "telemetry", "off"], cfg)
    return p.returncode == 0, _tail(p.stdout + p.stderr) or "ok"


def step_telemetry_is_off(cfg: dict) -> tuple:
    p = _run([_go(cfg), "env", "GOTELEMETRY"], cfg)
    value = p.stdout.strip()
    return p.returncode == 0 and value == "off", f"GOTELEMETRY={value}"


def judge_test_output(out: str) -> tuple:
    passed = re.findall(r"^\s*--- PASS: (\S+)", out, re.M)
    failed = re.findall(r"^\s*--- FAIL: (\S+)", out, re.M)
    skipped = re.findall(r"^\s*--- SKIP: (\S+)", out, re.M)
    top = [t for t in passed if "/" not in t]
    ok = (not failed and not skipped and all(t in top for t in REQUIRED_TESTS)
          and any(t.startswith("TestSocketFilter") for t in top))
    return ok, f"passed {top}; failed {failed}; skipped {skipped}"


def step_sandbox_tests(cfg: dict) -> tuple:
    env = _env(cfg)
    env["GOFLAGS"] = ""  # the aos module is not vendored; GOPROXY=off still forbids any download
    p = _run([_go(cfg), "test", "-count=1", "-v", "-run", TEST_PATTERN, *TEST_PACKAGES], cfg, cwd=cfg["aos_clone"],
             env=env)
    ok, detail = judge_test_output(p.stdout)
    if p.returncode != 0:
        ok, detail = False, f"exit {p.returncode}; {detail}; {_tail(p.stdout + p.stderr, 800)}"
    return ok, detail


def step_selfcheck(cfg: dict, name: str, workdir: str) -> tuple:
    report = os.path.join(workdir, f"selfcheck-{name}.json")
    p = _run([cfg["gate_bin"], "selfcheck", "-start", os.path.join(cfg["fixtures_root"], name),
              "-hidden", os.path.join(cfg["hidden_root"], name), "-work", os.path.join(workdir, f"selfcheck-{name}"),
              "-go", _go(cfg), "-report", report], cfg)
    return p.returncode == 0, f"report {report}" if p.returncode == 0 else _tail(p.stdout + p.stderr)


def step_strata(cfg: dict, timeout: float = 120.0) -> tuple:
    key = common.read_key(cfg)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    key = None
    try:
        with urllib.request.urlopen(urllib.request.Request(common.strata_root(cfg["base_url"]) + "/props", headers=headers),
                                    timeout=timeout) as resp:
            props = json.loads(resp.read())
        body = json.dumps({"model": cfg["model"], "messages": [{"role": "user", "content": "Reply with the word ok."}],
                           "max_tokens": 8, "stream": False}).encode()
        req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/chat/completions", data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            reply = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code} from {e.url.split('?')[0]}"
    except (urllib.error.URLError, OSError, ValueError) as e:
        return False, f"{type(e).__name__}"
    timings = reply.get("timings") if isinstance(reply, dict) else None
    window, key = common.context_window(props)
    ok = isinstance(props, dict) and isinstance(timings, dict) and bool(timings) and window > 0
    return ok, (f"context window {window or 'not found'}" + (f" ({key})" if key else "") +
                f"; props keys {len(props) if isinstance(props, dict) else 0};"
                f" timings {sorted(timings) if isinstance(timings, dict) else None}")


def steps(cfg: dict, workdir: str) -> list:
    return [
        ("telemetry_off", lambda: step_telemetry_off(cfg)),
        ("telemetry_is_off", lambda: step_telemetry_is_off(cfg)),
        ("sandbox_tests", lambda: step_sandbox_tests(cfg)),
        ("selfcheck_fleet", lambda: step_selfcheck(cfg, "fleet", workdir)),
        ("selfcheck_fleet-dev", lambda: step_selfcheck(cfg, "fleet-dev", workdir)),
        ("strata_timings", lambda: step_strata(cfg)),
    ]


def run(cfg: dict, log_path: str, workdir: str) -> bool:
    os.makedirs(workdir, exist_ok=True)
    for name, step in steps(cfg, workdir):
        try:
            ok, detail = step()
        except (OSError, subprocess.SubprocessError, common.ConfigError) as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        entry = {"step": name, "ok": ok, "detail": detail,
                 "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        with open(log_path, "a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        print(f"preflight: {name}: {'pass' if ok else 'FAIL'} ({detail})", flush=True)
        if not ok:
            return False
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--log")
    args = parser.parse_args(argv)
    cfg = common.load_config(args.config)
    workdir = os.path.join(cfg["trials_dir"], "preflight")
    log = args.log or os.path.join(cfg["trials_dir"], "preflight.jsonl")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    return 0 if run(cfg, log, workdir) else 1


if __name__ == "__main__":
    sys.exit(main())
