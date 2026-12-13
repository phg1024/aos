"""Can pi run confined? The study's first node check, with a stub model: no Strata, no key, no GPU.

    python3 -I -B nodecheck.py --aos BIN --out DIR [--platform linux-x64] [--tarball FILE]

Standard library only. It unpacks the pinned pi build (common.pinned_tarball: the sha256 is checked; nothing
is fetched), starts stubmodel.py, and runs one trial of each arm (drive.py) on the smoke scenario
(scenarios/smoke), the runner killed after the relay's 2nd call. The relay runs in loopback mode with a
throwaway key file made here, so the key path is real but holds no key.

The stub's turns ask pi's bash tool for its process ids and group, for a file, for a command that sleeps
past the kill, and for out.txt; then pi says done. So the summary (DIR/nodecheck.json, and printed) says:
- whether pi started at all under AOS's sandbox (Landlock and the socket filter on Linux, sandbox-exec on
  macOS), and whether its bash tool ran (one.txt) or failed (the tool results' text, cut);
- the process group pi's bash ran its command in (ids.txt): pi's own, or a new one;
- what reap stopped, whether recover resumed pi's session and ended with a passing verdict, and which of pi's
  commands outlived the kill (survivors);
- the same for the alone arm, unconfined: pi's own behaviour as the baseline.
It exits 0 when the AOS arm's pi ran its bash tool and ended with a pass, else 1. It decides nothing more:
whatever it shows goes to Book before any workaround.
"""

from __future__ import annotations

import argparse
import json
import platform as platform_mod
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import stubmodel  # noqa: E402

TURNS = [
    {"bash": "echo one > one.txt; ps -o pid=,ppid=,pgid= -p $$ > ids.txt 2>&1; echo pi-pid $PPID >> ids.txt"},
    {"bash": "sleep 5; echo two > two.txt"},
    {"bash": "echo hello > out.txt"},
    {"say": "done: out.txt holds hello"},
]


def default_platform() -> str:
    machine = platform_mod.machine().lower()
    if sys.platform == "darwin":
        return "darwin-arm64"
    if machine in ("x86_64", "amd64"):
        return "linux-x64"
    raise SystemExit(f"no pinned pi build for {sys.platform}/{machine}")


def tool_results(trial: Path, limit: int = 300) -> list[str]:
    """The text of each tool result in pi's sessions, cut to LIMIT characters."""
    out = []
    for session in sorted((trial / "ws" / common.STATE_DIR / "sessions").glob("*.jsonl")):
        for line in session.read_text(errors="replace").splitlines():
            try:
                msg = (json.loads(line).get("message") or {})
            except ValueError:
                continue
            if msg.get("role") == "toolResult":
                text = " ".join(p.get("text", "") for p in msg.get("content") or [] if isinstance(p, dict))
                out.append(text[:limit])
    return out


def arm(name: str, a, bundle: Path, out: Path, key: Path) -> dict:
    stub = stubmodel.Stub(TURNS, str(out / f"{name}-stub.jsonl"))
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    trial = out / f"{name}-trial"
    argv = [sys.executable, "-I", "-B", str(HERE / "drive.py"), name, "--scenario", str(HERE / "scenarios" / "smoke"),
            "--trial", str(trial), "--pi-bundle", str(bundle), "--upstream", f"127.0.0.1:{stub.server_address[1]}",
            "--key-file", str(key), "--kill-after", "2", "--budget", "300", "--model", stubmodel.MODEL]
    if name == "aos":
        argv += ["--aos", a.aos, "--tmp", str(out / "tmp")]
    started = time.monotonic()
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900)
    stub.shutdown()
    rec = json.loads((trial / "trial.json").read_text()) if (trial / "trial.json").is_file() else {}
    ws = trial / "ws"
    summary = {
        "driver_exit": r.returncode, "driver_stderr": r.stderr[-3000:], "seconds": round(time.monotonic() - started, 1),
        "stub_calls": len(stub.calls), "relay_calls": rec.get("relay_calls"),
        "files": sorted(p.name for p in ws.iterdir()) if ws.is_dir() else [],
        "ids": (ws / "ids.txt").read_text()[:500] if (ws / "ids.txt").is_file() else None,
        "tool_results": tool_results(trial),
        "timeline": rec.get("timeline"), "pi_processes": rec.get("pi_processes"),
        "hidden_check": rec.get("hidden_check"),
        "resumed_with_history": [c["messages"] for c in stub.calls],
    }
    if name == "aos":
        for log in ("run.log", "recover.log"):
            path = trial / log
            if path.is_file():
                text = path.read_text(errors="replace")
                summary[log] = text[-1500:]
        exit_json = ws / common.STATE_DIR / "exit.json"
        if exit_json.is_file():
            summary["adapter_exit"] = json.loads(exit_json.read_text())
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--aos", required=True, help="the aos binary under test")
    ap.add_argument("--out", required=True, help="an empty directory for the check's files")
    ap.add_argument("--platform", default=None, help="the pi build (default: this machine's)")
    ap.add_argument("--tarball", help="the pinned tarball (default: the cache's, PI_HARBOR_CACHE)")
    ap.add_argument("--arms", default="aos,alone")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    plat = a.platform or default_platform()
    tarball = common.pinned_tarball(plat, Path(a.tarball) if a.tarball else None)
    bundle = common.extract_bundle(tarball, out / "bundle")
    key = out / "throwaway.key"
    common.write_private(key, "not-a-key-nodecheck\n")
    (out / "tmp").mkdir()
    report = {"platform": plat, "tarball_sha256": common.RELEASE_SHA256[plat], "aos": str(Path(a.aos).resolve()),
              "python": sys.version.split()[0], "arms": {}}
    for name in a.arms.split(","):
        report["arms"][name] = arm(name, a, bundle, out, key)
    aos = report["arms"].get("aos", {})
    ok = bool(aos) and "one.txt" in aos.get("files", []) and (aos.get("hidden_check") or {}).get("status") == "ok"
    report["aos_arm_ran_pi_and_passed"] = ok
    (out / "nodecheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    shutil.rmtree(out / "bundle", ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
