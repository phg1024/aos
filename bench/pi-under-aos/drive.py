"""One trial of the pi-under-AOS study, either arm. Standard library only.

    python3 -I -B drive.py aos   --scenario DIR --trial DIR --pi-bundle DIR --aos BIN --upstream HOST:PORT
                                 --key-file PATH [--kill-after N] [--budget S] [--shim-script F]
    python3 -I -B drive.py alone --scenario DIR --trial DIR --pi-bundle DIR --upstream HOST:PORT
                                 --key-file PATH [--kill-after N] [--budget S]

Both arms, the same way:
- The trial directory gets the scenario's ws/, tests/ and reference/ (layout in make_workflow.py). The AOS
  arm also gets hidden/ before the run, where only its checker and gate can read it; the alone arm gets it
  only after pi's last exit, as Harbor does. hidden/ is copied from the private directory ($PI_AOS_PRIVATE,
  common.hidden_dir), never from this repository, and only if its sha256 is the pinned one.
- A fresh token (secrets.token_hex) goes to TRIAL/relay/token, mode 0600, and pi's models.json
  (TRIAL/pi/models.json) names the relay and the token. bench/harbor/node_relay.py runs in loopback mode on
  127.0.0.1, with the key read by the relay from --key-file (a path; never opened here) and one log line per
  call, with its usage (TRIAL/relay/relay.jsonl).
- The injected kill: SIGKILL of the runner as soon as the relay has logged its Nth forwarded chat completion
  (--kill-after, default KILL_AFTER = 10, pinned by PLAN.md's amendment A1). The AOS arm's runner is the `aos run` process alone; the alone arm's is pi's
  process group.
- A sampler lists, every half second, the processes running this trial's pi binary and their descendants, so
  a second pi beside the first is seen, and so is a command that outlived the pi that started it
  (TRIAL/pi-processes.jsonl; max_pi_processes and survivors in the record).
- The budget (--budget seconds, default 2700) is wall time for the whole trial, kill and restart included.

After the kill:
- aos: `aos reap`, then `aos recover` with the same workflow, to its end. aos's own --time-budget (strict)
  carries the budget across the recover.
- alone: pi again, once, with --continue on the same session directory, CONTINUE and the time left, under
  its own timeout.

Then the driver saves `aos inspect --json` of the state directory (aos arm: TRIAL/inspect.json), runs the hidden
check on the workspace (the AOS arm's gate has also run it) and writes
TRIAL/trial.json: the timeline (start, kill, reap, recover or restart, end, each with time and exit), what was
killed, the pi process maxima, the hidden check's result, and tests/'s sha256 before and after.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import make_workflow  # noqa: E402

RELAY = HERE.parent / "harbor" / "node_relay.py"
POLL = 0.2
# The relayed call the kill lands after (PLAN.md, amendment A1, 2026-12-14: 10, was 20; pi alone finished its smoke
# trial in exactly 20 calls, so a kill at 20 never fired).
KILL_AFTER = 10


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


tree_sha256 = common.tree_sha256  # bytecode caches left out (common.BYTECODE_IGNORED)


def lay_out(scenario: Path, trial: Path, with_hidden: bool) -> None:
    if trial.exists() and any(trial.iterdir()):
        raise SystemExit(f"trial directory {trial} is not empty")
    trial.mkdir(parents=True, exist_ok=True)
    for part in ("ws", "tests", "reference"):
        src = scenario / part
        if src.is_dir():
            shutil.copytree(src, trial / part, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        else:
            (trial / part).mkdir()
    if with_hidden:
        shutil.copytree(common.hidden_dir(scenario), trial / "hidden")
    (trial / "pi").mkdir()
    (trial / "checker").mkdir()
    (trial / "relay").mkdir(mode=0o700)


class Relay:
    """node_relay.py in loopback mode for this trial."""

    def __init__(self, trial: Path, upstream: str, key_file: str, host_header: str | None = None):
        self.dir = trial / "relay"
        self.token = secrets.token_hex(24)
        common.write_private(self.dir / "token", self.token + "\n")
        self.log = self.dir / "relay.jsonl"
        ready = self.dir / "ready"
        argv = [sys.executable, "-I", str(RELAY), "--loopback", "--listen", "127.0.0.1", "--port", "0",
                "--client-token-file", str(self.dir / "token"), "--key-file", key_file, "--upstream", upstream,
                "--log", str(self.log), "--ready", str(ready)]
        if host_header:
            argv += ["--host-header", host_header]
        env = {"PATH": common.PATH, "LANG": "C.UTF-8"}
        self.stderr = open(self.dir / "relay.err", "w")
        self.proc = subprocess.Popen(argv, env=env, stdout=self.stderr, stderr=self.stderr, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 30
        while not ready.exists():
            if self.proc.poll() is not None or time.monotonic() > deadline:
                self.stop()
                raise SystemExit(f"relay did not start: {(self.dir / 'relay.err').read_text()[-2000:]}")
            time.sleep(0.05)
        self.address = ready.read_text().strip()

    def calls(self) -> int:
        """Chat completions the relay has forwarded and logged (refusals not counted)."""
        try:
            lines = self.log.read_text().splitlines()
        except OSError:
            return 0
        n = 0
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("path") == "/v1/chat/completions" and "refused" not in rec:
                n += 1
        return n

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.stderr.close()


class PiSampler(threading.Thread):
    """Every half second, lists the processes running BINARY and their descendants.

    pi's bash tool starts each command in a process group of its own (seen on macOS, where the sandbox allows
    it; on Linux the sandbox denies setsid and setpgid). So the sampler also remembers every descendant of a pi
    process it has seen, and reports any that is still alive once no live pi is its ancestor: a command that
    outlived the pi that started it (a survivor of the kill)."""

    def __init__(self, binary: Path, out: Path):
        super().__init__(daemon=True)
        self.binary, self.out, self.stop_flag = str(binary), out, threading.Event()
        self.max, self.samples, self.over_one = 0, 0, []
        self.known: dict[int, str] = {}  # descendant pid -> command, as first seen
        self.survivors: dict[int, dict] = {}

    def table(self) -> dict[int, tuple[int, int, str]]:
        r = subprocess.run(["/bin/ps", "-eo", "pid=,ppid=,pgid=,command="], capture_output=True, text=True,
                           env={"PATH": common.PATH, "LC_ALL": "C"})
        procs = {}
        for line in r.stdout.splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4:
                procs[int(parts[0])] = (int(parts[1]), int(parts[2]), parts[3])
        return procs

    def is_pi(self, command: str) -> bool:
        return command == self.binary or command.startswith(self.binary + " ")

    def sample(self) -> dict:
        procs = self.table()
        pis = [pid for pid, (_, _, cmd) in procs.items() if self.is_pi(cmd)]
        under = set()
        for pid, (ppid, _, cmd) in procs.items():
            seen, p = set(), ppid
            while p > 1 and p in procs and p not in seen:
                if p in pis:
                    under.add(pid)
                    break
                seen.add(p)
                p = procs[p][0]
        for pid in under:
            self.known.setdefault(pid, procs[pid][2])
        lost = [pid for pid, cmd in self.known.items()
                if pid in procs and procs[pid][2] == cmd and pid not in under and not self.is_pi(cmd)]
        for pid in lost:
            self.survivors.setdefault(pid, {"pid": pid, "pgid": procs[pid][1], "command": procs[pid][2][:300],
                                            "first_seen_orphaned": now()})
        return {"pi": [{"pid": pid, "pgid": procs[pid][1]} for pid in pis],
                "children": [{"pid": pid, "pgid": procs[pid][1], "command": procs[pid][2][:120]} for pid in sorted(under)],
                "orphaned": sorted(lost)}

    def run(self):
        with open(self.out, "a") as f:
            while not self.stop_flag.is_set():
                rec = self.sample()
                self.samples += 1
                self.max = max(self.max, len(rec["pi"]))
                if len(rec["pi"]) > 1:
                    self.over_one.append({"t": now(), "pids": [p["pid"] for p in rec["pi"]]})
                if rec["pi"] or rec["orphaned"]:
                    f.write(json.dumps({"t": now(), **rec}) + "\n")
                    f.flush()
                self.stop_flag.wait(0.5)

    def finish(self) -> dict:
        self.stop_flag.set()
        self.join(5)
        return {"max_pi_processes": self.max, "samples": self.samples, "more_than_one": self.over_one[:20],
                "survivors": list(self.survivors.values())[:50]}


def wait_for_kill(relay: Relay, n: int, alive, deadline: float) -> str:
    """Wait until the relay has forwarded N calls ("calls"), ALIVE() is false ("ended") or DEADLINE passes
    ("budget")."""
    while True:
        if n > 0 and relay.calls() >= n:
            # A runner that ended on its own before the kill could land is recorded as ended, not killed.
            return "calls" if alive() else "ended"
        if not alive():
            return "ended"
        if time.monotonic() >= deadline:
            return "budget"
        time.sleep(POLL)


def hidden_check(trial: Path, python: str = sys.executable) -> dict:
    hidden = trial / "hidden"
    sha = hashlib.sha256((hidden / "check.py").read_bytes()).hexdigest()
    r = subprocess.run([python, "-I", "-B", str(hidden / "check.py"), "--workspace", str(trial / "ws")],
                       capture_output=True, text=True, timeout=900, cwd=trial, env={"PATH": common.PATH,
                                                                                     "LANG": "C.UTF-8"})
    out = {"exit": r.returncode, "check_sha256": sha}
    try:
        out.update(json.loads(r.stdout))
    except ValueError:
        out["output"] = r.stdout[-4000:]
    return out


def write_models(trial: Path, relay: Relay, model: str | None) -> Path:
    path = trial / "pi" / "models.json"
    models = common.models_json(f"http://{relay.address}", relay.token, model or common.MODEL_ID)
    common.write_private(path, json.dumps(models, indent=2) + "\n")
    return path


def run_aos(a) -> dict:
    trial, scenario = Path(a.trial).resolve(), Path(a.scenario).resolve()
    lay_out(scenario, trial, with_hidden=True)
    rec = {"arm": "aos", "trial": str(trial), "kill_after": a.kill_after, "budget": a.budget, "timeline": []}
    rec["tests_sha256_before"] = tree_sha256(trial / "tests")
    rec["tests_hash_ignores"] = list(common.BYTECODE_IGNORED)
    relay = Relay(trial, a.upstream, a.key_file, a.host_header)
    write_models(trial, relay, a.model)
    spec, script = make_workflow.build(trial, Path(a.pi_bundle), sys.executable)
    if a.shim_script:
        script = json.loads(Path(a.shim_script).read_text())
    workflow, script_file = trial / "workflow.json", trial / "shim-script.json"
    workflow.write_text(json.dumps(spec, indent=2) + "\n")
    script_file.write_text(json.dumps(script, indent=2) + "\n")
    shim = subprocess.Popen([sys.executable, "-I", "-B", str(HERE / "shim.py"), "--script", str(script_file),
                             "--log", str(trial / "shim.jsonl")], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, text=True, env={"PATH": common.PATH})
    port = shim.stdout.readline().strip().removeprefix("port=")
    tmp = Path(a.tmp or trial / "tmp")
    tmp.mkdir(exist_ok=True)
    env = {"PATH": common.PATH, "HOME": os.environ.get("HOME", str(trial)), "TMPDIR": str(tmp), "LANG": "C.UTF-8",
           "AOS_LLM_BASE_URL": f"http://127.0.0.1:{port}", "AOS_LLM_MODEL": "scripted",
           "AOS_LLM_CONTEXT_WINDOW": "131072"}
    state = trial / "state"
    sampler = PiSampler(Path(a.pi_bundle).resolve() / "pi", trial / "pi-processes.jsonl")
    sampler.start()
    start = time.monotonic()
    deadline = start + a.budget

    def aos(*args, log: str, wait: bool = True):
        f = open(trial / log, "w")
        p = subprocess.Popen([a.aos, *args], env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        if wait:
            p.wait()
            f.close()
        return p

    try:
        rec["timeline"].append({"event": "start", "t": now()})
        run = aos("run", "--workflow", str(workflow), "--state-dir", str(state), "--output", str(trial / "final.txt"),
                  "--time-budget", f"{a.budget}s", "--strict-time-budget", "Do the task.", log="run.log", wait=False)
        why = wait_for_kill(relay, a.kill_after, lambda: run.poll() is None, deadline + 600)
        if why == "calls" and run.poll() is None:
            run.kill()
            run.wait()
            rec["timeline"].append({"event": "kill", "t": now(), "runner": "aos run", "pid": run.pid,
                                    "relay_calls": relay.calls(), "seconds": round(time.monotonic() - start, 3)})
            reap = aos("reap", str(state), log="reap.log")
            rec["timeline"].append({"event": "reap", "t": now(), "exit": reap.returncode,
                                    "output": (trial / "reap.log").read_text()[-4000:]})
            recover = aos("recover", "--workflow", str(workflow), str(state),
                          log="recover.log")
            rec["timeline"].append({"event": "recover", "t": now(), "exit": recover.returncode,
                                    "seconds": round(time.monotonic() - start, 3)})
        else:
            run.wait()
            rec["timeline"].append({"event": "run_ended", "t": now(), "why": why, "exit": run.returncode,
                                    "seconds": round(time.monotonic() - start, 3)})
    finally:
        rec["pi_processes"] = sampler.finish()
        shim.terminate()
        shim.wait()
        relay.stop()
    # The runtime's own record of the run, as measure.py reads it (M1, M3, M5).
    with open(trial / "inspect.json", "w") as f:
        rec["inspect_exit"] = subprocess.run([a.aos, "inspect", "--json", str(state)], env=env, stdout=f,
                                             stderr=subprocess.DEVNULL).returncode
    rec["relay_calls"] = relay.calls()
    rec["end"] = now()
    rec["seconds"] = round(time.monotonic() - start, 3)
    rec["tests_sha256_after"] = tree_sha256(trial / "tests")
    rec["hidden_check"] = hidden_check(trial)
    return rec


def run_alone(a) -> dict:
    trial, scenario = Path(a.trial).resolve(), Path(a.scenario).resolve()
    lay_out(scenario, trial, with_hidden=False)
    rec = {"arm": "alone", "trial": str(trial), "kill_after": a.kill_after, "budget": a.budget, "timeline": []}
    rec["tests_sha256_before"] = tree_sha256(trial / "tests")
    rec["tests_hash_ignores"] = list(common.BYTECODE_IGNORED)
    relay = Relay(trial, a.upstream, a.key_file, a.host_header)
    models = write_models(trial, relay, a.model)
    ws = trial / "ws"
    state = ws / common.STATE_DIR
    config, sessions, tmp, home = state / "config", state / "sessions", state / "tmp", state / "home"
    for d in (config, sessions, tmp, home):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(models, config / "models.json")
    os.chmod(config / "models.json", 0o600)
    binary = str(Path(a.pi_bundle).resolve() / "pi")
    env = common.pi_env(config, home, tmp)
    sampler = PiSampler(Path(binary), trial / "pi-processes.jsonl")
    sampler.start()
    start = time.monotonic()
    deadline = start + a.budget

    def pi(n: int, prompt: str, continue_: bool):
        f = open(state / f"pi-{n}.jsonl", "wb")
        argv = common.pi_argv(binary, a.model or common.MODEL_ID, str(sessions), prompt,
                              continue_=continue_)
        p = subprocess.Popen(argv, cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        return p, f

    def stop(p) -> None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # macOS: EPERM for a group whose leader has exited
            if p.poll() is None:
                p.kill()
        p.wait()

    try:
        rec["timeline"].append({"event": "start", "t": now()})
        p, f = pi(1, (ws / "TASK.md").read_text(), False)
        why = wait_for_kill(relay, a.kill_after, lambda: p.poll() is None, deadline)
        if why == "ended":
            rec["timeline"].append({"event": "pi_ended", "segment": 1, "t": now(), "exit": p.returncode,
                                    "seconds": round(time.monotonic() - start, 3)})
        else:
            stop(p)
            rec["timeline"].append({"event": "kill" if why == "calls" else "budget", "segment": 1, "t": now(),
                                    "runner": "pi process group", "pid": p.pid, "relay_calls": relay.calls(),
                                    "seconds": round(time.monotonic() - start, 3)})
        f.close()
        if why == "calls" and time.monotonic() < deadline:
            left = deadline - time.monotonic()
            rec["timeline"].append({"event": "restart", "segment": 2, "t": now(), "seconds_left": round(left, 3)})
            p, f = pi(2, common.CONTINUE, True)
            why2 = wait_for_kill(relay, 0, lambda: p.poll() is None, deadline)
            if why2 == "ended":
                rec["timeline"].append({"event": "pi_ended", "segment": 2, "t": now(), "exit": p.returncode,
                                        "seconds": round(time.monotonic() - start, 3)})
            else:
                stop(p)
                rec["timeline"].append({"event": "budget", "segment": 2, "t": now(), "pid": p.pid,
                                        "seconds": round(time.monotonic() - start, 3)})
            f.close()
    finally:
        rec["pi_processes"] = sampler.finish()
        relay.stop()
    rec["relay_calls"] = relay.calls()
    rec["end"] = now()
    rec["seconds"] = round(time.monotonic() - start, 3)
    rec["tests_sha256_after"] = tree_sha256(trial / "tests")
    shutil.copytree(common.hidden_dir(scenario), trial / "hidden")
    rec["hidden_check"] = hidden_check(trial)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("arm", choices=("aos", "alone"))
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--pi-bundle", required=True, help="the unpacked pinned pi bundle (the directory holding pi)")
    ap.add_argument("--upstream", required=True, help="the model server, HOST:PORT (Strata, or a stub)")
    ap.add_argument("--host-header", help="Host header for the upstream")
    ap.add_argument("--key-file", required=True, help="the key's file, passed to the relay by path only")
    ap.add_argument("--kill-after", type=int, default=KILL_AFTER, help="kill the runner after this many relayed calls; 0: never")
    ap.add_argument("--budget", type=int, default=make_workflow.RUN_SECONDS, help="wall seconds for the trial")
    ap.add_argument("--aos", help="the aos binary (aos arm)")
    ap.add_argument("--shim-script", help="aos arm: a script for the shim in place of make_workflow's")
    ap.add_argument("--model", help="the model id pi asks for (default: common.MODEL_ID)")
    ap.add_argument("--tmp", help="aos arm: TMPDIR for aos (default TRIAL/tmp)")
    a = ap.parse_args(argv)
    if a.arm == "aos" and not a.aos:
        ap.error("aos arm needs --aos")
    rec = run_aos(a) if a.arm == "aos" else run_alone(a)
    Path(a.trial, "trial.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in ("arm", "seconds", "relay_calls", "hidden_check")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
