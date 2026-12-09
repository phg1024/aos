"""The Chapter 16 trial driver: one trial of one arm, from a fresh trial directory to its gate verdict and profile.

    python3 -I -B driver.py trial --config C --arm S|F3|F1 --fixture fleet|fleet-dev --repeat R --seed N --id ID
    python3 -I -B driver.py pin --fixtures DIR --out fixtures.json      (the fixtures' tree hashes, committed)

A trial, in order (design section 3; Book's driver brief, 2026-12-08):
1. A fresh trial directory T (it must not exist). The fixture's tree hash is checked against fixtures.json, and it is
   copied to T/workspace (S) or T/tree (F); the copy's hash is checked too.
2. The package graph: `ch16gate graph` (`go list -json ./...` and the gate's own search) run on a private copy
   (T/private/graph-src, never granted), written to T/graph/graph.json: one line per module package, relative paths
   only (every arm's agents read it).
3. The agents' Go config: a copy of the node's go_config (telemetry off) at T/goconfig, so no agent writes to the
   shared one; the agents' `check`, a copy of ch16gate, at T/bin.
4. The workflow: make_workflow's template for the arm, rendered for T.
5. Pre-checks. Any failure ends the trial before aos starts (status precheck_failed, exit 3):
   - grants: no path any agent, worker or integration command is granted (mounts, read and write paths, the
     worker root and its source, the integrated tree) is, contains or lies inside the aos clone, the hidden root,
     the scores dir or the key file, or has a component named "hidden"; nothing is granted outside T but the
     toolchain; and the Landlock rules of Ch 14 hold (no read-only mount or state dir inside a wider grant, every
     write path exists);
   - Strata answers (GET <base_url>/models with the key);
   - Strata's /props gives the context window (default_generation_settings.n_ctx, else n_ctx);
   - the fixture's tree hash matches its pin;
   - the disk (disk_path, /home on the node) has at least disk_min_gb GB free.
6. aos run, with the strict wall (--time-budget 3600s --strict-time-budget), AOS_LLM_SLOTS=1,
   AOS_LLM_CONTEXT_WINDOW set to the window read in step 5 (so AOS compacts on real prompt tokens at 0.8 of it, not
   by characters; trial.json's compaction says what run.started recorded, and a run that shows no numeric window or
   a default compaction is infra_error after the gate), the fault armed by
   the seed (AOS_FAULT), the key read from key_file into AOS_LLM_API_KEY only, in a process group of its own
   killed (the whole group) if it outlives the wall by 300 s. An aos that leaves no kernel log (it never started a
   run) ends the trial as infra_error before the gate, so a schedule stops there.
7. ch16gate check on the final tree (T/workspace or T/tree): the full report to <scores>/<id>/scores.json, the
   public verdict to T/verdict.json; the quality numbers to <scores>/<id>/quality.json.
8. aos-profile on T/state: T/profile.json, with model_slot.
9. The fault's recovery check from T/state (recovery.py), and T/trial.json: what Eval reports (pass/fail, walls,
   recovery, model_slot, paths). The quality and hidden numbers stay in the scores dir.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common  # noqa: E402
import make_workflow  # noqa: E402
import recovery  # noqa: E402

FIXTURES_JSON = os.path.join(HERE, "fixtures.json")
GOAL = "Migrate the repository as its MIGRATION.md and CONTRACT.json describe."
KILL_GRACE = 300


def log(msg: str) -> None:
    print(f"driver: {msg}", file=sys.stderr, flush=True)


# ---- pre-checks -------------------------------------------------------------------------------------------------

def _within(base: str, target: str) -> bool:
    return target == base or target.startswith(base.rstrip("/") + "/")


def _real(p: str) -> str:
    return os.path.realpath(p)


def check_grants(spec: dict, cfg: dict, trial: str) -> list:
    """Every path the workflow grants, against what no agent may reach. Returns the problems found."""
    problems = []
    forbidden = [("aos clone", cfg["aos_clone"]), ("hidden root", cfg["hidden_root"]),
                 ("scores dir", cfg["scores_dir"]), ("key file", cfg["key_file"])]
    allowed_roots = [_real(trial), _real(cfg["goroot"])]
    for granted in make_workflow.grants(spec):
        g = _real(granted)
        if "hidden" in g.split("/") or "hidden" in granted.split("/"):
            problems.append(f"grant {granted} is a hidden/ path")
        for name, path in forbidden:
            f = _real(path)
            if _within(g, f) or _within(f, g):
                problems.append(f"grant {granted} reaches the {name} ({path})")
        if not any(_within(root, g) for root in allowed_roots):
            problems.append(f"grant {granted} is outside the trial directory and the toolchain")
        if g == _real(trial):
            problems.append(f"grant {granted} is the whole trial directory")
    problems += unconfinable(spec, os.path.join(trial, "state"))
    problems += missing_write_paths(spec)
    return sorted(set(problems))


def _scopes(caps: dict, mounts: list):
    reads, writes, read_only = [], [], []
    for m in mounts:
        root = _real(m["host_path"])
        for scope in map(_real, caps.get("read_paths", [])):
            if _within(scope, root) or _within(root, scope):
                reads.append(root if _within(scope, root) else scope)
        if m.get("read_only"):
            read_only.append(root)
            continue
        for scope in map(_real, caps.get("write_paths", [])):
            if _within(scope, root) or _within(root, scope):
                writes.append(root if _within(scope, root) else scope)
    return reads, writes, read_only


def unconfinable(spec: dict, state_dir: str) -> list:
    """Ch 14's lesson (its make_workflow.unconfinable): Landlock only adds rights, so a read-only mount or the state
    directory strictly inside another granted root cannot be kept out, and a read-only mount inside a writable one
    cannot be kept read-only. macOS can express both, so only the node would refuse. Checked for every agent (its
    capabilities and its delegable set) and the integration commands."""
    problems = []
    holders = []
    for agent in spec.get("agents", []):
        holders.append((f"agent {agent.get('id', '?')}", agent.get("capabilities", {}), agent.get("mounts", [])))
        if agent.get("delegable"):
            holders.append((f"agent {agent.get('id', '?')} (delegable)", agent["delegable"], agent.get("mounts", [])))
    if spec.get("integration"):
        integ = spec["integration"]
        holders.append(("integration", integ.get("capabilities", {}), integ.get("mounts", [])))
    for name, caps, mounts in holders:
        reads, writes, read_only = _scopes(caps, mounts)
        for denied, kind in [(r, "read-only mount") for r in read_only] + [(_real(state_dir), "state dir")]:
            for root in sorted(set(reads + writes)):
                if root != denied and _within(root, denied):
                    problems.append(f"{name}: {kind} {denied} lies inside granted {root}, which Landlock cannot carve out")
        for denied in read_only:
            for root in sorted(set(writes)):
                if _within(root, denied) and root != denied:
                    problems.append(f"{name}: read-only mount {denied} lies inside writable {root}")
    return problems


def missing_write_paths(spec: dict) -> list:
    """Ch 14's other lesson: Landlock grants nothing on a missing path, so every write path must exist before aos
    starts."""
    problems = []
    for agent in spec.get("agents", []):
        for key in ("capabilities", "delegable"):
            for path in agent.get(key, {}).get("write_paths", []):
                if not os.path.isdir(path):
                    problems.append(f"agent {agent.get('id', '?')}: write path {path} does not exist")
    return problems


def check_strata(cfg: dict, timeout: float = 10.0) -> list:
    url = cfg["base_url"].rstrip("/") + "/models"
    try:
        key = common.read_key(cfg)
    except (OSError, common.ConfigError) as e:
        return [f"key file: {type(e).__name__}"]
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    key = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        return [f"Strata: GET /models answered {e.code}"]
    except (urllib.error.URLError, OSError, ValueError) as e:
        return [f"Strata: GET /models failed ({type(e).__name__})"]
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        return ["Strata: GET /models gave no model list"]
    return []


def check_fixture(fixture_dir: str, name: str, pins: dict) -> list:
    want = pins.get(name)
    if not want:
        return [f"fixture {name} has no pin in fixtures.json"]
    try:
        got = common.tree_hash(fixture_dir)
    except (OSError, common.TreeError) as e:
        return [f"fixture {name}: {e}"]
    return [] if got == want else [f"fixture {name}: tree hash {got} is not its pin {want}"]


def check_disk(cfg: dict) -> list:
    try:
        free = shutil.disk_usage(cfg["disk_path"]).free
    except OSError as e:
        return [f"disk {cfg['disk_path']}: {e}"]
    need = cfg["disk_min_gb"] * 1e9
    return [] if free >= need else [f"disk {cfg['disk_path']}: {free / 1e9:.1f} GB free, under {cfg['disk_min_gb']} GB"]


def check_context_window(cfg: dict, found: dict, timeout: float = 10.0) -> list:
    """Strata's context window, from /props, into found["context_window"] (and the key it came from). Without it
    AOS falls back to its character compaction (ch16-smoke-2: 73 compactions in S at prompts of 4-9k tokens), so a
    trial without it does not start."""
    try:
        key = common.read_key(cfg)
    except (OSError, common.ConfigError) as e:
        return [f"key file: {type(e).__name__}"]
    req = urllib.request.Request(common.strata_root(cfg["base_url"]) + "/props",
                                 headers={"Authorization": f"Bearer {key}"})
    key = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            props = json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        return [f"Strata: GET /props answered {e.code}"]
    except (urllib.error.URLError, OSError, ValueError) as e:
        return [f"Strata: GET /props failed ({type(e).__name__})"]
    window, where = common.context_window(props)
    if not window:
        return ["Strata: /props gives no context window (" + " or ".join(".".join(k) for k in common.WINDOW_KEYS) + ")"]
    found.update(context_window=window, context_window_key=where)
    return []


def prechecks(spec: dict, cfg: dict, trial: str, fixture_dir: str, name: str, pins: dict,
              found: dict | None = None) -> list:
    """All pre-checks, each run; [] when aos may start. found gets what a check read that the run needs (the
    context window)."""
    found = {} if found is None else found
    out = []
    for check, problems in (("grants", lambda: check_grants(spec, cfg, trial)),
                            ("strata", lambda: check_strata(cfg)),
                            ("context_window", lambda: check_context_window(cfg, found)),
                            ("fixture", lambda: check_fixture(fixture_dir, name, pins)),
                            ("disk", lambda: check_disk(cfg))):
        out += [{"check": check, "problem": p} for p in problems()]
    return out


# ---- the trial --------------------------------------------------------------------------------------------------

def load_pins() -> dict:
    with open(FIXTURES_JSON) as f:
        return json.load(f)


def final_tree(trial: str, arm: str) -> str:
    return os.path.join(trial, "workspace" if arm == "S" else "tree")


GRAPH_MAX_BYTES = 8192  # fleet's is about 1.7 KB; Book's bound is about 4 KB


def dependency_graph(cfg: dict, fixture_dir: str, trial: str) -> None:
    """The start tree's package graph (ch16gate graph), from a private copy. ch16-smoke-2: the raw
    `go list -deps -json` it replaces was standard library and all, and F1's supervisor could read it only in pages.
    The graph names relative paths only, so nothing of the private copy shows."""
    src = os.path.join(trial, "private", "graph-src")
    common.copy_tree(fixture_dir, src)
    os.makedirs(os.path.join(trial, "graph"))
    out = os.path.join(trial, "graph", "graph.json")
    proc = subprocess.run([cfg["gate_bin"], "graph", "-tree", src, "-go", os.path.join(cfg["goroot"], "bin", "go"),
                           "-out", out], cwd=src, env=common.go_env(cfg, cfg["go_config"]), capture_output=True,
                          timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ch16gate graph failed: {proc.stderr.decode(errors='replace')[-2000:]}")
    with open(out, "rb") as f:
        data = f.read()
    if len(data) > GRAPH_MAX_BYTES or src.encode() in data or os.path.realpath(src).encode() in data:
        raise RuntimeError(f"the package graph is {len(data)} bytes or names the private copy")
    json.loads(data)


def prepare(cfg: dict, arm: str, name: str, trial: str, pins: dict) -> dict:
    """Steps 1-4: the trial directory and the rendered workflow."""
    fixture_dir = os.path.join(cfg["fixtures_root"], name)
    problems = check_fixture(fixture_dir, name, pins)
    if problems:
        raise common.TreeError("; ".join(problems))
    os.makedirs(trial)
    for sub in ("state", "tmp", "private", "bin"):
        os.makedirs(os.path.join(trial, sub))
    tree = final_tree(trial, arm)
    common.copy_tree(fixture_dir, tree)
    if common.tree_hash(tree) != pins[name]:
        raise common.TreeError("the trial's copy of the fixture does not match its pin")
    if arm != "S":
        os.makedirs(os.path.join(trial, "workers"))
    dependency_graph(cfg, fixture_dir, trial)
    shutil.copytree(cfg["go_config"], os.path.join(trial, "goconfig"), symlinks=False)
    shutil.copy2(cfg["gate_bin"], os.path.join(trial, "bin", "ch16gate"))
    os.chmod(os.path.join(trial, "bin", "ch16gate"), 0o555)
    spec = make_workflow.render(make_workflow.template(arm, fixture_dir), trial, cfg["goroot"])
    common.write_json(os.path.join(trial, "workflow.json"), spec)
    return spec


def aos_env(cfg: dict, trial: str, fault: str, window: int) -> dict:
    """aos's environment. AOS_LLM_CONTEXT_WINDOW turns on the real-token compaction trigger (75edc7d) at the default
    ratio, 0.8 of the window, as in Ch 15's Run 2; AOS_COMPACT_RATIO is not passed (go_env is an allowlist)."""
    env = common.go_env(cfg, os.path.join(trial, "goconfig"))
    env.update({
        "AOS_LLM_CONTEXT_WINDOW": str(int(window)),
        "TMPDIR": os.path.join(trial, "tmp"),
        "AOS_LLM_BASE_URL": cfg["base_url"],
        "AOS_LLM_MODEL": cfg["model"],
        "AOS_LLM_SLOTS": "1",
        "AOS_FAULT": fault,
    })
    if cfg.get("backend"):
        env["AOS_LLM_BACKEND"] = cfg["backend"]
    return env


def started(trial: str) -> bool:
    """Whether aos began a run: its kernel log exists and holds at least one event (run.started is the first)."""
    try:
        with open(os.path.join(trial, "state", "kernel", "events.json")) as f:
            return bool(json.load(f))
    except (OSError, ValueError):
        return False


def compaction_record(trial: str) -> dict:
    """What run.started recorded about the window and compaction. ok: a numeric context_window and a configured
    (not "default") compaction."""
    try:
        with open(os.path.join(trial, "state", "kernel", "events.json")) as f:
            events = json.load(f)
    except (OSError, ValueError):
        events = []
    data = next((e.get("data") or {} for e in events if e.get("type") == "run.started"), {})
    out = {k: data.get(k) for k in ("context_window", "compaction_source", "compact_max_chars",
                                    "compact_max_prompt_tokens", "compact_target_prompt_tokens")}
    out["ok"] = str(out["context_window"] or "").isdigit() and out["compaction_source"] not in (None, "default")
    return out


def run_aos(cfg: dict, trial: str, fault: str, trial_id: str, window: int) -> dict:
    """Step 6. Returns the exit code, the wall and whether the driver had to kill it."""
    wall = int(cfg["wall_seconds"])
    cmd = [cfg["aos_bin"], "run", "--workflow", os.path.join(trial, "workflow.json"),
           "--state-dir", os.path.join(trial, "state"), "--output", os.path.join(trial, "final.txt"),
           "--report", os.path.join(trial, "report.html"), "--time-budget", f"{wall}s", "--strict-time-budget", GOAL]
    env = aos_env(cfg, trial, fault, window)
    env["AOS_LLM_API_KEY"] = common.read_key(cfg)
    began = time.monotonic()
    killed = False
    with open(os.path.join(trial, "run.log"), "wb") as out:
        proc = subprocess.Popen(cmd, cwd=trial, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        env = None
        try:
            code = proc.wait(timeout=wall + KILL_GRACE)
        except subprocess.TimeoutExpired:
            killed = True
            for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 30)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=grace)
                    break
                except subprocess.TimeoutExpired:
                    continue
            code = proc.returncode if proc.returncode is not None else -9
    return {"exit_code": code, "wall_s": round(time.monotonic() - began, 3), "killed_by_driver": killed}


def run_gate(cfg: dict, name: str, trial: str, arm: str, scores: str) -> dict:
    """Step 7."""
    fixture_dir = os.path.join(cfg["fixtures_root"], name)
    work = os.path.join(trial, "private", "gate")
    os.makedirs(scores)
    env = common.go_env(cfg, cfg["go_config"])
    began = time.monotonic()
    proc = subprocess.run([cfg["gate_bin"], "check", "-start", fixture_dir, "-hidden", os.path.join(cfg["hidden_root"], name),
                           "-tree", final_tree(trial, arm), "-work", work, "-go", os.path.join(cfg["goroot"], "bin", "go"),
                           "-report", os.path.join(scores, "scores.json"), "-verdict", os.path.join(trial, "verdict.json")],
                          env=env, capture_output=True, timeout=900)
    gate_s = round(time.monotonic() - began, 3)
    if proc.returncode != 0:
        return {"status": "error", "gate_s": gate_s, "error": proc.stderr.decode(errors="replace")[-500:]}
    with open(os.path.join(trial, "verdict.json")) as f:
        verdict = json.load(f)
    with open(os.path.join(scores, "scores.json")) as f:
        report = json.load(f)
    changes = report.get("changes", {})
    common.write_json(os.path.join(scores, "quality.json"), {
        "status": report["status"],
        "failed": report["failed"],
        "hidden_tests_failed": len(report["hidden_tests"]["failed"]),
        "hidden_tests_total": report["hidden_tests"]["total"],
        "diff_lines": report["diff"]["lines"],
        "diff_ratio": report["diff"]["ratio"],
        "widened": report["diff"]["widened"],
        "added_files": report["diff"]["added_files"],
        "scope_violations": len(report["outside_allowed"]) + len(changes.get("deleted") or []) + len(report["not_regular"]),
        "forbidden_changed": len(report["forbidden_changed"]),
    })
    return {"status": verdict["status"], "failed": verdict["failed"], "gate_s": gate_s}


def run_profile(cfg: dict, trial: str) -> dict:
    """Step 8."""
    out = os.path.join(trial, "profile.json")
    proc = subprocess.run([cfg["profile_bin"], "-state", os.path.join(trial, "state"), "-summary", out,
                           "-trace", os.path.join(trial, "trace.json"), "-q"], capture_output=True, timeout=600)
    if proc.returncode != 0:
        return {"status": "error", "error": proc.stderr.decode(errors="replace")[-500:]}
    with open(out) as f:
        summary = json.load(f)
    return {"status": "ok", "path": out, "model_slot": summary.get("model_slot"),
            "wall_s": (summary.get("round") or {}).get("wall_s")}


def run_trial(cfg: dict, arm: str, name: str, repeat: int, seed: int, trial_id: str) -> dict:
    pins = load_pins()
    trial = os.path.join(cfg["trials_dir"], trial_id)
    scores = os.path.join(cfg["scores_dir"], trial_id)
    fault = common.fault_for(arm, seed)
    summary = {"id": trial_id, "arm": arm, "fixture": name, "repeat": repeat, "seed": seed, "fault": fault,
               "paths": {"trial": trial, "scores": scores}}
    if os.path.lexists(trial) or os.path.lexists(scores):
        raise common.TreeError(f"trial {trial_id} has a directory already; a trial always starts fresh")
    spec = prepare(cfg, arm, name, trial, pins)
    found = {}
    problems = prechecks(spec, cfg, trial, os.path.join(cfg["fixtures_root"], name), name, pins, found)
    if problems:
        summary.update(status="precheck_failed", prechecks=problems)
        common.write_json(os.path.join(trial, "trial.json"), summary)
        return summary
    summary["prechecks"] = []
    summary.update(found)
    log(f"{trial_id}: aos starts ({arm}, {name}, fault {fault}, context window {found['context_window']})")
    summary["aos"] = run_aos(cfg, trial, fault, trial_id, found["context_window"])
    log(f"{trial_id}: aos exited {summary['aos']['exit_code']} after {summary['aos']['wall_s']} s")
    if not started(trial):
        # ch16-smoke-1: aos failed before any run (exit 1 in 3 ms, empty state/), and the gate then judged the
        # untouched start tree as an ordinary "fail". No kernel log means no trial: stop here.
        summary.update(status="infra_error", error=f"aos left no kernel log (exit {summary['aos']['exit_code']} "
                                                   f"after {summary['aos']['wall_s']} s); see {trial}/run.log")
        common.write_json(os.path.join(trial, "trial.json"), summary)
        return summary
    summary["compaction"] = compaction_record(trial)
    summary["gate"] = run_gate(cfg, name, trial, arm, scores)
    summary["profile"] = run_profile(cfg, trial)
    try:
        summary["recovery"] = recovery.check(os.path.join(trial, "state"), os.path.join(cfg["fixtures_root"], name),
                                             final_tree(trial, arm), arm)
    except (OSError, ValueError, KeyError) as e:
        summary["recovery"] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
    summary["status"] = "done" if summary["gate"]["status"] in ("pass", "fail") else "infra_error"
    if summary["profile"]["status"] != "ok" and "no kernel log" in summary["profile"].get("error", ""):
        summary.update(status="infra_error", error="aos-profile found no kernel log")
    elif not summary["compaction"]["ok"]:
        # ch16-smoke-2: the window was unknown and AOS compacted by characters. The tree is still judged, but the
        # trial does not count, and the schedule stops.
        summary.update(status="infra_error", error="run.started shows no context window or a default compaction: "
                       f"context_window {summary['compaction']['context_window']!r}, "
                       f"compaction_source {summary['compaction']['compaction_source']!r}")
    common.write_json(os.path.join(trial, "trial.json"), summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trial")
    t.add_argument("--config", required=True)
    t.add_argument("--arm", required=True, choices=sorted(make_workflow.ARMS))
    t.add_argument("--fixture", required=True, choices=common.FIXTURE_NAMES)
    t.add_argument("--repeat", type=int, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--id", required=True)
    p = sub.add_parser("pin")
    p.add_argument("--fixtures", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "pin":
        common.write_json(args.out, {n: common.tree_hash(os.path.join(args.fixtures, n)) for n in common.FIXTURE_NAMES})
        return 0
    try:
        cfg = common.load_config(args.config)
        summary = run_trial(cfg, args.arm, args.fixture, args.repeat, args.seed, args.id)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        log(f"trial {args.id}: {type(e).__name__}: {e}")
        return 2
    print(json.dumps({k: summary.get(k) for k in ("id", "status", "gate", "aos")}))
    return 3 if summary["status"] == "precheck_failed" else 0


if __name__ == "__main__":
    sys.exit(main())
