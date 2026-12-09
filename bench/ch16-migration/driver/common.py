"""What the Chapter 16 driver's commands share: the node configuration, the fixture tree hash, the Go environment,
and the trial seeds.

The configuration is a JSON file of absolute paths and settings on the node (see config.example.json). Paths that
are not given are derived from "scratch" (<S>):

    goroot      <S>/go/go1.26.3          the pinned toolchain (read-only for the agents)
    go_config   <S>/go/config            the node's Go config dir; telemetry is turned off there once, by preflight
    gopath      <S>/go/gopath            gocache <S>/go/gocache
    hidden_root <S>/hidden/ch16          <name>/tests and <name>/reference for each fixture; only the gate reads it
    scores_dir  <S>/scores/ch16          the gate's full reports and the quality numbers; outside every grant
    trials_dir  <S>/trials/ch16          one directory per trial

The key is only ever named by its path (key_file). The driver reads it into aos's environment as AOS_LLM_API_KEY
and into the Authorization header of its own Strata checks, and never writes or prints it.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat

FIXTURE_NAMES = ("fleet", "fleet-dev")
FAULT_SPAWNS = 3  # F's fault picks the Nth worker to write, N in 1..3: fleet has at least 3 natural groups

DEFAULTS = {
    "goroot": "{scratch}/go/go1.26.3",
    "go_config": "{scratch}/go/config",
    "gopath": "{scratch}/go/gopath",
    "gocache": "{scratch}/go/gocache",
    "hidden_root": "{scratch}/hidden/ch16",
    "scores_dir": "{scratch}/scores/ch16",
    "trials_dir": "{scratch}/trials/ch16",
    "disk_path": "/home",
    "disk_min_gb": 55,
    "wall_seconds": 3600,
    "trial_estimate_seconds": 4500,
}
REQUIRED = ("scratch", "aos_clone", "aos_bin", "gate_bin", "profile_bin", "key_file", "base_url", "model")
PATH_KEYS = ("scratch", "aos_clone", "aos_bin", "gate_bin", "profile_bin", "key_file", "goroot", "go_config", "gopath",
             "gocache", "hidden_root", "scores_dir", "trials_dir", "disk_path")


class ConfigError(ValueError):
    pass


def load_config(path: str) -> dict:
    with open(path) as f:
        raw = json.load(f)
    return make_config(raw)


def make_config(raw: dict) -> dict:
    missing = [k for k in REQUIRED if not raw.get(k)]
    if missing:
        raise ConfigError(f"config is missing {', '.join(missing)}")
    if "systemd_scope" in raw:
        # Removed after ch16-smoke-1: systemd-run --user needs the session bus (XDG_RUNTIME_DIR,
        # DBUS_SESSION_BUS_ADDRESS), which the driver's allowlisted environment does not carry, and it failed
        # before aos started. The run tool's process-group kill and the driver's killpg cover what it was for.
        raise ConfigError("systemd_scope is no longer a setting; remove it from the config")
    cfg = dict(raw)
    for key, value in DEFAULTS.items():
        if key not in cfg:
            cfg[key] = value.format(scratch=raw["scratch"]) if isinstance(value, str) else value
    for key in PATH_KEYS:
        p = cfg[key]
        if not isinstance(p, str) or not os.path.isabs(p) or p != os.path.normpath(p):
            raise ConfigError(f"config {key} must be a clean absolute path: {p!r}")
    if "fixtures_root" not in cfg:
        cfg["fixtures_root"] = os.path.join(cfg["aos_clone"], "bench", "ch16-migration", "fixture")
    return cfg


def read_key(cfg: dict) -> str:
    """The key, from its file. Callers put it only in aos's environment or a request header."""
    with open(cfg["key_file"]) as f:
        key = f.read().strip()
    if not key:
        raise ConfigError("the key file is empty")
    return key


class TreeError(ValueError):
    pass


def tree_files(root: str) -> dict:
    """Every regular file under root, by its slash-separated relative path, with its sha256. A symlink or any other
    non-regular file is refused: the fixture has none, and a copy must not either."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in list(dirnames):
            st = os.lstat(os.path.join(dirpath, name))
            if not stat.S_ISDIR(st.st_mode):
                raise TreeError(f"not a directory: {os.path.relpath(os.path.join(dirpath, name), root)}")
        for name in filenames:
            path = os.path.join(dirpath, name)
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                raise TreeError(f"not a regular file: {os.path.relpath(path, root)}")
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[os.path.relpath(path, root).replace(os.sep, "/")] = h.hexdigest()
    return out


def tree_hash(root: str) -> str:
    """sha256 over the sorted lines "<path>\\0<sha256>\\n" of tree_files."""
    h = hashlib.sha256()
    for rel, sha in sorted(tree_files(root).items()):
        h.update(f"{rel}\0{sha}\n".encode())
    return h.hexdigest()


def copy_tree(src: str, dst: str) -> None:
    """Copy src's regular files and directories to dst, which must not exist; modes kept, no links followed."""
    if os.path.lexists(dst):
        raise TreeError(f"{dst} exists")
    files = tree_files(src)
    os.makedirs(dst)
    for dirpath, dirnames, _ in os.walk(src):
        for name in dirnames:
            rel = os.path.relpath(os.path.join(dirpath, name), src)
            os.makedirs(os.path.join(dst, rel), exist_ok=True)
    for rel in files:
        s, d = os.path.join(src, rel), os.path.join(dst, rel)
        with open(s, "rb") as fi, open(d, "xb") as fo:
            fo.write(fi.read())
        os.chmod(d, stat.S_IMODE(os.lstat(s).st_mode))


def trial_seed(master: int, arm: str, repeat: int) -> int:
    digest = hashlib.sha256(f"ch16|{master}|{arm}|{repeat}".encode()).hexdigest()
    return int(digest[:16], 16)


def strata_root(base_url: str) -> str:
    """The server's root: base_url without its /v1 (Strata's /props is at the root)."""
    base = base_url.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


# Where a llama.cpp-style /props answer gives the context window, in tokens: the per-slot n_ctx first.
WINDOW_KEYS = (("default_generation_settings", "n_ctx"), ("n_ctx",))


def context_window(props) -> tuple:
    """(window, key) from Strata's /props answer; (0, "") if no key holds a positive integer."""
    for path in WINDOW_KEYS:
        value = props
        for part in path:
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value, ".".join(path)
    return 0, ""


def fault_for(arm: str, seed: int) -> str:
    """S: its one agent, killed at its first step after a write. F: the Nth worker to write a file (in the order of
    first writes), killed at its first step after that write; N drawn by the seed."""
    if arm == "S":
        return "kill_after_write:1"
    return f"kill_after_write:{1 + seed % FAULT_SPAWNS}"


KEY_ENV = ("AOS_LLM_API_KEY", "AOS_VLLM_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AOS_LLM_KEY_FILE")
PASS_ENV = ("HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ")


def go_env(cfg: dict, xdg_config: str, base: dict | None = None) -> dict:
    """The Go settings every go command of the driver, the gate and the agents gets: the pinned toolchain first on
    PATH, never another toolchain, the module settings the gate uses, and a config dir with telemetry off."""
    base = os.environ if base is None else base
    env = {k: base[k] for k in PASS_ENV if k in base}
    env.update({
        "PATH": f"{cfg['goroot']}/bin:/usr/local/bin:/usr/bin:/bin",
        "GOROOT": cfg["goroot"],
        "GOTOOLCHAIN": "local",
        "GOPATH": cfg["gopath"],
        "GOCACHE": cfg["gocache"],
        "XDG_CONFIG_HOME": xdg_config,
        "GOTELEMETRY": "off",
        "GOFLAGS": "-mod=vendor",
        "GOPROXY": "off",
        "GOWORK": "off",
        "CGO_ENABLED": "0",
    })
    return env


def write_json(path: str, value) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
