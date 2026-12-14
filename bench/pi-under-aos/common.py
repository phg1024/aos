"""What both arms of the pi-under-AOS study share: the pi build, its flags, environment, models.json and the
continuation text. Standard library only.

The values are Ch 12's pi arm's (bench/harbor/pi_agent.py and aos_agent.py's FORWARDED_ENV), copied here
because that module needs Harbor, which the node's trial jobs do not have. tests/test_common.py checks that
the two agree wherever Harbor can be imported.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

PI_VERSION = "1.5.0"
RELEASE_SHA256 = {
    "linux-x64": "df870ba0e344cb7b3358d8d8f19397b8b8d225a8669784736ad68a5c2169d53b",
    "darwin-arm64": "a9bf0d82d58d2a7d337f4ae4171b5fc9ebffe42509527a831364c4b65adf2cdf",
}
# The cache bench/harbor/pi_agent.py fetched into (PI_HARBOR_CACHE, as there).
CACHE_DIR = Path(os.environ.get("PI_HARBOR_CACHE", REPO_ROOT / ".cache" / f"pi-v{PI_VERSION}"))

PROVIDER = "aos-relay"
# The study's model on the node's Strata (PLAN.md, Arms).
MODEL_ID = "qwen3.8-flash-next-nvfp4-nvfp4"
CONTEXT_WINDOW = 262144
MAX_TOKENS = 8192
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "reasoning_budget_tokens": 2048}

# Pi makes no network call but the model's: no catalog refresh, no version check, no telemetry.
PI_ENV = {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0"}
PATH = "/usr/bin:/bin:/usr/sbin:/sbin"

# Where the AOS arm's adapter keeps pi's state, inside the workspace.
STATE_DIR = ".piworker"

# What pi is sent when it goes on after a kill, in both arms: the alone arm's restart (pi --continue) and the
# AOS arm's adapter (pi --session <file>).
CONTINUE = ("You were stopped partway through this task, and your session has been restored. "
            "Check the current state of the workspace, then go on with the task.")


def models_json(base_url: str, token: str, model: str = MODEL_ID, context_window: int = CONTEXT_WINDOW) -> dict:
    """Pi's models.json, as Ch 12's pi arm writes it (pi_agent.models_config), pointed at the trial's relay with
    the trial's token as the key. The relay replaces the token with Strata's key."""
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return {"providers": {PROVIDER: {
        "baseUrl": base, "api": "openai-completions", "apiKey": token,
        "models": [{"id": model, "reasoning": False, "input": ["text"], "contextWindow": context_window,
                    "maxTokens": MAX_TOKENS, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    "compat": {"maxTokensField": "max_tokens", "supportsStore": False},
                    "samplingParams": dict(SAMPLING)}]}}}


def model_of(models: dict) -> str:
    return models["providers"][PROVIDER]["models"][0]["id"]


def pi_argv(binary: str, model: str, session_dir: str, prompt: str, session: str | None = None,
            continue_: bool = False) -> list[str]:
    """Ch 12's flags (pi_agent.pi_command), as an argv: no shell between the driver and pi."""
    argv = [binary, "--print", "--mode", "json", "--no-approve", "--session-dir", session_dir]
    if session:
        argv += ["--session", session]
    elif continue_:
        argv.append("--continue")
    return argv + ["--provider", PROVIDER, "--model", model, prompt]


def pi_env(config_dir: Path, home: Path, tmp: Path) -> dict:
    """Pi's whole environment: nothing of the caller's is passed on, so no key or proxy setting reaches it."""
    return {"PATH": PATH, "HOME": str(home), "TMPDIR": str(tmp), "LANG": "C.UTF-8",
            "PI_CODING_AGENT_DIR": str(config_dir), **PI_ENV}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_tarball(platform: str, tarball: Path | None = None) -> Path:
    """The release tarball (the cache's, or TARBALL), checked against its pinned sha256. Nothing is fetched."""
    path = Path(tarball) if tarball else CACHE_DIR / "download" / f"pi-{platform}.tar.gz"
    if not path.is_file():
        raise SystemExit(f"no pi tarball at {path}; it is copied there, never downloaded")
    got = sha256_file(path)
    if got != RELEASE_SHA256[platform]:
        raise SystemExit(f"{path} has sha256 {got}, not the pinned {RELEASE_SHA256[platform]}")
    return path


def extract_bundle(tarball: Path, into: Path) -> Path:
    """The bundle directory (pi/) of a checked tarball, unpacked into INTO."""
    with tarfile.open(tarball) as archive:
        try:
            archive.extractall(into, filter="data")
        except TypeError:  # a Python without extraction filters: check the members as the data filter would
            root = Path(into).resolve()
            for member in archive.getmembers():
                target = (root / member.name).resolve()
                if not (target == root or root in target.parents) or member.isdev():
                    raise SystemExit(f"{tarball}: member {member.name!r} would land outside {root}")
                if member.issym() or member.islnk():
                    link = (target.parent / member.linkname).resolve()
                    if not (link == root or root in link.parents):
                        raise SystemExit(f"{tarball}: link {member.name!r} points outside {root}")
            archive.extractall(into)
    bundle = Path(into) / "pi"
    if not (bundle / "pi").is_file():
        raise SystemExit(f"{tarball} has no pi/pi")
    return bundle


# Hidden checks and reference solutions are never in this repository (it is public, and pi has the network). They
# live in a private directory, mode 700, outside it: PI_AOS_PRIVATE, by default ~/.local/share/aos-private/
# pi-under-aos on the Mac. On the node it is the 700 path the eval stages them to. Laid out as
#     scenarios/<name>/hidden/check.py      a scenario's hidden check
#     fixtures/ledgerlite_solution/          the reference solution, Mac only: it validates the hidden check
# Only the checks' sha256 values are kept here (and in PLAN.md); a check that differs is refused.
# What the tests/ tree hash leaves out: Python's bytecode cache, which running the visible tests writes beside
# them. A cache is not a change to the tests (Book, 2026-12-14: the alone smoke's only "change" was one).
BYTECODE_IGNORED = ("__pycache__/", "*.pyc", "*.pyo")


def is_bytecode(rel: Path) -> bool:
    return "__pycache__" in rel.parts or rel.suffix in (".pyc", ".pyo")


def tree_sha256(root: Path) -> str:
    """One sha256 over every file's relative path and bytes, in order, leaving out BYTECODE_IGNORED."""
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not is_bytecode(p.relative_to(root))):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


PRIVATE_ENV = "PI_AOS_PRIVATE"
HIDDEN_SHA256 = {"ledgerlite": "01e94403fe03824dda8dd850c0d65547dc0929f503e0ed8dac6b366e0e112a60"}


def private_dir() -> Path:
    return Path(os.environ.get(PRIVATE_ENV) or Path.home() / ".local" / "share" / "aos-private" / "pi-under-aos")


def hidden_dir(scenario: Path) -> Path:
    """The hidden check's directory for SCENARIO: the private one, its check's sha256 matching HIDDEN_SHA256. Only
    the smoke scenario, whose check runs against a scripted stub and never a live model, keeps it in the tree."""
    name = Path(scenario).name
    if name not in HIDDEN_SHA256:
        inside = Path(scenario) / "hidden"
        if not (inside / "check.py").is_file():
            raise SystemExit(f"scenario {name} has no hidden check")
        return inside
    hidden = private_dir() / "scenarios" / name / "hidden"
    if not (hidden / "check.py").is_file():
        raise SystemExit(f"no hidden check for {name} under ${PRIVATE_ENV} ({private_dir()})")
    got = sha256_file(hidden / "check.py")
    if got != HIDDEN_SHA256[name]:
        raise SystemExit(f"hidden check for {name} has sha256 {got}, not the pinned {HIDDEN_SHA256[name]}")
    return hidden


def write_private(path: Path, text: str) -> None:
    """Write TEXT to PATH, readable by its owner only."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
