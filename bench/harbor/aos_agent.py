"""Harbor installed-agent adapter that runs AOS inside a task container.

Install copies a static Linux `aos` binary (built by run-tb.sh) into the
container. Run fills the terminal-bench workflow with the container's working
directory and executes `aos run` there, so AOS's tools act on the task
environment directly. The model endpoint comes from the AOS_LLM_* variables of
the host process; a loopback base URL is rewritten to host.docker.internal so
the container can reach a server on the host.

Where the grade comes from: Harbor uploads a task's hidden tests to /tests
only after the agent exits, so the agent never sees them. By default it then
runs them in the agent's own container, which the AOS solver could write as
root (the workflow mounts / writable with unconfined_run); a separate
verifier environment is opt-in, per task. The tests are independent of the
agent's work only as far as the task image keeps them so.

Use with:
    harbor run --agent-import-path aos_agent:AOSAgent ...
with this directory on PYTHONPATH (run-tb.sh does both).
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
import tomllib
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

REPO_ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = Path(os.environ.get("AOS_HARBOR_DIST", REPO_ROOT / ".cache" / "harbor-dist"))
WORKFLOW_TEMPLATE = REPO_ROOT / "workflows" / "terminal-bench.json"

REMOTE_DIR = "/installed-agent/aos"
REMOTE_BIN = f"{REMOTE_DIR}/aos"
REMOTE_WORKFLOW = f"{REMOTE_DIR}/terminal-bench.json"
LOG_DIR = "/logs/agent"

GOARCH_BY_MACHINE = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}

# Forwarded from the host environment, with defaults for the local Strata server.
FORWARDED_ENV = {
    "AOS_LLM_BACKEND": "openai-compatible",
    "AOS_LLM_BASE_URL": "http://127.0.0.1:8080",
    "AOS_LLM_MODEL": "qwen3.8-flash-next-unsloth-ud-q4_k_xl",
    "AOS_LLM_API_KEY": "",
    "AOS_LLM_CONTEXT_WINDOW": "262144",
    "AOS_COMPACT_RATIO": "0.8",
    "AOS_LLM_TIMEOUT_SECONDS": "3600",
    "AOS_LLM_TEMPERATURE": "0.6",
    "AOS_LLM_TOP_P": "0.95",
    "AOS_LLM_MAX_TOKENS": "8192",
    "AOS_LLM_THINKING_BUDGET": "2048",
}

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Seconds kept back from Harbor's agent timeout so AOS stops on its own clock
# first; the shortest useful budget handed to AOS.
TIME_BUDGET_MARGIN_SEC = 20
MIN_TIME_BUDGET_SEC = 60

# How the AOS time budget is set: the time_budget agent kwarg
# (--ak time_budget=off), else AOS_TIME_BUDGET, else strict.
#   strict    the run is stopped when the budget runs out
#   advisory  the agent sees the budget and is warned, but is not stopped
#   off       no AOS time budget; only Harbor's timeout ends the trial
TIME_BUDGET_MODES = ("strict", "advisory", "off")

# The agents' reasoning setting: the reasoning agent kwarg sets AgentSpec
# reasoning on every agent of the workflow. Absent, the workflow goes as it
# is, with the run-wide AOS_LLM_THINKING_BUDGET (2048 by default).
#   --ak reasoning=off          chat_template_kwargs enable_thinking false;
#                               the run-wide budget is still sent
#   --ak reasoning=budget:512   reasoning_budget_tokens 512 in place of the
#                               run-wide budget
REASONING_MODES = ("off", "budget:N")

# When Harbor's agent timeout cancels run(), aos is asked to stop with
# SIGTERM, which it turns into a recorded, retryable exit with a final
# checkpoint, before Harbor collects the logs. The process is found by its
# name (/proc/*/comm), so this command cannot match its own shell, and is
# waited for up to TERMINATE_GRACE_SEC.
TERMINATE_GRACE_SEC = 15
TERMINATE_COMMAND = (
    'for p in /proc/[0-9]*; do [ "$(cat "$p/comm" 2>/dev/null)" = aos ] && kill -TERM "${p#/proc/}" 2>/dev/null; done; '
    "i=0; while [ $i -lt 20 ]; do alive=; "
    'for p in /proc/[0-9]*; do [ "$(cat "$p/comm" 2>/dev/null)" = aos ] && alive=1; done; '
    '[ -z "$alive" ] && exit 0; sleep 0.5; i=$((i+1)); done; exit 1'
)


def time_budget_mode(value: str | None) -> str:
    """The time budget mode from the kwarg, else the environment."""
    if value is None:
        value = os.environ.get("AOS_TIME_BUDGET") or "strict"
    mode = str(value).strip().lower()
    if mode not in TIME_BUDGET_MODES:
        raise ValueError(f"time_budget must be one of {', '.join(TIME_BUDGET_MODES)}, not {value!r}")
    return mode


def reasoning_setting(value: str | None) -> dict | None:
    """The AgentSpec reasoning setting from the kwarg ("off", "budget:N");
    None leaves the workflow as it is."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text == "off":
        return {"mode": "off"}
    mode, _, tokens = text.partition(":")
    if mode == "budget" and tokens.isdigit() and int(tokens) > 0:
        return {"mode": "budget", "budget_tokens": int(tokens)}
    raise ValueError(f"reasoning must be one of {', '.join(REASONING_MODES)} (N above 0), not {value!r}")


def reasoning_label(setting: dict | None) -> str:
    """The setting as the run metadata records it."""
    if setting is None:
        return "default"
    if setting["mode"] == "budget":
        return f"budget:{setting['budget_tokens']}"
    return setting["mode"]


def workflow_with_reasoning(workflow: str, setting: dict | None) -> str:
    """The workflow with every agent's reasoning set; unchanged for None."""
    if setting is None:
        return workflow
    spec = json.loads(workflow)
    for agent in spec.get("agents") or []:
        agent["reasoning"] = dict(setting)
    return json.dumps(spec, indent=2) + "\n"


def time_budget_flag(timeout: float | None, elapsed: float, mode: str = "strict") -> str:
    """AOS flags for Harbor's deadline, less what setup used and a margin.

    A strict budget makes AOS cancel the model call or command in flight
    and exit with a checkpoint when it runs out, so it stops on its own
    before Harbor kills the trial; an advisory one only informs the agent.
    Either way its agents are told to commit an answer with a tenth of it
    left. Mode off gives no budget.
    """
    if timeout is None or mode == "off":
        return ""
    budget = int(timeout - elapsed - TIME_BUDGET_MARGIN_SEC)
    if budget < MIN_TIME_BUDGET_SEC:
        return ""
    flag = f"--time-budget {budget}s "
    if mode == "strict":
        flag += "--strict-time-budget "
    return flag


def container_base_url(url: str) -> str:
    """Point a host-loopback URL at the Docker host as seen from a container."""
    parts = urlsplit(url)
    if parts.hostname not in LOOPBACK_HOSTS:
        return url
    netloc = "host.docker.internal" + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def agent_timeout_sec(task_toml: Path, job_config: Path) -> float | None:
    """Harbor's agent timeout for a trial: min(base, max) * multiplier.

    Harbor computes this in Trial but only hands it to its oracle agent, so
    it is rebuilt here from the task's task.toml and the job's config.json.
    """
    try:
        base = tomllib.loads(task_toml.read_text())["agent"]["timeout_sec"]
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError):
        return None
    if base is None:
        return None
    try:
        job = json.loads(job_config.read_text())
    except (OSError, json.JSONDecodeError):
        job = {}
    agent = (job.get("agents") or [{}])[0]
    base = agent.get("override_timeout_sec") or base
    if agent.get("max_timeout_sec"):
        base = min(base, agent["max_timeout_sec"])
    multiplier = job.get("agent_timeout_multiplier")
    if multiplier is None:
        multiplier = job.get("timeout_multiplier", 1.0)
    return float(base) * float(multiplier)


def usage_from_ledger(path: Path) -> dict | None:
    """Total the model-call ledger (calls.jsonl) AOS writes as it runs.

    The ledger survives a killed run, so it is the usage source when the
    trial timed out. A torn last line from the kill is skipped. Each call
    has a start line and, once it returns, an outcome line; a start no
    outcome names was in flight at the kill and is counted as in_flight.
    Ledgers from before the split have one line per finished call.
    """
    if not path.is_file():
        return None
    totals = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "in_flight": 0}
    starts, closed = set(), set()
    with path.open() as ledger:
        for line in ledger:
            try:
                call = json.loads(line)
            except json.JSONDecodeError:
                continue
            if call.get("phase") == "start":
                starts.add(call.get("seq"))
                continue
            if call.get("phase") == "outcome":
                closed.add(call.get("start"))
            totals["requests"] += 1
            for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                totals[key] += call.get(key) or 0
    totals["in_flight"] = len(starts - closed)
    return totals


def apply_usage(context: AgentContext, usage: dict, source: str) -> None:
    context.n_input_tokens = usage.get("prompt_tokens")
    context.n_output_tokens = usage.get("completion_tokens")
    context.n_cache_tokens = usage.get("cached_tokens")
    context.metadata = {
        **(context.metadata or {}),
        "requests": usage.get("requests") or usage.get("calls"),
        "in_flight": usage.get("in_flight") or 0,
        "usage_source": source,
    }


def parse_run_summary(output: str) -> dict | None:
    """Return the JSON summary `aos run` prints last, if present.

    A failed workflow prints "workflow failed: ..." after the summary, so
    only the JSON object itself is decoded.
    """
    start = output.rfind("\n{")
    start = start + 1 if start >= 0 else output.find("{")
    if start < 0:
        return None
    try:
        summary, _ = json.JSONDecoder().raw_decode(output[start:])
    except json.JSONDecodeError:
        return None
    return summary if isinstance(summary, dict) else None


class AOSAgent(BaseInstalledAgent):
    def __init__(self, *args, time_budget: str | None = None, reasoning: str | None = None, **kwargs):
        # Checked here, so a bad value fails the job before any trial runs.
        self._time_budget = time_budget_mode(time_budget)
        self._reasoning = reasoning_setting(reasoning)
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "aos"

    def version(self) -> str | None:
        return self._version or "dev"

    def get_version_command(self) -> str | None:
        return None

    async def install(self, environment: BaseEnvironment) -> None:
        machine = (await self.exec_as_root(environment, "uname -m")).stdout.strip()
        goarch = GOARCH_BY_MACHINE.get(machine)
        if goarch is None:
            raise RuntimeError(f"no AOS build for container architecture {machine!r}")
        binary = DIST_DIR / f"aos-linux-{goarch}"
        if not binary.is_file():
            raise RuntimeError(f"missing {binary}; build it with bench/harbor/run-tb.sh")
        await self.exec_as_root(environment, f"mkdir -p {REMOTE_DIR}")
        await environment.upload_file(binary, REMOTE_BIN)
        await self.exec_as_root(environment, f"chmod 755 {REMOTE_DIR} {REMOTE_BIN}")

    def _trial_timeout_sec(self, environment: BaseEnvironment) -> float | None:
        try:
            task_toml = Path(environment.environment_dir).parent / "task.toml"
            job_config = Path(environment.trial_paths.trial_dir).parent / "config.json"
        except (AttributeError, TypeError):
            return None
        return agent_timeout_sec(task_toml, job_config)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        started = time.monotonic()
        timeout = self._trial_timeout_sec(environment)
        workdir = (await self.exec_as_agent(environment, "pwd")).stdout.strip() or "/"
        workflow = workflow_with_reasoning(WORKFLOW_TEMPLATE.read_text().replace("__WORKDIR__", workdir), self._reasoning)
        await self._upload_config_text(
            environment, content=workflow, remote_path=REMOTE_WORKFLOW, filename="terminal-bench.json"
        )

        env = {key: os.environ.get(key, default) for key, default in FORWARDED_ENV.items()}
        env["AOS_LLM_BASE_URL"] = container_base_url(env["AOS_LLM_BASE_URL"])
        # The instruction travels in the environment to avoid shell quoting.
        env["AOS_INSTRUCTION"] = self.render_instruction(instruction)
        # amd64 task images run under QEMU on Apple Silicon, where Go's
        # signal-based async preemption can corrupt memory and crash the
        # runtime. Turning it off costs nothing for this I/O-bound process.
        env["GODEBUG"] = "asyncpreemptoff=1"

        budget_flag = time_budget_flag(timeout, time.monotonic() - started, self._time_budget)

        # Record the exit code instead of failing the trial: the hidden tests
        # decide the outcome even when the agent stops early.
        command = (
            f"mkdir -p {LOG_DIR} && cd {shlex.quote(workdir)} && "
            f"{{ {REMOTE_BIN} run --trace {budget_flag}--workflow {REMOTE_WORKFLOW} "
            f'--state-dir {LOG_DIR}/aos-state "$AOS_INSTRUCTION" 2>&1; '
            f'echo "aos_exit=$?"; }} | tee {LOG_DIR}/aos.log'
        )
        try:
            result = await self.exec_as_agent(environment, command=command, env=env)
        except asyncio.CancelledError:
            # Harbor's timeout: let aos record its own ending first.
            await self._terminate(environment)
            raise

        output = result.stdout or ""
        summary = parse_run_summary(output.rsplit("aos_exit=", 1)[0])
        metadata: dict = {
            "workdir": workdir,
            "model": env["AOS_LLM_MODEL"],
            "agent_timeout_sec": timeout,
            "time_budget": self._time_budget,
            "time_budget_flag": budget_flag.strip(),
            "reasoning": reasoning_label(self._reasoning),
        }
        if "aos_exit=" in output:
            metadata["aos_exit"] = output.rsplit("aos_exit=", 1)[1].strip().splitlines()[0]
        if summary:
            metadata["agent_runs"] = summary.get("agent_run_cnt")
        context.metadata = {**(context.metadata or {}), **metadata}

        # Usage comes from the call ledger via aos inspect; the final summary
        # is only a fallback.
        inspected = await self.exec_as_agent(
            environment, command=f"{REMOTE_BIN} inspect --json --tail 0 {LOG_DIR}/aos-state || true"
        )
        report = parse_run_summary("\n" + (inspected.stdout or ""))
        if report and report.get("total_usage"):
            apply_usage(context, report["total_usage"], "ledger")
        elif summary and summary.get("usage"):
            apply_usage(context, summary["usage"], "summary")

    async def _terminate(self, environment: BaseEnvironment) -> None:
        """Send aos SIGTERM and wait briefly for it to record its exit."""
        try:
            await asyncio.wait_for(self.exec_as_root(environment, TERMINATE_COMMAND), TERMINATE_GRACE_SEC)
        except Exception:
            # Harbor kills the trial anyway; a failure here only loses the
            # recorded ending.
            pass

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Harbor calls this when run() recorded nothing, e.g. after an agent
        # timeout killed it; the synced ledger still has every finished call.
        usage = usage_from_ledger(self.logs_dir / "aos-state" / "run" / "calls.jsonl")
        if usage:
            apply_usage(context, usage, "ledger")
