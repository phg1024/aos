# TB2 Run 2 on the node: run plan (Ch 15, intervention 2)

For Eval, who installs and runs. Book reviews this plan and gives the go.
The design is docs/design/ch15-interventions.md, section 2. This plan covers
how the run goes on the node. It does not cover the analysis.

## What runs

- **Tasks.** 8 tasks from terminal-bench@2.0: the brief's 9, minus
  polyglot-c-py. They are fix-git, vulnerable-secret,
  log-summary-date-ranges, prove-plus-comm, distribution-search,
  break-filter-js-from-html, regex-log and headless-terminal.
  - Their timeouts, CPUs, memory and images are in `plan.json`, taken from
    Ch 12's survey.
  - Every task asks for 1 CPU and 2048 MiB.
- **Arms.** AOS only, one binary, one server. Only the reasoning setting
  differs.

  | arm | setting | Harbor flags | sent on every call (`expect`) |
  |---|---|---|---|
  | A | run-wide budget 2048, Ch 12's setting | `--ak time_budget=strict` | `reasoning_budget_tokens` 2048, no `chat_template_kwargs` |
  | B | every agent's budget 512 | A's flags + `--ak reasoning=budget:512` | `reasoning_budget_tokens` 512, no `chat_template_kwargs` |
  | C | every agent's thinking off | A's flags + `--ak reasoning=off` | `chat_template_kwargs` `{"enable_thinking": false}`, plus the run-wide 2048 (AOS still sends it) |

  Other sampling is aos_agent.py's default, unchanged from Ch 12:
  - temperature 0.6, top_p 0.95, max_tokens 8192;
  - context 262144, compaction ratio 0.8, LLM timeout 3600 s;
  - time budget strict.
- **Size and order.**
  - k = 5 repeats: 8 × 3 × 5 = **120 counted trials**, one Harbor job each.
  - The order is in `schedule.json`, written by
    `tb_node.py schedule --plan plan.json --k 5 --seed 20261207`.
  - Each repeat runs every task in all three arms back to back, so drift
    over time hits the arms alike.
  - The task order is shuffled per repeat. Each task's arm order rotates
    from repeat to repeat.
- **Never rerun.**
  - A trial whose job directory exists is never run again.
  - If a chunk is killed mid-trial, that trial is recorded as
    `interrupted`. It is not replaced.
- **Smoke.** One uncounted trial before the run: fix-git, arm A, k = 1. It
  goes to `smoke.jsonl` and never counts.

## Pieces

| piece | file | what it does |
|---|---|---|
| relay | `bench/harbor/node_relay.py` | Listens on the docker bridge gateway (normally 172.17.0.1), never on a wildcard address. Refuses sources outside the docker bridges. Forwards only `POST /v1/chat/completions` and `GET /v1/models`, and replaces Authorization. Reads the key only from the `AOS_LLM_KEY_FILE` path. Writes one JSON line per request to `relay.jsonl`. |
| node mode | `bench/harbor/run-tb-node.sh` | `build`, `smoke`, `run`, `status`. Starts and stops the relay with each chunk. |
| driver | `bench/harbor/tb_node.py` | Runs the schedule. Ends a chunk before a quiet window, resumes, and runs `armcheck`. |

What goes in each relay record:
- time, source address, path, status, seconds and bytes;
- the request body's sha256;
- Ch 12's sampling fields, the message count and the User-Agent.

Message text is never logged. The body sha256 is the same hash as
`request_sha256` in each trial's AOS ledger, so `armcheck` can join every
call to what reached the server.

## Setup (Eval, once)

1. **Checkout.** A clean checkout of main on the node, at this plan's
   commit or later.
2. **Harbor.** Harbor 0.25.0, the Mac's version, in its own environment,
   for example a uv tool. Do not use or change the hos-ray, hos-cpu or vllm
   environments.
   - The run's user must be able to use docker without sudo.
   - No NVIDIA runtime is needed.
3. **Images.** Pull the 8 images listed in `plan.json`, so that pull time
   does not fall into repeat 1.
4. **Dist.** Build the AOS binary into node scratch:

   ```
   bench/harbor/run-tb-node.sh build <scratch>/harbor-dist 7de548d
   ```

   - The build refuses a dirty checkout, and refuses a HEAD that does not
     contain 7de548d.
   - Without Go on the node, run the same command on the Mac from a clean
     main checkout and copy both files across.
   - `run` and `smoke` check the binary against `BUILD.txt`'s sha256.
5. **Tests.** Run `bench/harbor/run-tb-node.sh --self-test` (CPU, about 10 s).
6. **Facts to record before the smoke.**
   - **Strata's parallel slots.** This sets N, the `--parallel` value.
     Ch 12 used 1. Eval read it on 2026-12-07: `/props` reports
     total_slots 1, so **N = 1** in every chunk.
   - **The model id** Strata serves.
   - **The upstream.** Strata's `HOST:PORT` as the node reaches it, and
     the Host header it expects. Eval, 2026-12-07: Strata listens on port
     8080 on the node, so `TB_STRATA_UPSTREAM=127.0.0.1:8080` with no
     `TB_STRATA_HOST_HEADER`.
   - **No Go on the node.** Eval, 2026-12-07: the node has no Go
     toolchain, and none is installed there. The dist is built on the Mac
     from a clean main checkout and copied across. `BUILD.txt` travels
     with the binary.

   Keep the upstream and Host header out of committed files. They go in
   the job's env_vars.

**Sources the relay accepts.** These are docker0, and br-* bridges that
did not exist when the relay started. Harbor creates each trial's compose
network after the start, so those count.
- A bridge that existed before the start (such as wandb_default,
  172.18/16) is never a source, even if it is recreated with the same
  subnet.
- The relay's stderr log names the excluded subnets.
- A request from an excluded bridge gets a 403, which stops the run.
- The host's own addresses (the local /32 entries in /proc/net/fib_trie)
  may send only `GET /v1/models`. This is the run script's backend check:
  on the node its source is the host's LAN address, not the gateway.
  Anything else from a host address gets a 403, the gateway included, so
  only the containers can spend through the relay. Host records carry
  `"host": true`, and their `src` is the node's LAN address: redact it
  before committing any part of `relay.jsonl`.

**If the node has a firewall.** If its INPUT policy would drop traffic from
the containers to the bridge gateway, the smoke shows it: no container
requests appear in `relay.jsonl`, and AOS reports connection errors. Then
stop and tell Book. Opening the port needs sudo, which this run does not
use.

## Each chunk is a CPU-only Ray job

```
entrypoint:  bash <checkout>/bench/harbor/run-tb-node.sh run \
               <checkout>/reports/terminal-bench/ch15-reasoning-node/schedule.json --parallel N
entrypoint_num_cpus: N + 2        # no GPU resources of any kind
entrypoint_memory:   20 GiB       # containers N × 2 GiB (limits) + 2 GiB host side
env_vars (paths and names only, never a key):
  AOS_LLM_KEY_FILE=<the node's Strata key file>   TB_STRATA_UPSTREAM=<host:port>
  TB_STRATA_HOST_HEADER=<host:port, if needed>    AOS_LLM_MODEL=<served id>
  TB_JOBS_DIR=<scratch>/tb2-run2-jobs             AOS_HARBOR_DIST=<scratch>/harbor-dist
  HARBOR=<path to harbor 0.25.0>                 TB_HARBOR_HOME=<the HOME whose ~/.cache/harbor holds the dataset>
```

For the smoke, the entrypoint is `run-tb-node.sh smoke <schedule>` with
N = 1.

**Rules the driver enforces.**
- **Concurrency.** `--parallel N` runs N trials at once. Each is its own
  Harbor job with `--n-concurrent 1`. Use the same N in every chunk.
- **Container limits.**
  - Harbor's `--cpus limit --memory limit` give each task container 1 CPU
    and 2 GiB.
  - The driver refuses an N for which N × 2048 MiB plus 2048 MiB exceeds
    20 GiB, so N ≤ 9.
- **Quiet windows.** No trial is started unless its worst case ends before
  the next quiet window (06:00–07:00 and 08:55–09:10 PT).
  - The worst case is the agent timeout plus the verifier timeout plus
    600 s. That is 2400 s for most tasks, 3000 s for
    break-filter-js-from-html and 7800 s for distribution-search.
  - When the next trial does not fit, the chunk waits for its running
    trials and exits 10.
  - Submit the next chunk after the window.
  - `run-tb-node.sh status <schedule>` prints whether the next trial fits
    now.
- **Where chunks fit.** Between 07:00 and 08:55, a distribution-search
  trial never fits. The natural chunk starts after 09:10 and can run until
  about 04:00.
- **Chunk size.** `--max-trials M` ends a chunk after M trials (exit 11),
  if a shorter job is wanted.
- **Exit codes.** 0 all done; 10 quiet window; 11 max trials; 12 armcheck
  failed; 13 bad streak. After 12 or 13 every later chunk exits the same way
  before it starts a trial, until the failure is reviewed and cleared with
  `--accept-armcheck-through R` (skips the check for repeats 1..R) or
  `--accept-streak-through S` (leaves seqs ≤ S out of the streak).

**What a chunk writes**, all under `TB_JOBS_DIR`:
- `results.jsonl`: per trial, Harbor's exit, the wall time, and the
  reward and exception type;
- `relay.jsonl`;
- `backend.jsonl`: the served models, checked through the relay before and
  after each chunk;
- `chunks.log`: the schedule's sha256, BUILD.txt, the Harbor version, the
  agent host and the model;
- `logs/` with one log per trial.

## Order of work

1. **Smoke**, one Ray job:
   `run-tb-node.sh smoke …/schedule.json`. Check all of the following:
   - exit 0, and a reward recorded in `smoke.jsonl`;
   - `relay.jsonl` has POSTs from a container subnet, with status 200;
   - `tb_node.py armcheck --schedule … --jobs-dir … --smoke` prints
     `"ok": true`. Every ledger call reached the relay and carried arm A's
     fields.

   Report the smoke to Book before the full run.
2. **Full run.** `run-tb-node.sh run …/schedule.json --parallel N`, in as
   many chunks as the windows need.
3. **After each repeat** the driver runs armcheck itself (see the
   Stop rules below). Repeat 1's is the first check of arms B and C.

**Stop rules.** Two of them the driver applies itself, between trials, so
a false alarm never kills a trial:
- **armcheck.** Once every trial of a repeat has a record, the driver runs
  armcheck over that repeat before it starts another trial and writes
  `armcheck-r<rep>.json`. On a failure it starts nothing more and exits 12.
  - A call of an interrupted trial may be missing from the relay only if
    all three hold: it is the trial's last ledger start; its outcome is
    "terminated by signal" or there is none; and it started within 10 s of
    the interrupt. The interrupt time comes from the signal outcome, or
    else from the last write to the trial's Harbor log. Such calls are
    listed as "interrupted, not relayed". The stop that kills a trial
    kills the relay too, so no row was written.
  - A call may have a non-200 relay row only if it is a context-window
    refusal: every such row is a 400 carrying the arm's fields, and the
    ledger holds the call as the trial's last start, with an outcome
    containing "request exceeds the context window". Strata refuses a
    prompt that leaves no room to answer rather than cut it, and AOS ends
    the trial there. Such calls are listed as "context-window refusal",
    with the prompt's token count where the outcome gives it. `status`
    counts them per arm as `context_refusals`.
  - Every other call must be in the relay with status 200 and the arm's
    fields.
- **Bad streak.** If the last three recorded trials each had a nonzero
  Harbor exit or no reward, the driver starts nothing more and exits 13.
  Interrupted trials are left out of the streak.

The watcher stops the chunk at once, and tells Book, only for these:
- a relay stop row: any 403 or 502, a host POST included (`tb_node.py
  status` counts them as `relay.stop` and lists them);
- `backend.jsonl` shows a different or missing model.

A client that went away mid-answer is not a stop; an example is an agent
whose strict time budget ran out mid-call. The relay records it with
Strata's status and `client_error`, and `status` counts it as
`client_error`. Before the client/upstream split, the relay logged this
case as a 502 with `"error": "BrokenPipeError"` and `resp_bytes > 0`.
`status` counts such rows as `legacy_client_gone`, and armcheck accepts
one only if its fields match the arm's.

For an exit of 12 or 13, tell Book. Don't clear it without Book's word.

## Expected time

At N = 1, Ch 12's trial times give about 28 minutes per pass of the 8
tasks in arm A. Arms B and C should take 60–100% of that.

| | per repeat | 120 trials |
|---|---|---|
| N = 1 | about 60–85 min | **about 5–7 h** |

- That fits one chunk started after 09:10, with the smoke before it.
- At N > 1 the wall time drops by less than a factor of N, because the
  server shares its slots.
- The run's wall time and per-call latency are only comparable across arms
  at the same N.
