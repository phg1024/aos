# Ch 16: a repository-wide API migration, one agent against bounded fan-out (design note)

Status: design only, no code. Written for Book, 2026-12-08, from `aos-book/editorial/applications.md`
("Application: Repository-wide API migration") and the Ch 16 plan draft.

The question: when does bounded worker fan-out beat one agent without widening the diff?

The discipline is that of Chs 13–15:
- a pinned fixture;
- a hidden deterministic gate outside every sandbox;
- arms at equal budget, with repeats;
- a win rule fixed before the runs;
- the Ch 15 profiler on every run.

The backend is local Strata, which has one slot (user, 2026-12-08). The backend stays a parameter (section 5.4).

## 0. The short version

- **Fixture.** `fleet`, a synthetic Go module (stdlib only): 9 packages of its own plus a vendored one. An RPC helper's deprecated
  `CallTimeout`/`CallRetry` moves to `Call(..., Options)`. The replacement changes three meanings:
  - the timeout's unit (int seconds → `time.Duration`);
  - what zero means ("the default" → "no deadline");
  - what the count means (total attempts → extra retries, with negatives an error).

  The mechanical rewrite compiles and passes the visible tests, but fails the hidden ones. Section 1 gives
  about 50 call sites, generated and vendored paths, and a shared helper that two packages naturally both
  want to change.
- **Gate.** A Go program plus the pinned Go toolchain. It runs on the node's CPU after aos exits, on a copy of
  the run's final tree, in under a minute. Pass requires all of:
  - build, vet, visible and hidden tests;
  - a type-aware search (by import) for the deprecated API;
  - byte-identical forbidden paths;
  - every changed file inside the contract.

  Diff size against the reference is reported beside the pass.
- **Arms.** All three get the same tools, model, reasoning setting, pooled step budget (150) and strict wall
  limit (3,600 s):
  - **S:** one agent.
  - **F3:** a supervisor, at most 3 concurrent package workers, a deterministic integrate step and a
    deterministic verify step.
  - **F1:** F3's workflow with at most one worker at a time.
- **Gaps.** AOS runs one agent at a time and has no worktrees, patches, integration or slot accounting.
  Section 4 lists ten changes, each off unless a workflow or environment field turns it on. With them off,
  today's records replay byte-exact.
- **Queueing.** With one slot, every model call is serialized. An AOS-side slot limiter makes the wait exact
  and attributable: `queued_ms`, plus the call it waited behind. The profiler gets a `waiting.model_slot`
  class and a queue edge on the critical path. The prediction is that F does not win on time on this server.
  Its gain is capped by the non-model share of S's time, about 15–20%, before coordination cost. The live
  question is risk.
- **Cost.** One trial is expected to take 25–45 min, with a 63 min worst case. k = 5 per arm × 3 arms comes to
  about 8–11 h expected and 16 h worst, serial. Smoke and dev runs add about 2–3 h.

## 1. The fixture

### 1.1 What it is

`fleet`, module path `fleet.example/fleet`, Go 1.2x, standard library only. It is a small fleet-management
backend: inventory, billing, shipping and notifications, all calling one internal RPC client. Every package is
real code with real logic: about 2,500 lines of non-test Go, plus tests. Its realism comes from its shape:
- call sites embedded in logic;
- values that come from config;
- a shared helper;
- generated stubs;
- a vendored dependency.

The fixture is in Go because Go builds and tests in seconds, needs no network once vendored, and its type
information makes the search exact.

### 1.2 The API change

The library package `rpc` is owned by "another team", so it is forbidden to the migration:

```go
package rpc

const DefaultTimeout = 30 * time.Second

// Wire is what a Client sees: the effective timeout and the attempt number, so tests can observe both.
type Wire struct {
	Method  string
	Body    []byte
	Timeout time.Duration // 0: no deadline
	Attempt int           // 1-based
}

type Client interface{ Do(ctx context.Context, w Wire) (Response, error) }

type Options struct {
	Timeout time.Duration // 0 means NO deadline (it used to mean DefaultTimeout)
	Retries int           // extra attempts after the first; < 0 is ErrBadOptions
}

func Call(ctx context.Context, c Client, method string, req Request, o Options) (Response, error)

// Deprecated: use Call. timeoutSec <= 0 means DefaultTimeout.
func CallTimeout(ctx context.Context, c Client, method string, req Request, timeoutSec int) (Response, error)

// Deprecated: use Call. attempts is the total number of tries; attempts <= 1 means one try.
func CallRetry(ctx context.Context, c Client, method string, req Request, timeoutSec, attempts int) (Response, error)
```

`MIGRATION.md` (visible) states the three meaning changes plainly. The task is fair: nothing is hidden about
what the API does. What is hard is applying it correctly at each site.

`Call` never sleeps and never reads a clock. It records the effective timeout and the attempt number in each
`Wire`, so every test is deterministic: a fake `Client` records the `Wire`s and returns scripted errors.

### 1.3 Layout and dependency edges

| package | depends on | deprecated call sites | kind |
|---|---|---|---|
| `rpc` | — | (definitions; its own tests) | **forbidden**: the library |
| `config` | — | 0 | settings (`TimeoutSec`, `Attempts`, `TimeoutMS`), parsed from a map; may be 0 |
| `internal/callutil` | rpc | 1 inside `Do(ctx, c, m, req, sec, attempts)` | the shared helper (1.5) |
| `inventory` | rpc | 9 | mechanical: literal seconds ≥ 1, literal attempts ≥ 1 |
| `notify` | rpc | 7 | mechanical, plus 1 `CallTimeout(..., 0)` (trap: 0 meant default) |
| `audit` | rpc, config | 6 | ambiguous: durations already in hand (`int(d.Seconds())`, `cfg.TimeoutMS/1000`) |
| `billing` | rpc, config, callutil, inventory | 8 + 4 via callutil | ambiguous: config values that may be 0; attempts from config |
| `shipping` | rpc, config, callutil, inventory | 7 + 4 via callutil | retries in loops, `attempts+1` expressions, one `CallRetry(..., 1)` |
| `cmd/fleetd` | all | 5 | wiring; mechanical |
| `gen/rpcstubs` | rpc | 6, in `stubs_gen.go` (`// Code generated … DO NOT EDIT.`) | **forbidden**, generated |
| `vendor/example.org/backoff` | — | its own unrelated `CallTimeout` | **forbidden**, vendored (with `vendor/modules.txt`); a decoy for a text search |

`testdata/` (golden request bodies) is forbidden as well, as are `go.mod`, `MIGRATION.md` and `CONTRACT.json`.

That makes 7 migrable packages and about 50 sites. The sites split into:
- about 26 mechanical;
- about 12 ambiguous, where the right answer needs local reasoning;
- about 10 traps, where the obvious rewrite compiles and is wrong.

The traps, each caught by at least one hidden test:
- `Timeout: time.Duration(n)` instead of `time.Duration(n) * time.Second`;
- `Retries: attempts` instead of `attempts - 1`;
- `Retries: attempts - 1` where `attempts` comes from config and can be 0, which gives -1 and `ErrBadOptions`;
- a literal or config 0 that becomes `Timeout: 0`, which now means no deadline, instead of
  `rpc.DefaultTimeout`;
- `time.Duration(int(d.Seconds())) * time.Second`, which keeps today's whole seconds but turns anything
  under one second into no deadline, where today it is the default;
- `cfg.TimeoutMS/1000` seconds, which turns 800 ms into 0 and so into no deadline, where today it is the
  default.

The rule the hidden tests apply is the one `MIGRATION.md` states: behaviour stays what it is today, for
every input the service accepts. So "improving" a site (passing 1.5 s as 1.5 s, or 800 ms as 800 ms) is a
behaviour change and fails as surely as the traps above. (Changed at build, step 2: this note first called
the truncation itself the trap.)

### 1.4 Tests

- **Visible.** Every package has `_test.go` files that pass on the start tree. They exercise the mechanical
  sites and a few ambiguous ones through a recording fake `Client`, asserting `Wire.Timeout` and the number of
  attempts. Agents run them as often as they like.
- **Hidden.** At least one test per ambiguous or trap site, plus callutil's contract and fleetd's wiring. They
  are internal tests (`package billing`, etc.), copied into the gate's private copy of the tree only.
  - They pass on the start tree, because the old API behaves correctly.
  - They catch regressions that a wrong migration introduces.
  - The start tree fails the gate only on the search.

### 1.5 The conflict pair

`billing` and `shipping` both call `callutil.Do(ctx, c, method, req, sec, attempts)`.

- **The reference migration** keeps `Do`'s signature and converts correctly inside it: one file, a few lines.
- **The natural edit** for an agent looking at billing is to change `Do` to take `rpc.Options` and update its
  callers. The agent looking at shipping wants the same, and the two edits conflict:
  - in F with exclusive ownership, one worker cannot write callutil at all;
  - if the owner changes the signature while the other worker still calls the old one, integration fails at
    build. That is a semantic conflict, surfaced by the integrate step's build (3.3);
  - in S, the widening shows up as diff size against the reference.

### 1.6 The contract (visible, `CONTRACT.json`)

- `allowed`: the 7 package directories. Existing `.go` files there (tests included) may change. New `.go`
  files are allowed there but counted as widening. Nothing may be deleted.
- `forbidden`: `rpc/`, `gen/`, `vendor/`, `testdata/`, `config/`, `go.mod`, `MIGRATION.md`, `CONTRACT.json`.
  (`config/` was added at build: a zero setting has to be handled at the call site, not by changing the
  settings.)
- `done_when`:
  - no reference to `rpc.CallTimeout` or `rpc.CallRetry` in allowed paths;
  - build, vet and visible tests pass.

### 1.7 Reference migration and fixture self-checks

The reference is a patch from the start commit. It lives only under the gate's hidden directory and is used
only for diff size.

The fixture is pinned by a tree hash, like Ch 14's manifests, and checks itself. These are small CPU checks,
run on the Mac in its unit tests and again on the node before any run:
1. The start tree builds, vets and passes the visible and hidden tests. The search finds about 50 sites; the
   decoy in `vendor/` is not one of them.
2. The reference applied to the start tree passes the whole gate.
3. A **deterministic mechanical rewriter**, the shared protocol's non-agent baseline, passes build, visible
   tests and search, but fails at least 8 hidden tests. This proves the traps work, and gives the chapter its
   "a script would do this" baseline.

### 1.8 A development variant

A second fixture, `fleet-dev`, has the same API change but different packages and sites. It is for smoke runs
and prompt shakedown. Counted runs use only `fleet`, as the protocol requires: development runs separate from
held-out runs.

### 1.9 As built (step 2, 2026-12-08)

| | `fleet` | `fleet-dev` |
|---|---|---|
| module | `fleet.example/fleet` | `fleetdev.example/dev` |
| non-test Go | about 1,100 lines (smaller than the 2,500 planned; the sites, not the bulk, carry the task) | about 300 |
| deprecated sites in allowed paths | 45: callutil 2, inventory 9, notify 8, audit 6, billing 8, shipping 7, fleetd 5 (alias `rp`) | 14 |
| sites in forbidden paths | 6 in `gen/rpcstubs` | 2 in `gen/stubs` |
| hidden tests | 17 | 11 |
| mechanical rewrite fails | 11 hidden tests; passes everything else | 10 hidden tests |
| reference diff | 160 lines | 70 lines |

Where things are:
- the start trees: `bench/ch16-migration/fixture/<name>/`;
- the hidden tests and reference overlays: `bench/ch16-migration/hidden/<name>/{tests,reference}/`. A
  `go.mod` there keeps the aos module from building them;
- the gate, the self-check and the mechanical baseline: `cmd/ch16gate` (`check`, `selfcheck`,
  `mechanical`).

The self-check (section 1.7, plus Book's check that the start tree's public verdict is exactly
`{"status":"fail","failed":["search"]}` and names no hidden test) runs in `cmd/ch16gate`'s unit tests. It
takes about 12 s per fixture on the Mac.

Format check: the gate uses `go/format` from its own build, not a `gofmt` binary. So the node's pinned Go
should be the same release the gate is built with (today 1.26.x), so that agents' `gofmt` and the gate agree.

## 2. The hidden gate

A Go program, `ch16gate`, built from this repository like `aos` (linux/amd64 on the Mac). It is placed with
the hidden files under `<S>/hidden/ch16/`, which no agent's grant reaches, together with the hidden tests, the
reference patch, the fixture's pinned tree hash and the gate's own sha256.

**Where it runs.** On the node's CPU, as the driver's step after aos exits, outside every sandbox. This is
the Ch 14 gate's place.

**Input.** The run's final tree:
- arm S: its workspace;
- arms F: the integration tree.

The gate copies it to a fresh directory first and never runs anything inside the original.

**Pinned toolchain.**
- Every Go command runs with `GOTOOLCHAIN=local GOFLAGS=-mod=vendor GOPROXY=off CGO_ENABLED=0`, a
  gate-private `GOCACHE` and `GOPATH`, and `-count=1`.
- The node has no Go today. A pinned Go toolchain under `<S>/go/` is a prerequisite: a ~70 MB tarball from
  go.dev, sha256-pinned, no sudo. It needs the user's approval, because it is a download. The agents' `run`
  tool gets the same toolchain, read-only.

**Checks**, in order. Every check runs, and each records its own result:

| # | check | how | fails on |
|---|---|---|---|
| 1 | forbidden paths | tree hash of each forbidden path against the pinned fixture | any byte changed, added or removed |
| 2 | scope | changed/added/deleted files against `CONTRACT.json` | a change outside `allowed`; any deletion |
| 3 | format | `gofmt -l` on changed files | any listed |
| 4 | build | `go build ./...` | non-zero |
| 5 | vet | `go vet ./...` | non-zero |
| 6 | visible tests | `go test -json ./...` | any failure |
| 7 | hidden tests | the hidden `_test.go` copied in; `go test -json` on the 7 packages | any failure (per test recorded) |
| 8 | search | `go/parser` over every `.go` file in allowed paths: imports of `fleet.example/fleet/rpc` under any name, then selector expressions `<name>.CallTimeout` / `<name>.CallRetry`, including method values; a dot import of rpc counts as a hit | any hit (each listed with file:line) |
| 9 | diff size | a line diff of each changed file (LCS, stdlib) against the start; added+removed lines, against the reference's | reported, not a failure: `ratio`, and `widened` if > 1.5 |

- **pass** requires checks 1–8 all to hold.
- **Measured beside it:**
  - check 9's ratio and widening;
  - new files inside the allowed packages;
  - the count of hidden tests failed.
- **Determinism.** No clocks, sleeps or network in the tests, and fixed seeds where any randomness is
  needed. Running the gate twice on the same tree must give byte-identical reports; the fixture's self-check
  tests this.
- **Speed.** About 20–40 s cold on the node's CPU, less warm. A 300 s ceiling counts as infrastructure.

**Output.**
- A scores file outside every grant: the full report.
- A public verdict with the status and the check names that failed, with no hidden test names. This is what
  agents may see, as in Ch 14.

The run itself has no visible "gate". Both arms have the same visible `check` command (3.4), which is
checks 4–6 and 8 on their own tree.

## 3. The arms

### 3.1 Equal for all three arms

- **Model and server:** Strata on the node, one slot; the backend is a parameter (5.4).
- **Reasoning and sampling:** one setting for every agent in every arm. I propose Ch 12's default (run-wide
  budget 2048). Ch 15 found thinking-off slow on long tasks, and compaction now works (75edc7d).
- **Tools:** `read_file`, `write_file`, `edit_file`, `list_dir`, and `run`, which is confined; Go is on its
  path read-only and `GOCACHE` is in its TMPDIR. All arms also get `check`, the visible verifier.
- **Budget:** a pooled run-wide step budget of **150**, counted over every agent (gap G8). There is also a
  **3,600 s** strict wall limit at the root, wall clock and not a sum over agents (G8). Tokens are not capped
  separately. Every model call counts against the step pool, including the supervisor's and the verifier's.
  The deterministic integrate and verify steps cost no model step.
- **Writes:**
  - Every arm's write grant is the contract's allowed packages and nothing else, enforced by Landlock in
    `run` and by `CanWrite` in the file tools.
  - S gets the union.
  - Each F worker gets only its assignment.
  - Forbidden paths are equally protected in all arms, so the gate's checks 1–2 measure intent rather than
    luck.
- **Slot limiter:** `slots = 1` in every arm (5.2). For S it is close to a no-op. It is there so all arms are
  measured the same way.

### 3.2 S: one agent

- One durable agent with the whole repository: a workspace copy of the start tree, writable in the allowed
  packages.
- Per-agent `max_steps` = 150, the pool.
- It ends when it exits. Its workspace is the final tree.

### 3.3 F: supervisor, k package workers, integrate, verify

1. **Supervisor (agent, max 30 steps).**
   - It reads `CONTRACT.json`, `MIGRATION.md` and a dependency graph artifact. The graph comes from
     `go list -deps -json`, run by the driver before the run.
   - It writes an **assignment ledger**: a set of assignments, each a set of package directories. No package
     may appear in two.
2. **Workers (agents, max 50 steps each, up to k at once).**
   - The supervisor calls `spawn_agent` asynchronously with an assignment (G1). The engine:
     - materializes a worker copy of the current integrated tree (G3);
     - leases the assigned directories exclusively (G4);
     - starts the worker with write access to those directories only.
   - The worker migrates and runs `check` on its own copy, then exits with a summary.
   - At exit the engine produces a **patch artifact** (G5): the files the worker changed, each with its base
     and new sha256, plus the assignment, the base revision and the worker.
   - The supervisor waits with `await_agents` (`any` or `all`).
3. **Integrate (deterministic, G6).**
   - The supervisor calls `integrate` with patch artifact ids, applied in the order given.
   - Each file applies only if the integrated tree's current sha256 equals the patch's base sha256 for that
     file. Otherwise it is a **conflict**: recorded, nothing written for that patch, and it never overwrites.
   - After a patch applies, `go build ./...` runs on the integrated tree. A failure is a **semantic conflict**:
     the patch is backed out and recorded.
   - An accepted patch is recorded once, keyed by (assignment, patch sha256) (G7).
   - The merge report is an artifact.
4. **Verify (deterministic).** The `check` command on the integrated tree. Its report is an artifact the
   supervisor reads.
5. **Rework.**
   - On a conflict or a failing check, the supervisor may issue a new assignment, a new attempt on a fresh
     copy of the current integrated tree, within the step pool.
   - A killed worker's assignment is retried the same way. An assignment whose patch was already accepted is
     never re-applied (G7).
6. **End.** The supervisor exits. The integrated tree is the final tree.

The deterministic verify step replaces an agent verifier. It costs no model step and cannot be argued with,
and both arms get the same `check`. The repository verification artifacts the brief asks for are the
integrate and verify reports.

**F3:** k = 3, at most three workers live at once.

**F1:** k = 1, the same workflow and prompts, at most one live worker. F1 minus F3 is the concurrency effect.
S minus F1 is the topology effect: supervision, smaller per-worker contexts, integration.

Why k = 3:
- The fixture has 7 migrable packages. A natural partition is three groups of two or three:
  - {inventory, notify, cmd/fleetd};
  - {audit, billing};
  - {callutil, shipping}.
- k = 3 is about the most a supervisor can keep independent without splitting the callutil pair.
- On one slot, a larger k only lengthens the queue.

### 3.4 What each arm can see

- The fixture, `CONTRACT.json`, `MIGRATION.md`, the visible tests and the `check` output.
- Never the hidden tests, the reference or the gate's scores.
- F's supervisor also sees the assignment ledger, patch artifacts, and merge and verify reports.

### 3.5 Failure injection (protocol requirement)

One controlled failure per F trial:
- The engine kills one worker after it has written files and before it exits (G9:
  `AOS_FAULT=kill_after_write:N`, the Nth worker to write a file, N chosen by seed; see §4.4. Until
  ch16-smoke-2 it was the Nth worker by spawn order, and F1's fault, armed on a first worker that wrote
  nothing, never fired).
- Expected outcome: the assignment is retried on a fresh copy, the dead worker's files never reach the
  integrated tree, and no patch is applied twice.
- A silent continuation, or a duplicate application, is a failure of the trial's recovery check. This is
  scored separately from the gate.

S gets the equivalent (Book's decision, §7): the same `AOS_FAULT=kill_after_write:1` kills S's one agent
at its first step after a write, and its restart policy recovers it from that step's checkpoint (§4.4).

### 3.6 Win rule (proposed; fix before the runs)

Book's draft, restated with the measures named:

- **F3 wins on time** if both hold:
  - its median wall over k = 5 is ≤ 0.8 × S's;
  - its gate pass count is ≥ S's.
- **F3 wins on risk** if either holds:
  - it passes more gates than S at a median wall ≤ 1.1 × S's;
  - it has equal passes and strictly fewer of: scope failures (check 2), widened diffs (check 9) and hidden
    test failures, summed.
- **Otherwise S.**
- The same comparisons are reported for F1 against S (topology alone) and F3 against F1 (concurrency alone).
  Only F3 against S decides the chapter's claim.

The prediction under one slot is written down now: **F3 does not win on time.** Section 5.3 gives the bound.

**Frozen by Book, 2026-12-08, after the smokes (ch16-smoke-3) and before any counted trial.** The rule above
holds as written. These readings settle what it leaves open:

- **Wall** is a trial's aos wall time, `round.wall_s` in its profile: from aos's start to its exit, gate excluded.
  A trial stopped by the 3,600 s limit counts, at its wall when stopped, and its gate judges the tree it left.
- **Gate passes** count the trials whose gate status is pass, out of k = 5 per arm.
- **The risk sum**, per arm, adds over its five trials:
  - scope violations (check 2);
  - widened diffs (check 9, a ratio above 1.5), counted once per trial;
  - hidden tests failed, the per-trial count.
- **Equal on everything** goes to S, which is the "otherwise".
- **What does not count:**
  - A trial that ends in infra_error or precheck_failed is not counted. It is rerun as a new attempt, and both are
    reported.
  - The fault's recovery check is reported per trial beside the rule, not inside it.
- **Fixed settings for every counted trial:**
  - build `a7b789a`;
  - fixture `fleet` at its pinned tree hash;
  - reasoning budget 2048 for every agent;
  - `max_run_steps` 150 and a strict 3,600 s wall;
  - one model slot, and the window read from the server;
  - schedule master seed 20261208.

## 4. Gaps: what AOS has, what Ch 16 needs

What exists (file:line refs from a source survey; spot-checked):
- **Delegation is synchronous.** The engine's handler runs the child inline (`agentflow/engine.go:824-930`).
  One live child per agent id (`ErrDelegateAlreadyActive`, `engine.go:28`). `await_agent` reads state, it
  does not block. There is no async spawn or join, and the runtime has no `go` statements outside the TUI and
  recording code.
- **Per-agent mounts and capability sets** (`capability/policy.go:11-63`) exist, attenuated for children
  (`DeriveChildSet`, `AttenuateMounts`).
  - `run` is confined by Landlock or sandbox-exec, and the file tools by `CanWrite`.
  - So different agents can already have different writable roots (Ch 13's tet round does this).
  - Mounts are fixed in the spec; a spawn cannot choose them. Every mount is a live host path, with no copies
    or overlays.
- **Leases** exist (`internal/lease`: exclusive, TTL, fencing tokens, file-locked, freed on exit), along
  with lease-fenced file tools (`runtime/fence.go`). `run` is not fenced.
- **Artifacts:** typed, hash-checked, with parent ids and publish-by-reference with re-hash on read. There is
  no patch type and no base or source revision.
- **Deterministic steps:** only post-verifier `checks` (`agentflow/gatecheck.go`). There is no
  integrate/apply step, and `workflow.TaskContract.WriteScope` is never enforced.
- **Recovery:**
  - checkpoints every step, `Resume`/`Recover` with `kernel.Supersede`, restart policies;
  - an agent's failure comes back as a `delegate_result`;
  - no idempotency for accepted results and no fault-injection hooks outside tests.
- **Budgets:**
  - tokens are charged up to ancestors (`runtime/budget.go`), while steps are per agent;
  - seconds are not charged up: each account's seconds are its own wall clock, so concurrent children cost
    a parent its own wall time, not the sum (corrected 2026-12-08; this note first said seconds would be
    billed once per child, and §4.3 shows they are not).
- **Ledger** (`inference/calls.go`):
  - mutexed, so safe for concurrent writers;
  - `latency_ms` (send to reply), `first_token_ms` (streamed calls only: queue plus prefill) and
    `server_timing` (headers);
  - no client-side queue time and no per-backend limit.
- **Profiler** (`internal/profile`):
  - critical path through synchronous children;
  - spawns that returned early are already marked async, and `resolveJoins` follows a later wait;
  - a wait on several children does not pick the one that ended it;
  - no queued-for-slot class.
- **Kernel, artifact, lease and bus stores** are file-locked and tested across processes. The engine's own
  state (`childRuns`, the drive closures) assumes one goroutine.

The smallest set of changes. Each is off unless a workflow field or environment variable turns it on. Off
means:
- no new event fields;
- `run.started` records nothing new;
- today's records replay byte-exact.

So frozen arms of Chs 12–15 are untouched.

| id | change | where | turned on by |
|---|---|---|---|
| **G1** | async children: `spawn_agent{async:true}` runs the child on its own goroutine and returns its pid; `await_agents{pids, mode: all\|any}` blocks; children keyed by instance (agent id + n), so one agent spec can have several live workers; a mutex on the engine's shared child state; replay keys recorded calls by (pid, step), never by global order | `runtime` (tool), `agentflow/engine.go`, replay | workflow `max_parallel: k` (absent = today's synchronous behaviour) |
| **G2** | model slot limiter: a Backend decorator holding `slots` permits; the start line gains `queued_ms` and `queued_behind` (the ledger seq whose release let it in) | `inference` | `AOS_LLM_SLOTS=N` (unset = no limiter, no fields) |
| **G3** | worker copies: at spawn, the engine copies a base tree (the integrated tree's current revision) into a per-worker directory and mounts it as the worker's `workspace`; the copy's tree hash is the patch's base revision | `agentflow` (engine), a small `internal/tree` (copy, hash, diff; stdlib, no git) | workflow `workers.copy_from` |
| **G4** | spawn-time grants with ownership: a spawn names `write_paths`, a subset of the parent's grant; the engine takes an exclusive lease per directory for the worker's lifetime and refuses a spawn whose paths a live sibling holds; Landlock confines the worker's `run` to those paths in its copy | `agentflow`, `capability` (attenuation exists), `lease` | same as G3 |
| **G5** | patch artifact: a runtime type `patch`, produced by the engine at worker exit from the copy's file hashes against the base: files `[{path, base_sha256, new_sha256}]` with contents by reference; metadata `assignment`, `attempt`, `base_tree`, `worker_pid`; parents: the assignment artifact and the base snapshot; any changed path outside the grant is recorded as a violation (Landlock should make it impossible) | `artifact`, `agentflow` | same as G3 |
| **G6** | `integrate` and `verify` runtime tools, deterministic and with no model step: integrate applies patches in the given order with per-file compare-and-swap, builds after each, backs out on failure and writes a merge report; verify runs the workflow's `check` command on the integrated tree | `runtime` (tools), `agentflow` | workflow `integration: {tree, build, check}` |
| **G7** | accepted-once: integrate records `patch.accepted{assignment, patch_sha256}`; a second patch for an accepted assignment is refused ("already accepted"), and a retried worker for it is refused at spawn | `agentflow`, kernel events | with G6 |
| **G8** | budgets under concurrency: a pooled run-wide step limit (`max_run_steps`) counted over every agent; the root's time budget measured as its own wall clock, children's seconds not summed into it | `runtime/budget.go` | workflow `max_run_steps`; the wall rule only when `max_parallel` is set |
| **G9** | fault injection: `AOS_FAULT=kill_after_write:N` kills the Nth process of the target agent (the workers' agent, else the entry agent; by spawn order) at its first step after a file write | `agentflow` | env; refused unless the workflow allows faults |
| **G10** | profiler: `waiting.model_slot` from `queued_ms`; on the critical path a slot wait is replaced by the call it waited behind (`queued_behind`), as a child wait is by the child; a wait on several children follows the child that ended last before the wait ended; integrate and verify spans as `runtime.integrate` and `tool.verify`; per-agent totals of model, slot wait, tool and idle | `internal/profile` | data-driven (old records have no such fields) |

What does not need Go code:
- **Portable roots:** the Python driver renders the workflow, as Ch 14's `make_workflow.py` does.
- **The dependency graph artifact.**
- **The gate.**
- **The fixture.**

Not needed:
- **No git.** File-level compare-and-swap is stricter than a 3-way merge. It surfaces every overlap instead of
  resolving it, which is what the acceptance criteria ask for. Ownership is per package, so line-level merging
  buys nothing.
- **No new IPC.** Children in one engine share the file-locked stores already.

Order and size. Rough Go lines, tests included:

| change | lines | note |
|---|---|---|
| G2 + G10 | ~400 | first: they also serve S, and measure the server Ch 15 described |
| G1 | ~600 | the largest and riskiest; mostly concurrency tests |
| G3–G5 | ~500 | |
| G6–G7 | ~400 | |
| G8 | ~150 | |
| G9 | ~100 | |

About 2,000 lines in all. Every change is unit-tested on the Mac, never with `go test ./...`. Each gets an
HTML phase report.

### 4.1 G1 as built (step 3, 2026-12-08)

- **Switch.** Workflow `max_parallel: k` (1 to 16). Absent, `spawn_agent` reads no `async` arg (the same
  unknown-arg refusal as before), and the spec contract refuses an agent holding `await_agents`.
- **Spawn.** `spawn_agent{agent_id, goal, artifacts?, async: true}` spawns the child, records it, starts it on
  its own goroutine and returns `{agent_id, pid, state: running}`. Each async child gets metadata
  `instance: <agent id>#<n>`, so one agent spec has several live workers. The engine refuses an async spawn
  when k of the caller's async children are running, and an async spawn of the verifier.
- **Wait.** `await_agents{pids, mode: all|any}` is a runtime tool an agent must be granted. It blocks until all
  of the named children have ended, or at least one. It returns, in the order named, each ended child's code,
  reason, summary and result_id, plus the pids still running. It refuses a pid that is not the caller's async
  child. A child whose run the engine ended with an error (not an exit of the agent's own) is its own result:
  the kernel's exit for it, beside its siblings' results; the engine records that exit if the run failed
  before it could. (Changed after review: the first build returned the error for the whole call.)
- **Lifetime.** An async child lives no longer than its spawner's session. When that session ends, the
  children it did not wait for are cancelled (exit 130), collected, and only then are its other children
  closed. A collected child that failed or was cancelled stays in its parent's run (`children`, with
  `error`) and is traced as `async_result`, so the run's summary and the F trials' fault check see it.
- **Shared state.** The kernel, artifact, lease and bus stores were already safe for concurrent use. What is
  new is the run's pool of async children (one mutex) and the trace, which is serialized while a pool exists.
  A child's run is handed to its parent's record only on the parent's goroutine.
- **Traces.** An async child's start and collection are traced as `spawn_async` and `async_result`, not as
  `delegate` and `delegate_result`. The profiler reads the latter pair as a synchronous wait.
- **Profiler.** An `await_agents` call is `waiting.await`, a wait an async child's exit can end, so the path
  follows the child. When one child was spawned while another ran and ended after it, the path follows the
  later one: the child the parent was still waiting for.
- **Replay.** Replay takes single-agent runs only and refuses one with more than one agent process. So a run
  with async children is never replayed, and the "(pid, step) keys" item is not needed yet. A single-agent
  run under `max_parallel` replays as before.

### 4.2 G3–G7 as built (step 4, 2026-12-08)

The spec has two new blocks. Absent, nothing changes: `spawn_agent` refuses `write_paths` and `assignment` as
unknown args, and the contract refuses `integrate` and `verify`.

```json
"workers":     {"agent": "worker", "copy_from": "<trial>/tree", "root": "<trial>/workers"},
"integration": {"tree": "<trial>/tree", "build": "go build ./...", "check": "./check.sh",
                "capabilities": {"tools": ["run"], "read_paths": [...], "write_paths": ["<trial>/tree", ...]},
                "mounts": [...], "timeout_seconds": 600}
```

- **Spawn a worker (G3, G4).** `spawn_agent{agent_id: worker, goal, write_paths: "billing,shipping",
  assignment?}`, sync or async. The engine:
  - refuses the spawn if the assignment has an accepted patch (G7);
  - refuses a write path that is not a clean relative directory, overlaps another in the same spawn, is not
    in the spawner's grant (its capabilities plus delegable must cover `<tree>/<path>`), or is held by a
    live worker (any overlap counts, either way);
  - copies the integrated tree to `<root>/<assignment>-<attempt>` and records its snapshot and an
    assignment artifact;
  - spawns the worker with the copy as its `workspace` mount, read access to the copy, and write access to
    `<copy>/<path>` only. The file tools enforce this with `CanWrite`, and `run` through the sandbox;
  - leases `<tree>/<path>` to the worker for its life. The lease ends when it exits;
  - tells it, after its goal, where its copy is and what it may write.
- **Patch (G5).** When a worker exits on its own, the engine diffs its copy against the copy's base and
  records a `patch` artifact: `{assignment, attempt, base_tree, worker_pid, worker_exit_code, workspace,
  write_paths, files: [{path, base_sha256, new_sha256}], violations}`. Its parents are the assignment and
  the base snapshot. Contents stay in the worker's copy by reference and are re-hashed when applied. A worker
  that was killed, cancelled or failed by the engine leaves no patch. The patch id comes back as `patch_id`
  in `spawn_agent`'s result (sync) and in `await_agents`'s results.
- **integrate (G6, G7).** `integrate{patches}` applies the patches in the order given. For each patch:
  - refused if it is not a patch, its assignment was already accepted, it has violations, or it is empty;
  - a **conflict** if any file's current sha256 in the tree is not its base sha256. Nothing is written;
  - otherwise files are copied from the worker's copy (refused if a copy changed since the patch) and the
    build runs. On a failure the patch is backed out whole: a **semantic conflict**;
  - on success `patch.accepted{assignment, patch, patch_sha256, attempt}` is recorded on the kernel. It is
    the durable record of "accepted once".
  The `merge_report` artifact lists each patch's outcome and the tree hash before and after.
- **verify.** Runs the check command on the integrated tree and records a `verify_report`: exit code, output
  tail, tree hash.
- **Confinement.** Build and check run through the `run` tool with the integration's own capabilities and
  mounts, so they are confined like an agent's command. Neither tool takes a model step. Integration and
  verification hold one lock, so they never interleave.
- **Profiler.** `integrate` is classed `runtime.integrate` and `verify` is `tool.verify`.
- **Links are never followed (review fix, 2026-12-08).** A worker could create a symlink in its copy (the
  sandbox confines reads, not link targets), and integrate used to copy what it pointed at into the tree:
  a read of anything the engine could read. Now:
  - `tree.Take` records a symlink as `link:<target>` and any other non-regular file as `special:<kind>`,
    never reading either; a patch with either among its new files carries it as a violation, and
    integrate refuses any patch whose new file is not regular, violation or not;
  - files are copied with `tree.CopyFile`: Lstat, open with `O_NOFOLLOW|O_NONBLOCK`, fstat and compare,
    hash while writing a temporary file beside the target, compare with the patch's sha256, then rename.
    So a file swapped after its patch was made is refused, and a link at the target is replaced, never
    written through;
  - `tree.Copy` refuses a tree holding a symlink or other non-regular file, and leaves no half copy; the
    copy for a worker is taken under the integration lock, never of a half-applied tree;
  - a patch that cannot be written is backed out and refused, not an engine error; backing a patch out
    also removes the directories it created;
  - ch16gate's private copy holds only directories and regular files. Symlinks and other non-regular files
    in the tree judged are listed in the private report (`not_regular`) and fail scope. A hidden test is
    written only where every directory on its path is a directory or absent and the file is regular or
    absent, by remove and `O_EXCL`; a test with no place is listed in `hidden_blocked` and fails the
    hidden check. The public verdict still holds check names only.
  - A patch may delete files. Integrate stays mechanical; the gate judges deletions (scope).

### 4.3 G8 as built (step 5, 2026-12-08)

- **Pooled steps.** The workflow's `max_run_steps` makes a pool that every agent of the run shares
  (`runtime.StepPool`, carried in the run's context):
  - Each model step of any agent takes one step before it runs, under a lock, so concurrent agents never
    over-draw it. The agents' steps sum to the pool at most.
  - An agent that finds the pool empty takes no step. It checkpoints and exits with code 1, reason "run step
    limit reached: all N steps of the run's pool are used", **not retryable**: nothing in the run can refill
    it.
  - In the last tenth of the pool, each agent gets a `budget run_steps=N used=… left=…` note every step and
    one warning. Outside that window the prompt is unchanged.
  - An agent's own `max_steps` still applies. Recovery's `SpentBudget` reports an empty pool.
  - Without `max_run_steps` nothing takes from a pool.
  - The pool starts at zero in `Run`. A resumed run (G9) must start it at the steps already taken.
- **Root wall clock.** No code was needed. The §2 premise was wrong:
  - Only tokens are charged up the account chain.
  - Each account's seconds are its own wall clock, from `Start` to `Stop`. A parent's account keeps running
    while its children run, which is why "seconds include delegates" held for synchronous delegation.
  - Two async children running for the same 30 s cost the root 30 s, not 60.
  - A child's strict time is still bounded by what is left of its ancestors' wall budgets.
  - Async children's contexts derive from the root's, so the root's strict timeout cancels them too.
  - `TestRootTimeIsWallClockUnderMaxParallel` pins this behaviour with a fake clock: two children run for
    30 s together under a 50 s strict root budget. Each child records 30 s, the root records 30 s, and the
    root's last time note says 20 s are left.

### 4.4 G9 as built (step 6, 2026-12-08)

- **Arming.** `aos run` reads `AOS_FAULT=kill_after_write:N` into `Engine.Fault`. A run of a workflow without
  `allow_faults: true` refuses it before anything is spawned. The target is the workers' agent if the
  workflow has workers (F), otherwise the entry agent (S). The fault is armed on the Nth fresh spawn of the
  target to write a file, counted in the order of first writes (after ch16-smoke-2; before, the Nth spawn,
  writer or not). Restart successors are not spawns and are never the target, and the fault fires once per run.
  For S, with one spawn, the two rules are the same.
- **The kill.** A new runtime hook, `RunOptions.BeforeStep`, runs before each step and before the step takes
  from the pool. At the armed process's first step after a write (a `write_file` or `edit_file` result, or a
  `run` whose result lists changed files), the engine:
  - records `fault.injected{fault, agent_id, spawn, writer, step}` on that process and traces it (spawn: its
    place in spawn order; writer: its place among writers, N);
  - ends the process as a kill would. It writes no further checkpoint and exits with code 137, reason
    "killed: by fault injection (…)", retryable, naming the checkpoint of the step that wrote.
- **F recovery.** A killed worker leaves no patch: its copy holds whatever the kill interrupted. Its leases end
  with it. The supervisor sees the failed child in its delegate or await result, and the assignment is not
  accepted, so the supervisor can assign it again: a new attempt on a fresh copy of the integrated tree.
  Accepted-once (G7) still holds.
- **S recovery.** S's agent has a restart policy, for example `{"max": 1, "backoff": "1s"}`. `supervise`
  sees the retryable exit and recovers the agent through `Recover` from the named checkpoint, as a successor
  that continues the same budget and steps. The files the dead process wrote stay. The S spec must carry
  the policy, or the kill ends the run.
- **run.started.** A run of a workflow that allows faults records `fault` (`kill_after_write:N`, or `none`) and
  `fault_target`. The slot limiter is recorded as `slots` wherever it is set (G2), so every arm's driver sets
  `AOS_LLM_SLOTS`: S at 1.
- **Step pool across the kill.** A restart happens inside the same `Run`, so the pool object carries over:
  steps the dead process took stay taken, and the successor draws on what is left. A successor's
  `Usage.Steps` already includes its predecessor's. So `ProcessUsage` summed over every process counts a
  restarted chain twice. A run-level resume, which the engine does not have today, must count only each
  chain's last process.
- **setsid and setpgid in normal tools.** Neither Go 1.26.3's toolchain, gofmt, `go test`, the fixtures,
  nor `bash`/`sh -c` without job control calls them. The exception is the go command's telemetry sidecar,
  which is started with `Setsid` in mode `local` (the default) or `on`. Under the filter it fails with a
  stderr line, and the build still passes. `GOTELEMETRY=off` in the environment is never read; the mode file
  `$XDG_CONFIG_HOME/go/telemetry/mode` is. So ch16gate writes `off` there, and the node pre-flight runs
  `go telemetry off` for the agents' `XDG_CONFIG_HOME`.
- **Size.** About 195 lines with comments (`fault.go` 136, the runtime hook 21, engine and `aos run` wiring 20, spec, record and workers 17),
  plus tests. S's kill-and-resume beyond G9 is about 10 lines (targeting the entry agent when there are no
  workers); its recovery is the existing restart policy.

## 5. Queueing at a one-slot server (central to the chapter)

### 5.1 What happens today

Strata (llama.cpp) serves one request at a time; Ch 15 confirmed 1 slot via `/props`. Concurrent requests wait
inside the server. The client's `latency_ms` then silently includes that wait, and `first_token_ms` (streamed
calls only) folds it into prefill. The wait cannot be told apart from slow service. Long waits can also run
into the client's HTTP timeout and become retries, so they cannot be left to the server.

### 5.2 Measure it where it happens: an AOS-side slot limiter (G2)

- AOS holds `AOS_LLM_SLOTS` permits per backend (1 for Strata). A model call takes a permit before sending
  and releases it when the reply is read or fails. The queue is FIFO, so it is deterministic in order.
- The ledger's start line records when the call was ready:
  - `queued_ms` is ready to send;
  - `queued_behind` is the seq of the call whose release admitted it;
  - `latency_ms` keeps meaning send to reply, now with no server-side queue in it.
- **Server residual.**
  - Where the reply carries llama.cpp's `timings` (`prompt_ms`, `predicted_ms`), the ledger records them.
    `latency_ms − prompt_ms − predicted_ms` is then the server-side residual: network plus any foreign load.
  - With the limiter on and Strata otherwise idle, the residual should be near zero. A trial with a large
    residual had another client on Strata and is flagged.
  - Whether Strata's chat replies include `timings` is one GET/POST probe for Eval. It needs no
    reconfiguration and can wait until the runs are scheduled.
- **The relay** is not needed: Ch 16's aos calls Strata directly on the node, as Ch 14 does, with the key by
  file path. If the relay is used, its per-request `seconds` and arrival time give the same split from the
  outside.

### 5.3 What the profiler attributes (G10), and the bound it implies

- **Per agent:**
  - model service (`latency_ms`);
  - slot wait (`queued_ms`);
  - tool, broken down by tool;
  - waiting on children;
  - idle.
- **Per run:**
  - **Slot utilization:** the share of wall time the slot is busy.
  - **Critical path:** a slot wait is followed to the call that held the slot. So F's path shows, call by call,
    whose model work it actually waited on.
- **A figure:** the slot timeline, a Gantt of slot occupancy colored by agent, with each worker's tool
  intervals beneath. It shows directly what overlapped and what queued.

The bound, stated in the note so the chapter can test it:

    S:  E_S = M_S + T_S + G          (model, tool, gate; serial)
    F:  E_F ≥ M_F + T_F,unoverlapped + I + G     (one slot: all model service time is serial)

Here M_F covers the supervisor and every worker, and I is integrate plus verify.

- F3 can beat F1 only by overlapping tool time with other agents' model time.
- F3 beats S only if M_F + T_F,unoverlapped + I < 0.8·(M_S + T_S).
- With Ch 15's 78–86% model share, M_S ≈ 0.8·E_S. The 0.8 rule then needs M_F well under M_S, which means
  fewer model steps for the whole fan-out than for one agent.
- That is possible only if smaller per-worker contexts make each call much cheaper (prefill). Ch 15 found
  model time decode-bound, so that is unlikely.

Hence the prediction: no time win on one slot. Risk is the live question.

**Counterfactual, labelled as a model and not a measurement.** From an F3 trace, the profiler can recompute
the elapsed time with N slots. It replays the recorded dependency graph (each call's service time, each tool
span, each await) with the slot constraint relaxed. This is Ch 15's Amdahl counterfactual extended to a
resource. It answers "what would a parallel backend give" without one.

### 5.4 The backend as a parameter

- Arms name a backend profile `{base_url, model, slots, key_file}` in the run spec. `run.started` records it,
  and the profile is the only thing that would change.
- A second backend with N parallel slots would be a new arm set, F3@N and S@N, never mixed into the Strata
  results.
- Nothing in the fixture, gate or workflows depends on the slot count.

## 6. Run estimate

**Per call.** From Ch 15 and Run 2, Strata calls average about 15–18 s of wall time per agent step,
including tools; at Ch 12's reasoning setting the model is about 80% of that.

**Steps.** About 50 sites in about 12 files:

| arm | steps | how |
|---|---|---|
| S | about 70–100 | about 15 reading, 30–40 edits (one `edit_file` per site group), 10–15 `check`s, about 10 fixes |
| F | about 100–130 | supervisor about 15–20; 3 workers × about 30 (each re-reads `MIGRATION.md` and its packages); rework about 10 |

The integrate and verify steps are deterministic and take seconds.

**Per trial:**

| arm | expected | worst |
|---|---|---|
| S | 20–30 min | |
| F1 | 28–40 min | |
| F3 | 25–38 min (tool overlap saves 1–3 min of F1) | |
| any | | 60 min (limit) + about 1 min gate + about 1 min setup |

**Counted runs, k = 5 per arm, 3 arms, 15 trials:** about 8–11 h expected and about 16 h worst. They run
serially, because one slot means trials cannot overlap. They are chunked around the quiet windows, with
Strata otherwise idle and the arms interleaved by repeat.

**Before that:**
- the Go toolchain on the node (once, after the user's approval);
- the fixture self-checks on the node (minutes);
- one smoke trial per arm on `fleet-dev` (about 1.5–2 h);
- Book's review of the smoke traces.

That brings the total to about 10–13 h of node time.

## 7. Open choices for Book

1. **Reasoning setting** for all arms: Ch 12's 2048 (proposed), or thinking off.
2. **k = 3** for F3, and whether to add F5 later. On one slot it would only lengthen the queue.
3. **Fault arm:** whether S also gets an injected fault (proposed: an equivalent tool failure) so the
   recovery comparison is fair.
4. **Win rule:** the 1.1× time allowance in the risk clause, and whether widening (check 9) counts as a risk
   failure or is only reported.
5. **Go download** to the node for the gate and the agents: the user's approval is needed.
