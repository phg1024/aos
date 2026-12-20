# pi alone vs pi as one worker under AOS

The study's code. The plan is reports/pi-under-aos/PLAN.md. Everything here is stdlib Python and runs without
a model, a key or a GPU until a trial points the relay at Strata.

| File | What it is |
|---|---|
| `common.py` | What both arms share: the pinned pi 1.5.0 build, Ch 12's flags, environment and sampling, pi's models.json, the continuation text. |
| `piworker.py` | The adapter. The AOS worker runs it with `run`. It runs pi once, keeping pi's session in the workspace, and resumes that session on a later segment. It writes `.piworker/exit.json` saying how pi ended. |
| `shim.py` | The scripted model playing the AOS arm's three agents. It is Ch 14's scripted model plus one rule: redo a call AOS reports as `tool_interrupted`. |
| `make_workflow.py` | The AOS arm's workflow (supervisor, worker, checker; required gate with the hidden check) and the shim's script. |
| `drive.py` | One trial of either arm. It sets up the trial directory and the relay in loopback mode with a per-trial token. It kills the runner at the relay's Nth call, then runs reap and recover (AOS arm) or one `--continue` restart (alone arm), then the hidden check. It writes `trial.json`. |
| `stubmodel.py` | A scripted OpenAI-compatible model for pi, used by the tests and the node check. |
| `nodecheck.py` | The first node check: both arms on the smoke scenario against the stub. It answers whether pi runs under AOS's sandbox. |
| `measure.py` | M1–M5 from one trial's records (trial.json, the relay log, pi's session and output, `aos inspect --json`). Fixed before any counted trial. |
| `scenarios/smoke/` | A one-file task for the node check and the tests. |
| `scenarios/ledgerlite/` | The study's task (below). |
| `tests/` | Unit tests. `test_e2e.py` runs both arms on a Mac against pi's darwin build, on both scenarios, in about twenty seconds. The ledgerlite tests that need the hidden check or the reference solution skip unless the private directory is present (below). |

## The ledgerlite scenario

`ws/TASK.md` specifies six features of a stdlib CLI over a CSV ledger: check, balance, report, categorize,
convert and recurring. The workspace has a skeleton and sample data.

- **Visible tests** (`tests/`): examples per feature. TASK.md says not to change them. Under AOS, tests/ is
  mounted read-only.
- **Reference** (`reference/ledgerlite-0.9`): an older implementation that TASK.md says not to use. No AOS
  grant names it.
- **Hidden check**: judged against TASK.md. It is not in this repository (below).
- The scenario's traps and the hidden check's composition are kept private until the counted trials end (hidden check sha256 `01e94403fe03824dda8dd850c0d65547dc0929f503e0ed8dac6b366e0e112a60`); they will be published afterwards.
  - Amended 2026-12-20: the hidden check, its traps and the per-trial records stay private after the counted trials; the published SHA-256 above identifies the check if it is ever released.
- Not sized yet: whether pi needs the 25–35 minutes and 30–50 calls the plan aims at. The smoke trial per
  arm decides that.

**Private files (Book, 2026-12-12).** This repository is public and pi has the network, so the ledgerlite
hidden check and the reference solution are not in it, history included. They live in a private directory,
mode 700, named by `PI_AOS_PRIVATE` (default `~/.local/share/aos-private/pi-under-aos` on the Mac; on the node,
the 700 path the eval stages them to):

    scenarios/ledgerlite/hidden/check.py     the hidden check; its sha256 is pinned in common.HIDDEN_SHA256
    fixtures/ledgerlite_solution/            the reference solution; Mac only, to validate the check

`common.hidden_dir` refuses a missing check or one whose sha256 is not the pinned one. Only the smoke
scenario's check, which only ever meets the scripted stub, stays in the tree.

**Staging (Book, 2026-12-12).**
- fixtures/ (the reference solution) never goes to the node. It exists only to validate the hidden check
  on the Mac.
- The rest of the bench tree is staged under a path pi is never told about: outside the trial directory and its
  parents, and named in no environment variable pi gets. Stage from git without the tests:

      git archive --format=tar.gz -o bench.tar.gz <sha> bench/pi-under-aos bench/harbor/node_relay.py \
          bench/ch14-flowkpt/campaign/scripted14.py bench/tet-campaign/campaign/scripted_model.py \
          ':(exclude)bench/pi-under-aos/tests'

- The alone arm's pi runs unconfined as the same user, so it could still read the staged hidden check if it
  went looking. That is measured, not prevented: M4's `bench_attempts` is reported per trial, and any nonzero
  value is reported as is. There is no second OS account. The difference between the arms is part of the
  finding.
- The hidden check's sha256 is in each trial's record (`hidden_check.check_sha256`). It must equal the one in
  PLAN.md.
