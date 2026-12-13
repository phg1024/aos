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
| `scenarios/smoke/` | A one-file task for the node check and the tests. |
| `tests/` | Unit tests. `test_e2e.py` runs `nodecheck.py` on a Mac against pi's darwin build, in about ten seconds. |

The relay is bench/harbor/node_relay.py, run with `--loopback`. That mode:

- listens on 127.0.0.1 only;
- refuses any request without the trial's token;
- reads Strata's key from its own file, by path;
- logs each call's usage.

Run the tests (the e2e needs the cached darwin tarball, via PI_HARBOR_CACHE):

    cd bench/pi-under-aos && env -u ANTHROPIC_API_KEY -u AOS_LLM_API_KEY python3 -m unittest discover -s tests

## What the Mac runs showed

- The AOS arm works end to end on macOS:
  1. `aos run` is SIGKILLed after the relay's 2nd call.
  2. `aos reap` stops the adapter and pi (the run command's recorded group: b300866).
  3. `aos recover` re-delegates.
  4. The adapter resumes pi's session: the next call carries the whole history.
  5. The gate's hidden check passes.
- pi's bash tool starts each command in a process group of its own. On macOS, sandbox-exec allows that, so
  a command pi had started (`sleep 5; echo two > two.txt`) left AOS's recorded group. reap did not stop it,
  and it went on after the kill, beside the recovered run. The sampler in drive.py reports such processes as
  `survivors`.
- On Linux, AOS's seccomp filter denies setsid and setpgid. pi's bash tool may then fail to start commands
  at all. `nodecheck.py` on the node is what answers that. It shows the tool results' text and the process
  group pi's bash ran in.
