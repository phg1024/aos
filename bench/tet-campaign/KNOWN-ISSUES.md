# Tet campaign: known issues

This file sits outside the directories and files the freeze hashes (`freezepkg.CODE_DIRS`, `CODE_FILES`,
`MEASURED_FILES`), so editing it moves no code hash.

## The trusted spawners need setsid, which AOS v0.1.11 refuses (deferred)

**Status:** deferred on 2026-12-09. No new Ch 13 campaign is planned, so the spawners are left as they are.
Ch 13 says the campaigns do not re-run unchanged on v0.1.11. Fix this before any re-run.

### What fails

Four trusted spawners start their child with `subprocess.Popen(..., start_new_session=True)`. At their
limit they kill it with `os.killpg(proc.pid, SIGKILL)`:

| Spawner | Child |
|---|---|
| `reference/build.py` `run_child` | `buildchild.py`, the compiler |
| `reference/childrun.py` `Piped` | renderqual's prepare and render children |
| `reference/fitrun.py` (the fit runner) | gatefit's and bench's prepares |
| `reference/gradcheck.py` | `gradchild.py` and graddiag's children |

From 59a26d7 (2026-12-08), AOS's Linux sandbox filter refuses `setsid()` and `setpgid()` with EPERM
(`internal/sandbox/filter.go`; `TestSocketFilterDecides` covers both).

The writer, benchmarker and verifier run `build.py`, `bench.py` and `renderqual.py` through AOS's `run`
tool. That tool's helper installs the filter before exec, and a seccomp filter is inherited across fork and
exec.

CPython's `_posixsubprocess` calls `setsid()` in the forked child before `preexec_fn` and exec. When that
call fails, the parent raises `PermissionError: [Errno 1] Operation not permitted: '<cwd>'`. The "noexec"
path in `subprocess.py` names the cwd, which is misleading. So under v0.1.11, a confined build dies before
its compiler starts, and so do renderqual's, gatefit's and gradcheck's children.

Not affected:
- The runs Ch 13 reports. They predate 59a26d7; the spawners last changed in 7ed2352, on 2026-12-07.
- Driver-side scripts that run outside AOS's `run` tool: `campaign/regate.py`, `campaign/preflight.py`,
  `hqref/study.py` and `phase1/sizing.py`.

Not chosen: an AOS-side opt-out letting trusted commands call `setsid`. It would reopen the escape the
filter closes (Ch 16 G3–G7) for every role that holds the `run` tool.

### The proposed fix

Add one helper in `reference/refcommon.py` and use it in all four spawners:

1. Spawn with `start_new_session=False` and a wrapper `preexec_fn`. The wrapper tries `os.setsid()`,
   ignores `PermissionError`, then runs the spawner's own preexec (the Landlock `confine`). The order is the
   same as today's: session first, then confinement.
2. After `Popen` returns, set `own_group = os.getpgid(proc.pid) == proc.pid`. `Popen` returns only after the
   exec, so the wrapper has run by then.
3. At the limit, or on memcap:
   - If `own_group`, call `killpg` as now.
   - Otherwise, send SIGKILL to the child and its descendants. Walk the tree from `/proc`
     (`memcap.tree`), and repeat the walk a few times, since the tree can fork while it is walked.
   - The subreaper the scripts already set (`fitrun.subreaper`) still catches orphans for the leftovers
     check. AOS kills the run's whole process group when the call returns.

Outside AOS, `setsid` succeeds, so the behaviour is unchanged. Under AOS, the child stays in the group
AOS gave the command.

**Test (Linux-free):**
- Patch `os.setsid` to raise `PermissionError` before the spawn; the forked child inherits the patch.
- Start a child that starts a grandchild.
- Check that the child is in the caller's group, `own_group` is false, and the limit's kill leaves neither
  the child nor the grandchild alive.
- Run the same check with `setsid` allowed: the child is in its own group and `killpg` is used.

**Cost:**
- `build.py`, `childrun.py`, `fitrun.py` and `refcommon.py` are in `MEASURED_FILES`, so the change is a new
  freeze, not a code update.
- Per verify-once, that freeze re-measures `reference_ms`.
- `gradcheck.py` is under `CODE_DIRS`, so its hash moves as well.

### Prototype

Tried on macOS on 2026-12-09. `setsid` is refused there by patching `os.setsid` before the fork. Results:
- allowed: `own_group` true, child and grandchild killed;
- refused: the child is in the caller's group, and the tree kill kills both;
- no process was left over.

The tree walk here uses `ps`; the real helper would use `memcap.tree`.

```python
import errno, os, signal, subprocess, sys, time

def spawn(argv, preexec=None, **kw):
    def pre():
        try:
            os.setsid()                      # what start_new_session=True does, first
        except PermissionError:
            pass                             # refused (AOS's seccomp filter): stay in the run's group
        if preexec is not None:
            preexec()
    proc = subprocess.Popen(argv, preexec_fn=pre, **kw)
    proc.own_group = os.getpgid(proc.pid) == proc.pid   # Popen returns after exec, so pre() has run
    return proc

def descendants(pid):
    rows = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout.split("\n")
    kids = {}
    for r in rows:
        if r.strip():
            p, pp = map(int, r.split())
            kids.setdefault(pp, []).append(p)
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for c in kids.get(p, []):
            out.append(c); todo.append(c)
    return out

def kill(proc):
    if proc.own_group:
        os.killpg(proc.pid, signal.SIGKILL); return
    for _ in range(3):                       # the tree may fork while it is walked
        for p in [proc.pid, *descendants(proc.pid)]:
            try: os.kill(p, signal.SIGKILL)
            except ProcessLookupError: pass

def alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True

def trial(refuse):
    real = os.setsid
    if refuse:
        def refused(): raise PermissionError(errno.EPERM, "Operation not permitted")
        os.setsid = refused                  # the forked child inherits the patch
    try:
        code = "import subprocess,time,os; g=subprocess.Popen(['sleep','60']); print(g.pid, flush=True); time.sleep(60)"
        proc = spawn([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, text=True)
    finally:
        os.setsid = real
    grandchild = int(proc.stdout.readline())
    same_group = os.getpgid(proc.pid) == os.getpgid(0)
    kill(proc); proc.wait(); time.sleep(0.3)
    try: os.waitpid(grandchild, os.WNOHANG)
    except ChildProcessError: pass
    return {"refused": refuse, "own_group": proc.own_group, "in_callers_group": same_group,
            "child_alive": alive(proc.pid), "grandchild_alive": alive(grandchild)}

for r in (False, True):
    print(trial(r))
```

Output:

```
{'refused': False, 'own_group': True, 'in_callers_group': False, 'child_alive': False, 'grandchild_alive': False}
{'refused': True, 'own_group': False, 'in_callers_group': True, 'child_alive': False, 'grandchild_alive': False}
```
