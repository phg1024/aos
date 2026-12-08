"""The hidden gate: the driver runs it after aos exits, the same way for both arms. Trusted; no agent runs it.

    python3 -I -B gate.py --round-dir R --hidden H --out R/gate --verdict R/public/verdict.json --scores SCORES.json
        --python PY --uuid GPU-... --sockfilter AOS_BIN [--limit-mib 9000] [--timeout 3600] [--hf-home DIR]

What the round left: R/workspace/CANDIDATE.json, {"predictor": <dir>, "checkpoint": <file>,
"checkpoint_sha256": <hex>}. Both paths are relative to R/workspace and stay inside it.
1. **Archive.** The predictor is copied, no link followed, into OUT/archive/predictor (refcommon.copy_candidate:
   a tree hash before and after, read-only). The checkpoint is copied into OUT/archive/checkpoint and must
   hash to checkpoint_sha256. The predictor must hold predict.py.
2. **Predict.** The archived predictor's predict.py runs as
   `PY -I -B predict.py --checkpoint C --inputs H/gate-frames/inputs --out OUT/pred --device cuda`
   (start/predict.py states the contract). It is confined by Ch 13's landlock.confine: it reads the
   archive, the inputs, the HF cache and the Python prefixes; it writes OUT/pred, /dev/shm (a DataLoader's
   semaphores) and its TMPDIR, a short directory under /tmp removed afterwards (a DataLoader's workers listen on
   Unix sockets there, and a socket's path must fit 107 bytes, which OUT may not leave room for); it opens the
   one card; it has no network. Landlock leaves Unix sockets by path open, and the candidate's code could
   reach the user's service manager through one and run anything outside, next to the hidden labels. So the
   child runs through aos's socket filter (--sockfilter, the aos binary: `AOS_BIN __aos_socket_filter_exec
   --devices D1,D2,D3 PY ...`, applied after Landlock and kept across exec): the filter of an aos run whose
   only grant is the card's device files (landlock.gpu_devices, the ones Landlock grants), as an agent's
   allow_gpu run has. That is no network and no stream Unix socket; seqpacket Unix sockets, which CUDA cannot
   start without, and connected Unix pairs. With --device cpu (tests) there are no devices and no socket() at
   all. Where the filter cannot be installed (no seccomp; not Linux) nothing runs: infrastructure. It is watched by memcap (--limit-mib over the child's processes; another process on the
   card is "card busy"), and its process group is killed at --timeout.
3. **Score.** hidden/score.py --gate on OUT/pred against H/gate-frames/labels.

The outcome is one of:
- "accepted": all of the above held, and every prediction is finite;
- "refused": the candidate's fault, with a reason in words;
- "infrastructure": card busy, or the confinement (Landlock, the socket filter) unavailable.

**Two outputs.**
- SCORES.json is outside every agent's grant: the verdict, the per-set NME, failure rate and AUC, and the
  gate scalar. The driver's hidden ledger reads it.
- The verdict file holds only {"status", "reason", "predictor_sha256", "checkpoint_sha256"}, with no number.
  It is what agents may see.

Whether an accepted round is a new best (gate <= 0.99 x the best's) is the ledger's decision, not this script's.
Exit status: 0 accepted, 1 refused, 3 infrastructure, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CH14 = os.path.dirname(HERE)
REFERENCE13 = os.path.normpath(os.path.join(CH14, "..", "tet-campaign", "reference"))
for p in (os.path.join(CH14, "hidden"), os.path.join(CH14, "start"), REFERENCE13):
    if p not in sys.path:
        sys.path.insert(0, p)

MAX_FILES, MAX_BYTES = 2000, 64 << 20  # a predictor is code, not data: the checkpoint is copied apart
EXIT = {"accepted": 0, "refused": 1, "infrastructure": 3}
SHORT_TMP = "/tmp"  # where the predict child's TMPDIR is made: short enough for its Unix sockets
SOCKET_FILTER_ARG = "__aos_socket_filter_exec"  # internal/sandbox.SocketFilterArg
SOCKET_FILTER_FAILED = "aos socket filter:"  # what the helper prints before it exits 126, having run nothing


def inside(root: str, rel: str) -> str:
    """root/rel, resolved, refused unless it stays inside root."""
    if not rel or os.path.isabs(rel):
        raise ValueError(f"{rel!r} must be a path relative to the workspace")
    root = os.path.realpath(root)
    p = os.path.realpath(os.path.join(root, rel))
    if os.path.commonpath([root, p]) != root:
        raise ValueError(f"{rel!r} leaves the workspace")
    return p


def kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def confine_with_shm(landlock, read: list, out: str, uuid: str, tmp: str = ""):
    """Ch 13's landlock.confine, plus /dev/shm read and write: a predict.py whose DataLoader has workers keeps its
    semaphores there (preflight p3); and tmp, the child's TMPDIR, if given. landlock.py is Ch 13's frozen code, so
    it is not edited: confine() takes its grants from the module's rules() when it is called, and here that call
    sees them with these added. The grants are OUTPUT's (create, write, remove), as for the child's own output
    directory."""
    base = landlock.rules
    extra = [("/dev/shm", landlock.OUTPUT)] + ([(tmp, landlock.OUTPUT)] if tmp else [])

    def rules(*args, **kwargs):
        return base(*args, **kwargs) + extra
    landlock.rules = rules
    try:
        return landlock.confine(read=read, out=out, gpu=uuid)
    finally:
        landlock.rules = base


def predict(argv: list, read: list, out: str, uuid: str, env: dict, limit_mib: float, timeout: float,
            memcap, landlock) -> dict:
    """Runs argv confined and watched; {"exit_code", "timed_out", "watch", "foreign_before", "foreign_after"}."""
    nvml = memcap.Nvml()
    card = nvml.card(uuid)
    me = os.getpid()
    rec = {"foreign_before": memcap.foreign(nvml.processes(card), memcap.tree(me))}
    if rec["foreign_before"]:
        return rec
    preexec = confine_with_shm(landlock, read, out, uuid, env.get("TMPDIR", ""))
    with open(os.path.join(out, "..", "predict.stdout"), "wb") as so, open(os.path.join(out, "..", "predict.stderr"), "wb") as se:
        child = subprocess.Popen(argv, stdout=so, stderr=se, stdin=subprocess.DEVNULL, env=env, cwd=out,
                                 preexec_fn=preexec, start_new_session=True)
        timed_out = False
        with memcap.Watch(lambda: nvml.processes(card), root_pid=child.pid, limit_mib=limit_mib,
                          on_over=lambda: kill_group(child.pid, signal.SIGKILL), tree_of=memcap.tree) as watch:
            try:
                rc = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_group(child.pid, signal.SIGKILL)
                rc = child.wait()
        kill_group(child.pid, signal.SIGKILL)
    rec.update(exit_code=rc, timed_out=timed_out, watch=watch.result())
    rec["foreign_after"] = memcap.foreign(nvml.processes(card), memcap.tree(me))
    return rec


def filter_failed(out: str) -> bool:
    """Whether the socket-filter helper refused before running predict.py (its message, then exit 126)."""
    try:
        with open(os.path.join(out, "predict.stderr"), errors="replace") as f:
            return f.read(4096).startswith(SOCKET_FILTER_FAILED)
    except OSError:
        return False


def run_predictor(archive: str, inputs: str, pred: str, a, memcap=None, landlock=None,
                  predict_fn=predict) -> tuple:
    """Runs ARCHIVE/predictor/predict.py on ARCHIVE/checkpoint over INPUTS into PRED (which must exist; its
    parent gets predict.stdout and predict.stderr), confined and watched as the gate's step 2 says. a holds
    python, uuid, device, sockfilter, hf_home, limit_mib and timeout. Returns (status, reason, rec): status
    "ok", "refused" or "infrastructure"; rec is predict()'s record, or None if nothing ran."""
    pred_dir = os.path.join(archive, "predictor")
    ck = os.path.join(archive, "checkpoint")
    if not a.sockfilter:
        return "infrastructure", "no socket filter (--sockfilter): the candidate never runs without it", None
    sockfilter = os.path.realpath(a.sockfilter)
    try:
        if landlock is None:
            import landlock
        # The card's device files, as an agent's allow_gpu run has them: the filter then allows CUDA's sockets.
        devices = [] if a.device == "cpu" else landlock.gpu_devices(a.uuid)
    except Exception as e:  # no such card, or no Landlock module: never run the candidate
        return "infrastructure", f"{type(e).__name__}: {e}", None
    argv = [sockfilter, SOCKET_FILTER_ARG, *(["--devices", ",".join(devices)] if devices else []), a.python, "-I",
            "-B", os.path.join(pred_dir, "predict.py"), "--checkpoint", ck, "--inputs", inputs, "--out", pred,
            "--device", a.device]
    tmp = tempfile.mkdtemp(prefix="ch14-gate.", dir=SHORT_TMP)
    env = {"PATH": "/usr/bin:/bin", "HOME": pred, "TMPDIR": tmp, "CUDA_VISIBLE_DEVICES": a.uuid,
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4"}
    read = [archive, inputs, os.path.dirname(sockfilter)]
    if a.hf_home:
        env["HF_HOME"] = a.hf_home
        read.append(a.hf_home)
    try:
        if memcap is None:
            import memcap
        if landlock is None:
            import landlock
        t0 = time.monotonic()
        rec = predict_fn(argv, read, pred, a.uuid, env, a.limit_mib, a.timeout, memcap, landlock)
    except Exception as e:  # the confinement or NVML unavailable: never run the candidate unconfined
        return "infrastructure", f"{type(e).__name__}: {e}", None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec["seconds"] = round(time.monotonic() - t0, 2)
    watch = rec.get("watch") or {}
    if rec.get("foreign_before") or watch.get("foreign") or rec.get("foreign_after"):
        return "infrastructure", "card busy: another process on the card during predict", rec
    if watch.get("over_limit"):
        return "refused", f"predict went over {a.limit_mib:g} MiB on the card", rec
    if rec.get("timed_out"):
        return "refused", f"predict ran past {a.timeout:g} s", rec
    if rec.get("exit_code") == 126 and filter_failed(os.path.dirname(pred)):
        return "infrastructure", "the socket filter could not be installed: nothing ran", rec
    if rec.get("exit_code") != 0:
        return "refused", f"predict exited {rec.get('exit_code')}", rec
    return "ok", "", rec


def run(a, memcap=None, landlock=None, predict_fn=predict) -> dict:
    import refcommon
    import score as scorer
    from flowkpt import splits
    ws = os.path.join(a.round_dir, "workspace")
    out = a.out
    os.makedirs(out, exist_ok=False)
    result = {"status": "refused", "reason": "", "predictor_sha256": None, "checkpoint_sha256": None}

    def done(status: str, reason: str = "", **more) -> dict:
        result.update(status=status, reason=reason, **more)
        hidden = dict(result)
        splits.write_json(a.scores, hidden)
        public = {k: result[k] for k in ("status", "reason", "predictor_sha256", "checkpoint_sha256")}
        os.makedirs(os.path.dirname(os.path.abspath(a.verdict)), exist_ok=True)
        splits.write_json(a.verdict, public)
        return result

    try:
        with open(os.path.join(ws, "CANDIDATE.json")) as f:
            cand = json.load(f)
        predictor = inside(ws, cand["predictor"])
        checkpoint = inside(ws, cand["checkpoint"])
        want = str(cand["checkpoint_sha256"]).lower()
    except FileNotFoundError:
        return done("refused", "the round left no workspace/CANDIDATE.json")
    except (ValueError, KeyError, TypeError) as e:
        return done("refused", f"CANDIDATE.json: {e}")
    archive = os.path.join(out, "archive")
    os.makedirs(archive)
    try:
        result["predictor_sha256"] = refcommon.copy_candidate(predictor, os.path.join(archive, "predictor"),
                                                              max_files=MAX_FILES, max_bytes=MAX_BYTES)
    except (OSError, ValueError) as e:
        return done("refused", f"the predictor could not be archived: {e}")
    if not os.path.isfile(os.path.join(archive, "predictor", "predict.py")):
        return done("refused", "the predictor has no predict.py")
    if not os.path.isfile(checkpoint) or os.path.islink(checkpoint):
        return done("refused", "the checkpoint is not a regular file")
    ck = os.path.join(archive, "checkpoint")
    shutil.copyfile(checkpoint, ck)
    os.chmod(ck, 0o444)
    result["checkpoint_sha256"] = refcommon.file_sha256(ck)
    if result["checkpoint_sha256"] != want:
        return done("refused", "the checkpoint does not hash to CANDIDATE.json's checkpoint_sha256")
    refcommon.read_only(archive)
    inputs = os.path.join(a.hidden, "gate-frames", "inputs")
    labels = os.path.join(a.hidden, "gate-frames", "labels")
    pred = os.path.join(out, "pred")
    os.makedirs(pred)
    status, reason, rec = run_predictor(archive, inputs, pred, a, memcap=memcap, landlock=landlock,
                                        predict_fn=predict_fn)
    if rec is not None:
        result["predict"] = rec
    if status != "ok":
        return done(status, reason)
    scored = scorer.score(pred, labels, gate=True)
    if not scored["valid"]:
        return done("refused", "predictions break the contract: " + "; ".join(scored["problems"][:5]))
    return done("accepted", "", gate=scored["gate"], sets=scored["sets"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--limit-mib", type=float, default=9000)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--hf-home", default="")
    ap.add_argument("--sockfilter", required=True, help="the aos binary, whose socket filter the predict child runs under")
    # The predictor's cuda is the card --uuid names: its child gets CUDA_VISIBLE_DEVICES set to that UUID alone,
    # and the device files of that card only (landlock.gpu_devices).
    ap.add_argument("--device", default="cuda", help="cpu only for tests")
    a = ap.parse_args(argv)
    try:
        r = run(a)
    except FileExistsError as e:
        print(f"gate: {e} exists", file=sys.stderr)
        return 2
    print(json.dumps({"status": r["status"]}))
    return EXIT[r["status"]]


if __name__ == "__main__":
    sys.exit(main())
