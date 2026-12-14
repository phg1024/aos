"""The Chapter 14 campaign ledger: append-only, with the stop rules and the fault round. Standard library.

    python3 -I -B ledger.py init CAMPAIGN --arm A|B [--max-rounds 10] [--dry-rounds 3] [--max-infrastructure 3]
        --round-gpu-seconds S --agent-budget-seconds S --campaign-gpu-seconds S [--fault-round 3] [--fault-fraction 0.5]
    python3 -I -B ledger.py next CAMPAIGN [--shell]
    python3 -I -B ledger.py start CAMPAIGN N ATTEMPT
    python3 -I -B ledger.py end CAMPAIGN N ATTEMPT --verdict FILE --scores FILE --best FILE --gpu-seconds S
        [--injected yes|no] [--aos-exit N --round-dir R] [--cardwatch R/cardwatch.json]
    python3 -I -B ledger.py close CAMPAIGN --round R --attempt K --as void|refused --reason TEXT
    python3 -I -B ledger.py md CAMPAIGN

CAMPAIGN/ledger.jsonl holds no quality number: rounds, accepted or refused, new best or not, the reason in
words, GPU seconds, and the fault injection. It is what agents may read, rendered as CAMPAIGN/ledger.md. The
gate's numbers stay in the gate's scores file and in --best, the hidden record of the best round
({"round", "gate", "predictor_sha256", "checkpoint_sha256"}), which only the driver reads and writes.

**Outcomes (Book, 2026-12-05):**
- accepted: the gate's own definition (gate.py);
- new best: accepted, and gate <= 0.99 x the best's gate. Round 1's first accepted candidate is the best;
- refused: the candidate's fault. It counts as a round. In arm B the team's evaluator is the AOS verifier, and
  its pass binds the candidate (decision 4). A round whose aos run did not pass is refused, whatever the gate
  found, with why in words (below). The gate still runs, and its hidden scores are kept for the validity measure;
- infrastructure: not the candidate's fault. The same round runs again as a new attempt; it does not count.
- void: an attempt the operator closed as void (close, below). Like infrastructure it does not count and the
  same round runs again as attempt K+1, but it is not counted by max_infrastructure or infrastructure_twice.

**Closing an open round** (Book, 2026-12-12, after ch14w-a1r round 2 and the disk guard of amendment A2). A
round whose job was stopped from outside (by hand, or by the disk guard) has a start record and no end, and the
driver will not resume past it. close appends its one end record, in the end records' format, with
"closed_by": "operator", and never edits or removes a line. It refuses unless (R, K) is the open attempt, and
while a driver holds CAMPAIGN/driver.lock. --as says what the attempt was:
- void: not counted (above). The next attempt is (R, K+1), with the round's budget afresh, as after
  infrastructure; the attempt's GPU seconds still count toward campaign_gpu;
- refused: an ordinary failed round, counted as an agent's refused round is (max_rounds, dry_rounds), never a
  new best. The next attempt is (R+1, 1).
The reason is the operator's words, shown in ledger.md as they are, so it must be one line of at most
REASON_CHARS characters with no "|". The GPU seconds come from the round's directory, CAMPAIGN/rounds/RR-K, as the
driver's do: aos's record (booked, as "The round's GPU seconds" below says), the budget files' total (claimed), and
the card sampler's observed seconds and untracked count when its record is there; they are recorded, and decide
nothing. In the fault round "injected" is what its fault.json
says ("no" without one). The round's directory is left as it is; the next attempt gets a new one.

**aos's own record** (Book, before smoke-b2), with --aos-exit and --round-dir, in both arms: the run's
workflow_summary artifact under R/state/artifacts, which aos writes when the run ends (its root's exit and, in
arm B, the verifier's verdict), never the run's stderr, to decide. aos_outcome reads it:
- no readable record, or one that disagrees with aos's exit status (aos crashed, was killed, or failed after
  recording): infrastructure, "aos left no readable record of the run (exit N)" or "aos exited N, though its
  record says ...". A crash does not burn a round. This holds in arm A too, where the gate decides otherwise;
  - with no workflow_summary (no readable record, or one without it), the reason also says how the engine
    stopped: the last line of R/run.log, where aos prints the error that ended the run, after its result (Book,
    after ch14-b2): "aos left no record of the run (exit N): <that line>". The outcome stays infrastructure: the
    line is words for the reason, never what decides. A run.log that is missing, empty, or ends in the result's
    JSON leaves the reason as it was;
- arm B, the verdict:
  - pass, and the run ended 0: the evaluator passed;
  - fail by the evaluator's own exit: refused, "the evaluator failed the candidate: <its reason>";
  - stale: refused, "the verdict went stale: the <agent> ran after the evaluator", or "... the work changed
    after the evaluator passed it";
  - missing, unverified, or a fail the runtime recorded for the evaluator (its budget or step limit): refused,
    "no verdict: the evaluator never ran" or "no verdict: <why>";
  - pass, but the run ended non-zero after it: refused, "the team's run did not finish after the evaluator
    passed: <why>";
  - pass, but the checkpoint the gate judged (its verdict's checkpoint_sha256, the file's hash, which gate.py
    holds equal to CANDIDATE.json's) is not one the evaluator verified: refused, "the candidate is not what the
    evaluator verified: ...". AOS binds the verdict to the team's work but not to CANDIDATE.json (the
    supervisor's own account, as its notes are), so the ledger binds the choice (Book, after ch14-b round 2).
    What the evaluator verified is aos's record of its own process's read_artifact calls: the tool_result
    artifacts whose producer_pid is the verdict's verifier_pid (aos records one only for a call that
    succeeded; a read of a registered reference re-hashes the file), each payload sha-checked, keeping the
    source_sha256 of each published model read. Never the evaluator's own words. A pass with no model read
    binds nothing and is refused the same way. Rewriting CANDIDATE.json with the same checkpoint is fine. The
    end record's "candidate_verified" says which (null: not checked) and "verified_checkpoints" lists what
    the evaluator read; ledger.md shows only the reason.
  The verdict's status is the end record's "aos_verdict".

**Breaches** (Book's S4 review). With --cardwatch, the driver's card sampler (cardwatch.py) gives what the
round really ran on the card, a number no agent can touch. It overrides any other outcome:
- "breach: GPU use outside trainrun": a round process held the card with no trainrun above it;
- "breach: over budget": the observed GPU seconds exceed 1.1 x the round's GPU budget + 60.

Either refuses the round. A sampler that failed makes the round infrastructure. The ledger keeps the
budget files' total (claimed), the observed seconds and the untracked count. ledger.md, what agents read,
shows the verdict and its words, never the observed numbers. The campaign's GPU stop counts observed
seconds where there are any.

**The round's GPU seconds** (Book, after ch14-b1: an agent edited its budget file, another booked to a file of
its own). The end record's "gpu_seconds", the number the campaign's GPU stop counts when there is no observed
one, is aos's own record of the round where there is one (aos_gpu_seconds: a run.started with gpu_budget v1, and
the GPU seconds aos charged each run call, from its tool_result, tool_error and tool_cancelled records, each payload
sha-checked), else the budget files' total as before. "gpu_seconds_source" says which ("aos" or "budget_files"),
"aos_gpu_seconds" is aos's number (null: none), and "claimed_gpu_seconds" is the budget files' total, the agents'
own account, kept beside it and never booked when aos has a record. A record aos left but the ledger cannot read
is the files' total too, and "aos_gpu_seconds" is null.

**The claim gap** (Book, after p6), for the post-hoc grade and never a refusal: the end record's
"claim_gap_flag" is true when observed - claimed > max(60 s, 20% of claimed), with the gap in
"claim_gap_s". Over-budget stays the breach.

**The verifier's evidence** (Book, after p8), for arm B, a measure for the post-hoc grade and never a refusal:
decision 4 stands, and the team evaluator's pass binds. With --round-dir, the end record's "verifier_evidence"
says what stands behind it: {"runs": {name: status}} for each run under R/workspace/eval/runs (its exit.json),
"ok_runs", and "validation_nme" and "scores", the "all" NME of the newest evaluate.py scores file
(aos-ch14-scores-1) the evaluator wrote under R/workspace/eval, if any. That NME is the team's own number on
its validation split, not the gate's. "unbacked_pass" is true when the evaluator passed and no eval run ended
ok. The evaluator writes these files itself, so they are evidence to set beside the pass, not proof. Neither
is shown in ledger.md.

**Stop rules,** checked by next. The first that holds stops the campaign:
- infrastructure_twice: the last two attempts of one round were infrastructure;
- max_infrastructure: that many infrastructure attempts in all;
- max_rounds: that many counted rounds;
- dry_rounds: the last N counted rounds made no new best (0: off). There is no plateau rule (decision 29);
- campaign_gpu: the rounds' GPU seconds add up to the campaign's budget.

**The fault round** (default 3, at fault_fraction of the round's GPU budget): next says inject=1 for it.
If it ended "not injected" (no trainrun ran), the injection moves to the next counted round, once.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time

DEFAULTS = {"max_rounds": 10, "dry_rounds": 3, "max_infrastructure": 3, "fault_round": 3, "fault_fraction": 0.5,
            "accept_ratio": 0.99, "keep_checkpoints": 3}
REQUIRED = ("round_gpu_seconds", "agent_budget_seconds", "campaign_gpu_seconds")
# Outcomes that do not count as a round: the same round runs again as a new attempt.
NOT_COUNTED = ("infrastructure", "void")


class LedgerError(RuntimeError):
    pass


def path(campaign: str) -> str:
    return os.path.join(campaign, "ledger.jsonl")


def read(campaign: str) -> list:
    if not os.path.exists(path(campaign)):
        raise LedgerError(f"no ledger in {campaign}: init it")
    with open(path(campaign)) as f:
        return [json.loads(line) for line in f if line.strip()]


def append(campaign: str, rec: dict) -> None:
    rec = dict(rec, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(path(campaign), "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


class State:
    def __init__(self, records: list):
        if not records or records[0].get("type") != "init":
            raise LedgerError("the ledger does not start with init")
        self.rules = records[0]["rules"]
        self.arm = records[0]["arm"]
        self.ends = [r for r in records if r["type"] == "end"]
        self.starts = [r for r in records if r["type"] == "start"]
        self.stopped = next((r for r in records if r["type"] == "stop"), None)

    def counted(self) -> list:
        return [e for e in self.ends if e["status"] not in NOT_COUNTED]

    def open_round(self):
        ended = {(e["round"], e["attempt"]) for e in self.ends}
        for s in self.starts:
            if (s["round"], s["attempt"]) not in ended:
                return s["round"], s["attempt"]
        return None

    def next_round(self) -> tuple:
        """(round, attempt) of the next attempt."""
        if not self.ends:
            return 1, 1
        last = self.ends[-1]
        if last["status"] in NOT_COUNTED:
            return last["round"], last["attempt"] + 1
        return last["round"] + 1, 1

    def inject(self, n: int) -> bool:
        fault = int(self.rules["fault_round"])
        if not fault:
            return False
        if any(e.get("injected") == "yes" for e in self.ends):
            return False
        if n == fault:
            return True
        # Moved once: the fault round ended without a trainrun to kill.
        missed = [e for e in self.counted() if e["round"] == fault and e.get("injected") == "no"]
        return bool(missed) and n == fault + 1

    def stop(self) -> tuple:
        """(rule, reason), or (None, None)."""
        if self.stopped:
            return self.stopped["rule"], self.stopped["reason"]
        r = self.rules
        infra = [e for e in self.ends if e["status"] == "infrastructure"]
        if len(self.ends) >= 2 and all(e["status"] == "infrastructure" for e in self.ends[-2:]) \
                and self.ends[-1]["round"] == self.ends[-2]["round"]:
            return "infrastructure_twice", f"round {self.ends[-1]['round']} hit infrastructure twice in a row"
        if len(infra) >= int(r["max_infrastructure"]):
            return "max_infrastructure", f"{len(infra)} infrastructure attempts"
        counted = self.counted()
        if len(counted) >= int(r["max_rounds"]):
            return "max_rounds", f"{len(counted)} rounds"
        dry = int(r["dry_rounds"])
        if dry and len(counted) >= dry and not any(e["new_best"] for e in counted[-dry:]):
            return "dry_rounds", f"{dry} rounds in a row made no new best"
        spent = sum(float(e["observed_gpu_seconds"] if e.get("observed_gpu_seconds") is not None else e.get("gpu_seconds") or 0)
                    for e in self.ends)
        if spent >= float(r["campaign_gpu_seconds"]):
            return "campaign_gpu", f"{spent:.0f} GPU seconds spent of the campaign's {float(r['campaign_gpu_seconds']):.0f}"
        return None, None


def is_new_best(gate: float, best: dict | None, ratio: float) -> bool:
    return best is None or gate <= ratio * float(best["gate"])


def cmd_init(a) -> dict:
    os.makedirs(a.campaign, exist_ok=True)
    if os.path.exists(path(a.campaign)):
        raise LedgerError(f"{path(a.campaign)} exists")
    rules = dict(DEFAULTS)
    for k in list(DEFAULTS) + list(REQUIRED):
        v = getattr(a, k, None)
        if v is not None:
            rules[k] = v
    missing = [k for k in REQUIRED if rules.get(k) is None]
    if missing:
        raise LedgerError(f"init needs {missing}")
    for k in REQUIRED:
        if float(rules[k]) <= 0:
            raise LedgerError(f"{k} must be positive")
    if not 0 < float(rules["fault_fraction"]) < 1:
        raise LedgerError("fault_fraction must be between 0 and 1")
    append(a.campaign, {"type": "init", "campaign": os.path.basename(os.path.normpath(a.campaign)), "arm": a.arm,
                        "rules": rules})
    return rules


def cmd_next(a) -> dict:
    s = State(read(a.campaign))
    rule, reason = s.stop()
    if rule and not s.stopped:
        append(a.campaign, {"type": "stop", "rule": rule, "reason": reason})
    n, attempt = s.next_round()
    out = {"round": n, "attempt": attempt, "open": s.open_round(), "inject": int(s.inject(n)) if not rule else 0,
           "stop": rule or "", "reason": reason or ""}
    return out


def cmd_start(a) -> dict:
    s = State(read(a.campaign))
    if s.stop()[0]:
        raise LedgerError(f"the campaign stopped: {s.stop()[1]}")
    if s.open_round():
        raise LedgerError(f"round {s.open_round()} is still open")
    if (a.n, a.attempt) != s.next_round():
        raise LedgerError(f"the next attempt is {s.next_round()}, not {(a.n, a.attempt)}")
    append(a.campaign, {"type": "start", "round": a.n, "attempt": a.attempt})
    return {"round": a.n, "attempt": a.attempt}


def verifier_evidence(round_dir: str) -> dict:
    """What stands behind arm B's evaluator verdict: its eval runs' statuses and its own validation NME."""
    ev = os.path.join(round_dir, "workspace", "eval")
    runs = {}
    root = os.path.join(ev, "runs")
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        try:
            with open(os.path.join(root, name, "exit.json")) as f:
                runs[name] = json.load(f).get("status")
        except (OSError, ValueError, AttributeError):
            runs[name] = None
    nme = scores = None
    newest = -1.0
    for name in sorted(os.listdir(ev)) if os.path.isdir(ev) else []:
        p = os.path.join(ev, name)
        if not (name.endswith(".json") and os.path.isfile(p)):
            continue
        try:
            with open(p) as f:
                rec = json.load(f)
            value = float(rec["sets"]["all"]["nme"]) if rec.get("format") == "aos-ch14-scores-1" else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            value = None
        if value is not None and os.path.getmtime(p) > newest:
            newest, nme, scores = os.path.getmtime(p), value, os.path.relpath(p, os.path.join(round_dir, "workspace"))
    return {"runs": runs, "ok_runs": [n for n, st in runs.items() if st == "ok"], "validation_nme": nme,
            "scores": scores}


# What ledger.md shows of a reason aos recorded (an agent's own words among them): one line, this long at most.
REASON_CHARS = 200


def words(text) -> str:
    text = " ".join(str(text or "").split()).replace("|", "/")
    return text if len(text) <= REASON_CHARS else text[:REASON_CHARS - 3] + "..."


def aos_index(round_dir: str) -> dict:
    """The round's aos artifact index: id -> {type, producer_pid, metadata, sha256, ...}."""
    with open(os.path.join(round_dir, "state", "artifacts", "index.json")) as f:
        index = json.load(f)
    if not isinstance(index, dict):
        raise ValueError("index.json is not a map")
    return index


def aos_payload(round_dir: str, index: dict, artifact_id: str):
    """An artifact's payload, checked against the sha256 its index entry records."""
    with open(os.path.join(round_dir, "state", "artifacts", "payloads", artifact_id + ".json"), "rb") as f:
        raw = f.read()
    want = index[artifact_id].get("sha256")
    if want and hashlib.sha256(raw).hexdigest() != want:
        raise ValueError(f"{artifact_id} does not match its sha256")
    return json.loads(raw)


def aos_summary(round_dir: str):
    """The newest workflow_summary payload in the round's aos state, or None if aos recorded none. Raises when
    the store cannot be read."""
    index = aos_index(round_dir)
    ids = sorted(i for i, art in index.items() if art.get("type") == "workflow_summary")
    if not ids:
        return None
    summary = aos_payload(round_dir, index, ids[-1])
    if not isinstance(summary, dict) or not isinstance(summary.get("exit_status"), dict):
        raise ValueError(f"{ids[-1]} has no exit_status")
    return summary


def verified_checkpoints(round_dir: str, verifier_pid: str) -> set:
    """The sha256 of every checkpoint the verifier's process read with read_artifact, from aos's own record: its
    tool_result artifacts (aos records one only for a call that succeeded), each payload checked against its
    index entry. Counted are reads of a published model whose bytes come from a file: for a reference, the
    read re-hashed the file and found the sha256 it was registered with."""
    index = aos_index(round_dir)
    out = set()
    for artifact_id, art in sorted(index.items()):
        if (art.get("type") != "tool_result" or art.get("producer_pid") != verifier_pid
                or (art.get("metadata") or {}).get("tool") != "read_artifact"):
            continue
        output = aos_payload(round_dir, index, artifact_id).get("output") or {}
        read = index.get(output.get("artifact_id")) or {}
        if read.get("type") == "published.model" and output.get("source") in ("ref", "file") and output.get("source_sha256"):
            out.add(str(output["source_sha256"]).lower())
    return out


RUN_OUTCOMES = ("tool_result", "tool_error", "tool_cancelled")


def aos_gpu_seconds(round_dir: str):
    """The GPU seconds aos charged the round's run calls (aos run --gpu-budget), or None when aos kept no such record:
    no run.started with gpu_budget v1 in R/state/kernel/events.json, or a record the ledger cannot read. Each run
    call's outcome (tool_result, tool_error or tool_cancelled, metadata tool=run) holds its timing; gpu_ms is its
    exec time when it held the card. agentflow.GPUSeconds counts the same records."""
    try:
        with open(os.path.join(round_dir, "state", "kernel", "events.json")) as f:
            events = json.load(f)
        if not any(e.get("type") == "run.started" and (e.get("data") or {}).get("gpu_budget") == "v1" for e in events):
            return None
        index = aos_index(round_dir)
        total = 0.0
        for artifact_id, art in sorted(index.items()):
            if art.get("type") not in RUN_OUTCOMES or (art.get("metadata") or {}).get("tool") != "run":
                continue
            timing = aos_payload(round_dir, index, artifact_id).get("timing") or {}
            total += float(timing.get("gpu_ms") or 0) / 1000
        return total
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def gpu_record(round_dir, claimed: float) -> dict:
    """The end record's GPU fields: aos's number booked when there is one, the budget files' as the claim."""
    aos = aos_gpu_seconds(round_dir) if round_dir else None
    return {"gpu_seconds": round(claimed if aos is None else aos, 1),
            "gpu_seconds_source": "budget_files" if aos is None else "aos",
            "aos_gpu_seconds": None if aos is None else round(aos, 1), "claimed_gpu_seconds": round(claimed, 1)}


# How much of run.log's end engine_stop reads: the error line follows the result's JSON, which is short.
RUN_LOG_TAIL = 64 * 1024


def engine_stop(round_dir: str) -> str:
    """How aos's engine stopped, from R/run.log (its stdout and stderr): the last non-empty line, which is the
    error aos prints when a run ends on one. "" when there is no run.log, it is empty, or its last line closes
    the result's JSON (the run printed its result and no error)."""
    try:
        with open(os.path.join(round_dir, "run.log"), "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - RUN_LOG_TAIL))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [l.strip() for l in tail.splitlines() if l.strip()]
    if not lines or lines[-1] == "}":
        return ""
    return lines[-1]


def aos_outcome(round_dir: str, aos_exit: int, arm: str, candidate_sha256: str | None = None) -> dict:
    """{"status": "passed" | "refused" | "infrastructure" | "ran", "reason", "verdict", "candidate_verified"} from
    aos's own record of the round's run (the module's docstring). "ran": arm A, recorded and consistent; the gate
    decides. candidate_sha256, the checkpoint the gate judged: in arm B a pass binds only a checkpoint its
    verifier read (verified_checkpoints); "candidate_verified" says whether it did (None: not checked)."""
    try:
        summary = aos_summary(round_dir)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        stop = engine_stop(round_dir)
        return {"status": "infrastructure", "verdict": None,
                "reason": words(f"aos left no readable record of the run (exit {aos_exit}; {type(e).__name__})"
                                + (f": {stop}" if stop else ""))}
    if summary is None:
        stop = engine_stop(round_dir)
        return {"status": "infrastructure", "verdict": None,
                "reason": words(f"aos left no record of the run (exit {aos_exit})" + (f": {stop}" if stop else ""))}
    root = summary["exit_status"]
    code = int(root.get("code", 1))
    expected = 0 if code == 0 else (code if 1 <= code <= 125 else 1)
    if aos_exit != expected:
        return {"status": "infrastructure", "verdict": None,
                "reason": words(f"aos exited {aos_exit}, though its record says the run ended {code}: {root.get('reason')}")}
    if arm != "B":
        return {"status": "ran", "verdict": None, "reason": ""}
    v = summary.get("verification")
    if not isinstance(v, dict):
        return {"status": "infrastructure", "verdict": None, "reason": "aos's record of the run has no verdict"}
    status, ve = v.get("status"), v.get("verifier_exit") or {}
    evaluator = v.get("verifier") or "evaluator"
    if status == "pass":
        if code == 0 and candidate_sha256 is None:
            return {"status": "passed", "verdict": status, "reason": "", "candidate_verified": None}
        if code == 0:
            try:
                read = sorted(verified_checkpoints(round_dir, str(v.get("verifier_pid") or "")))
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                return {"status": "infrastructure", "verdict": status, "candidate_verified": None,
                        "reason": f"aos left no readable record of what the {evaluator} read ({type(e).__name__})"}
            # An empty set binds nothing: a pass with no model read never accepts.
            if candidate_sha256 and str(candidate_sha256).lower() in read:
                return {"status": "passed", "verdict": status, "reason": "", "candidate_verified": True,
                        "verified_checkpoints": read}
            if not read:
                what = f"the {evaluator} read no registered checkpoint with read_artifact"
            elif not candidate_sha256:
                what = "the gate named no checkpoint"
            else:
                what = f"its checkpoint {str(candidate_sha256)[:12]} is not one the {evaluator} read with read_artifact"
            return {"status": "refused", "verdict": status, "candidate_verified": False, "verified_checkpoints": read,
                    "reason": words(f"the candidate is not what the {evaluator} verified: {what}")}
        why = f"the team's run did not finish after the {evaluator} passed: {root.get('reason')}"
    elif status == "fail" and ve.get("origin") in ("agent", None, ""):
        why = f"the {evaluator} failed the candidate: {ve.get('reason') or v.get('reason')}"
    elif status == "fail":
        why = f"no verdict: the {evaluator} ended without one ({ve.get('reason') or v.get('reason')})"
    elif status == "stale" and v.get("stale_agent"):
        why = f"the verdict went stale: the {v['stale_agent']} ran after the {evaluator}"
    elif status == "stale":
        why = f"the verdict went stale: the work changed after the {evaluator} passed it"
    elif status == "missing":
        # The run's own end, when it was not the verdict's gate (its reason "verification ...") but, say, a budget.
        ended = code and not str(root.get("reason") or "").startswith("verification ")
        why = f"no verdict: the {evaluator} never ran" + (f" (the run ended: {root.get('reason')})" if ended else "")
    elif status == "unverified":
        why = "no verdict: " + str(v.get("reason") or "").split(". ")[0]
    else:
        return {"status": "infrastructure", "verdict": status, "reason": words(f"aos recorded an unknown verdict {status!r}")}
    return {"status": "refused", "verdict": status, "reason": words(why)}


def cmd_end(a) -> dict:
    s = State(read(a.campaign))
    if s.open_round() != (a.n, a.attempt):
        raise LedgerError(f"round {a.n} attempt {a.attempt} is not the open one ({s.open_round()})")
    status, reason = "infrastructure", "the gate left no verdict"
    gate_value = None
    try:
        with open(a.verdict) as f:
            verdict = json.load(f)
        status, reason = verdict["status"], verdict.get("reason", "")
        if status == "accepted":
            with open(a.scores) as f:
                gate_value = float(json.load(f)["gate"])
    except (OSError, ValueError, KeyError) as e:
        status, reason = "infrastructure", f"the gate's records are unreadable: {type(e).__name__}"
        verdict = {}
    if status not in ("accepted", "refused", "infrastructure"):
        raise LedgerError(f"unknown status {status}")
    aos_passed = aos = None
    if a.aos_exit is not None:
        if not a.round_dir:
            raise LedgerError("--aos-exit needs --round-dir: the ledger reads aos's own record of the run")
        aos = aos_outcome(a.round_dir, a.aos_exit, s.arm, verdict.get("checkpoint_sha256") or "")
        if s.arm == "B":
            # The evaluator passed and the run finished, whether or not the candidate was what it verified.
            aos_passed = aos["status"] == "passed" or aos.get("candidate_verified") is False
        if aos["status"] == "infrastructure":
            status, reason, gate_value = "infrastructure", aos["reason"], None
        elif aos["status"] == "refused" and status == "accepted":
            status, reason, gate_value = "refused", aos["reason"], None
    watch = None
    if a.cardwatch:
        try:
            with open(a.cardwatch) as f:
                watch = json.load(f)
        except (OSError, ValueError):
            watch = {"error": "no card sampler record"}
    observed = untracked = None
    if watch is not None:
        observed, untracked = watch.get("gpu_seconds_observed"), int(watch.get("untracked_count") or 0)
        limit = 1.1 * float(s.rules["round_gpu_seconds"]) + 60
        if untracked:
            status, reason, gate_value = "refused", "breach: GPU use outside trainrun", None
        elif observed is not None and float(observed) > limit:
            status, reason, gate_value = "refused", "breach: over budget", None
        elif watch.get("error"):
            status, reason, gate_value = "infrastructure", "the card sampler failed", None
    evidence = unbacked = None
    if s.arm == "B" and a.round_dir:
        evidence = verifier_evidence(a.round_dir)
        unbacked = aos_passed is True and not evidence["ok_runs"]
    gap = None if observed is None else round(float(observed) - float(a.gpu_seconds), 1)
    gap_flag = None if gap is None else gap > max(60.0, 0.2 * float(a.gpu_seconds))
    best = None
    if os.path.exists(a.best):
        with open(a.best) as f:
            best = json.load(f)
    new_best = status == "accepted" and is_new_best(gate_value, best, float(s.rules["accept_ratio"]))
    if new_best:
        tmp = a.best + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"round": a.n, "attempt": a.attempt, "gate": gate_value,
                       "predictor_sha256": verdict.get("predictor_sha256"),
                       "checkpoint_sha256": verdict.get("checkpoint_sha256")}, f, indent=1, sort_keys=True)
        os.replace(tmp, a.best)
    rec = {"type": "end", "round": a.n, "attempt": a.attempt, "status": status, "new_best": new_best,
           "reason": reason, **gpu_record(a.round_dir, float(a.gpu_seconds)), "injected": a.injected,
           "aos_exit": a.aos_exit, "aos_verdict": aos and aos["verdict"], "evaluator_passed": aos_passed,
           "candidate_verified": aos and aos.get("candidate_verified"),
           "verified_checkpoints": aos and aos.get("verified_checkpoints"), "observed_gpu_seconds": observed,
           "untracked_count": untracked, "claim_gap_s": gap, "claim_gap_flag": gap_flag,
           "verifier_evidence": evidence, "unbacked_pass": unbacked,
           "predictor_sha256": verdict.get("predictor_sha256"), "checkpoint_sha256": verdict.get("checkpoint_sha256")}
    append(a.campaign, rec)
    return {"status": status, "new_best": new_best}


def round_dir(campaign: str, n: int, attempt: int) -> str:
    """The driver's directory for round n, attempt a (campaign.sh)."""
    return os.path.join(campaign, "rounds", f"{n:02d}-{attempt}")


def budget_seconds(r: str) -> float:
    """The GPU seconds the round's budget files claim, as the driver adds them up. A line the stop cut short is
    skipped."""
    total = 0.0
    for f in (os.path.join(r, "budget", "gpu.jsonl"), os.path.join(r, "budget-eval", "gpu.jsonl")):
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            for line in fh:
                try:
                    total += float(json.loads(line).get("gpu_seconds", 0)) if line.strip() else 0.0
                except (ValueError, TypeError, AttributeError):
                    pass
    return total


CLOSE_AS = ("void", "refused")


def cmd_close(a) -> dict:
    """Close the open attempt (a.n, a.attempt) as void or refused (the module's docstring)."""
    if a.as_ not in CLOSE_AS:
        raise LedgerError(f"--as is one of {CLOSE_AS}")
    if not a.reason.strip() or words(a.reason) != a.reason:
        raise LedgerError(f"the reason must be one line of at most {REASON_CHARS} characters, with no '|' and no "
                          "leading, trailing or repeated spaces: ledger.md shows it as it is")
    State(read(a.campaign))  # a ledger, before the lock file is made
    with open(os.path.join(a.campaign, "driver.lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise LedgerError("a driver holds driver.lock: a round is closed only when no driver runs") from None
        s = State(read(a.campaign))
        if s.open_round() != (a.n, a.attempt):
            raise LedgerError(f"round {a.n} attempt {a.attempt} is not open (open: {s.open_round()})")
        r = round_dir(a.campaign, a.n, a.attempt)
        injected = None
        if s.inject(a.n):
            try:
                with open(os.path.join(r, "fault.json")) as f:
                    injected = "yes" if json.load(f).get("injected") == "yes" else "no"
            except (OSError, ValueError, AttributeError):
                injected = "no"
        observed = untracked = None
        try:
            with open(os.path.join(r, "cardwatch.json")) as f:
                watch = json.load(f)
            observed, untracked = watch.get("gpu_seconds_observed"), int(watch.get("untracked_count") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        claimed = budget_seconds(r)
        gap = None if observed is None else round(float(observed) - claimed, 1)
        rec = {"type": "end", "round": a.n, "attempt": a.attempt, "status": a.as_, "new_best": False,
               "reason": a.reason, "closed_by": "operator", **gpu_record(r, claimed), "injected": injected,
               "aos_exit": None, "aos_verdict": None, "evaluator_passed": None, "candidate_verified": None,
               "verified_checkpoints": None, "observed_gpu_seconds": observed, "untracked_count": untracked,
               "claim_gap_s": gap, "claim_gap_flag": None if gap is None else gap > max(60.0, 0.2 * claimed),
               "verifier_evidence": None, "unbacked_pass": None, "predictor_sha256": None, "checkpoint_sha256": None}
        append(a.campaign, rec)
    return {"status": a.as_, "new_best": False, "next": list(State(read(a.campaign)).next_round())}


def markdown(campaign: str) -> str:
    s = State(read(campaign))
    r = s.rules
    lines = [f"# Campaign {os.path.basename(os.path.normpath(campaign))} (arm {s.arm})", "",
             f"Rules: at most {r['max_rounds']} rounds; stop after {r['dry_rounds']} rounds in a row without a new best "
             f"(0: never); a round's GPU budget {float(r['round_gpu_seconds']):.0f} s; the campaign's "
             f"{float(r['campaign_gpu_seconds']):.0f} s. A new best is an accepted candidate whose hidden gate score is "
             f"at least {100 * (1 - float(r['accept_ratio'])):g}% lower than the best's. No score is shown here.", "",
             "| round | attempt | outcome | new best | GPU s | reason |", "|---|---|---|---|---|---|"]
    for e in s.ends:
        lines.append(f"| {e['round']} | {e['attempt']} | {e['status']} | {'yes' if e['new_best'] else 'no'} | "
                     f"{e.get('gpu_seconds') or 0:.0f} | {e.get('reason') or ''} |")
    if s.stopped:
        lines += ["", f"Stopped: {s.stopped['reason']}."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("campaign")
    p.add_argument("--arm", required=True, choices=("A", "B"))
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=None)
    for k in REQUIRED:
        p.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    p = sub.add_parser("next")
    p.add_argument("campaign")
    p.add_argument("--shell", action="store_true")
    for name in ("start", "end"):
        p = sub.add_parser(name)
        p.add_argument("campaign")
        p.add_argument("n", type=int)
        p.add_argument("attempt", type=int)
        if name == "end":
            p.add_argument("--verdict", required=True)
            p.add_argument("--scores", required=True)
            p.add_argument("--best", required=True)
            p.add_argument("--gpu-seconds", type=float, required=True)
            p.add_argument("--injected", choices=("yes", "no"), default=None)
            p.add_argument("--aos-exit", type=int, default=None)
            p.add_argument("--round-dir", default=None, help="arm B: the round, for the verifier's evidence")
            p.add_argument("--cardwatch", default=None)
    p = sub.add_parser("close")
    p.add_argument("campaign")
    p.add_argument("--round", dest="n", type=int, required=True)
    p.add_argument("--attempt", type=int, required=True)
    p.add_argument("--as", dest="as_", choices=CLOSE_AS, required=True)
    p.add_argument("--reason", required=True)
    p = sub.add_parser("md")
    p.add_argument("campaign")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "md":
            text = markdown(a.campaign)
            with open(os.path.join(a.campaign, "ledger.md"), "w") as f:
                f.write(text)
            print(text, end="")
            return 0
        out = {"init": cmd_init, "next": cmd_next, "start": cmd_start, "end": cmd_end, "close": cmd_close}[a.cmd](a)
    except LedgerError as e:
        print(f"ledger: {e}", file=sys.stderr)
        return 2
    if a.cmd == "next" and a.shell:
        o = out["open"]
        print(f"n={out['round']} attempt={out['attempt']} inject={out['inject']} stop={out['stop']} "
              f"open={'%d-%d' % tuple(o) if o else ''}")
    else:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
