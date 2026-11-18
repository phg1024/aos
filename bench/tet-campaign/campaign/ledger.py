"""The campaign ledger: append-only, written before and after each round, and everything derived from it.

    python3 -I ledger.py init CAMPAIGN_DIR --round-limit-seconds L [--min-improvement F]
    python3 -I ledger.py open CAMPAIGN_DIR          # prints "round=N attempt=A" of a round left open, if any
    python3 -I ledger.py next CAMPAIGN_DIR [--shell]  # resumes, then prints the next round, or the stop
    python3 -I ledger.py start CAMPAIGN_DIR ROUND ATTEMPT --from WHERE --candidate-sha256 H
    python3 -I ledger.py end CAMPAIGN_DIR OUTCOME.json
    python3 -I ledger.py regate CAMPAIGN_DIR REGATE.json
    python3 -I ledger.py note CAMPAIGN_DIR TEXT
    python3 -I ledger.py markdown CAMPAIGN_DIR OUT.md

CAMPAIGN_DIR/ledger.jsonl holds one JSON record per line:

    campaign     once, first: the name, the rules' parameters, the reference's freeze-time fit
    round_start  round, attempt, its directory, what it was seeded from, the seed's tree hash
    round_end    the outcome (outcome.py): accepted, refused, infrastructure or pipeline, and why
    regate       the best candidate's gate checks run again (regate.py): passed, failed or infrastructure
    note         something the driver saw that is not a round (a skipped start)
    stop         why the campaign ended

A round counts when it ends accepted or refused. An infrastructure round
counts toward no rule and is rerun with the next attempt number, at most
max_infrastructure times in a campaign. Resuming (next) closes a round that
started and never ended as infrastructure ("unfinished"). The stop rules,
checked before each round: a pipeline failure; the same candidate's round
ending infrastructure twice in a row; more infrastructure rounds than
may be rerun; max_rounds counted; dry_rounds counted in a row with nothing
accepted; plateau_rounds accepted in a row, each improving the best by less
than plateau_improvement (5%, the plan's; never less than min_improvement);
or the next round would take the counted rounds past
round_time_cap_seconds, estimating it by the longest counted round so far (the
round's outer limit before there is one). The best candidate starts as the
reference, at a speedup of 1; an accepted candidate becomes the best when its
gate speedup (the speed check's geometric mean over the scenes, decision 12) beats the
best's by at least min_improvement, the freeze's noise floor (freeze.json
reference.min_improvement, passed to init).

A defective best is dethroned. A round refused by its verifier (refused_by
"verdict fail") may have found a defect it inherited from the best it started
from, and can only refuse itself (tet-4: rounds 8 and 9 each found round 7's
slot drain, and round 7, then round 10 built on it, stayed best). So after
such a round, before anything else, the best is re-gated (next prints
regate=...): its renderqual run again on fresh poses, with the repeat check.
The verifier's word only calls for this; the gate decides it. A best whose
re-gate fails is dethroned, and the best falls back to the new best before it,
which is re-gated in turn, down to the reference if need be; a re-gate that
passes, or meets infrastructure, leaves the best standing. The fallback is
always an earlier new best, never an accepted round that was not one: that
round started from a best now dethroned, or from one before it.

ledger.md, which the agents read, gives per round the hypothesis, the outcome,
the gate check that refused it, the worst PSNR per scene against the reference's
render, and the trusted speedups, per scene and their geometric mean; never the
verifier's own words.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULTS = {
    "max_rounds": 10,
    "max_infrastructure": 3,
    "dry_rounds": 3,
    "plateau_rounds": 2,
    # The noise floor: the least improvement that makes a new best. A campaign takes the freeze's
    # (freeze.json reference.min_improvement, max(2%, 3 CVs)); this default is for tests.
    "min_improvement": 0.05,
    # The plan's plateau: progress worth continuing for, a separate question from the noise floor.
    "plateau_improvement": 0.05,
    "round_time_cap_seconds": 14 * 3600,
}
COUNTED = ("accepted", "refused")
OUTCOMES = (*COUNTED, "infrastructure", "pipeline")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def path(campaign: Path) -> Path:
    return Path(campaign) / "ledger.jsonl"


def read(campaign: Path) -> list:
    """Every record. A last line cut short by a crash is dropped; anything else unreadable is an error."""
    lines = path(campaign).read_text().split("\n")
    records = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path(campaign)}: line {i + 1} is not JSON")
    if not records or records[0].get("type") != "campaign":
        raise ValueError(f"{path(campaign)}: the first record is not the campaign's")
    return records


def append(campaign: Path, record: dict) -> dict:
    record = {"utc": utc(), **record}
    p = path(campaign)
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        # A record a crash cut short was never written; it goes to ledger.cut, for the record, and
        # out of the ledger, where it would sit between two whole lines.
        whole = data.rfind(b"\n") + 1
        with open(Path(campaign) / "ledger.cut", "ab") as f:
            f.write(data[whole:] + b"\n")
        os.truncate(p, whole)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, (json.dumps(record, sort_keys=True) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    return record


def init(campaign: Path, name: str, round_limit_seconds: int, **overrides) -> dict:
    Path(campaign).mkdir(parents=True, exist_ok=True)
    rules = {**DEFAULTS, **overrides, "round_limit_seconds": round_limit_seconds}
    with open(path(campaign), "x") as f:
        f.write(json.dumps({"type": "campaign", "campaign": name, "utc": utc(), "rules": rules}, sort_keys=True) + "\n")
    return rules


class State:
    """What the records say: rounds, the best candidate, and whether and why to stop."""

    def __init__(self, records: list):
        self.records = records
        self.rules = records[0]["rules"]
        self.starts = [r for r in records if r["type"] == "round_start"]
        self.ends = [r for r in records if r["type"] == "round_end"]
        self.stopped = next((r for r in records if r["type"] == "stop"), None)
        self.counted = [r for r in self.ends if r["outcome"] in COUNTED]
        self.infrastructure = [r for r in self.ends if r["outcome"] == "infrastructure"]
        self.pipeline = [r for r in self.ends if r["outcome"] == "pipeline"]
        self.regates = [r for r in records if r["type"] == "regate"]
        self.dethroned = {r["round"]: r for r in self.regates if r["outcome"] == "failed"}
        self.best = {"from": "reference", "candidate_sha256": None, "speedup": 1.0, "round": 0}
        for end in self.ends:
            if end["outcome"] == "accepted" and end.get("new_best") and end["round"] not in self.dethroned:
                self.best = {"from": end["dir"], "candidate_sha256": end["candidate_sha256"],
                             "speedup": end["speedup"], "round": end["round"]}

    def regate_due(self):
        """{"round", "after", "dir", "candidate_sha256"}: the best, to be re-gated after the last round its
        verifier refused, if that round came after the best and the best has not been re-gated after it."""
        trigger = next((e for e in reversed(self.counted) if e.get("refused_by") == "verdict fail"), None)
        if trigger is None or self.best["round"] == 0 or trigger["round"] <= self.best["round"]:
            return None
        if any(r["round"] == self.best["round"] and r["after"] == trigger["round"] for r in self.regates):
            return None
        return {"round": self.best["round"], "after": trigger["round"], "dir": self.best["from"],
                "candidate_sha256": self.best["candidate_sha256"]}

    def open_start(self):
        """The round that started and has not ended, if any."""
        ended = {(e["round"], e["attempt"]) for e in self.ends}
        return next((s for s in reversed(self.starts) if (s["round"], s["attempt"]) not in ended), None)

    def next_round(self) -> tuple:
        n = len(self.counted) + 1
        attempt = 1 + sum(1 for s in self.starts if s["round"] == n)
        return n, attempt

    def judge_new(self, outcome: dict) -> dict:
        """Fills new_best and improvement for an outcome about to be recorded."""
        outcome = dict(outcome)
        outcome["new_best"] = False
        outcome["improvement"] = None
        if outcome["outcome"] == "accepted":
            speedup = outcome.get("speedup")
            if speedup is None:
                raise ValueError("an accepted round needs its bench speedup")
            outcome["improvement"] = speedup / self.best["speedup"] - 1
            # Faster by at least the noise floor (min_improvement, from the freeze), not by any amount: the
            # reference against itself is otherwise a new best half the time.
            outcome["new_best"] = outcome["improvement"] >= self.rules["min_improvement"]
        return outcome

    def stop_reason(self):
        r = self.rules
        if self.stopped:
            return self.stopped["reason"]
        if self.pipeline:
            last = self.pipeline[-1]
            return f"pipeline failure in {last['dir']}: {last['cause']}"
        last = self.ends[-2:]
        if len(last) == 2 and all(e["outcome"] == "infrastructure" for e in last) and \
                last[0].get("candidate_sha256") and last[0].get("candidate_sha256") == last[1].get("candidate_sha256"):
            return (f"the same candidate ({last[1]['candidate_sha256'][:12]}) hit infrastructure twice in a row: "
                    f"{last[1].get('cause')}")
        if len(self.infrastructure) > r["max_infrastructure"]:
            return f"{len(self.infrastructure)} infrastructure rounds; at most {r['max_infrastructure']} may be rerun"
        if len(self.counted) >= r["max_rounds"]:
            return f"{r['max_rounds']} rounds counted"
        tail = self.counted[-r["dry_rounds"]:]
        if len(tail) == r["dry_rounds"] and all(e["outcome"] != "accepted" for e in tail):
            return f"{r['dry_rounds']} rounds in a row with nothing accepted"
        # Never below the noise floor: a round that is not a new best is not progress either.
        plateau = max(r.get("plateau_improvement", DEFAULTS["plateau_improvement"]), r["min_improvement"])
        tail = self.counted[-r["plateau_rounds"]:]
        if len(tail) == r["plateau_rounds"] and all(
                e["outcome"] == "accepted" and e["improvement"] < plateau for e in tail):
            return (f"{r['plateau_rounds']} accepted rounds in a row each improved the best by less than "
                    f"{plateau:.0%}")
        used = sum(e["seconds"] for e in self.counted)
        estimate = max((e["seconds"] for e in self.counted), default=r["round_limit_seconds"])
        if used + estimate > r["round_time_cap_seconds"]:
            return (f"the next round, estimated at {estimate:.0f} s, would take the counted rounds' "
                    f"{used:.0f} s past {r['round_time_cap_seconds']} s")
        return None


def resume(campaign: Path) -> State:
    """Closes a round left open by a dead job as infrastructure, and returns the state."""
    state = State(read(campaign))
    start = state.open_start()
    if start is not None:
        append(campaign, {"type": "round_end", "round": start["round"], "attempt": start["attempt"],
                          "dir": start["dir"], "outcome": "infrastructure", "seconds": None,
                          "cause": "unfinished: the job ended during the round", "new_best": False,
                          "improvement": None})
        state = State(read(campaign))
    return state


def round_dir_name(n: int, attempt: int) -> str:
    return f"rounds/{n:02d}-{attempt}"


def markdown(state: State) -> str:
    lines = [
        "# Campaign ledger",
        "",
        "Kept by the campaign's driver; agents read it and cannot change it. One row per round, in order.",
        "Quality is the gate's worst PSNR per scene against the reference's render (the bar: mean 40 dB, worst",
        "35 dB a scene); speedups are the gate's frame times against the reference's, per scene and their",
        "geometric mean, which ranks candidates (the benchmarker's record measures lego alone).",
        "",
        f"Best so far: {'the reference' if state.best['round'] == 0 else 'round ' + str(state.best['round'])}"
        + (f", {state.best['speedup']:.2f}x" if state.best["round"] else "") + ".",
        "",
        "| round | outcome | refused by | worst PSNR per scene | speedup per scene | speedup (geometric mean) "
        "| hypothesis |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    def cell(v):
        return "" if v is None else str(v).replace("|", "/").replace("\n", " ")

    def x(v):
        return "" if v is None else f"{v:.2f}x"

    def scenes(values: dict, fmt) -> str:
        return ", ".join(f"{k} {fmt(v)}" for k, v in values.items() if v is not None)

    for e in state.ends:
        speed = e.get("speed") or {}
        quality = e.get("quality") or {}
        outcome = e["outcome"] + (" (new best)" if e.get("new_best") else "")
        if e["outcome"] == "infrastructure":
            outcome += f": {e['cause']}; rerun"
        for r in state.regates:
            if r["round"] == e["round"]:
                outcome += (f"; re-gated after round {r['after']}: {r['outcome']}"
                            + (f" ({r['reason']})" if r["outcome"] != "passed" and r.get("reason") else "")
                            + ("; dethroned" if r["outcome"] == "failed" else ""))
        lines.append("| " + " | ".join([
            f"{e['round']}" + (f" (attempt {e['attempt']})" if e["attempt"] > 1 else ""),
            cell(outcome), cell(e.get("refused_by")),
            scenes({k: (q or {}).get("psnr_worst") for k, q in quality.items()}, lambda v: f"{v:.1f} dB"),
            scenes({k: (b or {}).get("speedup") for k, b in (speed.get("scenes") or {}).items()}, x),
            x(e.get("speedup")), cell(e.get("hypothesis")),
        ]) + " |")
    if state.stopped:
        lines += ["", f"Stopped: {state.stopped['reason']}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    command, campaign = argv[0], Path(argv[1])
    rest = argv[2:]

    def opt(name):
        i = rest.index(name)
        return rest[i + 1]

    try:
        if command == "init":
            extra = {"min_improvement": float(opt("--min-improvement"))} if "--min-improvement" in rest else {}
            rules = init(campaign, campaign.name, int(opt("--round-limit-seconds")), **extra)
            print(json.dumps(rules, sort_keys=True))
        elif command == "next":
            state = resume(campaign)
            reason = state.stop_reason()
            due = state.regate_due() if not state.pipeline and not state.stopped else None
            if due is not None:
                # Before the stop, too: a campaign's best is settled before it ends.
                due = {"regate": due["round"], "after": due["after"], "dir": due["dir"],
                       "candidate_sha256": due["candidate_sha256"]}
                print("\n".join(f"{k}={v}" for k, v in due.items()) if "--shell" in rest
                      else json.dumps(due, sort_keys=True))
            elif reason is not None:
                if not state.stopped:
                    append(campaign, {"type": "stop", "reason": reason})
                print("stop=1" if "--shell" in rest else json.dumps({"stop": reason}))
                if "--shell" in rest:
                    print(f"stop: {reason}", file=sys.stderr)
            else:
                n, attempt = state.next_round()
                nxt = {"round": n, "attempt": attempt, "dir": round_dir_name(n, attempt),
                       "best_from": state.best["from"], "best_sha256": state.best["candidate_sha256"] or "none"}
                # The driver reads these as key=value lines; every value is a plain word.
                print("\n".join(f"{k}={v}" for k, v in nxt.items()) if "--shell" in rest
                      else json.dumps(nxt, sort_keys=True))
        elif command == "open":
            start = State(read(campaign)).open_start()
            if start is not None:
                print(f"round={int(start['round'])}\nattempt={int(start['attempt'])}")
        elif command == "start":
            n, attempt = int(rest[0]), int(rest[1])
            state = State(read(campaign))
            if state.open_start() is not None or (n, attempt) != state.next_round():
                print(f"ledger: round {n} attempt {attempt} is not the next one", file=sys.stderr)
                return 1
            append(campaign, {"type": "round_start", "round": n, "attempt": attempt,
                              "dir": round_dir_name(n, attempt), "from": opt("--from"),
                              "candidate_sha256": opt("--candidate-sha256")})
        elif command == "end":
            outcome = json.loads(Path(rest[0]).read_text())
            state = State(read(campaign))
            start = state.open_start()
            if start is None or (start["round"], start["attempt"]) != (outcome["round"], outcome["attempt"]):
                print("ledger: that round is not the open one", file=sys.stderr)
                return 1
            if outcome["outcome"] not in OUTCOMES:
                print(f"ledger: unknown outcome {outcome['outcome']!r}", file=sys.stderr)
                return 1
            record = append(campaign, {**state.judge_new(outcome), "type": "round_end", "dir": start["dir"]})
            print(json.dumps({k: record[k] for k in ("outcome", "cause", "new_best", "improvement")}))
        elif command == "regate":
            result = json.loads(Path(rest[0]).read_text())
            due = State(read(campaign)).regate_due()
            if due is None or (due["round"], due["after"]) != (result.get("round"), result.get("after")):
                print("ledger: that is not the re-gate due", file=sys.stderr)
                return 1
            if result.get("outcome") not in ("passed", "failed", "infrastructure"):
                print(f"ledger: unknown re-gate outcome {result.get('outcome')!r}", file=sys.stderr)
                return 1
            record = append(campaign, {**result, "type": "regate"})
            print(json.dumps({k: record.get(k) for k in ("round", "after", "outcome", "reason")}))
        elif command == "note":
            append(campaign, {"type": "note", "text": " ".join(rest)})
        elif command == "markdown":
            Path(rest[0]).write_text(markdown(State(read(campaign))))
        else:
            print(f"ledger: unknown command {command}", file=sys.stderr)
            return 2
    except (OSError, ValueError, KeyError, IndexError) as e:
        print(f"ledger: {command}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
