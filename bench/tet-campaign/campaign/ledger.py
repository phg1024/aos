"""The campaign ledger: append-only, written before and after each round, and everything derived from it.

    python3 -I ledger.py init CAMPAIGN_DIR --reference-fit-seconds S --round-limit-seconds L
    python3 -I ledger.py open CAMPAIGN_DIR          # prints "round=N attempt=A" of a round left open, if any
    python3 -I ledger.py next CAMPAIGN_DIR [--shell]  # resumes, then prints the next round, or the stop
    python3 -I ledger.py start CAMPAIGN_DIR ROUND ATTEMPT --from WHERE --candidate-sha256 H
    python3 -I ledger.py end CAMPAIGN_DIR OUTCOME.json
    python3 -I ledger.py note CAMPAIGN_DIR TEXT
    python3 -I ledger.py markdown CAMPAIGN_DIR OUT.md

CAMPAIGN_DIR/ledger.jsonl holds one JSON record per line:

    campaign     once, first: the name, the rules' parameters, the reference's freeze-time fit
    round_start  round, attempt, its directory, what it was seeded from, the seed's tree hash
    round_end    the outcome (outcome.py): accepted, refused, infrastructure or pipeline, and why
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
than plateau_improvement (5%, the plan's; never less than min_improvement); or the next round would take the counted rounds past
round_time_cap_seconds, estimating it by the longest counted round so far (the
round's outer limit before there is one). The best candidate starts as the
reference, at its freeze-time gate fit on lego; an accepted candidate becomes
the best when its gate fit on lego is faster by at least min_improvement, the
freeze's noise floor (freeze.json reference.min_improvement, passed to init).

ledger.md, which the agents read, gives per round the hypothesis, the outcome,
the gate check that refused it, quality as pass or fail, and the trusted
speedups; never a test-image number, and never the verifier's own words.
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


def init(campaign: Path, name: str, reference_fit_seconds: float, round_limit_seconds: int, **overrides) -> dict:
    Path(campaign).mkdir(parents=True, exist_ok=True)
    rules = {**DEFAULTS, **overrides, "round_limit_seconds": round_limit_seconds,
             "reference_fit_lego_seconds": reference_fit_seconds}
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
        self.best = {"from": "reference", "candidate_sha256": None,
                     "fit_lego_seconds": self.rules["reference_fit_lego_seconds"], "round": 0}
        for end in self.ends:
            if end["outcome"] == "accepted" and end.get("new_best"):
                self.best = {"from": end["dir"], "candidate_sha256": end["candidate_sha256"],
                             "fit_lego_seconds": end["fit_lego_seconds"], "round": end["round"]}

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
            best = self.best["fit_lego_seconds"]
            fit = outcome.get("fit_lego_seconds")
            if fit is None:
                raise ValueError("an accepted round needs fit_lego_seconds")
            outcome["improvement"] = (best - fit) / best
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
        "Quality is pass or fail at the gate's fits; speedups are against the reference renderer, from the",
        "trusted benchmark (short fits, an indicator) and from the gate's full fit on lego (what ranks candidates).",
        "",
        f"Best so far: {'the reference' if state.best['round'] == 0 else 'round ' + str(state.best['round'])}"
        + (f", gate fit on lego {state.best['fit_lego_seconds']:.1f} s" if state.best["round"] else "") + ".",
        "",
        "| round | outcome | refused by | quality lego / ficus | bench fit speedup | bench render speedup "
        "| gate fit speedup | hypothesis |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    ref = state.rules["reference_fit_lego_seconds"]

    def cell(v):
        return "" if v is None else str(v).replace("|", "/").replace("\n", " ")

    def pf(v):
        return {True: "pass", False: "fail"}.get(v, "")

    def x(v):
        return "" if v is None else f"{v:.2f}x"

    for e in state.ends:
        bench = e.get("bench") or {}
        quality = e.get("quality") or {}
        fit = e.get("fit_lego_seconds")
        outcome = e["outcome"] + (" (new best)" if e.get("new_best") else "")
        if e["outcome"] == "infrastructure":
            outcome += f": {e['cause']}; rerun"
        lines.append("| " + " | ".join([
            f"{e['round']}" + (f" (attempt {e['attempt']})" if e["attempt"] > 1 else ""),
            cell(outcome), cell(e.get("refused_by")),
            f"{pf(quality.get('lego'))} / {pf(quality.get('ficus'))}" if quality else "",
            x(bench.get("speedup_fit")), x(bench.get("speedup_render")),
            x(ref / fit) if fit else "", cell(e.get("hypothesis")),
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
            rules = init(campaign, campaign.name, float(opt("--reference-fit-seconds")),
                         int(opt("--round-limit-seconds")), **extra)
            print(json.dumps(rules, sort_keys=True))
        elif command == "next":
            state = resume(campaign)
            reason = state.stop_reason()
            if reason is not None:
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
