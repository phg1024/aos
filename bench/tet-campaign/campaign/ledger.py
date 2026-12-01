"""The campaign ledger: append-only, written before and after each round, and everything derived from it.

    python3 -I ledger.py init CAMPAIGN_DIR --round-limit-seconds L [--min-improvement F]
        [--round-time-cap-seconds C] [--start-sha256 H --start-speedup S]
    python3 -I ledger.py open CAMPAIGN_DIR          # prints "round=N attempt=A" of a round left open, if any
    python3 -I ledger.py next CAMPAIGN_DIR [--shell]  # resumes, then prints the next round, or the stop
    python3 -I ledger.py start CAMPAIGN_DIR ROUND ATTEMPT --from WHERE --candidate-sha256 H
    python3 -I ledger.py end CAMPAIGN_DIR OUTCOME.json
    python3 -I ledger.py regate CAMPAIGN_DIR REGATE.json
    python3 -I ledger.py note CAMPAIGN_DIR TEXT
    python3 -I ledger.py amend CAMPAIGN_DIR --plateau-rounds N --reason TEXT  # between jobs, never during one
    python3 -I ledger.py markdown CAMPAIGN_DIR OUT.md

CAMPAIGN_DIR/ledger.jsonl holds one JSON record per line:

    campaign     once, first: the name, the rules' parameters, and the start (Part 2: tet-2 r10, its hash and
                 its frozen speedup)
    round_start  round, attempt, its directory, what it was seeded from, the seed's tree hash
    round_end    the outcome (outcome.py): accepted, refused, infrastructure or pipeline, and why
    regate       the best candidate's gate checks run again (regate.py): passed, failed or infrastructure
    note         something the driver saw that is not a round (a skipped start)
    rules        an amendment to the rules, applied from its place on: the rules it sets and why
    stop         why the campaign ended, and by which rule

A round counts when it ends accepted or refused. An infrastructure round
counts toward no rule and is rerun with the next attempt number, at most
max_infrastructure times in a campaign. Resuming (next) closes a round that
started and never ended as infrastructure ("unfinished"). The stop rules,
checked before each round: a pipeline failure; the same candidate's round
ending infrastructure twice in a row; more infrastructure rounds than
may be rerun; max_rounds counted; dry_rounds counted in a row with nothing
accepted; plateau_rounds accepted in a row, each improving the best by less
than plateau_improvement (5%, the plan's; never less than min_improvement),
a rule off when plateau_rounds is 0, as it is for every campaign from decision 29
(the user: every formal campaign runs its ten rounds); or the next round would take the counted rounds past
round_time_cap_seconds, estimating it by the longest counted round so far (the
round's outer limit before there is one). The best candidate starts as the
campaign's start: the reference at a speedup of 1, or (Part 2) the start package
at the speedup the freeze measured (freeze.json start, passed to init), which a
new best must beat as any best; an accepted candidate becomes the best when its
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
which is re-gated in turn, down to the start if need be (the start is never
re-gated); a re-gate that passes, or meets infrastructure, leaves the best
standing. A best's re-gate judges the artifacts its round's gate prepared, kept
by their hashes ("artifacts", from its round_end), never a new prepare. The fallback is
always an earlier new best, never an accepted round that was not one: that
round started from a best now dethroned, or from one before it.

The rules are the campaign record's, and amended only by a rules record (amend), which
holds from its place in the ledger on and never rewrites a line before it: decision 29
turned the plateau off in campaigns begun with it on (p2hq-c1). A stop by a rule an
amendment then turns off no longer holds, so the campaign may go on, its rounds and
streaks counted as before; a stop by any other rule still ends it. Only AMENDABLE's
rules may be amended, and an amendment that changes nothing is not recorded.

ledger.md, which the agents read, gives per round the hypothesis, the outcome,
the gate check that refused it (renderqual's with the scene and what failed),
per scene whether it passed the gate's quality checks, lego's guard gap and
repeat worst (both against the reference's render), and the trusted speedups,
per scene and their geometric mean; never a number from the test photos, which
are held out on every scene (tet-5 r10: a number shown gets tuned against), never
a hidden scene's quality numbers, and never the verifier's own words.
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
    # Off (0): decision 29, every formal campaign runs its ten rounds. Campaigns begun before it recorded 2 and
    # were amended (amend); a positive count turns the rule back on.
    "plateau_rounds": 0,
    # The noise floor: the least improvement that makes a new best. A campaign takes the freeze's
    # (freeze.json reference.min_improvement, max(2%, 3 CVs)); this default is for tests.
    "min_improvement": 0.05,
    # The plan's plateau: progress worth continuing for, a separate question from the noise floor.
    "plateau_improvement": 0.05,
    # The counted rounds' time, all told: never under max_rounds x the round's outer limit (init), so the rule
    # below (used + the longest round > cap) cannot stop a campaign before max_rounds; None is that product.
    "round_time_cap_seconds": None,
}
COUNTED = ("accepted", "refused")
# The rules an amendment may set: those a running campaign may change without remeasuring anything.
AMENDABLE = ("plateau_rounds",)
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


def init(campaign: Path, name: str, round_limit_seconds: int, start: dict | None = None, **overrides) -> dict:
    """start: {"candidate_sha256", "speedup"} of the campaign's start package (Part 2), or None: the reference."""
    rules = {**DEFAULTS, **overrides, "round_limit_seconds": round_limit_seconds}
    least = rules["max_rounds"] * round_limit_seconds
    if rules["round_time_cap_seconds"] is None:
        rules["round_time_cap_seconds"] = least
    if rules["round_time_cap_seconds"] < least:
        raise ValueError(f"a time cap of {rules['round_time_cap_seconds']} s could stop the campaign before "
                         f"{rules['max_rounds']} rounds of {round_limit_seconds} s ({least} s)")
    Path(campaign).mkdir(parents=True, exist_ok=True)
    record = {"type": "campaign", "campaign": name, "utc": utc(), "rules": rules}
    if start is not None:
        record["start"] = start
    with open(path(campaign), "x") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return rules


class State:
    """What the records say: rounds, the best candidate, and whether and why to stop."""

    def __init__(self, records: list):
        self.records = records
        # The rules as amended, in order; a stop by a rule an amendment since turned off is lifted.
        self.rules = dict(records[0]["rules"])
        self.amendments = []
        self.stopped = None
        for r in records[1:]:
            if r["type"] == "rules":
                self.rules.update(r["set"])
                self.amendments.append(r)
                if self.stopped is not None and stop_rule(self.stopped) == "plateau" and not plateau_on(self.rules):
                    self.stopped = None
            elif r["type"] == "stop":
                self.stopped = r
        self.starts = [r for r in records if r["type"] == "round_start"]
        self.ends = [r for r in records if r["type"] == "round_end"]
        self.counted = [r for r in self.ends if r["outcome"] in COUNTED]
        self.infrastructure = [r for r in self.ends if r["outcome"] == "infrastructure"]
        self.pipeline = [r for r in self.ends if r["outcome"] == "pipeline"]
        self.regates = [r for r in records if r["type"] == "regate"]
        self.dethroned = {r["round"]: r for r in self.regates if r["outcome"] == "failed"}
        start = records[0].get("start") or {}
        self.start = {"from": "reference", "candidate_sha256": start.get("candidate_sha256"),
                      "speedup": float(start.get("speedup", 1.0)), "round": 0, "artifacts": None}
        self.best = self.start
        for end in self.ends:
            if end["outcome"] == "accepted" and end.get("new_best") and end["round"] not in self.dethroned:
                self.best = {"from": end["dir"], "candidate_sha256": end["candidate_sha256"],
                             "speedup": end["speedup"], "round": end["round"], "artifacts": end.get("artifacts")}

    def regate_due(self):
        """{"round", "after", "dir", "candidate_sha256", "artifacts"}: the best, to be re-gated after the last round
        its verifier refused, if that round came after the best and the best has not been re-gated after it."""
        trigger = next((e for e in reversed(self.counted) if e.get("refused_by") == "verdict fail"), None)
        if trigger is None or self.best["round"] == 0 or trigger["round"] <= self.best["round"]:
            return None
        if any(r["round"] == self.best["round"] and r["after"] == trigger["round"] for r in self.regates):
            return None
        return {"round": self.best["round"], "after": trigger["round"], "dir": self.best["from"],
                "candidate_sha256": self.best["candidate_sha256"], "artifacts": self.best.get("artifacts") or {}}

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
        return self.stop()[1]

    def stop(self) -> tuple:
        """(rule, reason) of the stop, (None, None) for none."""
        r = self.rules
        if self.stopped:
            return stop_rule(self.stopped), self.stopped["reason"]
        if self.pipeline:
            last = self.pipeline[-1]
            return "pipeline", f"pipeline failure in {last['dir']}: {last['cause']}"
        last = self.ends[-2:]
        if len(last) == 2 and all(e["outcome"] == "infrastructure" for e in last) and \
                last[0].get("candidate_sha256") and last[0].get("candidate_sha256") == last[1].get("candidate_sha256"):
            return "infrastructure_twice", (f"the same candidate ({last[1]['candidate_sha256'][:12]}) hit "
                                            f"infrastructure twice in a row: {last[1].get('cause')}")
        if len(self.infrastructure) > r["max_infrastructure"]:
            return "max_infrastructure", (f"{len(self.infrastructure)} infrastructure rounds; at most "
                                          f"{r['max_infrastructure']} may be rerun")
        if len(self.counted) >= r["max_rounds"]:
            return "max_rounds", f"{r['max_rounds']} rounds counted"
        tail = self.counted[-r["dry_rounds"]:]
        if len(tail) == r["dry_rounds"] and all(e["outcome"] != "accepted" for e in tail):
            return "dry_rounds", f"{r['dry_rounds']} rounds in a row with nothing accepted"
        if plateau_on(r):
            # Never below the noise floor: a round that is not a new best is not progress either.
            plateau = max(r.get("plateau_improvement", DEFAULTS["plateau_improvement"]), r["min_improvement"])
            tail = self.counted[-r["plateau_rounds"]:]
            if len(tail) == r["plateau_rounds"] and all(
                    e["outcome"] == "accepted" and e["improvement"] < plateau for e in tail):
                return "plateau", (f"{r['plateau_rounds']} accepted rounds in a row each improved the best by less "
                                   f"than {plateau:.0%}")
        used = sum(e["seconds"] for e in self.counted)
        estimate = max((e["seconds"] for e in self.counted), default=r["round_limit_seconds"])
        if used + estimate > r["round_time_cap_seconds"]:
            return "time_cap", (f"the next round, estimated at {estimate:.0f} s, would take the counted rounds' "
                                f"{used:.0f} s past {r['round_time_cap_seconds']} s")
        return None, None


def plateau_on(rules: dict) -> bool:
    """The plateau rule is on for a positive plateau_rounds; 0 (decision 29) or none is off."""
    return bool(rules.get("plateau_rounds"))


# A stop recorded before stops named their rule: the plateau's reason, as ledger.py wrote it (8d0c897 and before).
LEGACY_PLATEAU_STOP = " accepted rounds in a row each improved the best by less than "


def stop_rule(record: dict) -> str:
    """The rule a stop record names, or, for one written before stops named it, the plateau's by its words."""
    if record.get("rule"):
        return record["rule"]
    return "plateau" if LEGACY_PLATEAU_STOP in record.get("reason", "") else "unknown"


def amend(campaign: Path, values: dict, reason: str) -> dict | None:
    """Appends a rules record setting values, or nothing when the rules already hold them; returns the record."""
    if not reason.strip():
        raise ValueError("an amendment needs its reason")
    for k, v in values.items():
        if k not in AMENDABLE:
            raise ValueError(f"{k} is not a rule an amendment may set ({', '.join(AMENDABLE)})")
        if k == "plateau_rounds" and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
            raise ValueError("plateau_rounds is a count: 0 (off) or more")
    state = State(read(campaign))
    if state.open_start() is not None:
        raise ValueError("a round is open: amend only between jobs, after `next` has closed it")
    changed = {k: v for k, v in values.items() if state.rules.get(k) != v}
    if not changed:
        return None
    return append(campaign, {"type": "rules", "set": changed, "reason": reason})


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


def redact(text: str) -> str:
    """outcome.redact: a hypothesis recorded before outcome.py redacted it is redacted when shown."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import outcome
    return outcome.redact(text)


def round_dir_name(n: int, attempt: int) -> str:
    return f"rounds/{n:02d}-{attempt}"


def markdown(state: State) -> str:
    start = state.start
    lines = [
        "# Campaign ledger",
        "",
        "Kept by the campaign's driver; agents read it and cannot change it. One row per round, in order.",
        "Quality is the gate's, per scene: pass or the check that refused it (the photo bar against the held-out",
        "test photos, the guard, the repeat, the artifact); no number from the test photos is shown, for any scene.",
        "For lego alone, the guard's gap (dB: the test cameras' mean PSNR against the reference's render less the",
        "fresh poses', each view clamped) and the repeat's worst pair (dB). Speedups are the gate's frame times",
        "against the reference renderer's on the reference model, per scene and their geometric mean, which ranks",
        "candidates (the benchmarker's record measures lego alone, on a short prepare).",
        "",
        "Best so far: " + ((f"the start, {start['speedup']:.2f}x" if start["candidate_sha256"] else "the reference")
                           if state.best["round"] == 0 else f"round {state.best['round']}, {state.best['speedup']:.2f}x")
        + ".",
        "",
        "| round | outcome | refused by | quality per scene | lego guard gap / repeat worst | speedup per scene "
        "| speedup (geometric mean) | hypothesis |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def cell(v):
        return "" if v is None else str(v).replace("|", "/").replace("\n", " ")

    def x(v):
        return "" if v is None else f"{v:.2f}x"

    def scenes(values: dict, fmt) -> str:
        return ", ".join(f"{k} {fmt(v)}" for k, v in values.items() if v is not None)

    def verdict(q: dict) -> str:
        return "pass" if q.get("passed") else (q.get("refused_by") or "fail")

    def lego(q: dict) -> str:
        gap, worst = (q.get("guard") or {}).get("gap"), q.get("repeat_worst")
        return " / ".join("" if v is None else f"{v:.1f} dB" for v in (gap, worst)) if q else ""

    for e in state.ends:
        speed = e.get("speed") or {}
        quality = e.get("quality") or {}
        outcome = e["outcome"] + (" (new best)" if e.get("new_best") else "")
        if e["outcome"] == "infrastructure":
            outcome += f": {e['cause']}; rerun"
        for r in state.regates:
            if r["round"] == e["round"]:
                outcome += (f"; re-gated after round {r['after']}: {r['outcome']}"
                            + (f" ({r['refused_by']})" if r["outcome"] != "passed" and r.get("refused_by") else "")
                            + ("; dethroned" if r["outcome"] == "failed" else ""))
        lines.append("| " + " | ".join([
            f"{e['round']}" + (f" (attempt {e['attempt']})" if e["attempt"] > 1 else ""),
            cell(outcome), cell(e.get("refused_by")),
            cell(scenes({k: q for k, q in quality.items() if isinstance(q, dict)}, verdict)),
            cell(lego(quality.get("lego") or {})),
            scenes({k: (b or {}).get("speedup") for k, b in (speed.get("scenes") or {}).items()}, x),
            x(e.get("speedup")), cell(redact(e.get("hypothesis") or "")),
        ]) + " |")
    for a in state.amendments:
        lines += ["", "Rules amended: " + ", ".join(f"{k} {v}" for k, v in sorted(a["set"].items()))
                  + f" ({cell(a.get('reason'))}), from here on."]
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
            if "--round-time-cap-seconds" in rest:
                extra["round_time_cap_seconds"] = int(opt("--round-time-cap-seconds"))
            start = None
            if "--start-sha256" in rest or "--start-speedup" in rest:
                start = {"candidate_sha256": opt("--start-sha256"), "speedup": float(opt("--start-speedup"))}
                if len(start["candidate_sha256"]) != 64 or not start["speedup"] > 0:
                    raise ValueError("--start-sha256 is a tree hash and --start-speedup a positive number")
            rules = init(campaign, campaign.name, int(opt("--round-limit-seconds")), start, **extra)
            print(json.dumps(rules, sort_keys=True))
        elif command == "next":
            state = resume(campaign)
            reason = state.stop_reason()
            due = state.regate_due() if not state.pipeline and not state.stopped else None
            if due is not None:
                # Before the stop, too: a campaign's best is settled before it ends.
                due = {"regate": due["round"], "after": due["after"], "dir": due["dir"],
                       "candidate_sha256": due["candidate_sha256"],
                       "artifacts": ",".join(f"{k}:{v}" for k, v in sorted(due["artifacts"].items())) or "none"}
                print("\n".join(f"{k}={v}" for k, v in due.items()) if "--shell" in rest
                      else json.dumps(due, sort_keys=True))
            elif reason is not None:
                if not state.stopped:
                    append(campaign, {"type": "stop", "rule": state.stop()[0], "reason": reason})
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
        elif command == "amend":
            if "--plateau-rounds" not in rest or "--reason" not in rest:
                raise ValueError("amend takes --plateau-rounds N --reason TEXT")
            values = {"plateau_rounds": int(opt("--plateau-rounds"))}
            record = amend(campaign, values, opt("--reason"))
            state = State(read(campaign))
            print(json.dumps({"amended": record is not None, "rules": {k: state.rules.get(k) for k in values},
                              "stopped": state.stopped["reason"] if state.stopped else None}, sort_keys=True))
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
