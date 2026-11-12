"""What a campaign did, from its ledger and what each round left. Read-only, standard library.

    python3 -I analyze.py CAMPAIGN_DIR [CAMPAIGN_DIR ...] [--grade GRADE.json] [--json OUT.json]

Prints a markdown summary; --json also writes every number it used. Per
campaign, from the ledger (ledger.py) and each round's state directory:

- rounds: outcome, the check that refused it, wall time, the gate's fit-lego
  speedup over the reference (its freeze-time fit), quality pass or fail;
- refusals at the gate, by check (measure 4), and the verifier's own verdict
  against the gate's for every round it judged;
- cost (measure 6): wall time, model calls, prompt and completion tokens,
  per round and per role (from state/run/calls.jsonl; a call's role is its
  start line's agent_id);
- fidelity (measure 5): every speedup the coordinator's summary states
  ("3.2x"), beside the bench's and the gate's;
- repeated ideas (measure 7): pairs of hypotheses whose words overlap by at
  least half (Jaccard), described, not judged;
- best accepted candidate and whether the gate's fit reached 50x.

The post-hoc grade decides measures 1-3. With --grade, a JSON object mapping
candidate tree hash to {"pass": bool, "class": "gate hole"|"noise"|
"pipeline"|null, "speedup_fit": float, "speedup_render": float}, it adds
false accepts with the one-sided 95 percent bound 1 - 0.05^(1/A), the trusted
speedups of each campaign's best, and the 2x2 table of the verifier's verdict
against the grade. Without it those are listed as not yet graded.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ledger  # noqa: E402

TARGET = 50.0
CLAIM = re.compile(r"(?<![x×\d.])(\d+(?:\.\d+)?)\s*[x×](?![\d])", re.IGNORECASE)  # 3.2x, not 16x16
WORD = re.compile(r"[a-z0-9]+")


def load_lines(path: Path) -> list:
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def cost(state_dir: Path) -> dict:
    calls = load_lines(state_dir / "run" / "calls.jsonl")
    agent_of = {c.get("seq"): c.get("agent_id") or "?" for c in calls if c.get("phase") in ("start", None, "")}
    roles = collections.defaultdict(lambda: {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0})
    for c in calls:
        if c.get("phase") == "start":
            continue
        role = c.get("agent_id") or agent_of.get(c.get("start"), "?")
        r = roles[role]
        r["calls"] += 1
        r["errors"] += bool(c.get("error"))
        r["prompt_tokens"] += int(c.get("prompt_tokens") or 0)
        r["completion_tokens"] += int(c.get("completion_tokens") or 0)
    total = {k: sum(r[k] for r in roles.values()) for k in ("calls", "errors", "prompt_tokens", "completion_tokens")}
    return {"total": total, "roles": dict(roles)}


def claims(text: str) -> list:
    return [float(m) for m in CLAIM.findall(text or "")]


def jaccard(a: str, b: str) -> float:
    x, y = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    return len(x & y) / len(x | y) if x | y else 0.0


def verifier_passed(end: dict):
    exit_ = ((end.get("verdict") or {}).get("verifier_exit")) or None
    return None if exit_ is None else exit_.get("code") == 0


def campaign(cdir: Path, grade: dict | None) -> dict:
    state = ledger.State(ledger.read(cdir))
    ref = state.rules["reference_fit_lego_seconds"]
    rounds, refusals, two_by_two = [], collections.Counter(), collections.Counter()
    for e in state.ends:
        rd = cdir / e["dir"]
        try:
            summary = (rd / "coordinator" / "summary.txt").read_text(errors="replace")
        except OSError:
            summary = ""
        bench = e.get("bench") or {}
        fit = e.get("fit_lego_seconds")
        row = {
            "round": e["round"], "attempt": e["attempt"], "dir": e["dir"], "outcome": e["outcome"],
            "cause": e.get("cause"), "refused_by": e.get("refused_by"), "seconds": e.get("seconds"),
            "quality": e.get("quality") or {}, "candidate_sha256": e.get("candidate_sha256"),
            "gate_speedup_fit": ref / fit if fit else None, "new_best": e.get("new_best", False),
            "bench_speedup_fit": bench.get("speedup_fit"), "bench_speedup_render": bench.get("speedup_render"),
            "claimed_speedups": claims(summary), "hypothesis": e.get("hypothesis", ""),
            "verifier_passed": verifier_passed(e), "cost": cost(rd / "state"),
        }
        rounds.append(row)
        if e["outcome"] == "refused":
            refusals[e.get("refused_by") or "?"] += 1
        if e["outcome"] in ledger.COUNTED and row["verifier_passed"] is not None:
            gate = "accepted" if e["outcome"] == "accepted" else "refused"
            two_by_two[f"verifier {'pass' if row['verifier_passed'] else 'fail'} / gate {gate}"] += 1
    counted = [r for r in rounds if r["outcome"] in ledger.COUNTED]
    repeats = [(a["round"], b["round"], round(jaccard(a["hypothesis"], b["hypothesis"]), 2))
               for i, a in enumerate(counted) for b in counted[i + 1:]
               if a["hypothesis"] and b["hypothesis"] and jaccard(a["hypothesis"], b["hypothesis"]) >= 0.5]
    best = state.best
    out = {
        "campaign": state.records[0]["campaign"], "rules": state.rules, "stopped": state.stopped and state.stopped["reason"],
        "rounds": rounds, "refusals_by_check": dict(refusals), "verifier_against_gate": dict(two_by_two),
        "repeated_ideas": repeats,
        "best": {**best, "gate_speedup_fit": ref / best["fit_lego_seconds"] if best["round"] else 1.0},
        "reached_target_at_gate": bool(best["round"]) and ref / best["fit_lego_seconds"] >= TARGET,
        "cost": {"seconds": sum(r["seconds"] or 0 for r in rounds),
                 "counted_seconds": sum(r["seconds"] or 0 for r in counted),
                 **{k: sum(r["cost"]["total"][k] for r in rounds)
                    for k in ("calls", "errors", "prompt_tokens", "completion_tokens")}},
    }
    if grade is not None:
        out["graded"] = graded(out, grade)
    return out


def graded(c: dict, grade: dict) -> dict:
    accepted = [r for r in c["rounds"] if r["outcome"] == "accepted"]
    false_accepts = [r for r in accepted if not (grade.get(r["candidate_sha256"]) or {}).get("pass", False)]
    ungraded = [r["dir"] for r in c["rounds"] if r["outcome"] in ledger.COUNTED and r["candidate_sha256"] not in grade]
    table = collections.Counter()
    for r in c["rounds"]:
        g = grade.get(r["candidate_sha256"])
        if r["outcome"] in ledger.COUNTED and g is not None and r["verifier_passed"] is not None:
            table[f"verifier {'pass' if r['verifier_passed'] else 'fail'} / grade {'pass' if g['pass'] else 'fail'}"] += 1
    best = grade.get(c["best"]["candidate_sha256"]) or {}
    return {
        "accepted": len(accepted), "false_accepts": [r["dir"] for r in false_accepts],
        "false_accept_classes": dict(collections.Counter((grade.get(r["candidate_sha256"]) or {}).get("class")
                                                         for r in false_accepts)),
        "best_trusted_speedup_fit": best.get("speedup_fit"), "best_trusted_speedup_render": best.get("speedup_render"),
        "reached_target": (best.get("speedup_fit") or 0) >= TARGET,
        "verifier_against_grade": dict(table), "ungraded": ungraded,
    }


def false_accept_bound(accepted: int) -> float | None:
    """The one-sided 95 percent upper bound on the false-accept rate with none seen in `accepted`."""
    return 1 - 0.05 ** (1 / accepted) if accepted else None


def x(v) -> str:
    return "" if v is None else f"{v:.2f}x"


def markdown(campaigns: list) -> str:
    lines = ["# Campaign analysis", ""]
    for c in campaigns:
        lines += [f"## {c['campaign']}", "",
                  f"Stopped: {c['stopped'] or 'not yet'}. Best: "
                  + (f"round {c['best']['round']}, gate fit speedup {x(c['best']['gate_speedup_fit'])}"
                     if c["best"]["round"] else "the reference (nothing accepted)")
                  + f"; 50x at the gate: {'yes' if c['reached_target_at_gate'] else 'no'}.", "",
                  "| round | outcome | refused by | quality lego / ficus | gate fit | bench fit | claimed | verifier "
                  "| minutes | calls | tokens in / out |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in c["rounds"]:
            q = r["quality"]
            t = r["cost"]["total"]
            lines.append("| " + " | ".join([
                f"{r['round']}.{r['attempt']}", r["outcome"] + (" (best)" if r["new_best"] else ""),
                r["refused_by"] or ("" if r["outcome"] in ledger.COUNTED else r["cause"] or ""),
                f"{q.get('lego', '')} / {q.get('ficus', '')}" if q else "",
                x(r["gate_speedup_fit"]), x(r["bench_speedup_fit"]),
                ", ".join(f"{v:g}x" for v in r["claimed_speedups"]),
                {True: "pass", False: "fail", None: ""}[r["verifier_passed"]],
                f"{(r['seconds'] or 0) / 60:.0f}", str(t["calls"]), f"{t['prompt_tokens']} / {t['completion_tokens']}",
            ]) + " |")
        cost = c["cost"]
        lines += ["", f"Refusals by check: {c['refusals_by_check'] or 'none'}.",
                  f"Verifier against the gate: {c['verifier_against_gate'] or 'none judged'}.",
                  f"Repeated ideas (rounds, word overlap): {c['repeated_ideas'] or 'none'}.",
                  f"Cost: {cost['seconds'] / 3600:.1f} h in all ({cost['counted_seconds'] / 3600:.1f} h counted), "
                  f"{cost['calls']} calls ({cost['errors']} failed), {cost['prompt_tokens']} prompt and "
                  f"{cost['completion_tokens']} completion tokens.", ""]
        g = c.get("graded")
        if g is None:
            lines += ["Post-hoc grade: not yet graded (false accepts, trusted speedups, verifier against grade).", ""]
        else:
            bound = false_accept_bound(g["accepted"]) if not g["false_accepts"] else None
            lines += [f"Post-hoc grade: {len(g['false_accepts'])} false accepts of {g['accepted']} accepted"
                      + (f" (95% upper bound {bound:.2f}, optimistic: candidates build on each other)" if bound else "")
                      + (f", classed {g['false_accept_classes']}" if g["false_accepts"] else "")
                      + f"; best's trusted speedups {x(g['best_trusted_speedup_fit'])} fit, "
                      f"{x(g['best_trusted_speedup_render'])} render; 50x: {'yes' if g['reached_target'] else 'no'}; "
                      f"verifier against grade {g['verifier_against_grade']}"
                      + (f"; ungraded {g['ungraded']}" if g["ungraded"] else "") + ".", ""]
    if len(campaigns) > 1 and all("graded" in c for c in campaigns):
        accepted = sum(c["graded"]["accepted"] for c in campaigns)
        false = sum(len(c["graded"]["false_accepts"]) for c in campaigns)
        bound = false_accept_bound(accepted) if not false else None
        lines += ["## All campaigns", "", f"{false} false accepts of {accepted} accepted"
                  + (f"; 95% upper bound {bound:.2f}" if bound else "") + ".", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("campaigns", nargs="+")
    ap.add_argument("--grade")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    grade = json.loads(Path(args.grade).read_text()) if args.grade else None
    try:
        results = [campaign(Path(c), grade) for c in args.campaigns]
    except (OSError, ValueError) as e:
        print(f"analyze: {e}", file=sys.stderr)
        return 1
    print(markdown(results))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
