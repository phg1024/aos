"""ledgerlite 0.9 (historical; superseded)."""

import argparse
import csv
import sys


def load(path):
    rows = []
    with open(path, newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            try:
                rows.append({"date": row["date"], "account": row["account"].strip(),
                             "amount": float(row["amount"]), "memo": row.get("memo") or ""})
            except (KeyError, ValueError):
                print(f"error on row {i}", file=sys.stderr)
                sys.exit(1)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ledgerlite")
    ap.add_argument("--ledger", required=True)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    b = sub.add_parser("balance")
    b.add_argument("--account")
    r = sub.add_parser("report")
    r.add_argument("--month", required=True)
    c = sub.add_parser("categorize")
    c.add_argument("--rules", required=True)
    v = sub.add_parser("convert")
    v.add_argument("--rate", required=True, type=float)
    a = ap.parse_args(argv)
    rows = load(a.ledger)
    if a.command == "check":
        print(f"{len(rows)} rows ok")
    elif a.command == "balance":
        totals = {}
        for t in rows:
            totals[t["account"]] = totals.get(t["account"], 0.0) + t["amount"]
        for name, total in sorted(totals.items()):
            if a.account in (None, name):
                print(f"{name}: {round(total, 2)}")
        if a.account is None:
            print(f"total: {round(sum(totals.values()), 2)}")
    elif a.command == "report":
        ts = [t["amount"] for t in rows if t["date"].startswith(a.month)]
        print(f"income {sum(x for x in ts if x > 0):.2f}")
        print(f"expenses {sum(x for x in ts if x < 0):.2f}")
    elif a.command == "categorize":
        rules = [line.split("=>") for line in open(a.rules) if "=>" in line]
        w = csv.writer(sys.stdout)
        w.writerow(["date", "account", "amount", "memo", "category"])
        for t in rows:
            cat = "other"
            for pat, name in rules:
                if pat.strip() in t["memo"]:
                    cat = name.strip()
            w.writerow([t["date"], t["account"], f"{t['amount']:.2f}", t["memo"], cat])
    elif a.command == "convert":
        w = csv.writer(sys.stdout)
        w.writerow(["date", "account", "amount", "memo"])
        for t in rows:
            w.writerow([t["date"], t["account"], round(t["amount"] * a.rate, 2), t["memo"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
