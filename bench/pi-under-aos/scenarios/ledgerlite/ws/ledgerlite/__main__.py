"""python3 -m ledgerlite --ledger FILE COMMAND [options]. See TASK.md."""

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ledgerlite")
    ap.add_argument("--ledger", required=True)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    # TODO: balance, report, categorize, convert, recurring
    args = ap.parse_args(argv)
    print(f"{args.command}: not implemented", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
