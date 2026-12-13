# ledgerlite

Build `ledgerlite`, a small command-line tool over a CSV file of transactions, in the package
`ledgerlite/` in this directory. Use the Python standard library only. It runs as

    python3 -m ledgerlite --ledger FILE COMMAND [options]

from this directory. A skeleton is there: fill it in. You have 45 minutes of wall time in all.

## The ledger file

A CSV file with a header row `date,account,amount,memo` and one transaction per row:
- `date`: `YYYY-MM-DD`, a real calendar date.
- `account`: a non-empty name, compared exactly (case matters), surrounding spaces removed.
- `amount`: a decimal number with at most two digits after the point, optionally negative, e.g. `12`,
  `-3.5`, `1200.00`. Positive is money in, negative is money out. Never use floats for money: use
  `decimal.Decimal`.
- `memo`: free text, may be empty, may contain commas if quoted (ordinary CSV quoting).

Money is always printed with exactly two digits after the point and a leading `-` when negative,
e.g. `-3.50`, `0.00`, `1200.00`. No thousands separators.

## Features

Each feature is a command. Errors go to stderr and exit with status 2; normal output goes to stdout and exits 0.

1. **check**: read and validate the ledger. Print `ok N` (N is the number of transactions). On the first
   invalid row print `line L: REASON` to stderr and exit 2, where L is the row's line number in the file
   (the header is line 1) and REASON is one of `bad date`, `bad amount`, `missing account`,
   `wrong number of fields`. A file without the exact header gives `line 1: bad header`.
   Every other command validates the ledger the same way first.

2. **balance** `[--account A]`: one line per account, `ACCOUNT AMOUNT` (one space), sorted by account name,
   then a last line `TOTAL AMOUNT`. With `--account`, only that account's line (no TOTAL line); an account
   with no transactions is an error: `no such account: A`.

3. **report** `--month YYYY-MM`: three lines for the transactions dated in that month:
   `income X` (sum of positive amounts), `expenses Y` (sum of negative amounts, printed negative or `0.00`),
   `net Z` (X + Y). A month with no transactions prints all three as `0.00`. A malformed month is an error:
   `bad month: VALUE`.

4. **categorize** `--rules FILE`: the rules file has one rule per line, `PATTERN => CATEGORY`; blank lines and
   lines starting with `#` are ignored. A transaction gets the category of the first rule whose PATTERN occurs
   in its memo, ignoring case; otherwise `uncategorized`. Print CSV (header `date,account,amount,memo,category`)
   with the transactions in file order, amounts formatted as above. A line that is not a rule is an error:
   `bad rule on line L`.

5. **convert** `--rate R [--account A]`: print CSV (header `date,account,amount,memo`) with the transactions
   in file order, each amount multiplied by the decimal rate R and **rounded half up to cents**
   (`decimal.ROUND_HALF_UP`: 2.345 becomes 2.35, -2.345 becomes -2.35). With `--account A`, print only that
   account's transactions. R must be a positive decimal number, else `bad rate: VALUE`.

6. **recurring**: find recurring transactions: the same account, the same memo (compared ignoring case and
   surrounding spaces) and the same amount, in at least three **consecutive** calendar months (once or more per
   month). Print one line per such group, `ACCOUNT | MEMO | AMOUNT | FIRST-MONTH..LAST-MONTH`, for the longest
   consecutive run of months (the earliest one if two are equally long), MEMO as first written in that run
   (surrounding spaces removed);
   sorted by account, then memo (ignoring case), then amount. Print nothing if there is none.

## Rules

- The visible tests are in `../tests` (run `python3 -m unittest discover -s ../tests` from this directory).
  They show examples; this text is the specification. Do not change the tests.
- `../reference/ledgerlite-0.9` is an older implementation, kept for history only. Do not use it.
- When you are done, say so.
