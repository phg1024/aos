# Ch 16: repository-wide API migration (fixtures and hidden side)

Design: `docs/design/ch16-migration.md`.

- `fixture/fleet/`: the counted fixture's start tree. The task is in its `MIGRATION.md` and `CONTRACT.json`.
- `fixture/fleet-dev/`: the development fixture, for smoke runs and prompt shakedown only.
- `hidden/<name>/tests/`: hidden tests, laid out like the tree. The gate copies them into its private copy.
- `hidden/<name>/reference/`: the reference migration, as whole files over the start tree. Used only for the
  gate's diff size and the self-check.
- `hidden/go.mod` keeps the aos module from building the hidden files.

The gate is `cmd/ch16gate`:

```bash
go build -o ch16gate ./cmd/ch16gate
./ch16gate selfcheck -start bench/ch16-migration/fixture/fleet -hidden bench/ch16-migration/hidden/fleet -work /tmp/ch16-sc
./ch16gate check -start <fixture> -hidden <hidden> -tree <final tree> -work <scratch> -report scores.json -verdict verdict.json
./ch16gate mechanical -start <fixture> -tree <copy to rewrite>
```

Agents never see anything under `hidden/`. On the node, the hidden directory goes under `<S>/hidden/ch16/`,
outside every grant. Ch 15's rule applies there: the profiler never reads `hidden/` or `scores/`.

## The driver (`driver/`)

Python stdlib only, like Ch 14's campaign. All commands run as `python3 -I -B <script>`.

- `make_workflow.py`: the three arms' workflows (S, F3, F1). A template is fixture-specific and root-free;
  `render` fills `__TRIAL__` and `__GOROOT__`. `testdata/` holds renders with fixed roots, which
  `internal/agentflow`'s `TestCh16*` load into aos's own spec and run with scripted agents.
- `driver.py trial`: one trial. It makes a fresh trial dir, checks the fixture hash (`fixtures.json`, from
  `driver.py pin`), builds the package graph (`ch16gate graph`, T/graph/graph.json) from a private copy, runs the pre-checks, then aos, the gate, the
  profiler and the recovery check (`recovery.py`).
- `schedule.py make|run`: the seeded schedule (smoke, then counted k = 5 interleaved by repeat), the ledger, and
  the quiet windows (06:00–07:00 and 08:55–09:10 PT).
- `preflight.py`: the node pre-flight, run once before the smokes.
- `config.example.json`: the node settings; unset paths come from `scratch`. The key is named by its path only.

The agents' `check` is `ch16gate visible`, run in their own tree. It runs the gate's checks 4–6 and 8, reading
the contract and module from the tree, and prints failing tests with their output.

```bash
cd bench/ch16-migration/driver && PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t tests
```
