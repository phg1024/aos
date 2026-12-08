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
