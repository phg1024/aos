package main

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const rpcPath = "fleet.example/fleet/rpc"

func TestSearchFollowsTheImportName(t *testing.T) {
	src := `package p

import (
	rp "fleet.example/fleet/rpc"
	other "example.org/backoff"
)

func f() {
	rp.CallTimeout(nil, nil, "m", rp.Request{}, 1)
	g := rp.CallRetry
	_ = g
	other.CallTimeout(other.Default, 0, 1)
	rp.Call(nil, nil, "m", rp.Request{}, rp.Options{})
}
`
	hits := searchFile("p/p.go", []byte(src), rpcPath)
	if len(hits) != 2 || hits[0].What != "rp.CallTimeout" || hits[0].Line != 9 || hits[1].What != "rp.CallRetry" {
		t.Fatalf("%+v", hits)
	}
}

func TestSearchDotImportAndUnparsable(t *testing.T) {
	src := `package p

import . "fleet.example/fleet/rpc"

func CallRetry() {}

func f() { CallTimeout(nil, nil, "m", Request{}, 1); x.CallRetry() }
`
	hits := searchFile("p.go", []byte(src), rpcPath)
	if len(hits) != 1 || hits[0].What != ". CallTimeout" {
		t.Fatalf("%+v", hits)
	}
	if hits := searchFile("p.go", []byte("package p\nfunc {"), rpcPath); len(hits) != 1 || hits[0].What != "does not parse" {
		t.Fatalf("%+v", hits)
	}
	// A file that does not import rpc has no hits, whatever it calls.
	if hits := searchFile("p.go", []byte("package p\nfunc f() { rpc.CallTimeout() }\n"), rpcPath); len(hits) != 0 {
		t.Fatalf("%+v", hits)
	}
}

func TestLineDiff(t *testing.T) {
	for _, c := range []struct {
		a, b string
		want int
	}{
		{"a\nb\nc\n", "a\nb\nc\n", 0},
		{"a\nb\nc\n", "a\nx\nc\n", 2},
		{"a\nb\nc\n", "a\nb\nc\nd\n", 1},
		{"", "a\nb\n", 2},
		{"a\nb\nc\nd\n", "b\nd\ne\n", 3},
	} {
		if got := lineDiff(splitLines([]byte(c.a)), splitLines([]byte(c.b))); got != c.want {
			t.Errorf("%q → %q: %d, want %d", c.a, c.b, got, c.want)
		}
	}
}

func TestUnder(t *testing.T) {
	if !under("cmd/fleetd/main.go", "cmd/fleetd") || under("cmd/fleetdx/a.go", "cmd/fleetd") || !under("go.mod", "go.mod") || under("go.modx", "go.mod") {
		t.Fatal("under")
	}
}

func TestMechanicalRewrite(t *testing.T) {
	src := `package p

import (
	"context"

	rp "fleet.example/fleet/rpc"
)

func f(ctx context.Context, c rp.Client, n int) {
	rp.CallTimeout(ctx, c, "a", rp.Request{}, n/1000)
	rp.CallRetry(ctx, c, "b", rp.Request{}, 5, n+1)
}
`
	out, n, err := rewriteFile([]byte(src), rpcPath)
	if err != nil || n != 2 {
		t.Fatal(n, err)
	}
	for _, want := range []string{
		`rp.Call(ctx, c, "a", rp.Request{}, rp.Options{Timeout: time.Duration(n/1000) * time.Second})`,
		`rp.Call(ctx, c, "b", rp.Request{}, rp.Options{Timeout: time.Duration(5) * time.Second, Retries: n + 1 - 1})`,
		"\t\"context\"\n\t\"time\"\n",
	} {
		if !strings.Contains(string(out), want) {
			t.Errorf("missing %q in\n%s", want, out)
		}
	}
	if hits := searchFile("p.go", out, rpcPath); len(hits) != 0 {
		t.Fatalf("left %+v", hits)
	}
}

// fixture is the real fleet fixture, from this package's directory.
func fixture(t *testing.T) (start, hidden string) {
	return namedFixture(t, "fleet")
}

func namedFixture(t *testing.T, name string) (start, hidden string) {
	t.Helper()
	start, _ = filepath.Abs("../../bench/ch16-migration/fixture/" + name)
	hidden, _ = filepath.Abs("../../bench/ch16-migration/hidden/" + name)
	if _, err := os.Stat(filepath.Join(start, "CONTRACT.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go command")
	}
	return start, hidden
}

// The fixture proves what the design says: the start tree fails only the
// search and its public verdict names nothing else; the reference passes;
// the mechanical rewrite passes everything an agent can see and fails the
// hidden tests; the report is deterministic.
func TestFleetSelfCheck(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	start, hidden := fixture(t)
	work := t.TempDir()
	s, err := RunSelfCheck(start, hidden, work, "go", filepath.Join(work, "cache"))
	if err != nil {
		t.Fatal(err)
	}
	if !s.OK {
		t.Fatalf("problems: %v", s.Problems)
	}
	if s.Start.SearchHits != 45 || s.MechanicalSites != 45 || s.Mech.HiddenFailed < MinMechanicalHiddenFailures {
		t.Fatalf("%+v", s)
	}
}

// The development fixture proves the same, at its own size.
func TestFleetDevSelfCheck(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	start, hidden := namedFixture(t, "fleet-dev")
	work := t.TempDir()
	s, err := RunSelfCheck(start, hidden, work, "go", filepath.Join(work, "cache"))
	if err != nil {
		t.Fatal(err)
	}
	if !s.OK || s.Start.SearchHits != 14 {
		t.Fatalf("%+v", s)
	}
}

// A migration that touches what it must not is caught by the cheap checks,
// and the public verdict carries check names only.
func TestGateCatchesForbiddenScopeAndFormat(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	start, hidden := fixture(t)
	work := t.TempDir()
	tree := filepath.Join(work, "tree-in")
	if err := copyFixture(start, tree); err != nil {
		t.Fatal(err)
	}
	if err := copyFixture(filepath.Join(hidden, "reference"), tree); err != nil {
		t.Fatal(err)
	}
	stub := filepath.Join(tree, "gen", "rpcstubs", "stubs_gen.go")
	data, _ := os.ReadFile(stub)
	os.WriteFile(stub, append(data, []byte("\n// edited\n")...), 0o644)
	os.WriteFile(filepath.Join(tree, "NOTES.md"), []byte("notes\n"), 0o644)
	inv := filepath.Join(tree, "inventory", "inventory.go")
	data, _ = os.ReadFile(inv)
	os.WriteFile(inv, []byte(strings.Replace(string(data), "\treturn &Client{rpc: c}", "\treturn   &Client{rpc: c}", 1)), 0o644)
	os.Remove(filepath.Join(tree, "testdata", "charge_request.json"))

	r, err := Gate{Start: start, Hidden: hidden, Tree: tree, Work: filepath.Join(work, "gate"), GoCache: filepath.Join(work, "cache")}.Run()
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{CheckForbidden, CheckScope, CheckFormat, CheckVisible} {
		if !slices.Contains(r.Failed, want) {
			t.Errorf("not failed: %s (%v)", want, r.Failed)
		}
	}
	if slices.Contains(r.Failed, CheckHidden) || slices.Contains(r.Failed, CheckSearch) {
		t.Errorf("failed %v", r.Failed)
	}
	if !slices.Contains(r.Forbidden, "gen/rpcstubs/stubs_gen.go") || !slices.Contains(r.Outside, "NOTES.md") || !slices.Contains(r.Changes.Deleted, "testdata/charge_request.json") {
		t.Errorf("%+v %+v %+v", r.Forbidden, r.Outside, r.Changes)
	}
	verdict, _ := json.Marshal(r.Verdict())
	if strings.Contains(string(verdict), "Test") || strings.Contains(string(verdict), "billing") {
		t.Errorf("verdict leaks: %s", verdict)
	}
	// Go's telemetry is off by its mode file, not by GOTELEMETRY.
	if data, err := os.ReadFile(filepath.Join(work, "gate", "config", "go", "telemetry", "mode")); err != nil || string(data) != "off" {
		t.Errorf("telemetry mode %q %v", data, err)
	}
	// The tree judged is untouched: no hidden test was written into it.
	if _, err := os.Stat(filepath.Join(tree, "billing", "hidden_test.go")); err == nil {
		t.Error("hidden test left in the judged tree")
	}
}

// A tree that plants a symlink at a hidden test's path, pointing outside,
// fails scope; the gate neither follows nor writes through it, and the
// public verdict names no test. A directory at another hidden test's path
// leaves that test unplaced, which fails the hidden check.
func TestGateNeverFollowsPlantedLinks(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	start, hidden := fixture(t)
	work := t.TempDir()
	tree := filepath.Join(work, "tree-in")
	if err := copyFixture(start, tree); err != nil {
		t.Fatal(err)
	}
	if err := copyFixture(filepath.Join(hidden, "reference"), tree); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(work, "outside")
	os.MkdirAll(outside, 0o755)
	victim := filepath.Join(outside, "victim.go")
	os.WriteFile(victim, []byte("package victim\n"), 0o644)
	if err := os.Symlink(victim, filepath.Join(tree, "notify", "hidden_test.go")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(tree, "notify", "away")); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(tree, "billing", "hidden_test.go"), 0o755); err != nil {
		t.Fatal(err)
	}

	r, err := Gate{Start: start, Hidden: hidden, Tree: tree, Work: filepath.Join(work, "gate"), GoCache: filepath.Join(work, "cache")}.Run()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(r.NotRegular, []string{"notify/away", "notify/hidden_test.go"}) {
		t.Errorf("not regular %v", r.NotRegular)
	}
	if !slices.Equal(r.HiddenBlocked, []string{"billing/hidden_test.go"}) {
		t.Errorf("blocked %v", r.HiddenBlocked)
	}
	if !slices.Equal(r.Failed, []string{CheckScope, CheckHidden}) {
		t.Errorf("failed %v", r.Failed)
	}
	if data, _ := os.ReadFile(victim); string(data) != "package victim\n" {
		t.Fatalf("the gate wrote through the link: %q", data)
	}
	if entries, _ := os.ReadDir(outside); len(entries) != 1 {
		t.Fatalf("the gate wrote outside its copy: %v", entries)
	}
	// The private copy holds no link at all.
	filepath.WalkDir(filepath.Join(work, "gate", "tree"), func(path string, d os.DirEntry, err error) error {
		if err == nil && d.Type()&os.ModeSymlink != 0 {
			t.Errorf("%s is a link in the private copy", path)
		}
		return nil
	})
	verdict, _ := json.Marshal(r.Verdict())
	if strings.Contains(string(verdict), "Test") || strings.Contains(string(verdict), "hidden_test.go") || strings.Contains(string(verdict), "notify") {
		t.Errorf("verdict leaks: %s", verdict)
	}
}
