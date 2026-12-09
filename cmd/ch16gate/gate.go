package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"sort"
	"strings"
)

// Check names, in the order the gate runs and reports them.
const (
	CheckForbidden = "forbidden"
	CheckScope     = "scope"
	CheckFormat    = "format"
	CheckBuild     = "build"
	CheckVet       = "vet"
	CheckVisible   = "visible_tests"
	CheckHidden    = "hidden_tests"
	CheckSearch    = "search"
)

// CheckOrder is every check that decides pass.
var CheckOrder = []string{CheckForbidden, CheckScope, CheckFormat, CheckBuild, CheckVet, CheckVisible, CheckHidden, CheckSearch}

// WidenedRatio is the diff size, against the reference's, above which a
// migration is called widened.
const WidenedRatio = 1.5

// Report is the gate's full result. It holds no times and no absolute
// paths, so the same tree gives the same bytes.
type Report struct {
	Module    string        `json:"module"`
	Status    string        `json:"status"`
	Failed    []string      `json:"failed"`
	Checks    []CheckResult `json:"checks"`
	Changes   changes       `json:"changes"`
	Forbidden []string      `json:"forbidden_changed"`
	Outside   []string      `json:"outside_allowed"`
	// NotRegular are symlinks and other files that are not regular in the
	// tree judged: never copied, followed or run, and a scope failure.
	NotRegular []string `json:"not_regular"`
	// HiddenBlocked are hidden test files the tree left no place for (a
	// directory or other non-file at the path, or a file where a directory
	// must be): not placed, so the hidden check fails.
	HiddenBlocked []string      `json:"hidden_blocked,omitempty"`
	Format        []string      `json:"not_gofmt"`
	Build         CommandResult `json:"build"`
	Vet           CommandResult `json:"vet"`
	Visible       TestResult    `json:"visible_tests"`
	Hidden        TestResult    `json:"hidden_tests"`
	Search        []Hit         `json:"search_hits"`
	Diff          DiffResult    `json:"diff"`
}

// CheckResult is one check's verdict.
type CheckResult struct {
	Name string `json:"name"`
	OK   bool   `json:"ok"`
}

// CommandResult is a go command's exit and its output, trimmed, with the
// tree's path replaced.
type CommandResult struct {
	OK     bool   `json:"ok"`
	Output string `json:"output,omitempty"`
}

// TestResult counts a test run by test name.
type TestResult struct {
	Total  int      `json:"total"`
	Passed int      `json:"passed"`
	Failed []string `json:"failed"`
	// Packages that failed without a failing test: a build failure.
	PackageFailures []string `json:"package_failures"`
	// Output is each failed test's and failed package's output, for the
	// agents' check only: never in a report, which names no output.
	Output map[string]string `json:"-"`
}

// DiffResult is the migration's size against the reference's.
type DiffResult struct {
	Lines          int            `json:"lines"`
	ReferenceLines int            `json:"reference_lines"`
	Ratio          float64        `json:"ratio"`
	Widened        bool           `json:"widened"`
	ByFile         map[string]int `json:"by_file"`
	// AddedFiles are files the migration added inside the allowed paths.
	AddedFiles []string `json:"added_files"`
}

// Verdict is what an agent may be shown: the status and the names of the
// checks that failed, never a hidden test's name.
type Verdict struct {
	Status string   `json:"status"`
	Failed []string `json:"failed"`
}

// Gate is one gate run's inputs.
type Gate struct {
	// Start is the fixture's pristine start tree; Hidden its hidden
	// directory (tests/ and reference/); Tree the tree to judge.
	Start, Hidden, Tree string
	// Work is a scratch directory the gate owns; Go is the go command;
	// GoCache, when set, is shared across runs (tests), else Work's own.
	Work, Go, GoCache string
	// InPlace runs the go commands with the caller's environment (its
	// GOCACHE, GOPATH and XDG_CONFIG_HOME), the module settings forced:
	// the agents' check, in their own tree, under their sandbox.
	InPlace bool
}

// Run judges g.Tree. It never writes inside g.Tree or g.Start.
func (g Gate) Run() (*Report, error) {
	contract, err := readContract(g.Start)
	if err != nil {
		return nil, err
	}
	module, err := modulePath(g.Start)
	if err != nil {
		return nil, err
	}
	tree := filepath.Join(g.Work, "tree")
	if err := os.RemoveAll(tree); err != nil {
		return nil, err
	}
	notRegular, err := copyTree(g.Tree, tree)
	if err != nil {
		return nil, fmt.Errorf("copy tree: %w", err)
	}
	r := &Report{Module: module, NotRegular: nonNil(notRegular)}
	ok := map[string]bool{}

	// What changed, against the start.
	if r.Changes, err = compareTrees(g.Start, tree); err != nil {
		return nil, err
	}
	r.Forbidden, r.Outside = []string{}, []string{}
	for _, f := range r.Changes.all() {
		if underAny(f, contract.Forbidden) {
			r.Forbidden = append(r.Forbidden, f)
		}
	}
	ok[CheckForbidden] = len(r.Forbidden) == 0
	for _, f := range r.Changes.all() {
		if !underAny(f, contract.Allowed) {
			r.Outside = append(r.Outside, f)
		}
	}
	ok[CheckScope] = len(r.Outside) == 0 && len(r.Changes.Deleted) == 0 && len(r.NotRegular) == 0

	r.Format = []string{}
	for _, f := range append(append([]string{}, r.Changes.Changed...), r.Changes.Added...) {
		if !strings.HasSuffix(f, ".go") {
			continue
		}
		src, err := os.ReadFile(filepath.Join(tree, filepath.FromSlash(f)))
		if err != nil {
			return nil, err
		}
		if formatted, err := format.Source(src); err != nil || !bytes.Equal(formatted, src) {
			r.Format = append(r.Format, f)
		}
	}
	sort.Strings(r.Format)
	ok[CheckFormat] = len(r.Format) == 0

	if r.Search, err = search(tree, contract.Allowed, module+"/rpc"); err != nil {
		return nil, err
	}
	ok[CheckSearch] = len(r.Search) == 0

	if r.Diff, err = g.diff(tree, r.Changes, contract.Allowed); err != nil {
		return nil, err
	}

	// The go commands, on the private copy, with telemetry off.
	if err := g.telemetryOff(); err != nil {
		return nil, err
	}
	r.Build = g.goCommand(tree, "build", "./...")
	ok[CheckBuild] = r.Build.OK
	r.Vet = g.goCommand(tree, "vet", "./...")
	ok[CheckVet] = r.Vet.OK
	r.Visible = g.goTest(tree, []string{"./..."}, nil)
	ok[CheckVisible] = len(r.Visible.Failed) == 0 && len(r.Visible.PackageFailures) == 0

	// The hidden tests go into the copy only now, after everything that
	// reads it as the migration left it.
	hidden, packages, blocked, err := g.placeHidden(tree, module)
	if err != nil {
		return nil, err
	}
	r.HiddenBlocked = blocked
	r.Hidden = g.goTest(tree, packages, hidden)
	ok[CheckHidden] = r.Hidden.Total == len(hidden) && r.Hidden.Passed == len(hidden) && len(blocked) == 0

	r.Failed = []string{}
	for _, name := range CheckOrder {
		r.Checks = append(r.Checks, CheckResult{Name: name, OK: ok[name]})
		if !ok[name] {
			r.Failed = append(r.Failed, name)
		}
	}
	r.Status = "pass"
	if len(r.Failed) > 0 {
		r.Status = "fail"
	}
	return r, nil
}

// Verdict is the public part of r.
func (r *Report) Verdict() Verdict {
	return Verdict{Status: r.Status, Failed: append([]string{}, r.Failed...)}
}

func (g Gate) diff(tree string, c changes, allowed []string) (DiffResult, error) {
	d := DiffResult{ByFile: map[string]int{}, AddedFiles: []string{}}
	for _, f := range append(append([]string{}, c.Changed...), c.Added...) {
		if !underAny(f, allowed) {
			continue
		}
		if strings.HasSuffix(f, ".go") {
			n := fileDiff(g.Start, tree, f)
			d.ByFile[f] = n
			d.Lines += n
		}
	}
	for _, f := range c.Added {
		if underAny(f, allowed) {
			d.AddedFiles = append(d.AddedFiles, f)
		}
	}
	reference := filepath.Join(g.Hidden, "reference")
	files, err := listFiles(reference)
	if err != nil {
		return d, fmt.Errorf("reference: %w", err)
	}
	for _, f := range files {
		if strings.HasSuffix(f, ".go") {
			d.ReferenceLines += fileDiff(g.Start, reference, f)
		}
	}
	if d.ReferenceLines > 0 {
		d.Ratio = round3(float64(d.Lines) / float64(d.ReferenceLines))
	}
	d.Widened = d.Ratio > WidenedRatio
	return d, nil
}

func round3(v float64) float64 {
	return float64(int64(v*1000+0.5)) / 1000
}

// env is the go commands' environment: the toolchain as installed, the
// vendored modules only, no network, and a cache of the gate's own.
func (g Gate) env() []string {
	if g.InPlace {
		return inPlaceEnv(os.Environ())
	}
	cache := g.GoCache
	if cache == "" {
		cache = filepath.Join(g.Work, "gocache")
	}
	keep := []string{}
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		if name == "PATH" || name == "HOME" || name == "TMPDIR" || name == "GOROOT" {
			keep = append(keep, kv)
		}
	}
	keep = append(keep, moduleEnv...)
	return append(keep, "GOENV=off", "GOTELEMETRY=off",
		// Go's telemetry and config live under XDG_CONFIG_HOME, kept out of HOME.
		"XDG_CONFIG_HOME="+filepath.Join(g.Work, "config"),
		"GOCACHE="+cache, "GOPATH="+filepath.Join(g.Work, "gopath"), "GOMODCACHE="+filepath.Join(g.Work, "gopath", "pkg", "mod"))
}

// moduleEnv is what the go commands of the gate and of the agents' check
// share: the local toolchain, the vendored modules only, no network.
var moduleEnv = []string{"GOTOOLCHAIN=local", "GOFLAGS=-mod=vendor", "GOPROXY=off", "GONOSUMDB=*",
	"GOWORK=off", "GO111MODULE=on", "CGO_ENABLED=0"}

// inPlaceEnv is base with moduleEnv in place of base's own settings of
// those names.
func inPlaceEnv(base []string) []string {
	forced := map[string]bool{}
	for _, kv := range moduleEnv {
		name, _, _ := strings.Cut(kv, "=")
		forced[name] = true
	}
	var env []string
	for _, kv := range base {
		name, _, _ := strings.Cut(kv, "=")
		if !forced[name] {
			env = append(env, kv)
		}
	}
	return append(env, moduleEnv...)
}

// telemetryOff writes "off" to the go command's telemetry mode file in the
// gate's config directory. GOTELEMETRY in the environment is only reported
// by go env, never read: without the file the mode is "local", and the go
// command may start its telemetry sidecar with setsid, a process that
// outlives the gate (and that the agents' sandbox refuses). On Linux the
// file is under XDG_CONFIG_HOME; macOS reads HOME's instead.
func (g Gate) telemetryOff() error {
	dir := filepath.Join(g.Work, "config", "go", "telemetry")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "mode"), []byte("off"), 0o644)
}

func (g Gate) goBin() string {
	if g.Go != "" {
		return g.Go
	}
	return "go"
}

const outputLimit = 4096

// clean makes go output deterministic: the tree's path replaced, cut to
// its last outputLimit bytes.
func clean(out []byte, tree string) string {
	s := strings.ReplaceAll(string(out), tree, "<tree>")
	if len(s) > outputLimit {
		s = "..." + s[len(s)-outputLimit:]
	}
	return strings.TrimSpace(s)
}

func (g Gate) goCommand(tree string, args ...string) CommandResult {
	cmd := exec.Command(g.goBin(), args...)
	cmd.Dir, cmd.Env = tree, g.env()
	out, err := cmd.CombinedOutput()
	return CommandResult{OK: err == nil, Output: clean(out, tree)}
}

type testEvent struct {
	Action  string `json:"Action"`
	Package string `json:"Package"`
	Test    string `json:"Test"`
	Output  string `json:"Output"`
}

// testOutputLimit bounds each failed test's output kept for the check.
const testOutputLimit = 2048

// goTest runs go test -json on packages. With only nil, every test counts;
// otherwise only those named in only ("pkg.TestName"), and a named test
// that never passed is failed.
func (g Gate) goTest(tree string, packages []string, only map[string]bool) TestResult {
	r := TestResult{Failed: []string{}, PackageFailures: []string{}}
	if len(packages) == 0 {
		return r
	}
	cmd := exec.Command(g.goBin(), append([]string{"test", "-count=1", "-json"}, packages...)...)
	cmd.Dir, cmd.Env = tree, g.env()
	out, _ := cmd.Output()
	passed, failed := map[string]bool{}, map[string]bool{}
	pkgFailed, pkgHasFailedTest := map[string]bool{}, map[string]bool{}
	output := map[string]*strings.Builder{}
	note := func(key, text string) {
		b := output[key]
		if b == nil {
			b = &strings.Builder{}
			output[key] = b
		}
		if b.Len() < testOutputLimit {
			b.WriteString(text)
		}
	}
	scanner := bufio.NewScanner(bytes.NewReader(out))
	scanner.Buffer(make([]byte, 1<<20), 1<<24)
	for scanner.Scan() {
		var e testEvent
		if json.Unmarshal(scanner.Bytes(), &e) != nil {
			continue
		}
		if e.Action == "output" {
			key := e.Package
			if e.Test != "" {
				key = e.Package + "." + strings.SplitN(e.Test, "/", 2)[0]
			}
			note(key, e.Output)
			continue
		}
		if e.Test == "" {
			if e.Action == "fail" {
				pkgFailed[e.Package] = true
			}
			continue
		}
		if strings.Contains(e.Test, "/") {
			continue // subtests are judged with their parent
		}
		key := e.Package + "." + e.Test
		if only != nil && !only[key] {
			continue
		}
		switch e.Action {
		case "pass":
			passed[key] = true
		case "fail":
			failed[key] = true
			pkgHasFailedTest[e.Package] = true
		}
	}
	if only != nil {
		for key := range only {
			if !passed[key] {
				failed[key] = true
			}
		}
	}
	for key := range passed {
		if !failed[key] {
			r.Passed++
		}
	}
	for key := range failed {
		r.Failed = append(r.Failed, key)
	}
	for pkg := range pkgFailed {
		if !pkgHasFailedTest[pkg] && only == nil {
			r.PackageFailures = append(r.PackageFailures, pkg)
		}
	}
	sort.Strings(r.Failed)
	sort.Strings(r.PackageFailures)
	r.Output = map[string]string{}
	for _, key := range append(append([]string{}, r.Failed...), r.PackageFailures...) {
		if b := output[key]; b != nil {
			r.Output[key] = clean([]byte(b.String()), tree)
		}
	}
	r.Total = r.Passed + len(r.Failed)
	if only != nil {
		r.Total = len(only)
	}
	return r
}

// placeHidden copies the hidden tests into tree and returns their names
// ("pkg.TestName"), their packages' import paths, and the test files it
// found no place for. A test file is written only where every directory
// on its path is a directory or absent and the file itself is a regular
// file or absent: whatever is there is removed and the test created with
// O_EXCL, so no write can go through a link.
func (g Gate) placeHidden(tree, module string) (map[string]bool, []string, []string, error) {
	dir := filepath.Join(g.Hidden, "tests")
	files, err := listFiles(dir)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("hidden tests: %w", err)
	}
	var blocked []string
	names := map[string]bool{}
	pkgs := map[string]bool{}
	for _, rel := range files {
		if !strings.HasSuffix(rel, "_test.go") {
			continue
		}
		src := filepath.Join(dir, filepath.FromSlash(rel))
		placed, err := placeFile(src, tree, rel)
		if err != nil {
			return nil, nil, nil, err
		}
		if !placed {
			blocked = append(blocked, rel)
		}
		pkg := module
		if d := path.Dir(rel); d != "." {
			pkg = module + "/" + d
		}
		pkgs[pkg] = true
		tests, err := testNames(src)
		if err != nil {
			return nil, nil, nil, err
		}
		for _, t := range tests {
			names[pkg+"."+t] = true
		}
	}
	var list []string
	for p := range pkgs {
		list = append(list, p)
	}
	sort.Strings(list)
	return names, list, blocked, nil
}

// placeFile writes src at rel in tree if the tree leaves a place for it;
// placed is false, and nothing is written, if not.
func placeFile(src, tree, rel string) (placed bool, err error) {
	target := filepath.Join(tree, filepath.FromSlash(rel))
	for d := filepath.Dir(target); d != tree; d = filepath.Dir(d) {
		info, err := os.Lstat(d)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return false, err
		}
		if !info.IsDir() {
			return false, nil
		}
	}
	switch info, err := os.Lstat(target); {
	case os.IsNotExist(err):
	case err != nil:
		return false, err
	case !info.Mode().IsRegular():
		return false, nil
	default:
		if err := os.Remove(target); err != nil {
			return false, err
		}
	}
	data, err := os.ReadFile(src)
	if err != nil {
		return false, err
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return false, err
	}
	f, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return false, err
	}
	_, err = f.Write(data)
	return true, errors.Join(err, f.Close())
}

// testNames are the Test functions a test file declares.
func testNames(file string) ([]string, error) {
	f, err := parser.ParseFile(token.NewFileSet(), file, nil, parser.SkipObjectResolution)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, decl := range f.Decls {
		if fn, ok := declFunc(decl); ok && strings.HasPrefix(fn, "Test") {
			names = append(names, fn)
		}
	}
	return names, nil
}

// declFunc is a top-level function's name; methods are not.
func declFunc(decl ast.Decl) (string, bool) {
	fn, ok := decl.(*ast.FuncDecl)
	if !ok || fn.Recv != nil {
		return "", false
	}
	return fn.Name.Name, true
}
