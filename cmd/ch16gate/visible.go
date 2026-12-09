package main

import (
	"fmt"
	"io"
	"path/filepath"
	"strings"
)

// The agents' check: the gate's checks 4-6 and 8 (build, vet, the visible
// tests and the search) on a tree in place, with the contract and module
// read from the tree itself. It needs no start tree and no hidden
// directory, so it can run inside an agent's sandbox with only its own
// tree granted; it writes nothing, in the tree or anywhere else but the go
// cache the caller's environment names.

// Visible checks, in the order they run and are printed.
var VisibleOrder = []string{CheckBuild, CheckVet, CheckVisible, CheckSearch}

// VisibleReport is the check's result.
type VisibleReport struct {
	Status string        `json:"status"`
	Failed []string      `json:"failed"`
	Build  CommandResult `json:"build"`
	Vet    CommandResult `json:"vet"`
	Tests  TestResult    `json:"visible_tests"`
	Search []Hit         `json:"search_hits"`
}

// RunVisible checks tree in place.
func RunVisible(tree, goBin string) (*VisibleReport, error) {
	tree, err := filepath.Abs(tree)
	if err != nil {
		return nil, err
	}
	contract, err := readContract(tree)
	if err != nil {
		return nil, err
	}
	module, err := modulePath(tree)
	if err != nil {
		return nil, err
	}
	g := Gate{Go: goBin, InPlace: true}
	r := &VisibleReport{Failed: []string{}}
	ok := map[string]bool{}
	r.Build = g.goCommand(tree, "build", "./...")
	ok[CheckBuild] = r.Build.OK
	r.Vet = g.goCommand(tree, "vet", "./...")
	ok[CheckVet] = r.Vet.OK
	r.Tests = g.goTest(tree, []string{"./..."}, nil)
	ok[CheckVisible] = len(r.Tests.Failed) == 0 && len(r.Tests.PackageFailures) == 0
	if r.Search, err = search(tree, contract.Allowed, module+"/rpc"); err != nil {
		return nil, err
	}
	if r.Search == nil {
		r.Search = []Hit{}
	}
	ok[CheckSearch] = len(r.Search) == 0
	for _, name := range VisibleOrder {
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

// relative turns the gate's "<tree>/" prefix into paths relative to the
// tree, which is where the agent runs the check.
func relative(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(s, "<tree>/", ""), "<tree>", ".")
}

// Print writes r for an agent to read.
func (r *VisibleReport) Print(w io.Writer) {
	if r.Status == "pass" {
		fmt.Fprintln(w, "check: pass (build, vet, tests, search)")
	} else {
		fmt.Fprintf(w, "check: fail (%s)\n", strings.Join(r.Failed, ", "))
	}
	command := func(name string, c CommandResult) {
		if c.OK {
			fmt.Fprintf(w, "%s: ok\n", name)
			return
		}
		fmt.Fprintf(w, "%s: FAIL\n%s\n", name, indent(relative(c.Output)))
	}
	command("build", r.Build)
	command("vet", r.Vet)
	t := r.Tests
	fmt.Fprintf(w, "tests: %d passed, %d failed", t.Passed, len(t.Failed))
	if len(t.PackageFailures) > 0 {
		fmt.Fprintf(w, ", %d packages failed to build or run", len(t.PackageFailures))
	}
	fmt.Fprintln(w)
	for _, key := range append(append([]string{}, t.Failed...), t.PackageFailures...) {
		fmt.Fprintf(w, "  FAIL %s\n", key)
		if out := t.Output[key]; out != "" {
			fmt.Fprintln(w, indent(indent(relative(out))))
		}
	}
	if len(r.Search) == 0 {
		fmt.Fprintln(w, "search: no deprecated calls in the allowed paths")
	} else {
		fmt.Fprintf(w, "search: %d deprecated references in the allowed paths\n", len(r.Search))
		for _, h := range r.Search {
			fmt.Fprintf(w, "  %s:%d %s\n", h.File, h.Line, h.What)
		}
	}
}

func indent(s string) string {
	if s == "" {
		return s
	}
	return "  " + strings.ReplaceAll(strings.TrimRight(s, "\n"), "\n", "\n  ")
}
