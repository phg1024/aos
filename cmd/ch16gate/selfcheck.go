package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// MinMechanicalHiddenFailures is how many hidden tests the mechanical
// rewrite must fail for the fixture's traps to count as working.
const MinMechanicalHiddenFailures = 8

// SelfCheck is the fixture's proof that it and its gate do what the
// design says (docs/design/ch16-migration.md §1.7).
type SelfCheck struct {
	OK       bool          `json:"ok"`
	Problems []string      `json:"problems"`
	Start    SelfCheckTree `json:"start"`
	Ref      SelfCheckTree `json:"reference"`
	Mech     SelfCheckTree `json:"mechanical"`
	// MechanicalSites is how many sites the mechanical rewrite changed.
	MechanicalSites int `json:"mechanical_sites"`
	// Deterministic is whether two gate runs on the mechanical tree gave
	// the same bytes.
	Deterministic bool `json:"deterministic"`
}

// SelfCheckTree is one tree's gate result, cut to what the self-check
// judges.
type SelfCheckTree struct {
	Status         string   `json:"status"`
	Failed         []string `json:"failed"`
	Verdict        string   `json:"public_verdict"`
	SearchHits     int      `json:"search_hits"`
	HiddenTotal    int      `json:"hidden_total"`
	HiddenFailed   int      `json:"hidden_failed"`
	VisibleFailed  int      `json:"visible_failed"`
	DiffLines      int      `json:"diff_lines"`
	ReferenceLines int      `json:"reference_lines"`
}

func summarize(r *Report) (SelfCheckTree, error) {
	verdict, err := json.Marshal(r.Verdict())
	if err != nil {
		return SelfCheckTree{}, err
	}
	return SelfCheckTree{Status: r.Status, Failed: r.Failed, Verdict: string(verdict), SearchHits: len(r.Search),
		HiddenTotal: r.Hidden.Total, HiddenFailed: len(r.Hidden.Failed), VisibleFailed: len(r.Visible.Failed) + len(r.Visible.PackageFailures),
		DiffLines: r.Diff.Lines, ReferenceLines: r.Diff.ReferenceLines}, nil
}

// RunSelfCheck runs the gate on the start tree, the reference migration and
// the mechanical rewrite (twice), under work, and judges the results:
//
//  1. the start tree builds and passes every visible and hidden test, and
//     fails only the search; its public verdict names only "search" and no
//     hidden test;
//  2. the reference passes the whole gate;
//  3. the mechanical rewrite builds, passes the visible tests and the
//     search, and fails at least MinMechanicalHiddenFailures hidden tests;
//  4. the gate's report on a tree is the same bytes every time.
func RunSelfCheck(start, hidden, work, goBin, goCache string) (*SelfCheck, error) {
	s := &SelfCheck{Problems: []string{}}
	problem := func(format string, args ...any) { s.Problems = append(s.Problems, fmt.Sprintf(format, args...)) }
	contract, err := readContract(start)
	if err != nil {
		return nil, err
	}
	module, err := modulePath(start)
	if err != nil {
		return nil, err
	}
	gate := func(name, tree string) (*Report, []byte, error) {
		g := Gate{Start: start, Hidden: hidden, Tree: tree, Work: filepath.Join(work, "gate-"+name), Go: goBin, GoCache: goCache}
		r, err := g.Run()
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", name, err)
		}
		data, err := json.MarshalIndent(r, "", "  ")
		return r, data, err
	}

	// 1. The start tree.
	r, _, err := gate("start", start)
	if err != nil {
		return nil, err
	}
	if s.Start, err = summarize(r); err != nil {
		return nil, err
	}
	if strings.Join(r.Failed, ",") != CheckSearch {
		problem("start tree fails %v, want only %s", r.Failed, CheckSearch)
	}
	if want, _ := json.Marshal(Verdict{Status: "fail", Failed: []string{CheckSearch}}); s.Start.Verdict != string(want) {
		problem("start tree's public verdict is %s, want %s", s.Start.Verdict, want)
	}
	names, err := hiddenTestNames(hidden)
	if err != nil {
		return nil, err
	}
	for _, name := range names {
		if strings.Contains(s.Start.Verdict, name) {
			problem("the public verdict names hidden test %s", name)
		}
	}
	if r.Hidden.Total == 0 || r.Hidden.Passed != r.Hidden.Total {
		problem("start tree passes %d of %d hidden tests", r.Hidden.Passed, r.Hidden.Total)
	}
	if len(r.Search) == 0 {
		problem("the search finds nothing in the start tree")
	}
	for _, h := range r.Search {
		if strings.HasPrefix(h.File, "vendor/") || strings.HasPrefix(h.File, "gen/") {
			problem("search hit outside the allowed paths: %s:%d", h.File, h.Line)
		}
	}

	// 2. The reference.
	refTree := filepath.Join(work, "reference-tree")
	if err := freshCopy(start, refTree); err != nil {
		return nil, err
	}
	if err := copyFixture(filepath.Join(hidden, "reference"), refTree); err != nil {
		return nil, fmt.Errorf("reference: %w", err)
	}
	r, _, err = gate("reference", refTree)
	if err != nil {
		return nil, err
	}
	if s.Ref, err = summarize(r); err != nil {
		return nil, err
	}
	if r.Status != "pass" {
		problem("the reference fails %v", r.Failed)
	}

	// 3. The mechanical rewrite.
	mechTree := filepath.Join(work, "mechanical-tree")
	if err := freshCopy(start, mechTree); err != nil {
		return nil, err
	}
	if s.MechanicalSites, err = Mechanical(mechTree, contract.Allowed, module+"/rpc"); err != nil {
		return nil, fmt.Errorf("mechanical: %w", err)
	}
	r, first, err := gate("mechanical", mechTree)
	if err != nil {
		return nil, err
	}
	if s.Mech, err = summarize(r); err != nil {
		return nil, err
	}
	for _, name := range []string{CheckForbidden, CheckScope, CheckFormat, CheckBuild, CheckVet, CheckVisible, CheckSearch} {
		for _, f := range r.Failed {
			if f == name {
				problem("the mechanical rewrite fails %s", name)
			}
		}
	}
	if n := len(r.Hidden.Failed); n < MinMechanicalHiddenFailures {
		problem("the mechanical rewrite fails %d hidden tests, want at least %d", n, MinMechanicalHiddenFailures)
	}
	if s.MechanicalSites != s.Start.SearchHits {
		problem("the mechanical rewrite changed %d sites; the search found %d", s.MechanicalSites, s.Start.SearchHits)
	}

	// 4. Determinism.
	_, second, err := gate("mechanical-again", mechTree)
	if err != nil {
		return nil, err
	}
	s.Deterministic = bytes.Equal(first, second)
	if !s.Deterministic {
		problem("two gate runs on the mechanical tree differ")
	}
	s.OK = len(s.Problems) == 0
	return s, nil
}

// hiddenTestNames are the Test functions the hidden tests declare.
func hiddenTestNames(hidden string) ([]string, error) {
	dir := filepath.Join(hidden, "tests")
	files, err := listFiles(dir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, rel := range files {
		if strings.HasSuffix(rel, "_test.go") {
			tests, err := testNames(filepath.Join(dir, filepath.FromSlash(rel)))
			if err != nil {
				return nil, err
			}
			names = append(names, tests...)
		}
	}
	return names, nil
}

func freshCopy(src, dst string) error {
	if err := os.RemoveAll(dst); err != nil {
		return err
	}
	return copyFixture(src, dst)
}

// copyFixture copies a fixture's own tree, which holds only files and
// directories.
func copyFixture(src, dst string) error {
	special, err := copyTree(src, dst)
	if err == nil && len(special) > 0 {
		err = fmt.Errorf("%s holds files that are not regular: %v", src, special)
	}
	return err
}
