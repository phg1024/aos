// Command ch16gate is Ch 16's hidden gate: it judges a migrated tree of a
// fixture against the fixture's start tree, its contract, its hidden tests
// and its reference migration. It runs outside every sandbox, on a private
// copy of the tree, and never writes into the tree it judges.
//
//	ch16gate check -start DIR -hidden DIR -tree DIR -work DIR -report FILE -verdict FILE
//	ch16gate selfcheck -start DIR -hidden DIR -work DIR [-report FILE]
//	ch16gate mechanical -start DIR -tree DIR
//
// check writes the full report (for the chapter's scores, never shown to
// an agent) and the public verdict (status and failed check names), and
// exits 0 whether the tree passed or not; 2 means the gate itself failed.
// selfcheck exits 1 when the fixture does not prove what it must.
// mechanical rewrites -tree in place with the non-agent baseline.
//
// The go commands run with GOTOOLCHAIN=local, the vendored modules only,
// no network, cgo off and a cache under -work; -go names the toolchain.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	switch os.Args[1] {
	case "check":
		check(os.Args[2:])
	case "selfcheck":
		selfcheck(os.Args[2:])
	case "mechanical":
		mechanical(os.Args[2:])
	case "visible":
		visible(os.Args[2:])
	case "graph":
		graph(os.Args[2:])
	default:
		usage()
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: ch16gate check|selfcheck|mechanical|visible|graph [flags]")
	os.Exit(2)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "ch16gate:", err)
	os.Exit(2)
}

func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

func check(args []string) {
	fs := flag.NewFlagSet("check", flag.ExitOnError)
	g := Gate{}
	fs.StringVar(&g.Start, "start", "", "the fixture's start tree")
	fs.StringVar(&g.Hidden, "hidden", "", "the fixture's hidden directory (tests/, reference/)")
	fs.StringVar(&g.Tree, "tree", "", "the tree to judge")
	fs.StringVar(&g.Work, "work", "", "a scratch directory the gate owns")
	fs.StringVar(&g.Go, "go", "go", "the go command")
	report := fs.String("report", "", "where to write the full report")
	verdict := fs.String("verdict", "", "where to write the public verdict")
	_ = fs.Parse(args)
	if g.Start == "" || g.Hidden == "" || g.Tree == "" || g.Work == "" || *report == "" || *verdict == "" {
		fail(fmt.Errorf("check needs -start, -hidden, -tree, -work, -report and -verdict"))
	}
	r, err := g.Run()
	if err != nil {
		fail(err)
	}
	if err := writeJSON(*report, r); err != nil {
		fail(err)
	}
	if err := writeJSON(*verdict, r.Verdict()); err != nil {
		fail(err)
	}
	fmt.Println(r.Status)
}

func selfcheck(args []string) {
	fs := flag.NewFlagSet("selfcheck", flag.ExitOnError)
	start := fs.String("start", "", "the fixture's start tree")
	hidden := fs.String("hidden", "", "the fixture's hidden directory")
	work := fs.String("work", "", "a scratch directory")
	goBin := fs.String("go", "go", "the go command")
	report := fs.String("report", "", "where to write the result (default stdout)")
	_ = fs.Parse(args)
	if *start == "" || *hidden == "" || *work == "" {
		fail(fmt.Errorf("selfcheck needs -start, -hidden and -work"))
	}
	s, err := RunSelfCheck(*start, *hidden, *work, *goBin, "")
	if err != nil {
		fail(err)
	}
	if *report != "" {
		if err := writeJSON(*report, s); err != nil {
			fail(err)
		}
	} else {
		data, _ := json.MarshalIndent(s, "", "  ")
		fmt.Println(string(data))
	}
	if !s.OK {
		os.Exit(1)
	}
}

func mechanical(args []string) {
	fs := flag.NewFlagSet("mechanical", flag.ExitOnError)
	start := fs.String("start", "", "the fixture's start tree (for its contract and module)")
	tree := fs.String("tree", "", "the tree to rewrite in place")
	_ = fs.Parse(args)
	if *start == "" || *tree == "" {
		fail(fmt.Errorf("mechanical needs -start and -tree"))
	}
	contract, err := readContract(*start)
	if err != nil {
		fail(err)
	}
	module, err := modulePath(*start)
	if err != nil {
		fail(err)
	}
	n, err := Mechanical(*tree, contract.Allowed, module+"/rpc")
	if err != nil {
		fail(err)
	}
	fmt.Println(n, "sites rewritten")
}

// visible is the agents' check: build, vet, the visible tests and the
// search, on a tree in place. Exit 0 when all pass, 1 when any fails, 2 when
// it cannot run.
func visible(args []string) {
	fs := flag.NewFlagSet("visible", flag.ExitOnError)
	tree := fs.String("tree", ".", "the tree to check, in place")
	goBin := fs.String("go", "go", "the go command")
	asJSON := fs.Bool("json", false, "print the report as JSON")
	_ = fs.Parse(args)
	r, err := RunVisible(*tree, *goBin)
	if err != nil {
		fail(err)
	}
	if *asJSON {
		data, _ := json.MarshalIndent(r, "", "  ")
		fmt.Println(string(data))
	} else {
		r.Print(os.Stdout)
	}
	if r.Status != "pass" {
		os.Exit(1)
	}
}

// graph writes the module's package graph (graph.go) for the agents: the
// driver runs it on a private copy of the start tree before a run.
func graph(args []string) {
	fs := flag.NewFlagSet("graph", flag.ExitOnError)
	tree := fs.String("tree", ".", "the tree")
	goBin := fs.String("go", "go", "the go command")
	out := fs.String("out", "", "the graph file (required)")
	_ = fs.Parse(args)
	if *out == "" {
		usage()
	}
	g, err := BuildGraph(*tree, *goBin)
	if err != nil {
		fail(err)
	}
	data, err := g.Encode()
	if err != nil {
		fail(err)
	}
	if err := os.WriteFile(*out, data, 0o644); err != nil {
		fail(err)
	}
}
