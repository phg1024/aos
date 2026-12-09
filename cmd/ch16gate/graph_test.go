package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The graph of each fixture's start tree: every module package once, no
// standard library or vendored package, imports inside the module only,
// the contract's word for each, and deprecated counts that add up to the
// check's own search over the allowed directories. It is small (Book: about
// 4 KB for fleet), valid JSON, names no absolute path, and is the same
// built twice.
func TestGraphOfTheStartTrees(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	for _, name := range []string{"fleet", "fleet-dev"} {
		t.Run(name, func(t *testing.T) {
			start, _ := namedFixture(t, name)
			work := t.TempDir()
			t.Setenv("GOCACHE", filepath.Join(work, "cache"))
			t.Setenv("XDG_CONFIG_HOME", filepath.Join(work, "config"))
			tree := filepath.Join(work, "tree")
			if err := copyFixture(start, tree); err != nil {
				t.Fatal(err)
			}
			before := treeFiles(t, tree)
			g, err := BuildGraph(tree, "go")
			if err != nil {
				t.Fatal(err)
			}
			data, err := g.Encode()
			if err != nil {
				t.Fatal(err)
			}
			again, _ := BuildGraph(tree, "go")
			data2, _ := again.Encode()
			if string(data) != string(data2) || len(data) > 4096 || strings.Contains(string(data), work) {
				t.Fatalf("%d bytes, deterministic %v:\n%s", len(data), string(data) == string(data2), data)
			}
			var decoded Graph
			if err := json.Unmarshal(data, &decoded); err != nil || len(decoded.Packages) != len(g.Packages) {
				t.Fatalf("decode: %v", err)
			}
			contract, _ := readContract(tree)
			seen := map[string]bool{}
			allowedCalls := 0
			for _, p := range g.Packages {
				if seen[p.Dir] || strings.HasPrefix(p.Dir, "vendor") {
					t.Errorf("package %s twice or vendored", p.Dir)
				}
				seen[p.Dir] = true
				want := "outside"
				if underAny(p.Dir, contract.Allowed) {
					want = "allowed"
					allowedCalls += p.Calls + p.TestCalls
				} else if underAny(p.Dir, contract.Forbidden) {
					want = "forbidden"
				}
				if p.Contract != want {
					t.Errorf("%s: contract %s, want %s", p.Dir, p.Contract, want)
				}
				for _, imp := range p.Imports {
					if !seen[imp] && !hasDir(g, imp) {
						t.Errorf("%s imports %s, not a package of the module", p.Dir, imp)
					}
				}
			}
			for _, allowed := range contract.Allowed {
				if !seen[allowed] {
					t.Errorf("allowed %s is not in the graph", allowed)
				}
			}
			hits, err := search(tree, contract.Allowed, g.RPC)
			if err != nil || allowedCalls != len(hits) || allowedCalls == 0 {
				t.Fatalf("graph counts %d in allowed packages, the search %d (%v)", allowedCalls, len(hits), err)
			}
			if after := treeFiles(t, tree); len(after) != len(before) {
				t.Fatal("the graph wrote into the tree")
			}
		})
	}
}

func hasDir(g *Graph, dir string) bool {
	for _, p := range g.Packages {
		if p.Dir == dir {
			return true
		}
	}
	return false
}

// A package's counts split non-test from test files, and a dot import or
// a renamed import is counted as the search counts it.
func TestGraphCountsLikeTheSearch(t *testing.T) {
	tree := t.TempDir()
	files := map[string]string{
		"a/a.go":      "package a\n\nimport r \"m/rpc\"\n\nvar _ = r.CallTimeout\nvar _ = r.CallRetry\n",
		"a/a_test.go": "package a\n\nimport . \"m/rpc\"\n\nvar _ = CallRetry\n",
		"b/b.go":      "package b\n\nimport _ \"m/a\"\n",
	}
	for rel, body := range files {
		os.MkdirAll(filepath.Join(tree, filepath.Dir(rel)), 0o755)
		os.WriteFile(filepath.Join(tree, rel), []byte(body), 0o644)
	}
	list := `{"ImportPath":"m/a","Imports":["m/rpc","fmt"],"GoFiles":["a.go"],"TestGoFiles":["a_test.go"]}
{"ImportPath":"m/b","Imports":["m/a"],"GoFiles":["b.go"]}
{"ImportPath":"fmt","Standard":true}
{"ImportPath":"example.org/backoff","Dir":"vendor/example.org/backoff"}`
	g, err := graphFrom(tree, "m", Contract{Allowed: []string{"a"}, Forbidden: []string{"rpc"}}, strings.NewReader(list))
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Packages) != 2 {
		t.Fatalf("%+v", g.Packages)
	}
	a, b := g.Packages[0], g.Packages[1]
	if a.Dir != "a" || a.Contract != "allowed" || a.Calls != 2 || a.TestCalls != 1 || strings.Join(a.Imports, ",") != "rpc" {
		t.Errorf("a %+v", a)
	}
	if b.Dir != "b" || b.Contract != "outside" || b.Calls != 0 || strings.Join(b.Imports, ",") != "a" {
		t.Errorf("b %+v", b)
	}
}
