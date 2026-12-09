package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// The Ch 16 dependency graph the agents read (ch16-smoke-2: the raw
// `go list -deps -json` of fleet, stdlib included, was too long for F1's
// supervisor to read except in pages). One entry per package of the
// module, from `go list -json ./...` and the gate's own search:
// its directory, the module packages it imports, where CONTRACT.json puts
// it, and its deprecated call sites in non-test and test files, counted as
// the check counts them. Relative paths only, so it says the same of the
// private copy it is built from and of the tree the agents see.

// GraphNote explains the graph's fields to its reader.
const GraphNote = "One entry per package of the module. dir: its directory, relative to the tree. imports: the " +
	"module's packages it imports (as dirs; standard library and vendored packages left out). contract: allowed " +
	"(may change), forbidden (named in CONTRACT.json's forbidden), or outside (neither, so it must not change " +
	"either). calls and test_calls: references to the deprecated functions in its non-test and test files, as the " +
	"check's search counts them (the search covers the allowed directories only)."

// Graph is the graph file.
type Graph struct {
	Module     string         `json:"module"`
	RPC        string         `json:"rpc"`
	Deprecated []string       `json:"deprecated"`
	Note       string         `json:"note"`
	Packages   []GraphPackage `json:"packages"`
}

// GraphPackage is one package of the module.
type GraphPackage struct {
	Dir       string   `json:"dir"`
	Imports   []string `json:"imports"`
	Contract  string   `json:"contract"`
	Calls     int      `json:"calls"`
	TestCalls int      `json:"test_calls"`
}

type listedPackage struct {
	ImportPath   string
	Dir          string
	Imports      []string
	GoFiles      []string
	CgoFiles     []string
	TestGoFiles  []string
	XTestGoFiles []string
}

// BuildGraph lists tree's packages with goBin (in place, as the check runs
// go) and searches their files.
func BuildGraph(tree, goBin string) (*Graph, error) {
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
	cmd := exec.Command(goBin, "list", "-json", "./...")
	cmd.Dir, cmd.Env = tree, inPlaceEnv(os.Environ())
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go list: %v: %s", err, clean(stderr.Bytes(), tree))
	}
	return graphFrom(tree, module, contract, bytes.NewReader(out))
}

func graphFrom(tree, module string, contract Contract, list io.Reader) (*Graph, error) {
	rpc := module + "/rpc"
	g := &Graph{Module: module, RPC: rpc, Deprecated: Deprecated, Note: GraphNote, Packages: []GraphPackage{}}
	inModule := func(path string) (string, bool) {
		if path == module {
			return ".", true
		}
		rest, ok := strings.CutPrefix(path, module+"/")
		return rest, ok
	}
	dec := json.NewDecoder(list)
	for {
		var p listedPackage
		if err := dec.Decode(&p); err == io.EOF {
			break
		} else if err != nil {
			return nil, fmt.Errorf("go list output: %w", err)
		}
		dir, ok := inModule(p.ImportPath)
		if !ok {
			continue
		}
		entry := GraphPackage{Dir: dir, Imports: []string{}, Contract: "outside"}
		switch {
		case underAny(dir, contract.Allowed):
			entry.Contract = "allowed"
		case underAny(dir, contract.Forbidden):
			entry.Contract = "forbidden"
		}
		for _, imp := range p.Imports {
			if d, ok := inModule(imp); ok {
				entry.Imports = append(entry.Imports, d)
			}
		}
		sort.Strings(entry.Imports)
		count := func(files []string) (int, error) {
			n := 0
			for _, name := range files {
				src, err := os.ReadFile(filepath.Join(tree, filepath.FromSlash(dir), name))
				if err != nil {
					return 0, err
				}
				n += len(searchFile(filepath.ToSlash(filepath.Join(dir, name)), src, rpc))
			}
			return n, nil
		}
		var err error
		if entry.Calls, err = count(append(append([]string{}, p.GoFiles...), p.CgoFiles...)); err != nil {
			return nil, err
		}
		if entry.TestCalls, err = count(append(append([]string{}, p.TestGoFiles...), p.XTestGoFiles...)); err != nil {
			return nil, err
		}
		g.Packages = append(g.Packages, entry)
	}
	sort.Slice(g.Packages, func(i, j int) bool { return g.Packages[i].Dir < g.Packages[j].Dir })
	return g, nil
}

// Encode writes the graph compactly: one package to a line.
func (g *Graph) Encode() ([]byte, error) {
	head, err := json.Marshal(struct {
		Module     string   `json:"module"`
		RPC        string   `json:"rpc"`
		Deprecated []string `json:"deprecated"`
		Note       string   `json:"note"`
	}{g.Module, g.RPC, g.Deprecated, g.Note})
	if err != nil {
		return nil, err
	}
	var b bytes.Buffer
	b.Write(head[:len(head)-1])
	b.WriteString(",\n\"packages\": [\n")
	for i, p := range g.Packages {
		line, err := json.Marshal(p)
		if err != nil {
			return nil, err
		}
		b.Write(line)
		if i < len(g.Packages)-1 {
			b.WriteByte(',')
		}
		b.WriteByte('\n')
	}
	b.WriteString("]}\n")
	return b.Bytes(), nil
}
