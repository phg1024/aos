package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// treeFiles is every file under dir with its bytes.
func treeFiles(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		data, err := os.ReadFile(path)
		out[path] = string(data)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// The agents' check sees what the gate's checks 4-6 and 8 see, in place:
// the start tree fails only the search; the mechanical rewrite passes; a
// failing visible test is named with its output. It writes nothing in the
// tree.
func TestVisibleCheckInPlace(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the go toolchain")
	}
	start, _ := namedFixture(t, "fleet-dev")
	work := t.TempDir()
	t.Setenv("GOCACHE", filepath.Join(work, "cache"))
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(work, "config"))
	t.Setenv("GOFLAGS", "-mod=mod") // forced back to the gate's settings
	tree := filepath.Join(work, "tree")
	if err := copyFixture(start, tree); err != nil {
		t.Fatal(err)
	}
	before := treeFiles(t, tree)

	r, err := RunVisible(tree, "go")
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != "fail" || !slices.Equal(r.Failed, []string{CheckSearch}) || len(r.Search) != 14 {
		t.Fatalf("start: %+v", r)
	}
	var out bytes.Buffer
	r.Print(&out)
	if !strings.Contains(out.String(), "check: fail (search)") || !strings.Contains(out.String(), "14 deprecated references") ||
		strings.Contains(out.String(), work) {
		t.Fatalf("start printed:\n%s", out.String())
	}
	if after := treeFiles(t, tree); len(after) != len(before) {
		t.Fatalf("the check wrote into the tree: %d files, was %d", len(after), len(before))
	}

	contract, _ := readContract(start)
	module, _ := modulePath(start)
	if _, err := Mechanical(tree, contract.Allowed, module+"/rpc"); err != nil {
		t.Fatal(err)
	}
	if r, err = RunVisible(tree, "go"); err != nil || r.Status != "pass" {
		t.Fatalf("mechanical: %+v %v", r, err)
	}

	failing := "package orders\n\nimport \"testing\"\n\nfunc TestPlanted(t *testing.T) { t.Fatal(\"planted failure\") }\n"
	if err := os.WriteFile(filepath.Join(tree, "orders", "planted_test.go"), []byte(failing), 0o644); err != nil {
		t.Fatal(err)
	}
	if r, err = RunVisible(tree, "go"); err != nil || !slices.Equal(r.Failed, []string{CheckVisible}) {
		t.Fatalf("planted: %+v %v", r, err)
	}
	out.Reset()
	r.Print(&out)
	if !strings.Contains(out.String(), "FAIL "+module+"/orders.TestPlanted") || !strings.Contains(out.String(), "planted failure") {
		t.Fatalf("planted printed:\n%s", out.String())
	}
}

func TestInPlaceEnvForcesTheModuleSettings(t *testing.T) {
	env := inPlaceEnv([]string{"GOFLAGS=-mod=mod", "GOCACHE=/c", "GOTOOLCHAIN=auto", "PATH=/bin"})
	if !slices.Contains(env, "GOCACHE=/c") || !slices.Contains(env, "PATH=/bin") || !slices.Contains(env, "GOFLAGS=-mod=vendor") ||
		slices.Contains(env, "GOFLAGS=-mod=mod") || slices.Contains(env, "GOTOOLCHAIN=auto") {
		t.Fatal(env)
	}
}
