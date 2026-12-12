package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRepoRootIsTheCheckoutNotAUsersHome(t *testing.T) {
	t.Setenv("AOS_ROOT", "")
	root := repoRoot()
	if _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil {
		t.Fatalf("repoRoot() = %q, which holds no go.mod", root)
	}
	if want, _ := filepath.Abs(filepath.Join("..", "..")); root != want {
		t.Fatalf("repoRoot() = %q, want the checkout %q", root, want)
	}
	t.Setenv("AOS_ROOT", "/srv/aos")
	if root := repoRoot(); root != "/srv/aos" {
		t.Fatalf("with AOS_ROOT set, repoRoot() = %q", root)
	}
}
