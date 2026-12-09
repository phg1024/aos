package tree

import (
	"os"
	"path/filepath"
	"testing"
)

func write(t *testing.T, root, rel, body string) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestCopyTakeDiff(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "src")
	write(t, src, "a.go", "a")
	write(t, src, "pkg/b.go", "b")
	write(t, src, "pkg/c.go", "c")
	if err := os.Symlink("a.go", filepath.Join(src, "link")); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "dst")
	if err := Copy(src, dst); err != nil {
		t.Fatal(err)
	}
	if err := Copy(src, dst); err == nil {
		t.Fatal("copied over an existing target")
	}
	base, err := Take(src)
	if err != nil {
		t.Fatal(err)
	}
	copied, _ := Take(dst)
	if base.Hash != copied.Hash || len(base.Files) != 4 || base.Files["link"] != "link:a.go" {
		t.Fatalf("%+v %+v", base, copied)
	}
	write(t, dst, "pkg/b.go", "B")
	write(t, dst, "pkg/new.go", "n")
	os.Remove(filepath.Join(dst, "pkg", "c.go"))
	now, _ := Take(dst)
	if now.Hash == base.Hash {
		t.Fatal("hash did not change")
	}
	changes := Diff(base, now)
	if len(changes) != 3 || changes[0].Path != "pkg/b.go" || changes[0].Base == "" || changes[0].New == "" ||
		changes[1].Path != "pkg/c.go" || changes[1].New != "" || changes[2].Path != "pkg/new.go" || changes[2].Base != "" {
		t.Fatalf("%+v", changes)
	}
	if sum, _ := FileSHA(filepath.Join(dst, "missing")); sum != "" {
		t.Fatal(sum)
	}
}

func TestCleanRelAndUnder(t *testing.T) {
	for _, bad := range []string{"", ".", "..", "../x", "/abs", "a/../.."} {
		if _, err := CleanRel(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	if p, err := CleanRel(" billing/./x/ "); err != nil || p != "billing/x" {
		t.Fatal(p, err)
	}
	if !Under("billing/a.go", "billing") || Under("billingx/a.go", "billing") || !Under("billing", "billing") {
		t.Fatal("under")
	}
}
