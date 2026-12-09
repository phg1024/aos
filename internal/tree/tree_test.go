package tree

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"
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
	if base.Hash != copied.Hash || len(base.Files) != 3 {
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

// A symlink or a pipe is recorded, never followed or read, and a tree
// holding one is never copied.
func TestSymlinksAndSpecialFilesAreNamedNotFollowed(t *testing.T) {
	dir := t.TempDir()
	outside := filepath.Join(dir, "secret")
	write(t, dir, "secret", "s3cret")
	src := filepath.Join(dir, "src")
	write(t, src, "a.go", "a")
	if err := os.Symlink(outside, filepath.Join(src, "leak.go")); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(filepath.Join(src, "pipe"), 0o644); err != nil {
		t.Fatal(err)
	}
	snap, err := Take(src)
	if err != nil {
		t.Fatal(err)
	}
	if snap.Files["leak.go"] != "link:"+outside || snap.Files["pipe"] != "special:named pipe" || !Regular(snap.Files["a.go"]) ||
		Regular(snap.Files["leak.go"]) || Regular(snap.Files["pipe"]) || Regular("") {
		t.Fatalf("%+v", snap.Files)
	}
	if err := Copy(src, filepath.Join(dir, "dst")); !errors.Is(err, ErrNotRegular) {
		t.Fatalf("copied a tree with a symlink: %v", err)
	}
	// CopyFile never reads through a symlink, and never writes through one.
	if _, err := CopyFile(filepath.Join(src, "leak.go"), filepath.Join(dir, "out"), ""); !errors.Is(err, ErrNotRegular) {
		t.Fatalf("copied through a symlink: %v", err)
	}
	if _, err := os.Lstat(filepath.Join(dir, "out")); !os.IsNotExist(err) {
		t.Fatal("wrote the target's bytes")
	}
	target := filepath.Join(dir, "planted")
	if err := os.Symlink(outside, target); err != nil {
		t.Fatal(err)
	}
	if _, err := CopyFile(filepath.Join(src, "a.go"), target, ""); err != nil {
		t.Fatal(err)
	}
	if data, _ := os.ReadFile(outside); string(data) != "s3cret" {
		t.Fatalf("wrote through a symlink: %q", data)
	}
	if info, _ := os.Lstat(target); !info.Mode().IsRegular() {
		t.Fatal("the symlink at the target was not replaced")
	}
	// A pinned copy whose content differs writes nothing.
	pinned := filepath.Join(dir, "pinned")
	if _, err := CopyFile(filepath.Join(src, "a.go"), pinned, strings.Repeat("0", 64)); !errors.Is(err, ErrChanged) {
		t.Fatal(err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 3 { // secret, src, planted: no half copy, no temporary file
		var names []string
		for _, e := range entries {
			names = append(names, e.Name())
		}
		t.Fatalf("left behind: %v", names)
	}
}
