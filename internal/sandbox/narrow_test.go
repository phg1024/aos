package sandbox

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// narrowTree is a tree with a read-only system directory and a writable
// workspace, each with a read-only mount inside, as eval5's S5 had
// (/opt/review under /opt) and as a review mount in a workspace would be.
func narrowTree(t *testing.T) (root string, p Policy, system []string) {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	for _, dir := range []string{"sys/other", "sys/review/bin", "ws/a", "ws/b/c", "ws/b/ro/sub", "ws/b/ro/rw", "outside", "tmp"} {
		if err := os.MkdirAll(filepath.Join(root, dir), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, file := range []string{"sys/file", "sys/review/bin/review-test", "ws/top.txt", "ws/b/d.txt", "ws/b/ro/x.txt", "outside/secret"} {
		if err := os.WriteFile(filepath.Join(root, file), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// A link in the workspace to outside it grants nothing through it, before or after.
	if err := os.Symlink(filepath.Join(root, "outside"), filepath.Join(root, "ws/b/link")); err != nil {
		t.Fatal(err)
	}
	in := func(rel string) string { return filepath.Join(root, rel) }
	p = Policy{
		Read:     []string{in("sys/review"), in("ws")},
		Write:    []string{in("ws"), in("ws/b/ro/rw")},
		ReadOnly: []string{in("sys/review"), in("ws/b/ro")},
		Temp:     in("tmp"),
	}
	return root, p, []string{in("sys")}
}

// Every path in the tree, and a few that are not there.
func treePaths(t *testing.T, root string) []string {
	t.Helper()
	var out []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		out = append(out, path)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return append(out, filepath.Join(root, "ws/new.txt"), filepath.Join(root, "ws/b/ro/new.txt"), filepath.Dir(root))
}

func TestNarrowingKeepsAMountReadOnlyAndGrantsNothingNew(t *testing.T) {
	root, p, system := narrowTree(t)
	in := func(rel string) string { return filepath.Join(root, rel) }
	before := landlockRules(p, system, nil, nil)
	after, err := narrowReadOnly(before, p.ReadOnly, os.ReadDir)
	if err != nil {
		t.Fatal(err)
	}
	// The way down to the mount: the write grant on these is gone, not narrowed;
	// what is left is the workspace's own read grant. A link is reached through
	// its target's rules, so it counts here too: it got no rule of its own.
	way := []string{in("ws"), in("ws/b"), in("ws/new.txt"), in("ws/b/link")}
	for _, path := range treePaths(t, root) {
		was, is := rightsAt(before, path), rightsAt(after, path)
		if is&^was != 0 {
			t.Errorf("%s: granted %b, which it did not have (%b)", path, is&^was, was)
		}
		switch {
		case path == in("ws/b/ro/rw") || within(in("ws/b/ro/rw"), path):
			if is != accessAll {
				t.Errorf("%s, a write root of its own inside the mount: %b, want everything", path, is)
			}
		case within(in("ws/b/ro"), path):
			if is != readRights {
				t.Errorf("%s, inside the read-only mount: %b, want only reading (%b)", path, is, readRights)
			}
		case slices.Contains(way, path):
			if is != readRights {
				t.Errorf("%s, on the way to the mount: %b, want only the read grant (%b)", path, is, readRights)
			}
		default:
			if is != was {
				t.Errorf("%s, beside the mount: %b, want what it had (%b)", path, is, was)
			}
		}
	}
	// The mount's siblings, by name.
	for _, sibling := range []string{"ws/a", "ws/top.txt", "ws/b/c", "ws/b/d.txt"} {
		if got := rightsAt(after, in(sibling)); got != accessAll {
			t.Errorf("sibling %s: %b, want everything", sibling, got)
		}
	}
	if got := rightsAt(after, in("outside/secret")); got != 0 {
		t.Errorf("through the link, outside the grant: %b", got)
	}
	for _, r := range after {
		if r.Path == in("ws/b/link") {
			t.Errorf("the link got a rule: %+v", r)
		}
	}
}

// eval5 S5: a read-only mount inside a system directory that grants only
// reading changes nothing, where checkABI used to refuse every run.
func TestAReadOnlyMountInAReadOnlyRootChangesNoRule(t *testing.T) {
	root, p, system := narrowTree(t)
	p.Write, p.ReadOnly = nil, []string{filepath.Join(root, "sys/review")}
	before := landlockRules(p, system, nil, nil)
	after, err := narrowReadOnly(before, p.ReadOnly, func(dir string) ([]os.DirEntry, error) {
		t.Fatalf("listed %s: nothing needed narrowing", dir)
		return nil, nil
	})
	if err != nil || !slices.Equal(after, before) {
		t.Fatalf("got %v %v, want the rules as they were", after, err)
	}
	if got := rightsAt(after, filepath.Join(root, "sys/review/bin/review-test")); got != readRights {
		t.Errorf("the mount: %b", got)
	}
}

func TestNarrowingTwoMountsUnderOneRoot(t *testing.T) {
	root, p, _ := narrowTree(t)
	in := func(rel string) string { return filepath.Join(root, rel) }
	p.ReadOnly = []string{in("ws/a"), in("ws/b/ro")}
	before := landlockRules(p, nil, nil, nil)
	after, err := narrowReadOnly(before, p.ReadOnly, os.ReadDir)
	if err != nil {
		t.Fatal(err)
	}
	for path, want := range map[string]uint64{
		in("ws/a"): readRights, in("ws/b/ro/x.txt"): readRights, in("ws/b/c"): accessAll,
		in("ws/top.txt"): accessAll, in("ws/b/ro/rw"): accessAll, in("ws"): readRights,
	} {
		if got := rightsAt(after, path); got != want {
			t.Errorf("%s: %b, want %b", path, got, want)
		}
	}
}

func TestNarrowingAMountThatIsNotThere(t *testing.T) {
	root, p, _ := narrowTree(t)
	in := func(rel string) string { return filepath.Join(root, rel) }
	p.ReadOnly = []string{in("ws/b/gone/deeper")}
	after, err := narrowReadOnly(landlockRules(p, nil, nil, nil), p.ReadOnly, os.ReadDir)
	if err != nil {
		t.Fatal(err)
	}
	if got := rightsAt(after, in("ws/b/c")); got != accessAll {
		t.Errorf("a sibling: %b", got)
	}
	if got := rightsAt(after, in("ws/b/gone/deeper")); got != readRights {
		t.Errorf("the missing mount: %b, want only the workspace's read grant", got)
	}
}

func TestNarrowingThatCannotListRefuses(t *testing.T) {
	root, p, _ := narrowTree(t)
	_, err := narrowReadOnly(landlockRules(p, nil, nil, nil), p.ReadOnly, func(dir string) ([]os.DirEntry, error) {
		return nil, fs.ErrPermission
	})
	if !errors.Is(err, ErrUnavailable) {
		t.Fatalf("got %v, want ErrUnavailable", err)
	}
	_ = root
}

// With no read grant of its own, the way down to a mount in a write root
// keeps nothing: Landlock has no rule for a directory alone.
func TestTheWayDownLosesAWriteOnlyGrant(t *testing.T) {
	root, p, _ := narrowTree(t)
	in := func(rel string) string { return filepath.Join(root, rel) }
	p.Read = nil
	after, err := narrowReadOnly(landlockRules(p, nil, nil, nil), p.ReadOnly, os.ReadDir)
	if err != nil {
		t.Fatal(err)
	}
	for path, want := range map[string]uint64{in("ws"): 0, in("ws/b"): 0, in("ws/b/c"): accessAll, in("ws/b/ro/x.txt"): readRights} {
		if got := rightsAt(after, path); got != want {
			t.Errorf("%s: %b, want %b", path, got, want)
		}
	}
}
