package main

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"aos/internal/skills"
)

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// A workdir outside any aos checkout, with no skills/ of its own and no sibling aos/, still loads
// python-runner from the checkout aos-tui comes from; --skill-dir roots still load too.
func TestInteractiveSpecOutsideTheCheckoutLoadsPythonRunner(t *testing.T) {
	checkout, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	workdir := filepath.Join(t.TempDir(), "playground")
	if err := os.Mkdir(workdir, 0o755); err != nil {
		t.Fatal(err)
	}
	extra := filepath.Join(t.TempDir(), "extra")
	writeFile(t, filepath.Join(extra, "notes", "SKILL.md"), "# Notes\n")

	spec, agent := loadInteractiveSpec("", "", "You are a test agent.", workdir, nil, []string{extra}, []string{"notes"})
	if !slices.Contains(spec.SkillRoots, filepath.Join(checkout, "skills")) {
		t.Fatalf("skill roots %v lack the checkout's %s", spec.SkillRoots, filepath.Join(checkout, "skills"))
	}
	for _, root := range []string{filepath.Join(workdir, "skills"), filepath.Join(filepath.Dir(workdir), "aos", "skills"), extra} {
		if !slices.Contains(spec.SkillRoots, root) {
			t.Fatalf("skill roots %v lack %s", spec.SkillRoots, root)
		}
	}
	docs, err := skills.NewRegistry(spec.SkillRoots).LoadMany(agent.Skills)
	if err != nil {
		t.Fatalf("load %v: %v", agent.Skills, err)
	}
	paths := map[string]string{}
	for _, doc := range docs {
		paths[doc.Name] = doc.Path
	}
	if want := filepath.Join(checkout, "skills", "python-runner", "SKILL.md"); paths["python-runner"] != want {
		t.Fatalf("python-runner from %q; want %q", paths["python-runner"], want)
	}
	if want := filepath.Join(extra, "notes", "SKILL.md"); paths["notes"] != want {
		t.Fatalf("notes from %q; want %q", paths["notes"], want)
	}
}

// The skill a session cannot find is named, with every root that was searched.
func TestInteractiveSkillNotFoundNamesTheSkillAndEveryRoot(t *testing.T) {
	workdir := filepath.Join(t.TempDir(), "playground")
	if err := os.Mkdir(workdir, 0o755); err != nil {
		t.Fatal(err)
	}
	spec, agent := loadInteractiveSpec("", "", "You are a test agent.", workdir, nil, nil, []string{"no-such-skill"})
	_, err := skills.NewRegistry(spec.SkillRoots).LoadMany(agent.Skills)
	if !errors.Is(err, skills.ErrSkillNotFound) {
		t.Fatalf("err = %v; want one that is ErrSkillNotFound", err)
	}
	if want := `skill "no-such-skill" not found in: ` + strings.Join(spec.SkillRoots, ", "); err.Error() != want {
		t.Fatalf("err = %q; want %q", err, want)
	}
}

// The checkout is found from the source path the compiler recorded, or from the binary (symlinks
// resolved) in the checkout or its bin/; only an aos checkout's existing skills/ counts.
func TestCheckoutSkillRootsFromTheSourceOrTheBinary(t *testing.T) {
	checkout, _ := filepath.EvalSymlinks(t.TempDir())
	writeFile(t, filepath.Join(checkout, "go.mod"), "module aos\n\ngo 1.26\n")
	writeFile(t, filepath.Join(checkout, "skills", "python-runner", "SKILL.md"), "# Python runner\n")
	writeFile(t, filepath.Join(checkout, "bin", "aos-tui"), "")
	skillsDir := filepath.Join(checkout, "skills")

	elsewhere, _ := filepath.EvalSymlinks(t.TempDir())
	link := filepath.Join(elsewhere, "aos-tui")
	if err := os.Symlink(filepath.Join(checkout, "bin", "aos-tui"), link); err != nil {
		t.Fatal(err)
	}
	other, _ := filepath.EvalSymlinks(t.TempDir())
	writeFile(t, filepath.Join(other, "go.mod"), "module example.com/other\n")
	writeFile(t, filepath.Join(other, "skills", "x", "SKILL.md"), "# X\n")
	writeFile(t, filepath.Join(other, "bin", "tool"), "")

	for _, tc := range []struct {
		name, source, executable string
		want                     []string
	}{
		{"go run: the recorded source", filepath.Join(checkout, "cmd", "aos-tui", "skillroots.go"), filepath.Join(elsewhere, "go-build", "exe", "aos-tui"), []string{skillsDir}},
		{"-trimpath build in bin/", "aos/cmd/aos-tui/skillroots.go", filepath.Join(checkout, "bin", "aos-tui"), []string{skillsDir}},
		{"binary at the checkout's top", "aos/cmd/aos-tui/skillroots.go", filepath.Join(checkout, "aos-tui"), []string{skillsDir}},
		{"symlink to the binary", "aos/cmd/aos-tui/skillroots.go", link, []string{skillsDir}},
		{"both agree", filepath.Join(checkout, "cmd", "aos-tui", "skillroots.go"), filepath.Join(checkout, "bin", "aos-tui"), []string{skillsDir}},
		{"not an aos checkout", "aos/cmd/aos-tui/skillroots.go", filepath.Join(other, "bin", "tool"), nil},
		{"nothing", "", "", nil},
	} {
		if got := checkoutSkillRootsFrom(tc.source, tc.executable); !slices.Equal(got, tc.want) {
			t.Errorf("%s: got %v; want %v", tc.name, got, tc.want)
		}
	}
}
