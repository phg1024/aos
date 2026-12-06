package capability

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
)

// GPUEntry is the one command a run may have the cards for (Set.GPUEntry):
//
//	<Interpreter> [a word of Flags ...] <Script> [arguments, redirections]
//
// as a single simple command, with nothing around it: no "|", "&&", ";", no
// variable assignment before it, no quotes or expansions (the caller parses
// the command line with tools.ParseCommandLine's allowlist grammar). The
// interpreter and the script are matched where they really are:
//   - each word must be absolute and name the same file as the entry's path,
//     symlinks resolved, so a copy elsewhere does not match;
//   - each word, as written, and the file it resolves to, must lie in a
//     read-only mount of the run, so a symlink or a directory link placed in
//     writable space does not match, and nothing the run can write is on the
//     path between the check and the exec.
type GPUEntry struct {
	// Name is what a refusal calls the entry ("trainrun"); the script's path if empty.
	Name        string   `json:"name,omitempty"`
	Interpreter string   `json:"interpreter"`
	Script      string   `json:"script"`
	Flags       []string `json:"flags,omitempty"`
}

// firstEntry is a, or b when a names none.
func firstEntry(a, b *GPUEntry) *GPUEntry {
	if a != nil {
		return a
	}
	return b
}

// Label is how a refusal names the entry.
func (e GPUEntry) Label() string {
	if e.Name != "" {
		return e.Name
	}
	return e.Script
}

// Mismatch is why words (one simple command's words) are not the entry's
// command for a run with these mounts, or "" when they are.
func (e GPUEntry) Mismatch(words []string, mounts []Mount) string {
	if len(words) == 0 {
		return "no command"
	}
	if why := e.trusted("interpreter", words[0], e.Interpreter, mounts); why != "" {
		return why
	}
	i := 1
	for i < len(words) && strings.HasPrefix(words[i], "-") {
		if !slices.Contains(e.Flags, words[i]) {
			return fmt.Sprintf("the interpreter option %s is not one of %v", words[i], e.Flags)
		}
		i++
	}
	if i == len(words) {
		return "no script after the interpreter"
	}
	return e.trusted("script", words[i], e.Script, mounts)
}

// trusted is why word does not name want from a read-only mount, or "".
func (e GPUEntry) trusted(what, word, want string, mounts []Mount) string {
	if !filepath.IsAbs(word) {
		return fmt.Sprintf("the %s %s is not an absolute path", what, word)
	}
	if !filepath.IsAbs(want) {
		return fmt.Sprintf("the entry's %s %s is not an absolute path", what, want)
	}
	got, err := filepath.EvalSymlinks(word)
	if err != nil {
		return fmt.Sprintf("the %s %s cannot be resolved: %v", what, word, err)
	}
	target, err := filepath.EvalSymlinks(want)
	if err != nil || got != target {
		return fmt.Sprintf("the %s %s is not %s", what, word, want)
	}
	if !inReadOnlyMountAsWritten(filepath.Clean(word), mounts) || !InReadOnlyMount(got, mounts) {
		return fmt.Sprintf("the %s %s does not lie in a read-only mount", what, word)
	}
	return ""
}

// inReadOnlyMountAsWritten is whether path, as written, lies in a read-only
// mount, its root taken as written or resolved: no part of the path below the
// mount's root is the run's to change.
func inReadOnlyMountAsWritten(path string, mounts []Mount) bool {
	for _, mount := range mounts {
		if !mount.ReadOnly {
			continue
		}
		// As strings: a component of path that is a link the run placed must not count as the mount.
		if lexicallyWithin(filepath.Clean(mount.HostPath), path) || lexicallyWithin(resolvePath(mount.HostPath), path) {
			return true
		}
	}
	return false
}
