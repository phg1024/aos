package capability

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// GPUEntry is the one command a run may have the cards for (Set.GPUEntry):
//
//	<Interpreter> [a word of Flags ...] <Script> [arguments, redirections]
//
// The interpreter, its options and the script are written out, with no
// variable assignment before them and no expansion in them. The command line
// may hold this command once and, around it, only commands that start no
// program but the entry and Filters: cd, echo, an assignment to a variable
// not in the run's environment, and a filter such as tail reading its output
// (the caller, tools.gpuEntryMissing, reads the line). The interpreter and
// the script are matched where they really are:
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
	// Filters are programs, by absolute path, that may run beside the entry
	// on the same command line, such as /usr/bin/tail reading its output:
	// programs that start nothing and cannot use the card.
	Filters []string `json:"filters,omitempty"`
	// Status, when set, is where the entry records how a run ended, which the
	// run tool reads when a call of the entry returns (tools.EntryOutcome).
	Status *EntryStatus `json:"status,omitempty"`
}

// EntryStatus declares the entry's own record of how a run ended: the JSON
// file File in the directory the entry's RunDirFlag names, whose string
// field Field is the status (Ch 14's trainrun: --run-dir, exit.json,
// "status"). Normal are the statuses that are a normal end; any other is
// abnormal.
type EntryStatus struct {
	RunDirFlag string   `json:"run_dir_flag"`
	File       string   `json:"file"`
	Field      string   `json:"field"`
	Normal     []string `json:"normal,omitempty"`
}

// Problem is what is wrong with the declaration, or "".
func (s EntryStatus) Problem() string {
	switch {
	case !strings.HasPrefix(s.RunDirFlag, "-") || strings.ContainsAny(s.RunDirFlag, "= "):
		return fmt.Sprintf("run_dir_flag %q is not an option such as --run-dir", s.RunDirFlag)
	case s.File == "" || s.File != filepath.Base(s.File) || s.File == "." || s.File == "..":
		return fmt.Sprintf("file %q is not a file name", s.File)
	case s.Field == "":
		return "field is empty"
	}
	return ""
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

// FilterMismatch is why word, the first word of a simple command, does not
// name one of the entry's Filters for a run with these mounts, or "". An
// absolute word must name a filter, symlinks resolved, by a path that does not
// lie in a writable mount of the run, as written or resolved. A bare name is
// looked up on path (the run's PATH) as the shell will: the first directory
// holding it must name a filter's file, and no directory before or at it may
// be relative or lie in a writable mount, so nothing the run can write is
// found instead.
func (e GPUEntry) FilterMismatch(word, path string, mounts []Mount) string {
	if word == "" {
		return "no command"
	}
	if strings.Contains(word, "/") {
		if !filepath.IsAbs(word) {
			return fmt.Sprintf("the program %s is not an absolute path", word)
		}
		return e.filterFile(word, word, mounts)
	}
	for _, dir := range filepath.SplitList(path) {
		if dir == "" || !filepath.IsAbs(dir) {
			return fmt.Sprintf("the run's PATH has the relative directory %q before %s is found", dir, word)
		}
		if writable(dir, mounts) {
			return fmt.Sprintf("the run's PATH has %s, which the run can write, before %s is found", dir, word)
		}
		candidate := filepath.Join(dir, word)
		if info, err := os.Stat(candidate); err == nil && info.Mode().IsRegular() && info.Mode()&0o111 != 0 {
			return e.filterFile(word, candidate, mounts)
		}
	}
	return fmt.Sprintf("the program %s is not on the run's PATH", word)
}

// filterFile is why file (word, as found) is not one of the entry's Filters, or "".
func (e GPUEntry) filterFile(word, file string, mounts []Mount) string {
	got, err := filepath.EvalSymlinks(file)
	if err != nil {
		return fmt.Sprintf("the program %s cannot be resolved: %v", word, err)
	}
	if writable(filepath.Clean(file), mounts) || writable(got, mounts) {
		return fmt.Sprintf("the program %s lies where the run can write", word)
	}
	for _, filter := range e.Filters {
		if want, err := filepath.EvalSymlinks(filter); err == nil && filepath.IsAbs(filter) && want == got {
			return ""
		}
	}
	return fmt.Sprintf("the program %s is not the entry or one of the filters %v", word, e.Filters)
}

// writable is whether path, as written or resolved, lies in a mount the run
// may write.
func writable(path string, mounts []Mount) bool {
	for _, mount := range mounts {
		if mount.ReadOnly {
			continue
		}
		if lexicallyWithin(filepath.Clean(mount.HostPath), path) || lexicallyWithin(resolvePath(mount.HostPath), path) ||
			within(resolvePath(mount.HostPath), resolvePath(path)) {
			return true
		}
	}
	return false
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
