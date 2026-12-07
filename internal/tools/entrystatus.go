package tools

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"aos/internal/capability"
)

// The statuses a run of the entry gets when its status file says nothing of
// this call.
const (
	// EntryStatusNone: the call returned and the entry had not written its
	// status file since the call started. The file is absent, or it is the
	// one an earlier run left in a reused run directory. A run the entry
	// left in the background ends with the call (stopProcessGroup), so it
	// never writes one later; it is not read again either way.
	EntryStatusNone = "none"
	// EntryStatusUnknown: the file could not be found or read (Why says
	// why).
	EntryStatusUnknown = "unknown"
)

// maxEntryStatusFile bounds the status file read, and maxEntryStatus the
// status kept.
const (
	maxEntryStatusFile = 64 * 1024
	maxEntryStatus     = 32
)

// EntryOutcome is what the gpu_entry's own status file said about a run call
// of the entry (capability.EntryStatus), read when the call's processes had
// ended and before the call returned: Result.Entry, recorded, with Status
// shown to the agent as the result's entry_status.
//
// Known limit: another process that may write the run directory, such as a
// sibling agent, could write the file between the entry's exit and the
// read. The read comes right after the call's process group is reaped,
// before anything of the call is returned, so the window is that short, but
// it is not closed.
type EntryOutcome struct {
	Status string `json:"status"`
	// Normal is whether Status is one of the declaration's normal
	// statuses. It is false for none and unknown.
	Normal bool `json:"normal"`
	// File is the status file, when the line named it.
	File string `json:"file,omitempty"`
	// Why says why the status is none or unknown.
	Why string `json:"why,omitempty"`
}

// entryWatch is a run call of the entry whose status file is to be read when
// the call returns: the file, and the file as it was when the call started.
type entryWatch struct {
	status capability.EntryStatus
	file   string
	before os.FileInfo
	why    string
}

// watchEntryStatus starts watching command's status file, or returns nil
// when command does not run req's gpu_entry or the entry declares no status
// file. The run directory is read from the line as the shell would run it
// (entryRunDir), from the process's first mount; a file the process may not
// read is not read.
func (r *Runtime) watchEntryStatus(req Request, command string) *entryWatch {
	entry := req.CapabilitySet.GPUEntry
	if req.NoEntryStatus || entry == nil || entry.Status == nil || entry.Status.Problem() != "" {
		return nil
	}
	if gpuEntryLine(*entry, command, req.Mounts, os.Getenv("PATH"), gpuRunEnvironment()) != "" {
		return nil
	}
	watch := &entryWatch{status: *entry.Status}
	dir, why := entryRunDir(*entry, command, req.Mounts, mountRoot(req.Mounts))
	if why != "" {
		watch.why = why
		return watch
	}
	watch.file = filepath.Join(dir, entry.Status.File)
	if !r.evaluator.CanRead(watch.file, req.Mounts, req.CapabilitySet) {
		watch.why = fmt.Sprintf("%s is not readable by the run's process", watch.file)
		return watch
	}
	watch.before, _ = os.Stat(watch.file)
	return watch
}

// read is the call's EntryOutcome, once its processes have ended.
func (w *entryWatch) read(req Request, evaluator capability.Evaluator) *EntryOutcome {
	if w == nil {
		return nil
	}
	out := &EntryOutcome{Status: EntryStatusUnknown, File: w.file, Why: w.why}
	if w.why != "" {
		return out
	}
	after, err := os.Stat(w.file)
	switch {
	case os.IsNotExist(err):
		out.Status, out.Why = EntryStatusNone, "the entry wrote no status file during the call"
		return out
	case err != nil:
		out.Why = err.Error()
		return out
	case w.before != nil && os.SameFile(w.before, after) && w.before.ModTime().Equal(after.ModTime()) && w.before.Size() == after.Size():
		out.Status, out.Why = EntryStatusNone, "the status file is the one from before the call (a reused run directory)"
		return out
	case !after.Mode().IsRegular():
		out.Why = "the status file is not a regular file"
		return out
	}
	// The file as it resolves now must still be one the process may read.
	if resolved, err := filepath.EvalSymlinks(w.file); err != nil || !evaluator.CanRead(resolved, req.Mounts, req.CapabilitySet) {
		out.Why = "the status file does not resolve to a file the run's process may read"
		return out
	}
	status, why := readEntryStatus(w.file, w.status.Field)
	if why != "" {
		out.Why = why
		return out
	}
	out.Status, out.Why = status, ""
	out.Normal = slices.Contains(w.status.Normal, status)
	return out
}

// readEntryStatus is field's value in the JSON object in file: a plain word
// of at most maxEntryStatus bytes.
func readEntryStatus(file, field string) (string, string) {
	f, err := os.Open(file)
	if err != nil {
		return "", err.Error()
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxEntryStatusFile+1))
	if err != nil {
		return "", err.Error()
	}
	if len(data) > maxEntryStatusFile {
		return "", fmt.Sprintf("the status file is larger than %d bytes", maxEntryStatusFile)
	}
	var record map[string]any
	if err := json.Unmarshal(data, &record); err != nil {
		return "", "the status file is not a JSON object"
	}
	value, ok := record[field].(string)
	if !ok {
		return "", fmt.Sprintf("the status file has no string %q", field)
	}
	if value == "" || len(value) > maxEntryStatus || strings.IndexFunc(value, func(c rune) bool {
		return !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-' || c == '.')
	}) >= 0 {
		return "", fmt.Sprintf("the status file's %q is not a word of at most %d letters, digits, _ - or .", field, maxEntryStatus)
	}
	return value, ""
}

// entryRunDir is the run directory the entry's line passes with the
// declaration's RunDirFlag, absolute, as the shell will see it: the line's
// cd commands and variable assignments before the entry are followed, from
// cwd, and $NAME and $PWD expanded with them. Anything else ($HOME, $?, a
// cd it cannot follow) leaves the directory unknown, and why says so.
func entryRunDir(entry capability.GPUEntry, command string, mounts []capability.Mount, cwd string) (string, string) {
	commands, err := parseCommandLine(command, true)
	if err != nil {
		return "", "the command line has " + err.Error()
	}
	vars := map[string]string{}
	unknown := map[string]bool{}
	expand := func(word string) (string, string) {
		var b strings.Builder
		for i := 0; i < len(word); i++ {
			if word[i] != '$' {
				b.WriteByte(word[i])
				continue
			}
			j := i + 1
			for j < len(word) && (word[j] == '_' || word[j] >= 'a' && word[j] <= 'z' || word[j] >= 'A' && word[j] <= 'Z' || j > i+1 && word[j] >= '0' && word[j] <= '9') {
				j++
			}
			name := word[i+1 : j]
			value, known := vars[name]
			switch {
			case name == "PWD" && !known && !unknown[name]:
				value, known = cwd, true
			case unknown[name] || !known:
				return "", fmt.Sprintf("the word %s has $%s, which the line does not set", word, name)
			}
			b.WriteString(value)
			i = j - 1
		}
		return b.String(), ""
	}
	path := os.Getenv("PATH")
	env := gpuRunEnvironment()
	for _, simple := range commands {
		words := simple.Words
		helper, _ := gpuEntryHelper(entry, words, mounts, path, env)
		if helper {
			switch {
			case words[0] == "cd":
				if len(words) != 2 {
					return "", "a cd without one directory"
				}
				dir, why := expand(words[1])
				if why != "" {
					return "", why
				}
				if !filepath.IsAbs(dir) {
					dir = filepath.Join(cwd, dir)
				}
				cwd = filepath.Clean(dir)
			case strings.Contains(words[0], "="):
				for _, w := range words {
					name, value, _ := strings.Cut(w, "=")
					if expanded, why := expand(value); why == "" {
						vars[name] = expanded
						delete(unknown, name)
					} else {
						delete(vars, name)
						unknown[name] = true
					}
				}
			}
			continue
		}
		// The entry: its own arguments end at "--".
		for i, w := range words {
			if w == "--" {
				break
			}
			value, ok := "", false
			switch {
			case w == entry.Status.RunDirFlag && i+1 < len(words):
				value, ok = words[i+1], true
			case strings.HasPrefix(w, entry.Status.RunDirFlag+"="):
				value, ok = strings.TrimPrefix(w, entry.Status.RunDirFlag+"="), true
			}
			if !ok {
				continue
			}
			dir, why := expand(value)
			if why != "" {
				return "", why
			}
			if !filepath.IsAbs(dir) {
				dir = filepath.Join(cwd, dir)
			}
			return filepath.Clean(dir), ""
		}
		return "", fmt.Sprintf("the entry's command has no %s", entry.Status.RunDirFlag)
	}
	return "", "nothing on the command line runs the entry"
}
