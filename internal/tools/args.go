package tools

import "sort"

// toolArgs lists the args each tool of this package reads. A call may hold
// no others: the runtime refuses one that does (runtime.ErrUnknownToolArgs).
var toolArgs = map[string][]string{
	"read_file":  {"path", "offset", "limit"},
	"write_file": {"path", "content"},
	"edit_file":  {"path", "old_text", "new_text", "replace_all"},
	"list_dir":   {"path"},
	"find_files": {"root", "pattern"},
	"run":        {"command", "timeout"},
	"web_search": {"query", "timeout"},
	"web_fetch":  {"url", "offset", "timeout"},
}

// Args returns, sorted, the args tool reads, and whether tool is one of this
// package's.
func Args(tool string) ([]string, bool) {
	args, ok := toolArgs[tool]
	if !ok {
		return nil, false
	}
	out := append([]string(nil), args...)
	sort.Strings(out)
	return out, true
}
