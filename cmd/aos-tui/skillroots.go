package main

import (
	"bufio"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// checkoutSkillRoots are the aos checkout's own skills/ directories, found without the workdir, so a
// session started anywhere still has the skills aos ships (the interactive agent always loads
// python-runner). Two places are tried, and only an aos checkout's skills/ that exists is returned:
//   - the source this binary was compiled from, as the compiler recorded it: go run, and go build or
//     go install on this machine (a -trimpath build records no absolute path, so it has none);
//   - the binary itself, symlinks resolved: <checkout>/aos-tui or <checkout>/bin/aos-tui, so a built
//     binary in the checkout finds them wherever it was built.
func checkoutSkillRoots() []string {
	_, source, _, _ := runtime.Caller(0)
	executable, err := os.Executable()
	if err != nil {
		executable = ""
	}
	return checkoutSkillRootsFrom(source, executable)
}

// checkoutSkillRootsFrom is checkoutSkillRoots for a given source file (this file's path,
// <checkout>/cmd/aos-tui/skillroots.go) and executable path.
func checkoutSkillRootsFrom(source, executable string) []string {
	var checkouts []string
	if filepath.IsAbs(source) {
		checkouts = append(checkouts, filepath.Dir(filepath.Dir(filepath.Dir(source))))
	}
	if executable != "" {
		if resolved, err := filepath.EvalSymlinks(executable); err == nil {
			executable = resolved
		}
		dir := filepath.Dir(executable)
		checkouts = append(checkouts, dir, filepath.Dir(dir))
	}
	var out []string
	for _, checkout := range checkouts {
		root := filepath.Join(checkout, "skills")
		if info, err := os.Stat(root); err == nil && info.IsDir() && isAOSCheckout(checkout) {
			out = append(out, filepath.Clean(root))
		}
	}
	return dedupeStrings(out)
}

// isAOSCheckout reports whether dir holds the aos module: its go.mod declares module aos.
func isAOSCheckout(dir string) bool {
	file, err := os.Open(filepath.Join(dir, "go.mod"))
	if err != nil {
		return false
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		fields := strings.Fields(scanner.Text())
		if len(fields) == 2 && fields[0] == "module" {
			return strings.Trim(fields[1], `"`) == "aos"
		}
	}
	return false
}
