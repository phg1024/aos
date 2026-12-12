package sandbox

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Landlock's filesystem rights (uapi/linux/landlock.h). They live here, not in
// sandbox_linux.go, so the rule set a policy becomes, and its narrowing, can be
// built and tested on any platform; only Linux applies them.
const (
	accessExecute    = 1 << 0
	accessWriteFile  = 1 << 1
	accessReadFile   = 1 << 2
	accessReadDir    = 1 << 3
	accessRemoveDir  = 1 << 4
	accessRemoveFile = 1 << 5
	accessMakeChar   = 1 << 6
	accessMakeDir    = 1 << 7
	accessMakeReg    = 1 << 8
	accessMakeSock   = 1 << 9
	accessMakeFifo   = 1 << 10
	accessMakeBlock  = 1 << 11
	accessMakeSym    = 1 << 12
	accessRefer      = 1 << 13
	accessTruncate   = 1 << 14
	accessIoctlDev   = 1 << 15

	// accessAll is every right this package knows; restrict masks it down to
	// what the kernel handles.
	accessAll = 1<<16 - 1
	// readRights are a read grant's: run, read and list.
	readRights = accessExecute | accessReadFile | accessReadDir
	// deviceRights are a device file's: read, write and drive it.
	deviceRights = readRights | accessWriteFile | accessTruncate | accessIoctlDev
)

// maxNarrowedRules bounds the rules narrowing may produce: past it the policy
// is refused rather than applied one directory entry at a time.
const maxNarrowedRules = 8192

// rule is one Landlock path-beneath rule: Rights on Path and everything below
// it. NoFollow opens Path without following a final symlink; narrowing sets it
// on the entries it lists, so a link swapped in after the listing grants only
// the link itself, never its target.
type rule struct {
	Path     string
	Rights   uint64
	NoFollow bool
}

// landlockRules are the rules a policy becomes, in the order restrict adds
// them: read on the system, toolchain and Read roots; read, write and ioctl on
// the standard devices and the policy's Devices (and write on /proc with a
// device); everything on /dev/shm with SharedMemory, and on the scratch
// directory and the Write roots. ReadOnly and Hidden add no rule: see
// narrowReadOnly and checkABI.
func landlockRules(p Policy, system, toolchain, standardDevices []string) []rule {
	var out []rule
	for _, path := range append(append(append([]string{}, system...), toolchain...), p.Read...) {
		out = append(out, rule{Path: path, Rights: readRights})
	}
	for _, path := range append(append([]string{}, standardDevices...), p.Devices...) {
		out = append(out, rule{Path: path, Rights: deviceRights})
	}
	if len(p.Devices) > 0 {
		// See restrict: CUDA names its threads under /proc/self/task.
		out = append(out, rule{Path: "/proc", Rights: readRights | accessWriteFile | accessTruncate})
	}
	if p.SharedMemory {
		out = append(out, rule{Path: SharedMemoryDir, Rights: accessAll})
	}
	for _, path := range append([]string{p.Temp}, p.Write...) {
		out = append(out, rule{Path: path, Rights: accessAll})
	}
	return out
}

// narrowReadOnly makes every ReadOnly root read-only under Landlock, which
// cannot take a right away below a rule that grants it: a rule on a strict
// ancestor of a read-only root that grants more than readRights is replaced by
// the same rights on each entry of that ancestor, and of each directory down to
// the root's parent, except the one on the way to the root; the root itself
// gets the rule's read rights. So the root's siblings, and everything else the
// rule covered, keep what they had; the root keeps only reading; and nothing
// is granted that was not before. What the replaced rule covered and no entry
// does is lost: the ancestors on the way themselves (listing them, or creating
// a new entry directly in them), and entries made after the listing. A rule
// that grants only reading needs no change, so a read-only mount inside a
// read-only root (a system directory, say) leaves the rules as they are.
// Symbolic links listed get no rule: reaching through one is decided by its
// target's rules, before and after. list is os.ReadDir outside tests; a
// directory it cannot list refuses the policy.
func narrowReadOnly(rules []rule, readOnly []string, list func(string) ([]os.DirEntry, error)) ([]rule, error) {
	out := append([]rule(nil), rules...)
	for changed := true; changed; {
		changed = false
	scan:
		for i, r := range out {
			for _, root := range readOnly {
				if r.Path == root || !within(r.Path, root) || r.Rights&^readRights == 0 {
					continue
				}
				split, err := splitRule(r, root, readRights, list)
				if err != nil {
					return nil, err
				}
				out = append(append(append([]rule(nil), out[:i]...), split...), out[i+1:]...)
				if len(out) > maxNarrowedRules {
					return nil, fmt.Errorf("%w: keeping %s read-only inside %s needs more than %d rules", ErrUnavailable, root, r.Path, maxNarrowedRules)
				}
				changed = true
				break scan
			}
		}
	}
	return out, nil
}

// splitRule replaces r, a rule on a strict ancestor of root, by r's rights on
// every entry from r's path down to root's parent that is not on the way to
// root, and r's rights within keep on root itself.
func splitRule(r rule, root string, keep uint64, list func(string) ([]os.DirEntry, error)) ([]rule, error) {
	rel, err := filepath.Rel(r.Path, root)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	var out []rule
	dir := r.Path
	for _, step := range strings.Split(rel, string(filepath.Separator)) {
		entries, err := list(dir)
		if err != nil {
			return nil, fmt.Errorf("%w: read-only %s lies inside %s, and narrowing that grant could not list %s: %v", ErrUnavailable, root, r.Path, dir, err)
		}
		found := false
		for _, entry := range entries {
			if entry.Name() == step {
				found = true
				continue
			}
			if entry.Type()&os.ModeSymlink != 0 {
				continue
			}
			out = append(out, rule{Path: filepath.Join(dir, entry.Name()), Rights: r.Rights, NoFollow: true})
		}
		if !found {
			return out, nil // the root is not there: nothing below to keep it from
		}
		dir = filepath.Join(dir, step)
	}
	if rights := r.Rights & keep; rights != 0 {
		out = append(out, rule{Path: root, Rights: rights, NoFollow: true})
	}
	return out, nil
}

// rightsAt is what rules grant at path, as Landlock combines them: the union
// of every rule on path or above it.
func rightsAt(rules []rule, path string) uint64 {
	var rights uint64
	for _, r := range rules {
		if within(r.Path, path) {
			rights |= r.Rights
		}
	}
	return rights
}
