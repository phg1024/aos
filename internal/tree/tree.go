// Package tree copies, hashes and compares directory trees, for worker
// copies and their patches (Ch 16 G3, G5). Standard library only; no git.
package tree

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
)

// Snapshot is a tree's regular files by slash path, each with its sha256,
// and Hash, which names the whole: the sha256 of the sorted "path\x00sha\n"
// lines. A symlink is recorded as "link:" and its target, and any other
// file that is not regular as "special:" and its type: never followed or
// read, so a patch can name them as violations.
type Snapshot struct {
	Hash  string            `json:"hash"`
	Files map[string]string `json:"files"`
}

// Copy copies src's files and directories into dst, which must not exist
// yet. Modes are kept; times are not. On any error dst is removed. A tree with a symlink or any other
// file that is not regular is refused, not copied: the trees this copies
// hold only files and directories.
func Copy(src, dst string) error {
	if _, err := os.Lstat(dst); err == nil {
		return fmt.Errorf("tree: copy target %s exists", dst)
	}
	err := filepath.WalkDir(src, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, path)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)
		info, err := d.Info()
		if err != nil {
			return err
		}
		switch {
		case d.IsDir():
			return os.MkdirAll(target, info.Mode().Perm()|0o700)
		case info.Mode().IsRegular():
			_, err := CopyFile(path, target, "")
			return err
		}
		return fmt.Errorf("%w: %s is %s", ErrNotRegular, path, kind(info.Mode()))
	})
	if err != nil {
		// Nothing half-copied is left for anyone to use.
		return errors.Join(err, os.RemoveAll(dst))
	}
	return nil
}

// ErrNotRegular is a path that is a symlink or another file that is not
// regular where only a regular file may be; ErrChanged a file whose
// content is not the sha256 it was expected to have.
var (
	ErrNotRegular = errors.New("tree: not a regular file")
	ErrChanged    = errors.New("tree: file changed")
)

func kind(mode fs.FileMode) string {
	switch {
	case mode&fs.ModeSymlink != 0:
		return "a symlink"
	case mode.IsDir():
		return "a directory"
	case mode&fs.ModeNamedPipe != 0:
		return "a named pipe"
	case mode&fs.ModeSocket != 0:
		return "a socket"
	case mode&fs.ModeDevice != 0:
		return "a device"
	}
	return "not a regular file"
}

// OpenRegular opens path for reading only if it is a regular file, never
// through a symlink at its last component, and only if the file opened is
// the one checked: Lstat, open with O_NOFOLLOW (and O_NONBLOCK, so a pipe
// swapped in cannot block), then fstat and compare.
func OpenRegular(path string) (*os.File, fs.FileInfo, error) {
	before, err := os.Lstat(path)
	if err != nil {
		return nil, nil, err
	}
	if !before.Mode().IsRegular() {
		return nil, nil, fmt.Errorf("%w: %s is %s", ErrNotRegular, path, kind(before.Mode()))
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		if errors.Is(err, syscall.ELOOP) {
			return nil, nil, fmt.Errorf("%w: %s became a symlink", ErrNotRegular, path)
		}
		return nil, nil, err
	}
	after, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	if !after.Mode().IsRegular() || !os.SameFile(before, after) {
		f.Close()
		return nil, nil, fmt.Errorf("%w: %s changed while it was opened", ErrNotRegular, path)
	}
	return f, after, nil
}

// CopyFile copies the regular file src to dst, creating dst's directory,
// and returns the content's sha256. src is opened with OpenRegular, so a
// symlink is never followed. The content is hashed as it is written to a
// temporary file beside dst; when want is not empty and the hash differs,
// nothing is written and the error is ErrChanged. Otherwise the temporary
// file is renamed over dst, which replaces a symlink at dst rather than
// writing through it. The mode is src's.
func CopyFile(src, dst, want string) (string, error) {
	in, info, err := OpenRegular(src)
	if err != nil {
		return "", err
	}
	defer in.Close()
	dir := filepath.Dir(dst)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	out, err := os.CreateTemp(dir, ".tree-copy-*")
	if err != nil {
		return "", err
	}
	tmp := out.Name()
	defer os.Remove(tmp) // a no-op once renamed
	h := sha256.New()
	if _, err := io.Copy(io.MultiWriter(out, h), in); err != nil {
		out.Close()
		return "", err
	}
	if err := out.Chmod(info.Mode().Perm()); err != nil {
		out.Close()
		return "", err
	}
	if err := out.Close(); err != nil {
		return "", err
	}
	sum := hex.EncodeToString(h.Sum(nil))
	if want != "" && sum != want {
		return sum, fmt.Errorf("%w: %s is %s, not %s", ErrChanged, src, sum, want)
	}
	return sum, os.Rename(tmp, dst)
}

// Take hashes root's tree.
func Take(root string) (Snapshot, error) {
	files := map[string]string{}
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		sum, err := FileSHA(path)
		if err != nil {
			return err
		}
		files[filepath.ToSlash(rel)] = sum
		return nil
	})
	if err != nil {
		return Snapshot{}, err
	}
	return Snapshot{Hash: hashOf(files), Files: files}, nil
}

// FileSHA is a file's sha256, "link:<target>" for a symlink, and "" for a
// path that does not exist.
func FileSHA(path string) (string, error) {
	info, err := os.Lstat(path)
	if os.IsNotExist(err) || errors.Is(err, syscall.ENOTDIR) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	if info.Mode()&fs.ModeSymlink != 0 {
		link, err := os.Readlink(path)
		return "link:" + link, err
	}
	if !info.Mode().IsRegular() {
		return "special:" + strings.TrimPrefix(kind(info.Mode()), "a "), nil
	}
	f, _, err := OpenRegular(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func hashOf(files map[string]string) string {
	paths := make([]string, 0, len(files))
	for p := range files {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	h := sha256.New()
	for _, p := range paths {
		fmt.Fprintf(h, "%s\x00%s\n", p, files[p])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Change is one file that differs between two snapshots. An empty Base is
// a file added, an empty New one deleted.
type Change struct {
	Path string `json:"path"`
	Base string `json:"base_sha256,omitempty"`
	New  string `json:"new_sha256,omitempty"`
}

// Diff lists the files that differ from base to now, sorted by path.
func Diff(base, now Snapshot) []Change {
	var out []Change
	for p, sum := range now.Files {
		if base.Files[p] != sum {
			out = append(out, Change{Path: p, Base: base.Files[p], New: sum})
		}
	}
	for p, sum := range base.Files {
		if _, ok := now.Files[p]; !ok {
			out = append(out, Change{Path: p, Base: sum})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Path < out[j].Path })
	return out
}

// Under reports whether slash path p is dir or inside it.
func Under(p, dir string) bool {
	return p == dir || strings.HasPrefix(p, dir+"/")
}

// CleanRel checks a relative directory a spawn names: slash-separated,
// inside the tree, not the tree itself.
func CleanRel(p string) (string, error) {
	p = strings.TrimSpace(p)
	clean := filepath.ToSlash(filepath.Clean(filepath.FromSlash(p)))
	if p == "" || clean == "." || filepath.IsAbs(p) || clean == ".." || strings.HasPrefix(clean, "../") {
		return "", fmt.Errorf("tree: %q is not a directory inside the tree", p)
	}
	return clean, nil
}

// Regular reports whether a snapshot's sha256 names a regular file's
// content: not a symlink, not another kind of file, not absent.
func Regular(sum string) bool {
	return sum != "" && !strings.HasPrefix(sum, "link:") && !strings.HasPrefix(sum, "special:")
}
