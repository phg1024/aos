// Package tree copies, hashes and compares directory trees, for worker
// copies and their patches (Ch 16 G3, G5). Standard library only; no git.
package tree

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Snapshot is a tree's regular files by slash path, each with its sha256,
// and Hash, which names the whole: the sha256 of the sorted "path\x00sha\n"
// lines. A symlink is recorded as "link:" and its target.
type Snapshot struct {
	Hash  string            `json:"hash"`
	Files map[string]string `json:"files"`
}

// Copy copies src's files, directories and symlinks into dst, which must
// not exist yet. Modes are kept; times are not.
func Copy(src, dst string) error {
	if _, err := os.Lstat(dst); err == nil {
		return fmt.Errorf("tree: copy target %s exists", dst)
	}
	return filepath.WalkDir(src, func(path string, d fs.DirEntry, err error) error {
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
		case info.Mode()&fs.ModeSymlink != 0:
			link, err := os.Readlink(path)
			if err != nil {
				return err
			}
			return os.Symlink(link, target)
		case info.Mode().IsRegular():
			return CopyFile(path, target, info.Mode().Perm())
		}
		return fmt.Errorf("tree: %s is neither a file, a directory nor a symlink", path)
	})
}

// CopyFile copies one regular file, creating dst's directory.
func CopyFile(src, dst string, mode fs.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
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
	if os.IsNotExist(err) {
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
		return "", fmt.Errorf("tree: %s is not a regular file", path)
	}
	f, err := os.Open(path)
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
