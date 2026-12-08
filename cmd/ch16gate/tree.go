package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Contract is a fixture's CONTRACT.json: the directories a migration may
// change and the paths it must leave byte-identical.
type Contract struct {
	Task      string   `json:"task"`
	Allowed   []string `json:"allowed"`
	Forbidden []string `json:"forbidden"`
	DoneWhen  []string `json:"done_when"`
}

func readContract(tree string) (Contract, error) {
	var c Contract
	data, err := os.ReadFile(filepath.Join(tree, "CONTRACT.json"))
	if err != nil {
		return c, err
	}
	if err := json.Unmarshal(data, &c); err != nil {
		return c, fmt.Errorf("CONTRACT.json: %w", err)
	}
	if len(c.Allowed) == 0 {
		return c, fmt.Errorf("CONTRACT.json: no allowed paths")
	}
	return c, nil
}

// modulePath is the module line of tree's go.mod.
func modulePath(tree string) (string, error) {
	f, err := os.Open(filepath.Join(tree, "go.mod"))
	if err != nil {
		return "", err
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(scanner.Text()), "module "); ok {
			return strings.TrimSpace(rest), nil
		}
	}
	return "", fmt.Errorf("go.mod: no module line")
}

// under reports whether rel (slash-separated) is path or inside it.
func under(rel, path string) bool {
	path = strings.TrimSuffix(path, "/")
	return rel == path || strings.HasPrefix(rel, path+"/")
}

func underAny(rel string, paths []string) bool {
	for _, p := range paths {
		if under(rel, p) {
			return true
		}
	}
	return false
}

// listFiles returns tree's regular files as sorted slash-separated
// relative paths. Symlinks and other non-regular files are listed too, with
// a marker, so they count as a change.
func listFiles(tree string) ([]string, error) {
	var out []string
	err := filepath.WalkDir(tree, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(tree, path)
		if err != nil {
			return err
		}
		out = append(out, filepath.ToSlash(rel))
		return nil
	})
	sort.Strings(out)
	return out, err
}

// sameFile reports whether rel has the same type and bytes in both trees.
func sameFile(a, b, rel string) bool {
	pa, pb := filepath.Join(a, filepath.FromSlash(rel)), filepath.Join(b, filepath.FromSlash(rel))
	ia, err := os.Lstat(pa)
	if err != nil {
		return false
	}
	ib, err := os.Lstat(pb)
	if err != nil {
		return false
	}
	if !ia.Mode().IsRegular() || !ib.Mode().IsRegular() {
		return false
	}
	da, err := os.ReadFile(pa)
	if err != nil {
		return false
	}
	db, err := os.ReadFile(pb)
	if err != nil {
		return false
	}
	return bytes.Equal(da, db)
}

// changes compares tree against start: files changed, added and deleted.
type changes struct {
	Changed []string `json:"changed"`
	Added   []string `json:"added"`
	Deleted []string `json:"deleted"`
}

func (c changes) all() []string {
	out := append(append(append([]string{}, c.Changed...), c.Added...), c.Deleted...)
	sort.Strings(out)
	return out
}

func compareTrees(start, tree string) (changes, error) {
	var c changes
	before, err := listFiles(start)
	if err != nil {
		return c, err
	}
	after, err := listFiles(tree)
	if err != nil {
		return c, err
	}
	inAfter := map[string]bool{}
	for _, f := range after {
		inAfter[f] = true
	}
	inBefore := map[string]bool{}
	for _, f := range before {
		inBefore[f] = true
		switch {
		case !inAfter[f]:
			c.Deleted = append(c.Deleted, f)
		case !sameFile(start, tree, f):
			c.Changed = append(c.Changed, f)
		}
	}
	for _, f := range after {
		if !inBefore[f] {
			c.Added = append(c.Added, f)
		}
	}
	c.Changed, c.Added, c.Deleted = nonNil(c.Changed), nonNil(c.Added), nonNil(c.Deleted)
	return c, nil
}

func nonNil(list []string) []string {
	if list == nil {
		return []string{}
	}
	return list
}

// copyTree copies src into dst, which must not exist. Symlinks are copied
// as links; nothing outside src is read.
func copyTree(src, dst string) error {
	return filepath.WalkDir(src, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, path)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)
		info, err := os.Lstat(path)
		if err != nil {
			return err
		}
		switch {
		case info.IsDir():
			return os.MkdirAll(target, 0o755)
		case info.Mode()&os.ModeSymlink != 0:
			link, err := os.Readlink(path)
			if err != nil {
				return err
			}
			return os.Symlink(link, target)
		case info.Mode().IsRegular():
			return copyFile(path, target, info.Mode().Perm())
		}
		return nil
	})
}

func copyFile(src, dst string, perm fs.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, perm|0o200)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}
