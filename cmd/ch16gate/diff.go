package main

import (
	"os"
	"path/filepath"
	"strings"
)

// splitLines splits text into lines; a final line without a newline counts.
func splitLines(data []byte) []string {
	if len(data) == 0 {
		return nil
	}
	lines := strings.Split(string(data), "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

// lineDiff is the number of lines added plus removed between a and b: a
// minimal edit, from their longest common subsequence.
func lineDiff(a, b []string) int {
	// Trim the common head and tail first; most edits are small.
	for len(a) > 0 && len(b) > 0 && a[0] == b[0] {
		a, b = a[1:], b[1:]
	}
	for len(a) > 0 && len(b) > 0 && a[len(a)-1] == b[len(b)-1] {
		a, b = a[:len(a)-1], b[:len(b)-1]
	}
	if len(a) == 0 || len(b) == 0 {
		return len(a) + len(b)
	}
	prev := make([]int, len(b)+1)
	cur := make([]int, len(b)+1)
	for i := 1; i <= len(a); i++ {
		for j := 1; j <= len(b); j++ {
			switch {
			case a[i-1] == b[j-1]:
				cur[j] = prev[j-1] + 1
			case prev[j] >= cur[j-1]:
				cur[j] = prev[j]
			default:
				cur[j] = cur[j-1]
			}
		}
		prev, cur = cur, prev
	}
	return len(a) + len(b) - 2*prev[len(b)]
}

// fileDiff is lineDiff between rel in two trees; a file missing from one
// counts as empty there.
func fileDiff(start, tree, rel string) int {
	a, _ := os.ReadFile(filepath.Join(start, filepath.FromSlash(rel)))
	b, _ := os.ReadFile(filepath.Join(tree, filepath.FromSlash(rel)))
	return lineDiff(splitLines(a), splitLines(b))
}
