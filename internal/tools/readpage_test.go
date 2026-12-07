package tools

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"aos/internal/capability"
)

// read_file reads a long file in pages: offset and limit in bytes, each
// page cut on a rune, the next offset in the result and in the notice, which
// names read_file itself and never a tool the reader may not hold. Paging
// through gives back the file exactly (ch14-b2 r3: an analyst without run
// read the same 64 KiB head four times).
func TestReadFileReadsInPages(t *testing.T) {
	dir, _ := filepath.EvalSymlinks(t.TempDir())
	path := filepath.Join(dir, "metrics.jsonl")
	var b strings.Builder
	for i := 0; b.Len() < 125*1024; i++ {
		b.WriteString(`{"step":` + strconv.Itoa(i) + `,"loss":0.5,"note":"π≈3.14 – ok"}` + "\n")
	}
	content := b.String()
	os.WriteFile(path, []byte(content), 0o644)
	os.WriteFile(filepath.Join(dir, "small.txt"), []byte("short"), 0o644)
	runtime := NewRuntime()
	read := func(args map[string]string) (Result, error) {
		return runtime.Execute(Request{Tool: "read_file", Args: args, Mounts: []capability.Mount{{Name: "root", HostPath: "/"}},
			CapabilitySet: capability.Set{Tools: []string{"read_file"}, ReadPaths: []string{dir}}})
	}

	var got strings.Builder
	offset, pages := "", 0
	for {
		args := map[string]string{"path": path}
		if offset != "" {
			args["offset"] = offset
		}
		result, err := read(args)
		if err != nil {
			t.Fatal(err)
		}
		out := result.Output
		pages++
		if out["size_bytes"] != strconv.Itoa(len(content)) || out["offset"] != strconv.Itoa(got.Len()) {
			t.Fatalf("page %d: size %s offset %s, read %d", pages, out["size_bytes"], out["offset"], got.Len())
		}
		page := out["content"]
		next := out["next_offset"]
		if next == "" {
			if out["truncated"] != "" || strings.Contains(page, "[truncated") {
				t.Fatalf("the last page says it is truncated: %v", out["truncated"])
			}
			got.WriteString(page)
			break
		}
		notice := "\n[truncated: showing bytes " + out["offset"] + "-" + next + " of " + out["size_bytes"] + "; call read_file again with offset=" + next + " to continue]"
		if out["truncated"] != "true" || !strings.HasSuffix(page, notice) || strings.Contains(page, " run ") {
			t.Fatalf("page %d notice: %q", pages, page[max(0, len(page)-160):])
		}
		page = strings.TrimSuffix(page, notice)
		if len(page) > MaxToolOutputBytes || !utf8.ValidString(page) {
			t.Fatalf("page %d: %d bytes, valid %t", pages, len(page), utf8.ValidString(page))
		}
		got.WriteString(page)
		offset = next
	}
	if got.String() != content || pages != 2 {
		t.Fatalf("paged %d pages, %d of %d bytes, equal %t", pages, got.Len(), len(content), got.String() == content)
	}

	// A small limit, an offset inside a rune, an offset past the end.
	at := strings.Index(content, "π") + 1
	result, err := read(map[string]string{"path": path, "offset": strconv.Itoa(at), "limit": "1"})
	if err != nil || !strings.HasPrefix(result.Output["content"], "π\n[truncated") || result.Output["offset"] != strconv.Itoa(at-1) || result.Output["next_offset"] != strconv.Itoa(at+1) {
		t.Fatalf("mid-rune: %+v, %v", result.Output, err)
	}
	result, err = read(map[string]string{"path": path, "offset": "99999999"})
	if err != nil || result.Output["content"] != "" || result.Output["next_offset"] != "" || result.Output["offset"] != strconv.Itoa(len(content)) {
		t.Fatalf("past the end: %+v, %v", result.Output, err)
	}
	// A limit over the cap is the cap.
	result, _ = read(map[string]string{"path": path, "limit": "999999"})
	if result.Output["next_offset"] == "" || len(result.Output["next_offset"]) > 6 {
		t.Fatalf("over the cap: next %s", result.Output["next_offset"])
	}
	if n, _ := strconv.Atoi(result.Output["next_offset"]); n > MaxToolOutputBytes {
		t.Fatalf("a page of %d bytes", n)
	}
	// A whole small file reads as it always did.
	result, err = read(map[string]string{"path": filepath.Join(dir, "small.txt")})
	if err != nil || len(result.Output) != 2 || result.Output["content"] != "short" {
		t.Fatalf("small: %+v, %v", result.Output, err)
	}
	for _, bad := range []map[string]string{{"offset": "-1"}, {"offset": "x"}, {"limit": "0"}, {"limit": "a lot"}} {
		bad["path"] = path
		if _, err := read(bad); err == nil {
			t.Fatalf("%v read", bad)
		}
	}
}
