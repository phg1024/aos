package tools

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"aos/internal/capability"
)

func TestSimpleHTMLToTextHandlesOutOfOrderClosingTags(t *testing.T) {
	html := strings.Join([]string{
		"</style>",
		"<html><head>",
		"<style>.hidden { display:none; }</style>",
		"<script>console.log('ignore');</script>",
		"</head><body><h1>Gemma 4</h1><p>Google model overview</p></body></html>",
	}, "")

	text := simpleHTMLToText(html)
	if !strings.Contains(text, "Gemma 4") {
		t.Fatalf("expected visible body text, got %q", text)
	}
	if strings.Contains(text, "console.log") || strings.Contains(text, "display:none") {
		t.Fatalf("expected script/style content to be removed, got %q", text)
	}
}

func TestRemoveTagDropsBrokenTrailingScriptSafely(t *testing.T) {
	html := "<div>before</div><script>let x = 1;"
	text := simpleHTMLToText(html)
	if !strings.Contains(text, "before") {
		t.Fatalf("expected visible text to remain, got %q", text)
	}
}

func TestExtractHTMLSearchResultsParsesDuckDuckGoHTML(t *testing.T) {
	html := `
<html><body>
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fai.google.dev%2Fgemma">Gemma | Google AI</a>
  <div class="result__snippet">Gemma is a family of lightweight open models from Google.</div>
  <a class="result__a" href="https://blog.google/technology/developers/gemma/">Gemma updates</a>
  <div class="result__snippet">Latest developer news for the Gemma model family.</div>
</body></html>`

	results := extractHTMLSearchResults(html)
	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}
	if results[0].URL != "https://ai.google.dev/gemma" {
		t.Fatalf("unexpected first url %q", results[0].URL)
	}
	if !strings.Contains(results[0].Snippet, "lightweight open models") {
		t.Fatalf("unexpected first snippet %q", results[0].Snippet)
	}
}

func TestSummarizeInstantAnswerReturnsEmptyWhenNoUsefulFields(t *testing.T) {
	got := summarizeInstantAnswer(map[string]interface{}{
		"Heading": "Nothing useful",
	})
	if got != "" {
		t.Fatalf("expected empty summary, got %q", got)
	}
}

func TestWebSearchReturnsResultsWithoutRawPayload(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/answer" {
			_, _ = w.Write([]byte(`{"AbstractText":"","RelatedTopics":[]}`))
			return
		}
		_, _ = w.Write([]byte(`<html><body>` + strings.Repeat("<!-- padding -->", 2000) +
			`<a class="result__a" href="https://example.com/megakernel">Megakernel <b>notes</b></a>` +
			`<a class="result__snippet" href="#">Fuse a whole decode step into one kernel launch.</a>` +
			`</body></html>`))
	}))
	defer server.Close()
	prevAnswer, prevHTML := instantAnswerEndpoint, htmlSearchEndpoint
	instantAnswerEndpoint, htmlSearchEndpoint = server.URL+"/answer", server.URL+"/html"
	defer func() { instantAnswerEndpoint, htmlSearchEndpoint = prevAnswer, prevHTML }()

	result, err := NewRuntime().Execute(Request{
		Tool:          "web_search",
		Args:          map[string]string{"query": "megakernel"},
		CapabilitySet: capability.Set{Tools: []string{"web_search"}, AllowNetwork: true},
	})
	if err != nil {
		t.Fatalf("web_search: %v", err)
	}
	if _, ok := result.Output["raw"]; ok {
		t.Fatalf("expected no raw payload in output, got %d bytes", len(result.Output["raw"]))
	}
	got := result.Output["result"]
	for _, want := range []string{"Megakernel notes", "https://example.com/megakernel", "one kernel launch"} {
		if !strings.Contains(got, want) {
			t.Fatalf("expected %q in result:\n%s", want, got)
		}
	}
}

func TestWebFetchReturnsPagedTextOnly(t *testing.T) {
	paragraph := strings.Repeat("Tile binning keeps triangles near their pixels. ", 2000)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte("<html><head><script>ignored()</script></head><body><p>" + paragraph + "</p></body></html>"))
	}))
	defer server.Close()
	fetch := func(args map[string]string) Result {
		t.Helper()
		args["url"] = server.URL
		result, err := NewRuntime().Execute(Request{Tool: "web_fetch", Args: args, CapabilitySet: capability.Set{Tools: []string{"web_fetch"}, AllowNetwork: true, NetworkAllow: []string{"127.0.0.1"}}})
		if err != nil {
			t.Fatalf("web_fetch: %v", err)
		}
		return result
	}

	first := fetch(map[string]string{})
	if _, ok := first.Output["content"]; ok {
		t.Fatal("expected raw page content to be omitted")
	}
	if strings.Contains(first.Output["text"], "ignored()") || first.Output["truncated"] != "true" {
		t.Fatalf("expected extracted, truncated text; truncated=%q", first.Output["truncated"])
	}
	if len(first.Output["text"]) > MaxToolOutputBytes+200 {
		t.Fatalf("expected text capped near %d bytes, got %d", MaxToolOutputBytes, len(first.Output["text"]))
	}
	total, _ := strconv.Atoi(first.Output["text_bytes"])
	if total <= MaxToolOutputBytes {
		t.Fatalf("expected total text size above the cap, got %d", total)
	}

	rest := fetch(map[string]string{"offset": strconv.Itoa(MaxToolOutputBytes)})
	if rest.Output["truncated"] != "" || !strings.Contains(rest.Output["text"], "Tile binning") {
		t.Fatalf("expected the remaining text without truncation, got truncated=%q", rest.Output["truncated"])
	}
}

// A run with no allow_gpu has no device beyond the usual ones. One that names a card not
// on this machine is refused, and its command never starts: on macOS that is every card.
func TestAllowGPUIsOffByDefaultAndFailsClosed(t *testing.T) {
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	policy, err := r.runPolicy(Request{PID: "pid-1", CapabilitySet: capability.Set{Tools: []string{"run"}}})
	if err != nil || policy.Devices != nil || policy.VisibleGPUs != nil {
		t.Fatalf("no grant: %+v, %v", policy, err)
	}
	marker := filepath.Join(t.TempDir(), "ran")
	dir := t.TempDir()
	result, err := r.Execute(Request{
		Tool: "run", Args: map[string]string{"command": "touch " + marker}, PID: "pid-2",
		Mounts:        []capability.Mount{{Name: "ws", HostPath: dir}},
		CapabilitySet: capability.Set{Tools: []string{"run"}, ReadPaths: []string{dir}, WritePaths: []string{dir}, AllowGPU: []string{"GPU-not-here"}},
	})
	if !errors.Is(err, ErrRunUnconfined) || !strings.Contains(err.Error(), "GPU-not-here") {
		t.Fatalf("a card not here: %+v, %v", result, err)
	}
	if _, err := os.Stat(marker); err == nil {
		t.Fatal("the command ran")
	}
}

// smoke-1: a writer's runs worked in its scratch directory, but write_file there was refused. The file tools may
// read and write the process's own scratch directory, as its runs do; not another process's, and not before a
// run has made the scratch root.
func TestFileToolsReachTheProcessesOwnScratch(t *testing.T) {
	r := NewRuntime()
	ws := t.TempDir()
	set := capability.Set{Tools: []string{"write_file", "read_file", "edit_file"}, ReadPaths: []string{ws}, WritePaths: []string{ws}}
	mounts := []capability.Mount{{Name: "ws", HostPath: ws}}
	call := func(tool, pid, path string, args map[string]string) (Result, error) {
		a := map[string]string{"path": path}
		for k, v := range args {
			a[k] = v
		}
		return r.Execute(Request{Tool: tool, Args: a, PID: pid, Mounts: mounts, CapabilitySet: set})
	}
	early := filepath.Join(t.TempDir(), "pid-1", "probe.py")
	if _, err := call("write_file", "pid-1", early, map[string]string{"content": "x"}); !errors.Is(err, ErrPathDenied) {
		t.Fatalf("no scratch root yet, so nothing outside the grants: %v", err)
	}
	r.ScratchRoot = t.TempDir()
	mine, err := r.scratchDir("pid-1")
	if err != nil {
		t.Fatal(err)
	}
	theirs, err := r.scratchDir("pid-2")
	if err != nil {
		t.Fatal(err)
	}
	probe := filepath.Join(mine, "sub", "probe.py")
	if _, err := call("write_file", "pid-1", probe, map[string]string{"content": "print(1)\n"}); err != nil {
		t.Fatalf("write_file in its own scratch: %v", err)
	}
	if _, err := call("edit_file", "pid-1", probe, map[string]string{"old_text": "1", "new_text": "2"}); err != nil {
		t.Fatalf("edit_file in its own scratch: %v", err)
	}
	if got, err := call("read_file", "pid-1", probe, nil); err != nil || got.Output["content"] != "print(2)\n" {
		t.Fatalf("read_file in its own scratch: %+v, %v", got, err)
	}
	if _, err := call("write_file", "pid-1", filepath.Join(theirs, "x.py"), map[string]string{"content": "x"}); !errors.Is(err, ErrPathDenied) {
		t.Fatalf("another process's scratch: %v", err)
	}
	if _, err := call("read_file", "pid-2", probe, nil); !errors.Is(err, ErrPathDenied) {
		t.Fatalf("pid-2 reading pid-1's scratch: %v", err)
	}
	if _, err := call("write_file", "pid-1", filepath.Join(r.ScratchRoot, "beside.py"), map[string]string{"content": "x"}); !errors.Is(err, ErrPathDenied) {
		t.Fatalf("the scratch root itself, outside any process's directory: %v", err)
	}
}

// allow_shm reaches the sandbox policy, and only when the set has it (a DataLoader with workers needs
// /dev/shm for its semaphores on Linux; preflight p3).
func TestAllowSharedMemoryReachesThePolicy(t *testing.T) {
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	policy, err := r.runPolicy(Request{PID: "pid-1", CapabilitySet: capability.Set{Tools: []string{"run"}}})
	if err != nil || policy.SharedMemory {
		t.Fatalf("no grant: %+v, %v", policy, err)
	}
	policy, err = r.runPolicy(Request{PID: "pid-2", CapabilitySet: capability.Set{Tools: []string{"run"}, AllowSharedMemory: true}})
	if err != nil || !policy.SharedMemory {
		t.Fatalf("allow_shm: %+v, %v", policy, err)
	}
}
