package runtime

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"aos/internal/capability"
	"aos/internal/tools"
)

// tet-5's preflight: the assessment read web_fetch's body from "content", a key
// the tool never sets, so every good fetch was flagged empty_response and the
// agent told to try another strategy. The body is in "text".
func TestAssessWebFetch(t *testing.T) {
	for _, c := range []struct {
		name   string
		output map[string]string
		useful bool
		reason string
	}{
		{"a page", map[string]string{"status": "200", "text": "a page"}, true, ""},
		{"an empty body", map[string]string{"status": "200", "text": " \n"}, false, "empty_response"},
		{"a client error", map[string]string{"status": "404", "text": "not found"}, false, "http_error"},
		{"a server error", map[string]string{"status": "503", "text": ""}, false, "http_error"},
		{"only the old key", map[string]string{"status": "200", "content": "a page"}, false, "empty_response"},
	} {
		useful, reason := assessToolResult(tools.Result{Tool: "web_fetch", Output: c.output})
		if useful != c.useful || reason != c.reason {
			t.Errorf("%s: useful=%v reason=%q, want %v %q", c.name, useful, reason, c.useful, c.reason)
		}
	}
}

// The same, through the tool itself, so the assessment and the tool's keys
// cannot drift apart again.
func TestAssessWebFetchOfTheToolsOwnResult(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/page" {
			w.Write([]byte("a page"))
		}
	}))
	defer server.Close()
	set := capability.Set{Tools: []string{"web_fetch"}, AllowNetwork: true, NetworkAllow: []string{"127.0.0.1"}}
	for _, c := range []struct {
		path   string
		useful bool
		reason string
	}{{"/page", true, ""}, {"/empty", false, "empty_response"}} {
		result, err := tools.NewRuntime().Execute(tools.Request{Tool: "web_fetch", CapabilitySet: set,
			Args: map[string]string{"url": server.URL + c.path, "timeout": "10s"}})
		if err != nil {
			t.Fatal(err)
		}
		if useful, reason := assessToolResult(result); useful != c.useful || reason != c.reason {
			t.Errorf("%s: useful=%v reason=%q, want %v %q (output %v)", c.path, useful, reason, c.useful, c.reason, result.Output)
		}
	}
}
