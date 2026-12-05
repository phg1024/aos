package runtime_test

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// lastArtifactID is the artifact ID in the latest history message that names one.
func lastArtifactID(request runtime.GenerateRequest) string {
	for i := len(request.History) - 1; i >= 0; i-- {
		if strings.Contains(request.History[i].Content, "artifact_id:") {
			return artifactIn(request.History[i].Content)
		}
	}
	return ""
}

// storedToolErrors are the error texts of the run's tool_error records, in order.
func storedToolErrors(t *testing.T, store *artifact.Store) []string {
	t.Helper()
	var out []string
	for _, record := range recordsOfType(t, store, func(kind string) bool { return kind == "tool_error" }) {
		var failure struct {
			Error string `json:"error"`
		}
		if err := store.ReadJSON(record.ID, &failure); err != nil {
			t.Fatal(err)
		}
		out = append(out, failure.Error)
	}
	return out
}

// A checkpoint over the 1 MiB cap, and not text, is published by reference: the
// store keeps its path, size and sha256 and none of its bytes. A read checks the
// file, and once the file changes the read fails as tampered.
func TestPublishByRefRecordsTheFileWithoutItsBytes(t *testing.T) {
	dir := t.TempDir()
	content := make([]byte, 3*tools.MaxSourceBytes+17)
	if _, err := rand.Read(content); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "model.pt")
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(content)
	want := hex.EncodeToString(sum[:])
	k, store, _ := newCancelFixture(t)
	process, err := k.Spawn(kernel.ProcessSpec{Role: "worker", Mounts: []capability.Mount{{Name: "work", HostPath: dir}},
		CapabilitySet: capability.Set{Tools: []string{"publish_artifact", "read_file"}, ReadPaths: []string{dir}}})
	if err != nil {
		t.Fatal(err)
	}
	var refID string
	backend := &funcBackend{fn: func(call int, _ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
		switch call {
		case 1:
			return toolAction("publish_artifact", map[string]string{"type": "checkpoint_ref", "ref": path}), nil
		case 2:
			refID = lastArtifactID(request)
			return toolAction("read_artifact", map[string]string{"id": refID}), nil
		case 3:
			// The same size, one byte changed.
			changed := append([]byte(nil), content...)
			changed[len(changed)/2] ^= 0xff
			if err := os.WriteFile(path, changed, 0o644); err != nil {
				t.Error(err)
			}
			return toolAction("read_artifact", map[string]string{"id": refID}), nil
		case 4:
			if err := os.Remove(path); err != nil {
				t.Error(err)
			}
			// Other args, or the repeated failing call is suppressed.
			return toolAction("read_artifact", map[string]string{"id": refID, "offset": "0"}), nil
		}
		return exitResult("done"), nil
	}}
	agentRuntime := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), MaxSteps: 8, Backend: backend}
	if _, err := agentRuntime.RunWithOptions(context.Background(), process.PID, nil, runtime.RunOptions{ContinueOnToolError: true}); err != nil {
		t.Fatal(err)
	}
	published := recordsOfType(t, store, isPublished)
	if len(published) != 1 || published[0].ID != refID {
		t.Fatalf("published = %+v, ref %q", published, refID)
	}
	record := published[0]
	if record.Metadata["kind"] != "published" || record.Metadata["source"] != "ref" || record.Metadata["source_path"] != path || record.Metadata["source_sha256"] != want {
		t.Fatalf("metadata = %v", record.Metadata)
	}
	if _, ok := record.Metadata["produced_by"]; !ok {
		t.Fatalf("no provenance: %v", record.Metadata)
	}
	info, err := os.Stat(record.Path)
	if err != nil || info.Size() > 1024 {
		t.Fatalf("the store holds %v bytes: %v", info, err)
	}
	var payload struct {
		Body string `json:"body"`
	}
	if err := store.ReadJSON(record.ID, &payload); err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Ref    string `json:"ref"`
		Size   int64  `json:"size"`
		SHA256 string `json:"sha256"`
	}
	if err := json.Unmarshal([]byte(payload.Body), &ref); err != nil || ref.Ref != path || ref.Size != int64(len(content)) || ref.SHA256 != want {
		t.Fatalf("body = %s, %v", payload.Body, err)
	}
	if outputs := toolOutputs(t, store, "publish_artifact"); len(outputs) != 1 || outputs[0]["source"] != "ref" || outputs[0]["source_sha256"] != want {
		t.Fatalf("publish output = %v", outputs)
	}
	reads := toolOutputs(t, store, "read_artifact")
	if len(reads) != 1 || reads[0]["body"] != payload.Body || reads[0]["source"] != "ref" || reads[0]["source_path"] != path || reads[0]["source_sha256"] != want {
		t.Fatalf("reads = %v", reads)
	}
	failures := storedToolErrors(t, store)
	if len(failures) != 2 {
		t.Fatalf("tool errors = %q", failures)
	}
	for _, failure := range failures {
		if !strings.Contains(failure, artifact.ErrArtifactTampered.Error()) {
			t.Fatalf("not tampered: %q", failure)
		}
	}
	if !strings.Contains(failures[0], strconv.Itoa(len(content))+" bytes") {
		t.Fatalf("a changed file: %q", failures[0])
	}
}

// A ref has a path's authority and nothing more, takes no body or path beside it,
// and names a regular file. Each refusal stores nothing.
func TestPublishByRefRefuses(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	good := filepath.Join(dir, "model.pt")
	if err := os.WriteFile(good, []byte{0, 1, 2, 0xff}, 0o644); err != nil {
		t.Fatal(err)
	}
	secret := filepath.Join(outside, "secret.pt")
	if err := os.WriteFile(secret, []byte("hunter2"), 0o644); err != nil {
		t.Fatal(err)
	}
	fifo := filepath.Join(dir, "fifo")
	if err := syscall.Mkfifo(fifo, 0o644); err != nil {
		t.Fatal(err)
	}
	both := []string{"publish_artifact", "read_file"}
	for _, test := range []struct {
		name   string
		tools  []string
		args   map[string]string
		wants  string
		denied string
	}{
		{name: "no read_file", tools: []string{"publish_artifact"}, args: map[string]string{"ref": good}, wants: "needs read_file", denied: "capability not granted"},
		{name: "outside the scopes", tools: both, args: map[string]string{"ref": secret}, wants: "outside", denied: tools.DeniedOutside},
		{name: "a directory", tools: both, args: map[string]string{"ref": dir}, wants: "not a regular file"},
		{name: "a FIFO", tools: both, args: map[string]string{"ref": fifo}, wants: "not a regular file"},
		{name: "missing", tools: both, args: map[string]string{"ref": filepath.Join(dir, "absent.pt")}, wants: "no such file"},
		{name: "with a body", tools: both, args: map[string]string{"ref": good, "body": "typed"}, wants: "one of body, path or ref"},
		{name: "with a path", tools: both, args: map[string]string{"ref": good, "path": good}, wants: "one of body, path or ref"},
	} {
		t.Run(test.name, func(t *testing.T) {
			store, k, pid := publishFixture(t, dir, test.tools, toolAction("publish_artifact", withType(test.args)))
			if published := recordsOfType(t, store, isPublished); len(published) != 0 {
				t.Fatalf("stored %+v", published)
			}
			failures := storedToolErrors(t, store)
			if len(failures) != 1 || !strings.Contains(failures[0], test.wants) {
				t.Fatalf("errors = %q", failures)
			}
			events, err := k.Events()
			if err != nil {
				t.Fatal(err)
			}
			var seen []map[string]string
			for _, event := range events {
				if event.Type == "capability.denied" && event.ProcessID == pid {
					seen = append(seen, event.Data)
				}
			}
			if test.denied == "" {
				if len(seen) != 0 {
					t.Fatalf("denials = %v", seen)
				}
				return
			}
			if len(seen) != 1 || seen[0]["reason"] != test.denied || seen[0]["capability"] != "read_file" || seen[0]["path"] == "" {
				t.Fatalf("denials = %v", seen)
			}
		})
	}
}

// Parents join the checkpoint among the record's parents, and lineage becomes
// lineage.* metadata, on every form of publish.
func TestPublishRecordsParentsAndLineage(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.pt")
	if err := os.WriteFile(path, []byte{0, 1, 2, 3}, 0o644); err != nil {
		t.Fatal(err)
	}
	k, store, _ := newCancelFixture(t)
	process, err := k.Spawn(kernel.ProcessSpec{Role: "worker", Mounts: []capability.Mount{{Name: "work", HostPath: dir}},
		CapabilitySet: capability.Set{Tools: []string{"publish_artifact", "read_file"}, ReadPaths: []string{dir}}})
	if err != nil {
		t.Fatal(err)
	}
	var configID, dataID string
	backend := &funcBackend{fn: func(call int, _ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
		switch call {
		case 1:
			return toolAction("publish_artifact", map[string]string{"type": "config", "body": "lr=3e-4"}), nil
		case 2:
			configID = lastArtifactID(request)
			return toolAction("publish_artifact", map[string]string{"type": "data", "body": "split=train", "lineage": `{"source":"imagenet_subset"}`}), nil
		case 3:
			dataID = lastArtifactID(request)
			return toolAction("publish_artifact", map[string]string{"type": "checkpoint_ref", "ref": path, "parents": configID + ", " + dataID,
				"lineage": `{"step":"1200","run_id":"r7"}`}), nil
		case 4:
			return toolAction("publish_artifact", map[string]string{"type": "checkpoint_ref", "ref": path, "parents": "art-999999"}), nil
		}
		return exitResult("done"), nil
	}}
	agentRuntime := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), MaxSteps: 8, Backend: backend}
	if _, err := agentRuntime.RunWithOptions(context.Background(), process.PID, nil, runtime.RunOptions{ContinueOnToolError: true}); err != nil {
		t.Fatal(err)
	}
	published := recordsOfType(t, store, isPublished)
	if len(published) != 3 {
		t.Fatalf("published = %+v", published)
	}
	if published[1].Metadata["lineage.source"] != "imagenet_subset" {
		t.Fatalf("typed lineage = %v", published[1].Metadata)
	}
	ref := published[2]
	if ref.Metadata["lineage.step"] != "1200" || ref.Metadata["lineage.run_id"] != "r7" || ref.Metadata["source"] != "ref" {
		t.Fatalf("ref metadata = %v", ref.Metadata)
	}
	parents := ref.ParentIDs
	if len(parents) < 2 || parents[len(parents)-2] != configID || parents[len(parents)-1] != dataID {
		t.Fatalf("parents = %v, want ... %s %s", parents, configID, dataID)
	}
	if len(parents) == 3 {
		if first, err := store.Metadata(parents[0]); err != nil || first.Type != "checkpoint" {
			t.Fatalf("the first parent is not the checkpoint: %+v, %v", first, err)
		}
	}
	failures := storedToolErrors(t, store)
	if len(failures) != 1 || !strings.Contains(failures[0], runtime.ErrArtifactNotReadable.Error()) {
		t.Fatalf("an unknown parent: %q", failures)
	}
}

// Malformed lineage is refused before anything is read or stored.
func TestPublishRefusesBadLineage(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.pt")
	if err := os.WriteFile(path, []byte{0, 1}, 0o644); err != nil {
		t.Fatal(err)
	}
	many := map[string]string{}
	for i := range 21 {
		many["k"+strconv.Itoa(i)] = "v"
	}
	tooMany, err := json.Marshal(many)
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name, lineage, wants string
	}{
		{name: "not JSON", lineage: "step=1200", wants: "JSON object of strings"},
		{name: "an array", lineage: `["a"]`, wants: "JSON object of strings"},
		{name: "null", lineage: "null", wants: "JSON object of strings"},
		{name: "a number value", lineage: `{"step":1200}`, wants: "JSON object of strings"},
		{name: "an upper-case key", lineage: `{"Step":"1"}`, wants: `key "Step"`},
		{name: "a dotted key", lineage: `{"a.b":"1"}`, wants: `key "a.b"`},
		{name: "a long key", lineage: `{"` + strings.Repeat("k", 41) + `":"1"}`, wants: "must be 1 to 40"},
		{name: "a long value", lineage: `{"note":"` + strings.Repeat("v", 513) + `"}`, wants: "more than 512"},
		{name: "too many keys", lineage: string(tooMany), wants: "21 keys"},
	} {
		t.Run(test.name, func(t *testing.T) {
			store, _, _ := publishFixture(t, dir, []string{"publish_artifact", "read_file"}, toolAction("publish_artifact", withType(map[string]string{"ref": path, "lineage": test.lineage})))
			if published := recordsOfType(t, store, isPublished); len(published) != 0 {
				t.Fatalf("stored %+v", published)
			}
			if failures := storedToolErrors(t, store); len(failures) != 1 || !strings.Contains(failures[0], test.wants) {
				t.Fatalf("errors = %q", failures)
			}
		})
	}
}

// Reading a reference checks the file it names, so the reader needs what the
// publisher needed: a parent without read_file, or without the file in its read
// scopes, may hold the artifact and still not read it.
func TestReadOfARefNeedsTheReadersReadAuthority(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.pt")
	if err := os.WriteFile(path, []byte{0, 1, 2, 3}, 0o644); err != nil {
		t.Fatal(err)
	}
	other := t.TempDir()
	for _, test := range []struct {
		name   string
		set    capability.Set
		wants  string
		denied string
	}{
		{name: "no read_file", set: capability.Set{ReadPaths: []string{dir}}, wants: "needs read_file", denied: "capability not granted"},
		{name: "outside its scopes", set: capability.Set{Tools: []string{"read_file"}, ReadPaths: []string{other}}, wants: "outside", denied: tools.DeniedOutside},
		{name: "allowed", set: capability.Set{Tools: []string{"read_file"}, ReadPaths: []string{dir}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			k, store, _ := newCancelFixture(t)
			reader, err := k.Spawn(kernel.ProcessSpec{Role: "lead", Mounts: []capability.Mount{{Name: "work", HostPath: dir}}, CapabilitySet: test.set})
			if err != nil {
				t.Fatal(err)
			}
			publisher, err := k.Spawn(kernel.ProcessSpec{ParentPID: reader.PID, Role: "worker", Mounts: []capability.Mount{{Name: "work", HostPath: dir}},
				CapabilitySet: capability.Set{Tools: []string{"publish_artifact", "read_file"}, ReadPaths: []string{dir}}})
			if err != nil {
				t.Fatal(err)
			}
			publish := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), MaxSteps: 3,
				Backend: scripted(toolAction("publish_artifact", map[string]string{"type": "checkpoint_ref", "ref": path}))}
			if _, err := publish.RunWithOptions(context.Background(), publisher.PID, nil, runtime.RunOptions{ContinueOnToolError: true}); err != nil {
				t.Fatal(err)
			}
			published := recordsOfType(t, store, isPublished)
			if len(published) != 1 {
				t.Fatalf("published = %+v", published)
			}
			read := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), MaxSteps: 3,
				Backend: scripted(toolAction("read_artifact", map[string]string{"id": published[0].ID}))}
			if _, err := read.RunWithOptions(context.Background(), reader.PID, nil, runtime.RunOptions{ContinueOnToolError: true}); err != nil {
				t.Fatal(err)
			}
			failures := storedToolErrors(t, store)
			if test.wants == "" {
				if reads := toolOutputs(t, store, "read_artifact"); len(failures) != 0 || len(reads) != 1 || reads[0]["source"] != "ref" {
					t.Fatalf("errors %q, reads %v", failures, reads)
				}
				return
			}
			if len(failures) != 1 || !strings.Contains(failures[0], test.wants) {
				t.Fatalf("errors = %q", failures)
			}
			events, err := k.Events()
			if err != nil {
				t.Fatal(err)
			}
			var seen []map[string]string
			for _, event := range events {
				if event.Type == "capability.denied" && event.ProcessID == reader.PID {
					seen = append(seen, event.Data)
				}
			}
			if len(seen) != 1 || seen[0]["reason"] != test.denied || seen[0]["action"] != "read_artifact" || seen[0]["path"] != path {
				t.Fatalf("denials = %v", seen)
			}
		})
	}
}
