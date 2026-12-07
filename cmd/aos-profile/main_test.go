package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/profile/profiletest"
)

func round(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := profiletest.TwoAgent().Write(filepath.Join(dir, "state")); err != nil {
		t.Fatal(err)
	}
	if err := profiletest.Budget(filepath.Join(dir, "budget", "gpu.jsonl"), [2]float64{8, 16}); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestProfileARound(t *testing.T) {
	dir := round(t)
	out := t.TempDir()
	tracePath, summaryPath := filepath.Join(out, "trace.json"), filepath.Join(out, "summary.json")
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-round", dir, "-trace", tracePath, "-summary", summaryPath}, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d: %s", code, stderr.String())
	}
	text := stdout.String()
	for _, want := range []string{"critical path", "model.call", "tool.gpu", "if a group were faster", "busy 8.00s of 20s (40.0%), from budget records", "trainer"} {
		if !strings.Contains(text, want) {
			t.Errorf("text has no %q:\n%s", want, text)
		}
	}
	var summary struct {
		CriticalPath struct {
			WallS   float64            `json:"wall_s"`
			Classes map[string]float64 `json:"classes"`
		} `json:"critical_path"`
	}
	data, err := os.ReadFile(summaryPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &summary); err != nil || summary.CriticalPath.WallS != 20 || summary.CriticalPath.Classes["model.call"] != 8 {
		t.Fatalf("summary %v %+v", err, summary)
	}
	data, err = os.ReadFile(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	var trace map[string]any
	if err := json.Unmarshal(data, &trace); err != nil || trace["traceEvents"] == nil {
		t.Fatalf("trace %v", err)
	}
	if _, err := os.Stat(tracePath + ".tmp"); !os.IsNotExist(err) {
		t.Fatal("a temporary file was left")
	}
	if strings.Contains(string(data), `"call"`) {
		t.Fatal("the default trace carries call arguments")
	}
	if code := run([]string{"-round", dir, "-trace", tracePath, "-args", "-q"}, &stdout, &stderr); code != 0 {
		t.Fatalf("-args: exit %d: %s", code, stderr.String())
	}
	if data, _ = os.ReadFile(tracePath); !strings.Contains(string(data), `"call":"read_file path=README.md"`) {
		t.Fatal("-args left the arguments out")
	}
}

func TestStateFlagsAndRefusals(t *testing.T) {
	dir := round(t)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-state", filepath.Join(dir, "state"), "-budget", filepath.Join(dir, "budget", "gpu.jsonl"), "-q"}, &stdout, &stderr); code != 0 || stdout.Len() != 0 {
		t.Fatalf("-state: exit %d, stdout %q, stderr %s", code, stdout.String(), stderr.String())
	}
	for _, args := range [][]string{
		{},
		{"-round", dir, "-state", dir},
		{"-round", dir, "-budget", "x"},
		{"-round", dir, "-trace", filepath.Join(dir, "state", "trace.json")},
		{"-state", filepath.Join(dir, "hidden", "state")},
		{"-state", filepath.Join(dir, "state"), "-cardwatch", filepath.Join(dir, "scores", "cardwatch.json")},
	} {
		stderr.Reset()
		if code := run(args, &stdout, &stderr); code != 2 {
			t.Errorf("%v: exit %d, want 2 (%s)", args, code, stderr.String())
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "state", "trace.json")); !os.IsNotExist(err) {
		t.Fatal("wrote into the state directory")
	}
	if code := run([]string{"-round", t.TempDir()}, &stdout, &stderr); code != 1 {
		t.Errorf("a directory with no state: exit %d", code)
	}
}
