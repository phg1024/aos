package agentflow

import (
	"fmt"
	"strings"
	"testing"

	"aos/internal/runtime"
)

// outcomeRefs are two archived segments whose messages carry n abnormal run
// outcomes between them, at messages 1..n.
func outcomeRefs(n int) []runtime.MemoryRef {
	refs := []runtime.MemoryRef{
		{ArtifactID: "art-000100", MessageCount: 40, FromSeq: 1, ToSeq: 40, Tools: []runtime.ToolCount{{Name: "run", Count: 9}}},
		{ArtifactID: "art-000200", MessageCount: 2000, FromSeq: 41, ToSeq: 2040, Tools: []runtime.ToolCount{{Name: "run", Count: 9}}},
	}
	for seq := 1; seq <= n; seq++ {
		i := 0
		if seq > 40 || seq > n/2 {
			i = 1
		}
		refs[i].Outcomes = append(refs[i].Outcomes, runtime.ArchivedOutcome{Seq: seq, RunFact: runtime.RunFact{
			Artifact: fmt.Sprintf("art-%06d", seq), Event: fmt.Sprintf("evt-%06d", seq),
			Outcome: "status killed (exit 9)", Seconds: 124, Command: fmt.Sprintf("python trainrun.py --run-dir r%d", seq),
		}})
	}
	return refs
}

func withoutOutcomes(refs []runtime.MemoryRef) []runtime.MemoryRef {
	out := append([]runtime.MemoryRef(nil), refs...)
	for i := range out {
		out[i].Outcomes = nil
	}
	return out
}

// An abnormal run outcome in an archived message is a line of the archive
// index, after the segments, with its message number, outcome artifact and
// event. With none, the index is as it was, and the header sizes have no
// outcome counts.
func TestTheArchiveIndexListsAbnormalRunOutcomes(t *testing.T) {
	backend := PromptBackend{Agent: AgentSpec{ID: "writer", SystemPrompt: "Write."}}
	refs := outcomeRefs(1)
	before := backend.archiveIndex(withoutOutcomes(refs))
	if strings.Contains(before, "Abnormal") {
		t.Fatalf("no outcomes, yet: %s", before)
	}
	want := strings.TrimSuffix(before, "\n") +
		"Abnormal run outcomes in archived messages (recorded by the runtime, not a summary: run calls that failed, were killed, timed out or were cut off; newest last):\n" +
		"- msg 1 (art-000001, evt-000001): status killed (exit 9) after 124s: \"python trainrun.py --run-dir r1\"\n\n"
	if got := backend.archiveIndex(refs); got != want {
		t.Fatalf("archive index:\n%s\nwant:\n%s", got, want)
	}
	sizes := backend.HeaderSizes(runtime.GenerateRequest{MemoryRefs: refs})
	if sizes["outcome_lines"] != 1 || sizes["outcome_earlier"] != 0 || sizes["archive_index_bytes"] != len(want) {
		t.Fatalf("sizes %+v", sizes)
	}
	for key := range backend.HeaderSizes(runtime.GenerateRequest{MemoryRefs: withoutOutcomes(refs)}) {
		if strings.HasPrefix(key, "outcome_") {
			t.Fatalf("sizes without outcomes have %s", key)
		}
	}
	// The single-prompt form's memory_refs leave them to the archive index, which caps them.
	prompt := backend.userPrompt(runtime.GenerateRequest{MemoryRefs: refs})
	if strings.Contains(prompt, "--run-dir r1") || strings.Contains(prompt, `"outcomes"`) {
		t.Fatalf("user prompt: %s", prompt)
	}
}

// The index shows the newest eight outcomes across segments, oldest of them
// first, and the message numbers of the rest on one bounded line; each line
// is bounded whatever the command.
func TestTheArchiveIndexCapsAbnormalRunOutcomes(t *testing.T) {
	backend := PromptBackend{Agent: AgentSpec{ID: "writer", SystemPrompt: "Write."}}
	refs := outcomeRefs(12)
	got := backend.archiveIndex(refs)
	var shown []string
	for _, line := range strings.Split(got, "\n") {
		if strings.HasPrefix(line, "- msg ") {
			shown = append(shown, line)
		}
	}
	if len(shown) != 8 || !strings.HasPrefix(shown[0], "- msg 5 ") || !strings.HasPrefix(shown[7], "- msg 12 ") {
		t.Fatalf("shown %q", shown)
	}
	if !strings.Contains(got, "\n- +4 earlier, at messages 1, 2, 3, 4: read_memory from=N to=N to see one\n- msg 5 ") {
		t.Fatalf("archive index:\n%s", got)
	}
	if sizes := backend.HeaderSizes(runtime.GenerateRequest{MemoryRefs: refs}); sizes["outcome_lines"] != 8 || sizes["outcome_earlier"] != 4 {
		t.Fatalf("sizes %+v", sizes)
	}

	many := outcomeRefs(2000)
	many[1].Outcomes[len(many[1].Outcomes)-1].Command = strings.Repeat("x", 500)
	many[1].Outcomes[len(many[1].Outcomes)-1].Outcome = strings.Repeat("y", 500)
	got = backend.archiveIndex(many)
	for _, line := range strings.Split(got, "\n") {
		switch {
		case strings.HasPrefix(line, "- msg "):
			if len(line) > 2+200 {
				t.Fatalf("%d bytes: %s", len(line), line)
			}
		case strings.HasPrefix(line, "- +"):
			if len(line) > 2+160+len(", ...: read_memory from=N to=N to see one") || !strings.HasPrefix(line, "- +1992 earlier, at messages 1, 2, ") || !strings.HasSuffix(line, ", ...: read_memory from=N to=N to see one") {
				t.Fatalf("%d bytes: %s", len(line), line)
			}
		}
	}
	block := got[strings.Index(got, "Abnormal"):]
	if len(block) > 2048 {
		t.Fatalf("the block is %d bytes", len(block))
	}
}

// A frozen probe arm's index lists no outcomes, whatever its refs hold.
func TestAFrozenArmsArchiveIndexListsNoOutcomes(t *testing.T) {
	backend := PromptBackend{Agent: AgentSpec{ID: "writer", SystemPrompt: "Write."}, Recall: runtime.RecallOff()}
	refs := outcomeRefs(3)
	if got, want := backend.archiveIndex(refs), backend.archiveIndex(withoutOutcomes(refs)); got != want {
		t.Fatalf("frozen arm:\n%s\nwant:\n%s", got, want)
	}
	if _, ok := backend.HeaderSizes(runtime.GenerateRequest{MemoryRefs: refs})["outcome_lines"]; ok {
		t.Fatal("a frozen arm counts outcome lines")
	}
}
