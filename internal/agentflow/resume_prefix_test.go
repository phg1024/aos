package agentflow_test

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// scriptedMessages answers each call with the next reply or error, keeping the
// prompt of every call.
type scriptedMessages struct {
	replies []string
	errs    []error
	prompts [][]runtime.Message
}

func (c *scriptedMessages) CompleteJSON(context.Context, string, string, any) error { return nil }

func (c *scriptedMessages) CompleteMessages(_ context.Context, messages []runtime.Message) (string, error) {
	c.prompts = append(c.prompts, append([]runtime.Message(nil), messages...))
	n := len(c.prompts) - 1
	return c.replies[n], c.errs[n]
}

// A process that ended retryably and is recovered as a new process starts from
// its predecessor's last prompt: the same system prompt, the same task header
// (no pid, no resumed_from), the same history, and then the runtime's note of
// the restart and what came after, appended. Without stable_header, the
// header, the prompt's second message, names the new pid, as it used to.
func TestAResumedProcessExtendsItsPredecessorsPrompt(t *testing.T) {
	for _, stable := range []bool{true, false} {
		root := t.TempDir()
		k, err := kernel.New(filepath.Join(root, "kernel"))
		if err != nil {
			t.Fatal(err)
		}
		store, err := artifact.New(filepath.Join(root, "artifacts"))
		if err != nil {
			t.Fatal(err)
		}
		workspace := filepath.Join(root, "workspace")
		os.MkdirAll(workspace, 0o755)
		process, err := k.Spawn(kernel.ProcessSpec{Role: "interactive", Metadata: map[string]string{"goal": "Interactive terminal session"},
			Mounts:        []capability.Mount{{Name: "workspace", HostPath: workspace}},
			CapabilitySet: capability.Set{Tools: []string{"run"}, ReadPaths: []string{workspace}, WritePaths: []string{workspace}}})
		if err != nil {
			t.Fatal(err)
		}
		cut := &runtime.UnusableReply{Reason: runtime.ReplyMaxTokens}
		completer := &scriptedMessages{
			replies: []string{`{"action":{"type":"message","message":"Hello."}}`, "", "",
				`{"action":{"type":"exit","exit_status":{"code":0,"reason":"done","retryable":false}}}`},
			errs: []error{nil, cut, cut, nil},
		}
		backend := agentflow.PromptBackend{Completer: completer, Agent: agentflow.AgentSpec{ID: "interactive"}, NoStableHeader: !stable}
		agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend, MaxSteps: 8, NoResumeNote: !stable}
		first, err := agent.Run(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "say hello"}})
		if err != nil || !first.ExitStatus.Retryable {
			t.Fatalf("the first process should end retryably: %+v, %v", first.ExitStatus, err)
		}
		last := completer.prompts[2]
		recovered, err := agent.Recover(context.Background(), process.PID, "", []runtime.Message{{Role: "user", Content: "and again"}}, runtime.RunOptions{})
		if err != nil || recovered.PID == process.PID {
			t.Fatalf("recover: %+v, %v", recovered, err)
		}
		resumed := completer.prompts[3]
		if !stable {
			if reflect.DeepEqual(resumed[1], last[1]) || !strings.Contains(resumed[1].Content, recovered.PID) {
				t.Fatalf("without stable_header the header names the new pid:\n%s", resumed[1].Content)
			}
			continue
		}
		if len(resumed) <= len(last) || !reflect.DeepEqual(resumed[:len(last)], last) {
			for i := range min(len(last), len(resumed)) {
				if !reflect.DeepEqual(last[i], resumed[i]) {
					t.Fatalf("message %d differs:\n%q\n%q", i, last[i].Content, resumed[i].Content)
				}
			}
			t.Fatalf("the resumed prompt (%d messages) should extend the last one (%d)", len(resumed), len(last))
		}
		added := resumed[len(last):]
		if !strings.Contains(added[0].Content, "was restarted from its checkpoint") || !strings.HasSuffix(added[len(added)-1].Content, "] and again") {
			t.Fatalf("appended: %+v", added)
		}
		if strings.Contains(resumed[1].Content, "process_id") || strings.Contains(resumed[1].Content, "resumed_from") {
			t.Fatalf("the header should name no pid: %s", resumed[1].Content)
		}
	}
}
