package agentflow_test

import (
	"context"
	"slices"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/kernel"
	"aos/internal/runtime"
)

// Ch 14 b1: the trainer published the candidate's checkpoint from a file, then a
// newer record a model typed; the supervisor named the checkpoint in its goal only;
// the runtime attached the typed record, and the verifier was denied the checkpoint.
// These tests hold the rules that came of it (run.started evidence_binding,
// evidence_attach v2, goal_handles and denial_hint).

// rawRecordN is the nth raw record published so far, oldest first.
func (f *evidenceFixture) rawRecordN(n int) func() string {
	return func() string {
		ids := strings.Split(f.all(), ",")
		if n >= len(ids) {
			return ""
		}
		return ids[n]
	}
}

func wholeReadOf(handle func() string) []step {
	return []step{page(handle, "0", "50000"), page(handle, "50000", "")}
}

func delegateWithGoal(agentID, goal string, handles func() string) step {
	return func(runtime.GenerateRequest) runtime.GenerateResult {
		return runtime.GenerateResult{Action: runtime.GenerateAction{Type: "delegate", Delegate: &runtime.DelegateCall{AgentID: agentID, Goal: goal, Artifacts: handles()}}}
	}
}

func spawnWithGoal(agentID, goal string, handles func() string) step {
	return func(runtime.GenerateRequest) runtime.GenerateResult {
		return runtime.GenerateResult{Action: runtime.GenerateAction{Type: "tool", ToolCall: &runtime.ToolCall{Name: "spawn_agent", Args: map[string]string{"agent_id": agentID, "goal": goal, "artifacts": handles()}}}}
	}
}

func none() string { return "" }

// everyToolError is each tool error any request showed, once: a later request's
// history may have let an early one go.
func everyToolError(requests []runtime.GenerateRequest) string {
	var seen []string
	for _, request := range requests {
		for _, message := range request.History {
			if strings.Contains(message.Content, "tool_error") && !slices.Contains(seen, message.Content) {
				seen = append(seen, message.Content)
			}
		}
	}
	return strings.Join(seen, "\n")
}

// A2: a typed record published after the file does not hide it. The verdict names
// the latest record with the source the declaration asks for, and the runtime
// attaches it; before evidence_binding the typed record stood, and nothing could pass.
func TestATypedRecordAfterTheFileDoesNotHideIt(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		f := newEvidenceFixture(t)
		file := f.rawRecordN(0)
		engine := f.engine(scripts{
			"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("verifier"), finished}},
			"benchmarker": {replies: []step{publishFile(f), publishTyped, finished}},
			"verifier":    {replies: joined(wholeReadOf(file), attempts(3))},
		})
		engine.NoEvidenceBinding = legacy
		summary, err := engine.Run(context.Background(), f.spec(rawRecord, 6, nil), agentflow.RunRequest{Goal: "verify"})
		if err != nil {
			t.Fatal(err)
		}
		check := summary.Verification.Evidence[0]
		if legacy {
			if summary.Verification.Status != agentflow.VerdictUnverified || check.ArtifactID != f.latest() || check.Status != agentflow.EvidenceNotFromFile {
				t.Fatalf("legacy: verdict %+v", summary.Verification)
			}
			continue
		}
		if summary.Verification.Status != agentflow.VerdictPass || check.ArtifactID != file() || check.Status != agentflow.EvidenceRead || check.Named {
			t.Fatalf("verdict %+v", summary.Verification)
		}
		if out := runAnalyzer(t, f.state); strings.Contains(out, "DISAGREE") {
			t.Fatalf("the analyzer disagrees:\n%s", out)
		}
	}
}

// A reference to a file meets from_file: every read checks it against the file.
func TestAReferenceMeetsFromFile(t *testing.T) {
	f := newEvidenceFixture(t)
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("verifier"), finished}},
		"benchmarker": {replies: []step{toolStep("publish_artifact", map[string]string{"type": "raw_record", "ref": f.record}), finished}},
		"verifier":    {replies: []step{page(f.latest, "0", ""), pass()}},
	})
	summary, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"})
	if err != nil {
		t.Fatal(err)
	}
	if summary.Verification.Status != agentflow.VerdictPass || summary.Verification.Evidence[0].Status != agentflow.EvidenceRead {
		t.Fatalf("verdict %+v", summary.Verification)
	}
}

// A1: a delegation to the verifier attaches every eligible record its delegator may
// read, newest first, and no typed one when a file is required.
func TestEveryEligibleRecordIsAttached(t *testing.T) {
	f := newEvidenceFixture(t)
	verifier := &script{replies: joined(f.wholeRead(), []step{pass()})}
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("verifier"), finished}},
		"benchmarker": {replies: []step{publishFile(f), publishTyped, publishNewer(f), finished}},
		"verifier":    verifier,
	})
	summary, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"})
	if err != nil {
		t.Fatal(err)
	}
	ids := f.rawRecords(t) // oldest first: the file, the typed record, the newer file
	grants := f.grants(t)
	if want := ids[2] + "," + ids[0]; len(grants) != 1 || grants[0].Metadata["artifacts"] != want || grants[0].Metadata[runtime.NamedHandlesMetadata] != "" {
		t.Fatalf("grants %+v, want %s", grants, want)
	}
	if summary.Verification.Status != agentflow.VerdictPass {
		t.Fatalf("verdict %+v", summary.Verification)
	}
	if first := verifier.requests()[0].History[0].Content; strings.Contains(first, "not attached") {
		t.Fatalf("nothing was left out: %q", first)
	}
}

// Past MaxEvidenceAttach the oldest are left out, and the verifier is told how many.
func TestTheAttachmentIsCappedAndTheVerifierToldWhatWasLeftOut(t *testing.T) {
	f := newEvidenceFixture(t)
	n := agentflow.MaxEvidenceAttach + 2
	var publishes []step
	for range n {
		publishes = append(publishes, publishFile(f))
	}
	spec := f.spec(rawRecord, 4, nil)
	for i := range spec.Agents {
		if spec.Agents[i].ID == "benchmarker" {
			spec.Agents[i].MaxSteps = n + 2
		}
	}
	verifier := &script{replies: joined(f.wholeRead(), []step{pass()})}
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("verifier"), finished}},
		"benchmarker": {replies: joined(publishes, []step{finished})},
		"verifier":    verifier,
	})
	if _, err := engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "verify"}); err != nil {
		t.Fatal(err)
	}
	ids := f.rawRecords(t)
	grants := f.grants(t)
	if len(grants) != 1 {
		t.Fatalf("grants %+v", grants)
	}
	attached := runtime.SplitHandles(grants[0].Metadata["artifacts"])
	if len(attached) != agentflow.MaxEvidenceAttach || attached[0] != ids[n-1] || slices.Contains(attached, ids[0]) || slices.Contains(attached, ids[1]) {
		t.Fatalf("attached %v of %v", attached, ids)
	}
	first := verifier.requests()[0].History[0].Content
	if !strings.Contains(first, "2 older published.raw_record records from benchmarker were not attached (only the newest 16 are)") {
		t.Fatalf("the verifier was not told: %q", first)
	}
}

// The binding question: a delegator that names exactly one record of the evidence
// binds the verdict to it, though a newer one exists; naming two binds none.
func TestANamedRecordBindsTheVerdict(t *testing.T) {
	for _, c := range []struct {
		name   string
		legacy bool
		named  func(f *evidenceFixture) func() string
		status string
		bound  int
	}{
		{"one named", false, func(f *evidenceFixture) func() string { return f.rawRecordN(0) }, agentflow.VerdictPass, 0},
		{"two named", false, func(f *evidenceFixture) func() string { return f.all }, agentflow.VerdictUnverified, 1},
		{"one named, before binding", true, func(f *evidenceFixture) func() string { return f.rawRecordN(0) }, agentflow.VerdictUnverified, 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := newEvidenceFixture(t)
			older := f.rawRecordN(0)
			engine := f.engine(scripts{
				"coordinator": {replies: []step{delegateStep("benchmarker"), delegateAttaching("verifier", c.named(f)), finished}},
				"benchmarker": {replies: []step{publishFile(f), publishNewer(f), finished}},
				"verifier":    {replies: joined(wholeReadOf(older), attempts(3))},
			})
			engine.NoEvidenceBinding = c.legacy
			summary, err := engine.Run(context.Background(), f.spec(rawRecord, 6, nil), agentflow.RunRequest{Goal: "verify"})
			if err != nil {
				t.Fatal(err)
			}
			check := summary.Verification.Evidence[0]
			if summary.Verification.Status != c.status || check.ArtifactID != f.rawRecords(t)[c.bound] || check.Named != (c.bound == 0) {
				t.Fatalf("verdict %+v", summary.Verification)
			}
			if out := runAnalyzer(t, f.state); strings.Contains(out, "DISAGREE") {
				t.Fatalf("the analyzer disagrees:\n%s", out)
			}
		})
	}
}

// What a nomination binds is named in the refusal, so the verifier knows which to read.
func TestARefusalSaysTheRecordWasNamed(t *testing.T) {
	f := newEvidenceFixture(t)
	verifier := &script{replies: joined([]step{pass()}, wholeReadOf(f.rawRecordN(0)), []step{pass()})}
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("benchmarker"), delegateAttaching("verifier", f.rawRecordN(0)), finished}},
		"benchmarker": {replies: []step{publishFile(f), publishNewer(f), finished}},
		"verifier":    verifier,
	})
	summary, err := engine.Run(context.Background(), f.spec(rawRecord, 6, nil), agentflow.RunRequest{Goal: "verify"})
	if err != nil {
		t.Fatal(err)
	}
	if summary.Verification.Status != agentflow.VerdictPass {
		t.Fatalf("verdict %+v", summary.Verification)
	}
	if errs := everyToolError(verifier.requests()); !strings.Contains(errs, f.rawRecordN(0)()+" (published.raw_record from benchmarker, the one your delegator named) was not read") {
		t.Fatalf("tool errors %q", errs)
	}
}

// A3: a goal that names an artifact ID the delegation does not attach is refused,
// on either route, with the one message; nothing starts. The same ID in "artifacts"
// passes, and so does a goal naming what the runtime attached itself.
func TestAGoalNamingAnUnattachedArtifactIsRefused(t *testing.T) {
	const message = "but this delegation does not attach it. Text grants nothing: put it in \"artifacts\", or take it out of the goal."
	for _, route := range []struct {
		name string
		step func(string, string, func() string) step
	}{{"delegate", delegateWithGoal}, {"spawn_agent", spawnWithGoal}} {
		t.Run(route.name, func(t *testing.T) {
			f := newEvidenceFixture(t)
			// The typed record is not eligible, so the runtime does not attach it.
			typed := f.rawRecordN(1)
			goal := func() string { return "verify " + typed() + ", now attached" }
			refused := func(r runtime.GenerateRequest) runtime.GenerateResult {
				return route.step("verifier", goal(), none)(r)
			}
			named := func(r runtime.GenerateRequest) runtime.GenerateResult {
				return route.step("changer", goal(), typed)(r)
			}
			coordinator := &script{replies: []step{delegateStep("benchmarker"), refused, named, finished}}
			engine := f.engine(scripts{
				"coordinator": coordinator,
				"benchmarker": {replies: []step{publishFile(f), publishTyped, finished}},
				"verifier":    {replies: attempts(3)},
				"changer":     {replies: []step{finished}},
			})
			if _, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"}); err != nil {
				t.Fatal(err)
			}
			if verifierPID(f) != "" {
				t.Fatal("the refused delegation started")
			}
			if errs := everyToolError(coordinator.requests()); !strings.Contains(errs, "your goal names "+typed()+", "+message) {
				t.Fatalf("tool errors %q", errs)
			}
			grants := f.grants(t)
			if len(grants) != 1 || grants[0].Metadata["artifacts"] != typed() {
				t.Fatalf("the named delegation: grants %+v", grants)
			}
		})
	}
	// The runtime's own attachment counts as attached.
	f := newEvidenceFixture(t)
	coordinator := &script{replies: []step{delegateStep("benchmarker"), func(r runtime.GenerateRequest) runtime.GenerateResult {
		return delegateWithGoal("verifier", "verify "+f.latest(), none)(r)
	}, finished}}
	engine := f.engine(scripts{
		"coordinator": coordinator,
		"benchmarker": {replies: []step{publishFile(f), finished}},
		"verifier":    {replies: joined(f.wholeRead(), []step{pass()})},
	})
	summary, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"})
	if err != nil {
		t.Fatal(err)
	}
	if summary.Verification.Status != agentflow.VerdictPass {
		t.Fatalf("verdict %+v; tool errors %q", summary.Verification, toolErrorsOf(coordinator.requests()))
	}
}

// Before goal_handles a goal's IDs were text, and the delegation started.
func TestNoGoalHandlesLetsAGoalNameAnything(t *testing.T) {
	f := newEvidenceFixture(t)
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateWithGoal("changer", "see art-000099", none), finished}},
		"changer":     {replies: []step{finished}},
	})
	engine.NoGoalHandles = true
	if _, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"}); err != nil {
		t.Fatal(err)
	}
	processes, err := f.kernel.Processes()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(processes, func(p kernel.Process) bool { return p.Metadata["agent_id"] == "changer" }) {
		t.Fatal("the delegation did not start")
	}
}

// A4: a refused read_artifact says what is attached and how to get another; the
// answer is the same for every reason, so it tells nothing of what exists.
func TestADeniedReadSaysWhatIsAttachedAndHow(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		f := newEvidenceFixture(t)
		outsider := f.outsider(t)
		verifier := &script{replies: joined([]step{page(func() string { return outsider }, "0", ""), page(func() string { return "art-999999" }, "0", "")}, f.wholeRead(), []step{pass()})}
		engine := f.engine(scripts{
			"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("verifier"), finished}},
			"benchmarker": {replies: []step{publishFile(f), finished}},
			"verifier":    verifier,
		})
		engine.NoDenialHint = legacy
		if _, err := engine.Run(context.Background(), f.spec(rawRecord, 6, nil), agentflow.RunRequest{Goal: "verify"}); err != nil {
			t.Fatal(err)
		}
		errs := everyToolError(verifier.requests())
		hint := "Attached to this process: " + f.latest() + ". A process may read its own chain's published records"
		if strings.Count(errs, runtime.ErrArtifactNotReadable.Error()) != 2 || strings.Contains(errs, hint) == legacy {
			t.Fatalf("legacy %v: tool errors %q", legacy, errs)
		}
		if !legacy && strings.Count(errs, "Only the agent that delegated to it can attach another") != 2 {
			t.Fatalf("the two refusals differ: %q", errs)
		}
	}
}

// Each rule is recorded in run.started, and switched off for a record without it.
func TestTheBindingRulesAreRecorded(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		f := newEvidenceFixture(t)
		engine := f.engine(scripts{"coordinator": {replies: []step{finished}}})
		engine.NoEvidenceBinding, engine.NoGoalHandles, engine.NoDenialHint, engine.EvidenceAttachV1 = legacy, legacy, legacy, legacy
		if _, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"}); err != nil {
			t.Fatal(err)
		}
		events, err := f.kernel.Events()
		if err != nil {
			t.Fatal(err)
		}
		at := slices.IndexFunc(events, func(event kernel.Event) bool { return event.Type == "run.started" })
		data := events[at].Data
		want := map[string]string{
			agentflow.EvidenceBindingField: agentflow.EvidenceBindingV1,
			agentflow.GoalHandlesField:     agentflow.GoalHandlesV1,
			agentflow.DenialHintField:      agentflow.DenialHintV1,
			agentflow.EvidenceAttachField:  agentflow.EvidenceAttachV2,
		}
		for field, value := range want {
			if legacy {
				value = ""
				if field == agentflow.EvidenceAttachField {
					value = agentflow.EvidenceAttachV1
				}
			}
			if data[field] != value {
				t.Fatalf("legacy %v: %s = %q, want %q", legacy, field, data[field], value)
			}
		}
	}
}
