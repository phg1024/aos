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

// tet-1 round 3: the coordinator wrote the record's id in the verifier's goal,
// which grants nothing, and a verifier that passed every check could not read it.
// Under evidence_attach a delegation to the verifier attaches the latest declared
// record its delegator may read, on either route, and the delegator is told.
func TestTheVerifiersDelegationAttachesTheDeclaredEvidence(t *testing.T) {
	for _, route := range []struct {
		name string
		step func(string, func() string) step
	}{{"delegate", delegateAttaching}, {"spawn_agent", spawnAttaching}} {
		t.Run(route.name, func(t *testing.T) {
			f := newEvidenceFixture(t)
			coordinator := &script{replies: []step{delegateStep("benchmarker"), route.step("verifier", func() string { return "" }), finished}}
			verifier := &script{replies: joined(f.wholeRead(), []step{pass()})}
			engine := f.engine(scripts{"coordinator": coordinator, "benchmarker": {replies: []step{publishFile(f), finished}}, "verifier": verifier})
			summary, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"})
			if err != nil {
				t.Fatal(err)
			}
			if summary.Verification.Status != agentflow.VerdictPass {
				t.Fatalf("verdict %+v", summary.Verification)
			}
			grants := f.grants(t)
			if len(grants) != 1 || grants[0].ProducerPID != verifierPID(f) || grants[0].Metadata["artifacts"] != f.latest() {
				t.Fatalf("grants %+v", grants)
			}
			if first := verifier.requests()[0].History[0].Content; !strings.Contains(first, f.latest()) {
				t.Fatalf("the verifier was not told: %q", first)
			}
			requests := coordinator.requests()
			if told := requests[len(requests)-1].History; !slices.ContainsFunc(told, func(m runtime.Message) bool {
				// delegate_result says attached=<id>; spawn_agent's result, attached:<id>.
				return strings.Contains(m.Content, "attached="+f.latest()) || strings.Contains(m.Content, "attached:"+f.latest())
			}) {
				t.Fatal("the coordinator was not told what its delegation attached")
			}
		})
	}
}

// A verifier delegated before the record exists gets it when it is resumed.
func TestTheEvidenceIsAttachedWhenAParkedVerifierIsResumed(t *testing.T) {
	f := newEvidenceFixture(t)
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("verifier"), delegateStep("benchmarker"), delegateStep("verifier"), finished}},
		"benchmarker": {replies: []step{publishFile(f), finished}},
		"verifier":    {replies: joined([]step{waitStep("I need the benchmarker's record")}, f.wholeRead(), []step{pass()})},
	})
	summary, err := engine.Run(context.Background(), f.spec(rawRecord, 6, nil), agentflow.RunRequest{Goal: "verify"})
	if err != nil {
		t.Fatal(err)
	}
	if summary.Verification.Status != agentflow.VerdictPass {
		t.Fatalf("verdict %+v", summary.Verification)
	}
}

// No right is new: a delegator that may not read the record attaches nothing, and
// its delegation still starts; the verifier cannot read it, and nothing passes. (The
// changer that delegated it exits after it, so the verdict is stale besides.)
func TestTheEvidenceAttachedIsOnlyWhatTheDelegatorMayRead(t *testing.T) {
	f := newEvidenceFixture(t)
	spec := f.spec(rawRecord, 4, nil)
	for i := range spec.Agents {
		if spec.Agents[i].ID == "changer" {
			// A sibling of the benchmarker, so not an ancestor of its record.
			spec.Agents[i].AllowedAgents = []string{"verifier"}
			spec.Agents[i].Capabilities.Tools = append(spec.Agents[i].Capabilities.Tools, "spawn_agent", "read_file")
		}
	}
	verifier := &script{replies: joined([]step{page(f.latest, "0", "")}, attempts(3))}
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("changer"), finished}},
		"benchmarker": {replies: []step{publishFile(f), finished}},
		"changer":     {replies: []step{delegateStep("verifier"), finished}},
		"verifier":    verifier,
	})
	summary, err := engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "verify"})
	if err != nil {
		t.Fatal(err)
	}
	if verifierPID(f) == "" {
		t.Fatal("the delegation did not start")
	}
	if grants := f.grants(t); len(grants) != 0 {
		t.Fatalf("granted %+v", grants)
	}
	if summary.Verification.Status == agentflow.VerdictPass || summary.Verification.Evidence[0].Status != agentflow.EvidenceUnread ||
		!strings.Contains(toolErrorsOf(verifier.requests()), runtime.ErrArtifactNotReadable.Error()) {
		t.Fatalf("verdict %+v", summary.Verification)
	}
}

// The run records that it attached so, and a record without the field replays
// as before (internal/replay sets NoEvidenceAttach from it).
func TestEvidenceAttachIsRecorded(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		f := newEvidenceFixture(t)
		engine := f.engine(scripts{
			"coordinator": {replies: []step{delegateStep("benchmarker"), delegateStep("verifier"), finished}},
			"benchmarker": {replies: []step{publishFile(f), finished}},
			"verifier":    {replies: joined(f.wholeRead(), []step{pass()})},
		})
		engine.NoEvidenceAttach = legacy
		summary, err := engine.Run(context.Background(), f.spec(rawRecord, 4, nil), agentflow.RunRequest{Goal: "verify"})
		if err != nil {
			t.Fatal(err)
		}
		events, err := f.kernel.Events()
		if err != nil {
			t.Fatal(err)
		}
		at := slices.IndexFunc(events, func(event kernel.Event) bool { return event.Type == "run.started" })
		if at < 0 {
			t.Fatal("no run.started")
		}
		recorded := events[at].Data[agentflow.EvidenceAttachField]
		want, status := agentflow.EvidenceAttachV1, agentflow.VerdictPass
		if legacy {
			want, status = "", agentflow.VerdictUnverified
		}
		if recorded != want || summary.Verification.Status != status {
			t.Fatalf("legacy %v: recorded %q, verdict %+v", legacy, recorded, summary.Verification)
		}
	}
}
