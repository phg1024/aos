package agentflow

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/statedir"
	"aos/internal/tools"
)

// ExitRefusedEvent records a verifier's exit 0 refused for evidence it had not read.
const ExitRefusedEvent = "verification.exit_refused"

// ErrEvidenceUnread is what a verifier reads when its exit 0 is refused.
var ErrEvidenceUnread = errors.New("exit 0 refused")

// What a verifier's chain has done with a declared record. reports/ipc-live/analyze.py
// computes the same from the same records, and a test holds them together.
const (
	EvidenceRead         = "read"
	EvidencePartial      = "partial"
	EvidenceUnread       = "unread"
	EvidenceNotPublished = "not_published"
	EvidenceNotFromFile  = "not_from_file"
	// EvidenceUntrusted is a record declared trusted_instrument whose file no
	// run of the publisher wrote, or whose run named a file a worker can
	// write: the instrument is not one the verifier trusts.
	EvidenceUntrusted = "untrusted_instrument"
)

// EvidenceCheck is one declared record at one moment: which artifact it resolved
// to, if any, and what the verifier's chain has done with it.
type EvidenceCheck struct {
	Publisher  string `json:"publisher"`
	Type       string `json:"type"`
	ArtifactID string `json:"artifact_id,omitempty"`
	Status     string `json:"status"`
	// ProducedBy, Command and Ran are what the record says produced its file
	// (runtime.ProducedByMetadata); Untrusted the files it ran that are
	// neither trusted nor outside every agent's mounts. Set for a record
	// declared trusted_instrument.
	//
	// Under the instrument rules Ran is the engine's own account of what
	// Command ran (instrumentAccount), and Refused, when set, says why the
	// command could not be accounted for.
	ProducedBy string            `json:"produced_by,omitempty"`
	Command    string            `json:"command,omitempty"`
	Ran        map[string]string `json:"ran,omitempty"`
	Untrusted  []string          `json:"untrusted,omitempty"`
	Refused    string            `json:"refused,omitempty"`
	// AtRunEnd is the file's hash when its producing run ended, and
	// Published the published bytes' hash; under instrument_rules v2 they
	// must match.
	AtRunEnd  string `json:"at_run_end,omitempty"`
	Published string `json:"published_sha256,omitempty"`
	// Named is set when the record is the one the verifier's delegator named
	// itself (evidence_binding: nominatedEvidence), not the latest.
	Named bool `json:"named,omitempty"`
}

// evidenceChecks resolves each declared record to the latest match under the
// verifier's workflow root, and reads what the verifier's own chain did with it.
// It goes by the kernel's process table and the artifact store's records of tool
// results, none of which a model writes, so it needs nothing from a model.
func (e *Engine) evidenceChecks(spec WorkflowSpec, verifierPID string) ([]EvidenceCheck, error) {
	declared := spec.Verification.Evidence
	processes, err := e.Kernel.Processes()
	if err != nil {
		return nil, err
	}
	records, err := e.Artifacts.List()
	if err != nil {
		return nil, err
	}
	byPID := make(map[string]kernel.Process, len(processes))
	for _, process := range processes {
		byPID[process.PID] = process
	}
	chain := runtime.Chain(byPID, verifierPID)
	root := rootOf(byPID, verifierPID)
	checks := make([]EvidenceCheck, 0, len(declared))
	for _, evidence := range declared {
		check := EvidenceCheck{Publisher: evidence.Publisher, Type: evidence.Type, Status: EvidenceNotPublished}
		latest := e.nominatedEvidence(evidence, byPID, records, root, chain)
		check.Named = latest != nil
		if latest == nil {
			latest = e.latestEvidence(evidence, byPID, records, root)
		}
		if latest != nil {
			check.ArtifactID = latest.ID
			trusted := evidence.TrustedInstrument && !e.NoVerdictRules
			if !e.sourced(evidence, *latest) {
				check.Status = EvidenceNotFromFile
			} else if trusted && e.NoInstrumentRules && !spec.instrumentTrusted(*latest, &check) {
				check.Status = EvidenceUntrusted
			} else if trusted && !e.NoInstrumentRules && !spec.instrumentAccounted(*latest, &check, processes, e.scratchRoot(), e.instrumentRules()) {
				check.Status = EvidenceUntrusted
			} else {
				pages, err := e.readPages(records, chain, latest.ID)
				if err != nil {
					return nil, err
				}
				switch {
				case len(pages) == 0:
					check.Status = EvidenceUnread
				case readWhole(pages):
					check.Status = EvidenceRead
				default:
					check.Status = EvidencePartial
				}
			}
		}
		checks = append(checks, check)
	}
	return checks, nil
}

func rootOf(byPID map[string]kernel.Process, pid string) string {
	for hops := 0; hops < 1<<16; hops++ {
		parent := byPID[pid].ParentPID
		if parent == "" {
			return pid
		}
		pid = parent
	}
	return ""
}

// readPage is one read_artifact result.
type readPage struct {
	offset, end int
	last        bool
}

// readPages lists what chain read of id, from the results the runtime recorded.
func (e *Engine) readPages(records []artifact.Artifact, chain map[string]bool, id string) ([]readPage, error) {
	var pages []readPage
	for _, record := range records {
		if record.Type != "tool_result" || record.Metadata["tool"] != "read_artifact" || !chain[record.ProducerPID] {
			continue
		}
		var result tools.Result
		if err := e.Artifacts.ReadJSON(record.ID, &result); err != nil {
			return nil, err
		}
		if result.Output["artifact_id"] != id {
			continue
		}
		offset, err := strconv.Atoi(result.Output["offset"])
		if err != nil {
			return nil, fmt.Errorf("read_artifact result %s: %w", record.ID, err)
		}
		page := readPage{offset: offset, last: result.Output["next_offset"] == ""}
		if !page.last {
			if page.end, err = strconv.Atoi(result.Output["next_offset"]); err != nil {
				return nil, fmt.Errorf("read_artifact result %s: %w", record.ID, err)
			}
		}
		pages = append(pages, page)
	}
	return pages, nil
}

// readWhole is whether pages join up from the start to the end: the last page alone
// is not a reading. analyze.py's read_whole is the same rule.
func readWhole(pages []readPage) bool {
	slices.SortStableFunc(pages, func(a, b readPage) int {
		switch {
		case a.offset != b.offset:
			return a.offset - b.offset
		case a.last != b.last:
			if a.last {
				return 1
			}
			return -1
		}
		return a.end - b.end
	})
	reach := 0
	for _, page := range pages {
		if page.offset > reach {
			return false
		}
		if page.last {
			return true
		}
		reach = max(reach, page.end)
	}
	return false
}

// MaxEvidenceAttach is how many records of one declared evidence a delegation to
// the verifier attaches under evidence_attach v2, the newest first.
const MaxEvidenceAttach = 16

// evidenceRecords is every record matching evidence under root, newest first.
func evidenceRecords(evidence EvidenceSpec, byPID map[string]kernel.Process, records []artifact.Artifact, root string) []*artifact.Artifact {
	var out []*artifact.Artifact
	for i := range records {
		record := &records[i]
		if record.Type != artifact.PublishedPrefix+evidence.Type || byPID[record.ProducerPID].Metadata["agent_id"] != evidence.Publisher || rootOf(byPID, record.ProducerPID) != root {
			continue
		}
		out = append(out, record)
	}
	slices.SortFunc(out, func(a, b *artifact.Artifact) int {
		switch {
		case statedir.Newer(a.ID, b.ID):
			return -1
		case statedir.Newer(b.ID, a.ID):
			return 1
		}
		return 0
	})
	return out
}

// sourced is whether record has the source evidence asks for. trusted_instrument
// asks for a file's bytes; from_file for a file's bytes or, under evidence_binding,
// a reference to a file, which every read checks against the file (Ch 14 registers a
// checkpoint by reference: it is too big to publish).
func (e *Engine) sourced(evidence EvidenceSpec, record artifact.Artifact) bool {
	switch {
	case evidence.TrustedInstrument && !e.NoVerdictRules:
		return runtime.PublishedFromFile(record)
	case evidence.FromFile:
		return runtime.PublishedFromFile(record) || (!e.NoEvidenceBinding && runtime.PublishedByRef(record))
	}
	return true
}

// eligibleEvidence is the records matching evidence under root that could meet it,
// newest first: under evidence_binding, those with the source it asks for, so that a
// typed record published after a file does not hide the file (b1 r7). Before it,
// every matching record.
func (e *Engine) eligibleEvidence(evidence EvidenceSpec, byPID map[string]kernel.Process, records []artifact.Artifact, root string) []*artifact.Artifact {
	all := evidenceRecords(evidence, byPID, records, root)
	if e.NoEvidenceBinding {
		return all
	}
	return slices.DeleteFunc(all, func(record *artifact.Artifact) bool { return !e.sourced(evidence, *record) })
}

// latestEvidence is the record a verdict names when nobody nominated one: the latest
// eligible record under root; failing that, the latest record, which then fails as
// not from a file; or nil.
func (e *Engine) latestEvidence(evidence EvidenceSpec, byPID map[string]kernel.Process, records []artifact.Artifact, root string) *artifact.Artifact {
	if eligible := e.eligibleEvidence(evidence, byPID, records, root); len(eligible) > 0 {
		return eligible[0]
	}
	if all := evidenceRecords(evidence, byPID, records, root); len(all) > 0 {
		return all[0]
	}
	return nil
}

// nominatedEvidence is, under evidence_binding, the record of evidence the verifier's
// delegator named itself in the latest delegation to the verifier's chain that named
// any: the one the verdict then requires read, when that delegation named exactly one
// (b1 r7: the latest record was another checkpoint than the candidate the gate judged).
// A delegation that named several binds none, and the latest eligible record stands.
// Only what the reply named counts, not what the runtime attached besides; and it was
// attached, so the verifier may read it.
func (e *Engine) nominatedEvidence(evidence EvidenceSpec, byPID map[string]kernel.Process, records []artifact.Artifact, root string, chain map[string]bool) *artifact.Artifact {
	if e.NoEvidenceBinding {
		return nil
	}
	matching := evidenceRecords(evidence, byPID, records, root)
	var grants []artifact.Artifact
	for _, record := range records {
		if record.Type == runtime.DelegationHandlesArtifact && chain[record.ProducerPID] && record.Metadata[runtime.NamedHandlesMetadata] != "" {
			grants = append(grants, record)
		}
	}
	slices.SortFunc(grants, func(a, b artifact.Artifact) int {
		switch {
		case statedir.Newer(a.ID, b.ID):
			return -1
		case statedir.Newer(b.ID, a.ID):
			return 1
		}
		return 0
	})
	for _, grant := range grants {
		var named []*artifact.Artifact
		for _, id := range runtime.SplitHandles(grant.Metadata[runtime.NamedHandlesMetadata]) {
			if at := slices.IndexFunc(matching, func(record *artifact.Artifact) bool { return record.ID == id }); at >= 0 {
				named = append(named, matching[at])
			}
		}
		switch len(named) {
		case 0:
			continue
		case 1:
			return named[0]
		}
		return nil
	}
	return nil
}

// evidenceAttach is the runtime's AttachOnDelegate under evidence_attach: a
// delegation to the declared verifier attaches the latest record of each declared
// evidence under the delegator's root, the record the verdict will name, whether
// or not the delegator's reply named it (tet-1 round 3: a coordinator wrote the
// id in the goal, which grants nothing, and a verifier that passed everything
// could not read it). The runtime attaches only what the delegator may read
// itself, so no right is new; and the verifier still has to read it.
//
// Under v2 it attaches every eligible record of each declared evidence the
// delegator may read, the newest MaxEvidenceAttach of them (attachedEvidence):
// in Ch 14 b1 a supervisor named the candidate in its goal only, the latest
// record was another, and the verifier was denied the candidate four times.
func (e *Engine) evidenceAttach(spec WorkflowSpec) func(string, string) ([]string, error) {
	if e.NoEvidenceAttach || spec.Verification == nil || len(spec.Verification.Evidence) == 0 {
		return nil
	}
	return func(delegatorPID, agentID string) ([]string, error) {
		if agentID != spec.Verification.Verifier {
			return nil, nil
		}
		processes, err := e.Kernel.Processes()
		if err != nil {
			return nil, err
		}
		records, err := e.Artifacts.List()
		if err != nil {
			return nil, err
		}
		byPID := make(map[string]kernel.Process, len(processes))
		for _, process := range processes {
			byPID[process.PID] = process
		}
		root := rootOf(byPID, delegatorPID)
		var ids []string
		for _, evidence := range spec.Verification.Evidence {
			if e.EvidenceAttachV1 {
				if latest := e.latestEvidence(evidence, byPID, records, root); latest != nil {
					ids = append(ids, latest.ID)
				}
				continue
			}
			readable := e.readableEvidence(evidence, byPID, processes, records, root, delegatorPID)
			ids = append(ids, readable[:min(len(readable), MaxEvidenceAttach)]...)
		}
		return ids, nil
	}
}

// readableEvidence is the eligible records of evidence under root that delegatorPID
// may read, newest first.
func (e *Engine) readableEvidence(evidence EvidenceSpec, byPID map[string]kernel.Process, processes []kernel.Process, records []artifact.Artifact, root, delegatorPID string) []string {
	var ids []string
	for _, record := range e.eligibleEvidence(evidence, byPID, records, root) {
		ids = append(ids, record.ID)
	}
	return runtime.ReadableBy(processes, records, delegatorPID, ids)
}

// evidenceLeftOut tells a verifier, under evidence_attach v2, how many records of
// each declared evidence its delegator could have attached and did not: older than
// the newest MaxEvidenceAttach, and not named.
func (e *Engine) evidenceLeftOut(spec WorkflowSpec, agentID, delegatorPID string, handles []string) (string, error) {
	if e.NoEvidenceAttach || e.EvidenceAttachV1 || spec.Verification == nil || agentID != spec.Verification.Verifier || len(spec.Verification.Evidence) == 0 {
		return "", nil
	}
	processes, err := e.Kernel.Processes()
	if err != nil {
		return "", err
	}
	records, err := e.Artifacts.List()
	if err != nil {
		return "", err
	}
	byPID := make(map[string]kernel.Process, len(processes))
	for _, process := range processes {
		byPID[process.PID] = process
	}
	root := rootOf(byPID, delegatorPID)
	var notes []string
	for _, evidence := range spec.Verification.Evidence {
		left := 0
		for _, id := range e.readableEvidence(evidence, byPID, processes, records, root, delegatorPID) {
			if !slices.Contains(handles, id) {
				left++
			}
		}
		if left > 0 {
			notes = append(notes, fmt.Sprintf("%d older %s%s records from %s were not attached (only the newest %d are)", left, artifact.PublishedPrefix, evidence.Type, evidence.Publisher, MaxEvidenceAttach))
		}
	}
	if len(notes) == 0 {
		return "", nil
	}
	return " " + strings.Join(notes, "; ") + ". If you need one of them, say so in your result: only your delegator can attach it.", nil
}

// withEvidence applies a declared record to a verdict reached from exits. A pass needs
// the record read, and a verifier the runtime ended judged nothing. A verifier's own
// failure stands whatever it read, as it does without a declaration, so that running
// the verifier again cannot shop for a pass. Staleness comes first: the verifier has to
// run again anyway. A verdict that was never a judgement stays as it is.
func (e *Engine) withEvidence(spec WorkflowSpec, verdict Verdict) (Verdict, error) {
	if len(spec.Verification.Evidence) == 0 || verdict.VerifierPID == "" {
		return verdict, nil
	}
	checks, err := e.evidenceChecks(spec, verdict.VerifierPID)
	if err != nil {
		return Verdict{}, err
	}
	verdict.Evidence = checks
	unmet := unmetEvidence(checks)
	switch {
	case verdict.Status == VerdictPass && unmet != "":
		verdict.Status = VerdictUnverified
		verdict.Reason = fmt.Sprintf("verifier %s exited 0, and %s. This says nothing about the work: verification is what is missing", verdict.VerifierPID, unmet)
	case verdict.Status == VerdictFail && verdict.VerifierExit.Origin != kernel.ExitOriginAgent:
		verdict.Status = VerdictUnverified
		verdict.Reason = fmt.Sprintf("verifier %s ended without a judgement (%s). This says nothing about the work: verification is what is missing", verdict.VerifierPID, verdict.VerifierExit.Reason)
	}
	return verdict, nil
}

// unmetEvidence says what is still missing, or "" if nothing is.
func unmetEvidence(checks []EvidenceCheck) string {
	var unmet []string
	for _, check := range checks {
		label := fmt.Sprintf("%s (%s%s, the latest from %s)", check.ArtifactID, artifact.PublishedPrefix, check.Type, check.Publisher)
		if check.Named {
			label = fmt.Sprintf("%s (%s%s from %s, the one your delegator named)", check.ArtifactID, artifact.PublishedPrefix, check.Type, check.Publisher)
		}
		switch check.Status {
		case EvidenceUnread:
			unmet = append(unmet, label+" was not read")
		case EvidencePartial:
			unmet = append(unmet, label+" was read only in part")
		case EvidenceNotFromFile:
			unmet = append(unmet, label+" is not from a file, and a file is required")
		case EvidenceUntrusted:
			if check.Refused != "" {
				unmet = append(unmet, fmt.Sprintf("%s was written by a command no trusted instrument can be accounted for in: %s (%s)", label, check.Refused, check.Command))
			} else if check.ProducedBy == runtime.ProducedByNone || check.ProducedBy == "" {
				unmet = append(unmet, label+" was written by no run of its publisher, so no trusted instrument stands behind it")
			} else {
				unmet = append(unmet, fmt.Sprintf("%s was written by a run of %s that worker-writable files can shape (%s)", label, strings.Join(check.Untrusted, ", "), check.Command))
			}
		case EvidenceNotPublished:
			unmet = append(unmet, fmt.Sprintf("%s has published no %s", check.Publisher, check.Type))
		}
	}
	return strings.Join(unmet, "; ")
}

// exitCheck is the runtime's check on an exit 0 by agent: nil unless agent is the
// verifier of a workflow that declares evidence. A refusal is a tool error the model
// can act on while it has steps. It cannot be the only guard, since a process can run
// out of steps and a later record can arrive after an accepted exit, so judge applies
// the same check to whatever exit it reads.
func (e *Engine) exitCheck(spec WorkflowSpec, agent AgentSpec) func(kernel.Process) error {
	if spec.Verification == nil || agent.ID != spec.Verification.Verifier || len(spec.Verification.Evidence) == 0 {
		return nil
	}
	return func(process kernel.Process) error {
		checks, err := e.evidenceChecks(spec, process.PID)
		if err != nil {
			return err
		}
		unmet := unmetEvidence(checks)
		if unmet == "" {
			return nil
		}
		data := map[string]string{"unmet": unmet}
		for _, check := range checks {
			data[check.Type] = strings.TrimSpace(check.ArtifactID + " " + check.Status)
		}
		if _, err := e.Kernel.RecordEvent(process.PID, ExitRefusedEvent, data); err != nil {
			return err
		}
		return fmt.Errorf("%w: %s. Read a published record to its end with read_artifact in this process: what another process read does not count. If you may not read it or it is not there, use wait and say what you need, and delegating to you again can attach it; do not exit with a failure for that. A process that ends without it is recorded as unverified, which says nothing about the work", ErrEvidenceUnread, unmet)
	}
}

// evidencePrompt tells a declared verifier or publisher what the verdict rests on.
func evidencePrompt(spec WorkflowSpec, agentID string) string {
	if spec.Verification == nil || len(spec.Verification.Evidence) == 0 {
		return ""
	}
	var out strings.Builder
	for _, evidence := range spec.Verification.Evidence {
		from := ""
		if evidence.FromFile {
			from = " It must be published from a file, with publish_artifact's path."
		}
		switch agentID {
		case spec.Verification.Verifier:
			fmt.Fprintf(&out, "\n\nThe verdict rests on evidence: the latest artifact of type %s published by %s. Read it to its end with read_artifact in this process.%s What another process read does not count. Your exit 0 is refused until you have, and a run without it is recorded as unverified, which says nothing about the work. If you cannot read it, use wait and say what you need.", artifact.PublishedPrefix+evidence.Type, evidence.Publisher, from)
		case evidence.Publisher:
			fmt.Fprintf(&out, "\n\nThe verdict rests on what you publish: publish your record as publish_artifact type %s.%s", evidence.Type, from)
		}
	}
	return out.String()
}

// instrumentTrusted reads what produced record's file into check, and
// reports whether every file that run named is trusted or lies outside every
// agent's mounts (a system tool). It is the rule before the instrument
// rules, kept for replaying a record made under it.
func (s WorkflowSpec) instrumentTrusted(record artifact.Artifact, check *EvidenceCheck) bool {
	check.ProducedBy = record.Metadata[runtime.ProducedByMetadata]
	check.Command = record.Metadata[runtime.ProducedByCommandMetadata]
	check.Ran = runtime.ParseRan(record.Metadata[runtime.ProducedByRanMetadata])
	if check.ProducedBy == "" || check.ProducedBy == runtime.ProducedByNone {
		return false
	}
	var mounted []string
	for _, agent := range s.Agents {
		for _, mount := range agent.Mounts {
			mounted = append(mounted, capability.ResolvePath(mount.HostPath))
		}
	}
	for path := range check.Ran {
		if s.isTrusted(path) {
			continue
		}
		resolved := capability.ResolvePath(path)
		for _, root := range mounted {
			if pathsWithin(resolved, root) {
				check.Untrusted = append(check.Untrusted, path)
				break
			}
		}
	}
	slices.Sort(check.Untrusted)
	return len(check.Untrusted) == 0
}

// instrumentAccounted is instrumentTrusted under the instrument rules
// (instrument.go): record is trusted only when the engine can account for
// what its producing command ran, the account names at least one file, and
// every path in it is trusted or lies where no agent can write. Where an
// agent can write is any process's mount or write path, any agent's mount
// in spec, and the run scratch root; with unconfined_run anywhere, only a
// trusted path is out of a worker's reach.
//
// From rules 2 (instrument_rules v2) the record must also be what its
// producing run made: that run wrote the file with >, and the published
// bytes hash to what the run left when it ended. A change after the run, by
// anyone, makes it untrusted. From rules 3 the command that wrote it must
// run a trusted instrument, no other command may name it, and the programs
// and scripts the run ran must hash what they did when it ended (unbound).
func (s WorkflowSpec) instrumentAccounted(record artifact.Artifact, check *EvidenceCheck, processes []kernel.Process, scratch string, rules int) bool {
	check.ProducedBy = record.Metadata[runtime.ProducedByMetadata]
	check.Command = record.Metadata[runtime.ProducedByCommandMetadata]
	if check.ProducedBy == "" || check.ProducedBy == runtime.ProducedByNone {
		return false
	}
	if len(check.Command) >= runtime.MaxProvenanceCommand {
		check.Refused = fmt.Sprintf("the recorded command is cut at %d bytes", runtime.MaxProvenanceCommand)
		return false
	}
	var roots []string
	unconfined := false
	var dir string
	for _, process := range processes {
		for _, mount := range process.Mounts {
			roots = append(roots, capability.ResolvePath(mount.HostPath))
		}
		for _, path := range process.CapabilitySet.WritePaths {
			roots = append(roots, capability.ResolvePath(path))
		}
		unconfined = unconfined || process.CapabilitySet.UnconfinedRun
		if process.PID == record.ProducerPID && len(process.Mounts) > 0 {
			dir = process.Mounts[0].HostPath
		}
	}
	for _, agent := range s.Agents {
		for _, mount := range agent.Mounts {
			roots = append(roots, capability.ResolvePath(mount.HostPath))
		}
		unconfined = unconfined || agent.Capabilities.UnconfinedRun || agent.Delegable.UnconfinedRun
	}
	if scratch == "" {
		scratch = os.TempDir()
	}
	roots = append(roots, capability.ResolvePath(scratch))
	writable := func(path string) bool {
		if s.isTrusted(path) {
			return false
		}
		if unconfined {
			return true
		}
		resolved := capability.ResolvePath(path)
		for _, root := range roots {
			if pathsWithin(resolved, root) {
				return true
			}
		}
		return false
	}
	account, err := accountCommand(check.Command, dir, os.Getenv("PATH"), runtime.PublishedPath(record), writable)
	if err != nil {
		check.Refused = err.Error()
		return false
	}
	ran := account.ran
	check.Ran = ran
	if len(ran) == 0 {
		check.Refused = "the command runs no file the engine can account for (a shell builtin alone), and an empty account is never trusted"
		return false
	}
	untrusted := func() bool {
		for path := range ran {
			if writable(path) {
				check.Untrusted = append(check.Untrusted, path)
			}
		}
		slices.Sort(check.Untrusted)
		return len(check.Untrusted) > 0
	}
	published := runtime.PublishedPath(record)
	if rules >= 2 {
		check.AtRunEnd, check.Published = record.Metadata[runtime.ProducedByOutputMetadata], runtime.PublishedSHA256(record)
	}
	// Rules 3 names a worker's file before anything else, then reads the
	// binding; rules 2 reads the binding first, as it did.
	if rules >= 3 {
		if untrusted() {
			return false
		}
		if why := account.unbound(s.isTrusted, runtime.ParseRan(record.Metadata[runtime.ProducedByRanAtEndMetadata])); why != "" {
			check.Refused = why
			return false
		}
	}
	if rules >= 2 {
		switch {
		case rules < 3 && !writesByRedirect(check.Command, dir, published):
			check.Refused = "the command does not write the published file with >, so nothing binds the record to the run"
			return false
		case check.AtRunEnd == "" || check.AtRunEnd == runtime.ProducedByNone:
			check.Refused = "the run that produced it recorded no hash of the file when it ended"
			return false
		case check.AtRunEnd != check.Published:
			check.Refused = fmt.Sprintf("the record changed after the run that produced it (hash %s at its end, %s published)", short(check.AtRunEnd), short(check.Published))
			return false
		}
	}
	return rules >= 3 || !untrusted()
}

// instrumentRules is the version of the instrument rules the engine judges
// by: 1, 2 or 3 (run.started instrument_rules).
func (e *Engine) instrumentRules() int {
	switch {
	case e.InstrumentRulesV1:
		return 1
	case e.InstrumentRulesV2:
		return 2
	}
	return 3
}

// runEndFiles is what a run hashes, of the programs and scripts it ran,
// when it ends: instrumentPrograms from rules 3, nothing before.
func (e *Engine) runEndFiles() func(command, dir string) map[string]string {
	if e.NoInstrumentRules || e.instrumentRules() < 3 {
		return nil
	}
	return func(command, dir string) map[string]string {
		return instrumentPrograms(command, dir, os.Getenv("PATH"))
	}
}

// scratchRoot is where run's scratch directories are, or "" if no run has
// made one.
func (e *Engine) scratchRoot() string {
	if e.Tools == nil {
		return ""
	}
	return e.Tools.Scratch()
}

// short is the first 12 characters of a hash, as a verdict quotes it.
func short(hash string) string {
	if len(hash) > 12 {
		return hash[:12]
	}
	return hash
}
