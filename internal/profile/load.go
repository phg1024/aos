// Package profile answers where an agent round's wall time went, from the
// records AOS and a round's driver already write, read-only:
//
//   - the kernel event log (state/kernel/events.json): processes, their
//     spawns, state transitions and exits, tool intents, backend retries;
//   - the durable trace (state/run/trace.jsonl): tool calls and results,
//     delegations and their results, gate checks;
//   - the model-call ledger (state/run/calls.jsonl): each call's start and
//     outcome, tokens and latency;
//   - the artifact index (state/artifacts/index.json): checkpoints and memory
//     writes (runtime work), and, where the other three are missing, the
//     steps themselves;
//   - where a round has them, the driver's card sampler (cardwatch.json),
//     the GPU budget files trainrun appends to, and trainrun's exit.json.
//
// Load reads them, Build turns them into one Round of per-process
// activities, and the Round gives each process a timeline that covers its
// whole life with classed segments, the round's critical path, the
// attribution of wall time on and off that path, Amdahl-style
// counterfactuals, and a Chrome/Perfetto trace. Time no record explains is
// reported as unaccounted, never folded into another class.
//
// The profiler never opens anything under a directory named hidden or
// scores: quality numbers are not its data. It reads no tool output and no
// exit reason, only names, times, token counts and commands.
package profile

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// ErrForbidden refuses a path under a hidden or scores directory.
var ErrForbidden = errors.New("profile: refusing to read under a hidden or scores directory")

// forbidden reports whether path, as given or with its symlinks resolved,
// has a hidden or scores element. The deepest part of path that exists is
// resolved (a symlink anywhere in a round, to a file or to a directory, is
// followed); one that exists but does not resolve (dangling, a loop) is
// forbidden too: where it leads cannot be told.
func forbidden(path string) bool {
	if lexicallyForbidden(path) {
		return true
	}
	existing := filepath.Clean(path)
	for {
		if _, err := os.Lstat(existing); err == nil {
			break
		}
		parent := filepath.Dir(existing)
		if parent == existing {
			return false // nothing of it exists: nothing to read
		}
		existing = parent
	}
	resolved, err := filepath.EvalSymlinks(existing)
	return err != nil || lexicallyForbidden(resolved)
}

func lexicallyForbidden(path string) bool {
	for _, part := range strings.Split(filepath.ToSlash(filepath.Clean(path)), "/") {
		if part == "hidden" || part == "scores" {
			return true
		}
	}
	return false
}

// readFile is the one way the profiler opens a file.
func readFile(path string) ([]byte, error) {
	if forbidden(path) {
		return nil, fmt.Errorf("%w: %s", ErrForbidden, path)
	}
	return os.ReadFile(path)
}

// present reports whether a regular file is at path, and refuses one the
// profiler may not read.
func present(path string) (bool, error) {
	if forbidden(path) {
		return false, fmt.Errorf("%w: %s", ErrForbidden, path)
	}
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular(), nil
}

// isFile and isDir only look; Load decides what may be read.
func isFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func isDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// Inputs names the files of one round. Only StateDir is required; the rest
// are read where given.
type Inputs struct {
	StateDir string
	// CardWatch is the driver's cardwatch.json.
	CardWatch string
	// BudgetFiles are the GPU budget files trainrun appends one record per
	// run to ({"run_dir", "gpu_seconds", "ended"}).
	BudgetFiles []string
	// RunsDir holds trainrun run directories, each with its exit.json.
	RunsDir string
}

// RoundInputs finds a round's files under a Ch 14-style round directory:
// state/, cardwatch.json, budget*/gpu.jsonl and workspace/runs/. A
// directory with a kernel/ of its own is taken as the state directory. It
// only finds them; Load refuses any that leads under hidden or scores.
func RoundInputs(dir string) (Inputs, error) {
	if forbidden(dir) {
		return Inputs{}, fmt.Errorf("%w: %s", ErrForbidden, dir)
	}
	in := Inputs{StateDir: filepath.Join(dir, "state")}
	if isDir(filepath.Join(dir, "kernel")) || isDir(filepath.Join(dir, "artifacts")) {
		in.StateDir = dir
		return in, nil
	}
	if !isDir(in.StateDir) {
		return Inputs{}, fmt.Errorf("profile: %s has no state directory", dir)
	}
	if path := filepath.Join(dir, "cardwatch.json"); isFile(path) {
		in.CardWatch = path
	}
	budgets, _ := filepath.Glob(filepath.Join(dir, "budget*", "gpu.jsonl"))
	sort.Strings(budgets)
	for _, path := range budgets {
		if isFile(path) {
			in.BudgetFiles = append(in.BudgetFiles, path)
		}
	}
	if runs := filepath.Join(dir, "workspace", "runs"); isDir(runs) {
		in.RunsDir = runs
	}
	return in, nil
}

// KernelEvent is one event of the kernel log (kernel.Event).
type KernelEvent struct {
	ID        string            `json:"id"`
	ProcessID string            `json:"process_id"`
	Type      string            `json:"type"`
	Timestamp time.Time         `json:"timestamp"`
	Data      map[string]string `json:"data,omitempty"`
}

// TraceRecord is one line of the durable trace (agentflow.TraceRecord).
type TraceRecord struct {
	Seq         int       `json:"seq"`
	Time        time.Time `json:"time"`
	AgentID     string    `json:"agent_id"`
	PID         string    `json:"pid"`
	Kind        string    `json:"kind"`
	Detail      string    `json:"detail"`
	KernelEvent string    `json:"kernel_event,omitempty"`
}

// CallRecord is the part of a calls-ledger line (inference.CallRecord) the
// profiler uses: no messages, no reply.
type CallRecord struct {
	Seq     int       `json:"seq"`
	Phase   string    `json:"phase,omitempty"`
	Start   int       `json:"start,omitempty"`
	Time    time.Time `json:"time"`
	PID     string    `json:"pid,omitempty"`
	AgentID string    `json:"agent_id,omitempty"`
	Step    int       `json:"step,omitempty"`
	// Reason, on a call that is not its step's first, says why: retry,
	// resend or repair. Older ledgers mark only a repair (Repair).
	Reason           string `json:"reason,omitempty"`
	Repair           bool   `json:"repair,omitempty"`
	Model            string `json:"model"`
	PromptTokens     int    `json:"prompt_tokens"`
	CachedTokens     int    `json:"cached_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	LatencyMS        int64  `json:"latency_ms"`
	// FirstTokenMS and ServerTiming are recorded on streamed calls'
	// outcomes from 5fadd3e on; older ledgers have neither.
	FirstTokenMS *int64            `json:"first_token_ms,omitempty"`
	ServerTiming map[string]string `json:"server_timing,omitempty"`
	Error        string            `json:"error,omitempty"`
	// ReasoningTokens is the server's count of reasoning in completion,
	// where it sends one; ledgers from before the calls ledger read it
	// have none.
	ReasoningTokens *int `json:"reasoning_tokens,omitempty"`
	// Response and Reasoning are the reply and the thinking kept apart
	// from it (since fcbe014); the profile keeps only their lengths.
	Response  string `json:"response,omitempty"`
	Reasoning string `json:"reasoning,omitempty"`
	// ReasoningSetting is, on a start line, the calling agent's reasoning
	// setting ("off", "budget N"); absent for none, and on ledgers from
	// before the setting existed.
	ReasoningSetting string `json:"reasoning_setting,omitempty"`
	// QueuedMS and QueuedBehind are, on a start line, the call's wait for
	// a slot of the backend's slot limiter and the call whose release let
	// it in; ledgers of runs without a limiter have neither.
	QueuedMS     *int64 `json:"queued_ms,omitempty"`
	QueuedBehind int    `json:"queued_behind,omitempty"`
	// Timings is the server's compute timing on an outcome, where the
	// limiter was on and the server sent one.
	Timings *ServerTimings `json:"timings,omitempty"`
	// Attempts is how many requests a limited call sent, where it re-sent
	// one inside the call. The slot was held through them all, so they stay
	// model service: the re-send is immediate, with no backoff sleep.
	Attempts int `json:"attempts,omitempty"`
}

// ServerTimings is a llama.cpp server's compute timing for one reply.
type ServerTimings struct {
	PromptMS    float64 `json:"prompt_ms"`
	PredictedMS float64 `json:"predicted_ms"`
}

// RunTiming is a run call's own split of its time (tools.RunTiming),
// recorded on its outcome from a4dfc61 on.
type RunTiming struct {
	StartedAt time.Time `json:"started_at"`
	SetupMS   int64     `json:"setup_ms"`
	ExecMS    int64     `json:"exec_ms"`
	FinishMS  int64     `json:"finish_ms"`
}

// ArtifactRecord is one entry of the artifact index (artifact.Artifact).
type ArtifactRecord struct {
	ID          string            `json:"id"`
	Type        string            `json:"type"`
	ProducerPID string            `json:"producer_pid"`
	ParentIDs   []string          `json:"parent_ids,omitempty"`
	Path        string            `json:"path"`
	SHA256      string            `json:"sha256,omitempty"`
	Metadata    map[string]string `json:"metadata,omitempty"`
	CreatedAt   time.Time         `json:"created_at"`
	// PayloadBytes is a tool outcome's payload size, from a stat of the
	// file, nothing read: about what the result added to the agent's
	// history. It is -1 where the payload is not there.
	PayloadBytes int64 `json:"-"`
}

// CardWatch is the driver's card sampler record. It keeps counts only, no
// per-sample times.
type CardWatch struct {
	IntervalS          float64 `json:"interval_s"`
	Samples            int     `json:"samples"`
	ActiveSamples      int     `json:"active_samples"`
	GPUSecondsObserved float64 `json:"gpu_seconds_observed"`
	UntrackedCount     int     `json:"untracked_count"`
	Error              *string `json:"error"`
	Started            string  `json:"started"`
	Stopped            string  `json:"stopped,omitempty"`
}

// BudgetRecord is one line of a GPU budget file: a trainrun run's wall
// seconds on the card, ending at Ended (second resolution).
type BudgetRecord struct {
	File       string  `json:"file"`
	RunDir     string  `json:"run_dir"`
	GPUSeconds float64 `json:"gpu_seconds"`
	Ended      string  `json:"ended"`
}

// TrainrunExit is the part of a trainrun exit.json the profiler uses.
type TrainrunExit struct {
	Run      string  `json:"run"`
	Status   string  `json:"status"`
	ExitCode *int    `json:"exit_code"`
	Seconds  float64 `json:"seconds"`
	LastStep *int    `json:"last_step"`
}

// Records is everything Load read for one round.
type Records struct {
	Inputs    Inputs
	Events    []KernelEvent
	Trace     []TraceRecord
	Calls     []CallRecord
	Artifacts []ArtifactRecord
	CardWatch *CardWatch
	Budget    []BudgetRecord
	Exits     []TrainrunExit
	// Payloads are the few artifact payloads the profiler reads, by ID:
	// agent_run and delegate_result (who ran under whom), and run tool
	// results (the command), decoded into payloadInfo.
	Payloads map[string]payloadInfo
	// Missing names the inputs that were not there.
	Missing []string
	// Notes are problems met while reading (a payload whose hash did not
	// match, a torn line).
	Notes []string
}

// payloadInfo is all the profiler takes from a payload.
type payloadInfo struct {
	AgentID   string
	PID       string
	ParentPID string
	// Command is a run call's command, shortened; Kind is what the whole
	// command is (runKind).
	Command string
	Kind    string
	// SpawnedPID is the child a spawn_agent call's result names.
	SpawnedPID string
	// Timing is a run outcome's timing, where it has one.
	Timing *RunTiming
}

// Load reads a round's records. A missing optional file is listed in
// Missing; a file that is there but cannot be read is an error.
func Load(in Inputs) (*Records, error) {
	if in.StateDir == "" {
		return nil, errors.New("profile: no state directory")
	}
	for _, path := range append([]string{in.StateDir, in.CardWatch, in.RunsDir}, in.BudgetFiles...) {
		if path != "" && forbidden(path) {
			return nil, fmt.Errorf("%w: %s", ErrForbidden, path)
		}
	}
	rec := &Records{Inputs: in, Payloads: map[string]payloadInfo{}}
	state := in.StateDir

	events := filepath.Join(state, "kernel", "events.json")
	ok, err := present(events)
	if err != nil {
		return nil, err
	}
	if path := events; ok {
		data, err := readFile(path)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(data, &rec.Events); err != nil {
			return nil, fmt.Errorf("profile: %s: %w", path, err)
		}
	} else {
		rec.Missing = append(rec.Missing, "kernel event log (state/kernel/events.json)")
	}

	if rec.Trace, err = readJSONL[TraceRecord](filepath.Join(state, "run", "trace.jsonl"), rec); err != nil {
		return nil, err
	}
	if rec.Trace == nil {
		rec.Missing = append(rec.Missing, "trace (state/run/trace.jsonl)")
	}
	if rec.Calls, err = readJSONL[CallRecord](filepath.Join(state, "run", "calls.jsonl"), rec); err != nil {
		return nil, err
	}
	if rec.Calls == nil {
		rec.Missing = append(rec.Missing, "model-call ledger (state/run/calls.jsonl)")
	}

	if err := loadArtifacts(rec); err != nil {
		return nil, err
	}

	if in.CardWatch != "" {
		data, err := readFile(in.CardWatch)
		if err != nil {
			return nil, err
		}
		var watch CardWatch
		if err := json.Unmarshal(data, &watch); err != nil {
			return nil, fmt.Errorf("profile: %s: %w", in.CardWatch, err)
		}
		rec.CardWatch = &watch
	} else {
		rec.Missing = append(rec.Missing, "card sampler (cardwatch.json)")
	}

	for _, path := range in.BudgetFiles {
		lines, err := readJSONL[BudgetRecord](path, rec)
		if err != nil {
			return nil, err
		}
		for i := range lines {
			lines[i].File = filepath.Base(filepath.Dir(path)) + "/" + filepath.Base(path)
		}
		rec.Budget = append(rec.Budget, lines...)
	}
	if len(in.BudgetFiles) == 0 {
		rec.Missing = append(rec.Missing, "GPU budget files (budget*/gpu.jsonl)")
	}

	if in.RunsDir != "" {
		paths, _ := filepath.Glob(filepath.Join(in.RunsDir, "*", "exit.json"))
		sort.Strings(paths)
		for _, path := range paths {
			if forbidden(path) {
				// A run directory under (or leading to) hidden or scores is
				// passed over, never read.
				rec.Notes = append(rec.Notes, "run directory passed over (hidden or scores): "+filepath.Base(filepath.Dir(path)))
				continue
			}
			data, err := readFile(path)
			if err != nil {
				return nil, err
			}
			var exit TrainrunExit
			if json.Unmarshal(data, &exit) != nil {
				rec.Notes = append(rec.Notes, "unreadable trainrun exit record: "+filepath.Base(filepath.Dir(path)))
				continue
			}
			exit.Run = filepath.Base(filepath.Dir(path))
			rec.Exits = append(rec.Exits, exit)
		}
	}
	return rec, nil
}

// readJSONL reads one record per line; a missing file is nil, a line that
// does not decode (a torn last line) is skipped and noted.
func readJSONL[T any](path string, rec *Records) ([]T, error) {
	if ok, err := present(path); err != nil || !ok {
		return nil, err
	}
	data, err := readFile(path)
	if err != nil {
		return nil, err
	}
	out := []T{}
	scanner := bufio.NewScanner(bytes.NewReader(data))
	scanner.Buffer(make([]byte, 0, 1<<20), 1<<30)
	skipped := 0
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var record T
		if json.Unmarshal(line, &record) != nil {
			skipped++
			continue
		}
		out = append(out, record)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("profile: %s: %w", path, err)
	}
	if skipped > 0 {
		rec.Notes = append(rec.Notes, fmt.Sprintf("%s: %d line(s) did not decode and were skipped", filepath.Base(path), skipped))
	}
	return out, nil
}

// loadArtifacts reads the index and the payloads the profiler needs.
func loadArtifacts(rec *Records) error {
	dir := filepath.Join(rec.Inputs.StateDir, "artifacts")
	path := filepath.Join(dir, "index.json")
	if ok, err := present(path); err != nil {
		return err
	} else if !ok {
		rec.Missing = append(rec.Missing, "artifact index (state/artifacts/index.json)")
		return nil
	}
	data, err := readFile(path)
	if err != nil {
		return err
	}
	var index map[string]ArtifactRecord
	if err := json.Unmarshal(data, &index); err != nil {
		return fmt.Errorf("profile: %s: %w", path, err)
	}
	for _, record := range index {
		rec.Artifacts = append(rec.Artifacts, record)
	}
	sort.Slice(rec.Artifacts, func(i, j int) bool {
		a, b := rec.Artifacts[i], rec.Artifacts[j]
		if !a.CreatedAt.Equal(b.CreatedAt) {
			return a.CreatedAt.Before(b.CreatedAt)
		}
		return a.ID < b.ID
	})
	for i := range rec.Artifacts {
		record := &rec.Artifacts[i]
		if record.Type != "tool_result" && record.Type != "tool_error" {
			continue
		}
		size, err := payloadSize(dir, *record)
		if err != nil {
			return err
		}
		record.PayloadBytes = size
	}
	for _, record := range rec.Artifacts {
		tool := record.Metadata["tool"]
		want := record.Type == "agent_run" || record.Type == "delegate_result" ||
			(record.Type == "tool_result" && (tool == "run" || tool == "spawn_agent")) ||
			((record.Type == "tool_error" || record.Type == "tool_cancelled") && tool == "run")
		if !want {
			continue
		}
		info, err := readPayload(dir, record)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if errors.Is(err, ErrForbidden) {
			return err
		}
		if err != nil {
			rec.Notes = append(rec.Notes, fmt.Sprintf("payload %s skipped: %v", record.ID, err))
			continue
		}
		rec.Payloads[record.ID] = info
	}
	return nil
}

// payloadPath is where an artifact's payload is in this state directory:
// the index's path may be another machine's.
func payloadPath(dir string, record ArtifactRecord) string {
	name := filepath.Base(filepath.FromSlash(record.Path))
	if name == "." || name == "/" || name == "" {
		name = record.ID + ".json"
	}
	return filepath.Join(dir, "payloads", name)
}

// payloadSize is the size of an artifact's payload file, or -1 where it is
// not there.
func payloadSize(dir string, record ArtifactRecord) (int64, error) {
	path := payloadPath(dir, record)
	if forbidden(path) {
		return 0, fmt.Errorf("%w: %s", ErrForbidden, path)
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return -1, nil
	}
	return info.Size(), nil
}

// readPayload reads an artifact's payload from this state directory (the
// index's path may be another machine's), checks its hash, and keeps only
// the fields payloadInfo names.
func readPayload(dir string, record ArtifactRecord) (payloadInfo, error) {
	path := payloadPath(dir, record)
	if ok, err := present(path); err != nil {
		return payloadInfo{}, err
	} else if !ok {
		return payloadInfo{}, fs.ErrNotExist
	}
	data, err := readFile(path)
	if err != nil {
		return payloadInfo{}, err
	}
	if record.SHA256 != "" && sha256Hex(data) != record.SHA256 {
		return payloadInfo{}, errors.New("sha256 does not match the index")
	}
	var payload struct {
		AgentID   string `json:"agent_id"`
		PID       string `json:"pid"`
		ParentPID string `json:"parent_pid"`
		Output    struct {
			Command string `json:"command"`
			PID     string `json:"pid"`
		} `json:"output"`
		Timing *RunTiming `json:"timing"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		return payloadInfo{}, err
	}
	return payloadInfo{AgentID: payload.AgentID, PID: payload.PID, ParentPID: payload.ParentPID,
		Command: shorten(payload.Output.Command), Kind: runKind(payload.Output.Command), SpawnedPID: payload.Output.PID, Timing: payload.Timing}, nil
}

// shorten keeps a command to the length the trace keeps (120 characters),
// on one line.
func shorten(value string) string {
	value = strings.Join(strings.Fields(value), " ")
	if len(value) > 120 {
		return value[:117] + "..."
	}
	return value
}
