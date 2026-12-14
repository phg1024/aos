package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/framing"
	"aos/internal/sandbox"
)

// runWaitDelay bounds how long the run tool waits for stdout/stderr to close
// after the shell exits or is killed.
var runWaitDelay = 2 * time.Second

// MaxToolOutputBytes caps file contents and command output returned to an
// agent, so a single large result cannot overflow the model context. A
// command's stdout and stderr share it.
const MaxToolOutputBytes = 64 * 1024

// MaxToolResultBytes bounds a whole tool result as the runtime records it:
// one capped output plus the fields around it, such as the echoed command.
// Compaction is validated against it.
const MaxToolResultBytes = MaxToolOutputBytes + 4096

// maxEchoedCommandBytes caps the command run echoes back; the full command
// is in the agent's own action.
const maxEchoedCommandBytes = 2048

// Search endpoints are variables so tests can point them at a local server.
var (
	instantAnswerEndpoint = "https://api.duckduckgo.com/"
	htmlSearchEndpoint    = "https://html.duckduckgo.com/html/"
)

var ErrToolDenied = errors.New("tool execution denied by capabilities")

var ErrPathDenied = errors.New("path access denied by capabilities")

type Request struct {
	Tool          string
	Args          map[string]string
	CapabilitySet capability.Set
	Mounts        []capability.Mount
	// PID is the calling process; run keeps a scratch directory per PID.
	PID string
	// HashOutputs has a run that ends hash the files it wrote by
	// redirection (Result.Wrote).
	HashOutputs bool
	// HashRan, when set on a run, finds the programs and scripts the
	// command ran, hashed, when it ends (Result.Ran). The engine sets it
	// under instrument_rules v3; dir is where the command ran.
	HashRan func(command, dir string) map[string]string
	// LeaseHeld looks up the live lease on a resource, for a run that
	// GPURequiresLease gates: who holds it ("" for no one) and how long it
	// has left. The agent runtime answers it from its lease manager. Nil
	// refuses every gated run.
	LeaseHeld func(resource string) (owner string, left time.Duration, err error)
	// NoReadPaging has read_file read as it did before pages: offset and
	// limit ignored, the file cut at MaxToolOutputBytes, and the note on a
	// cut pointing at run. It is for frozen probe arms, which behave as they
	// did when frozen.
	NoReadPaging bool
	// NoEntryStatus has run read no gpu_entry status file (Result.Entry), as
	// before delegate_runs, and for frozen probe arms.
	NoEntryStatus bool
	// GPUBudget, when set, is the tightest GPU-seconds budget the process
	// answers to. A run that would have the cards is clamped to what is left
	// of it, and runs without them once less than a second is left.
	GPUBudget *GPUBudget
	// gpuWithheld is set by run when gpu_entry or gpu_requires_lease kept the
	// cards from this run: why (gpuEntryMissing, gpuLeaseMissing).
	gpuWithheld string
}

type Result struct {
	Tool    string            `json:"tool"`
	Summary string            `json:"summary"`
	Output  map[string]string `json:"output,omitempty"`
	// Changes, on a run result, is what the command did to the workspace
	// mount's files. It is recorded, not shown to the agent. A run that was
	// cancelled or timed out returns its changes with its error.
	Changes *FileChanges `json:"changes,omitempty"`
	// Wrote, on a run result asked for with HashOutputs, is a SHA-256 of
	// each regular file the command wrote with > or >>, by absolute path,
	// taken when it ended. A command outside ParseCommandLine's grammar has
	// none. It is recorded, not shown to the agent.
	Wrote map[string]string `json:"wrote,omitempty"`
	// Ran, on a run result asked for with HashRan, is a SHA-256 of each
	// program and script the command ran, by absolute path, taken when it
	// ended. A verdict compares it with the files as they are then. It is
	// recorded, not shown to the agent.
	Ran map[string]string `json:"ran,omitempty"`
	// Timing, on a run result (or the result a cut-off run returns with its
	// error), is where the call's time went. It is recorded, not shown to
	// the agent.
	Timing *RunTiming `json:"timing,omitempty"`
	// Entry, on the result of a run of a gpu_entry that declares a status
	// file (or the result a cut-off run returns with its error), is what
	// that file said of this call, read before the call returned. Its
	// Status is also shown, as the output's entry_status.
	Entry *EntryOutcome `json:"entry,omitempty"`
}

// RunTiming splits a run call's time: StartedAt is when the call reached
// the tool; SetupMS runs from there to the command's start (checking the
// arguments, building the confined command, snapshotting the mounts);
// ExecMS is the command, until it ended and its output pipes closed; and
// FinishMS is stopping what it left running and listing the files it
// changed.
//
// GPUMS is ExecMS when the command had the cards, and 0 when it had none: what
// a GPU-seconds budget is charged. A call's processes end when it returns, so
// nothing it started holds a card past it.
type RunTiming struct {
	StartedAt time.Time `json:"started_at"`
	SetupMS   int64     `json:"setup_ms"`
	ExecMS    int64     `json:"exec_ms"`
	FinishMS  int64     `json:"finish_ms"`
	GPUMS     int64     `json:"gpu_ms,omitempty"`
}

type Runtime struct {
	evaluator capability.Evaluator
	// Protected paths (the state directory) are out of reach of every
	// tool, even where a mount and scope would grant them.
	Protected []string
	// ModelHosts are the model endpoint's hosts, which web_fetch refuses
	// unless the capability set's NetworkAllow names them.
	ModelHosts []string
	// Confine builds the confined command for run; nil means
	// sandbox.Command. Tests replace it to simulate a platform without a
	// sandbox.
	Confine func(ctx context.Context, policy sandbox.Policy, dir, command string) (*exec.Cmd, error)
	// ResolveGPUs turns allow_gpu's UUIDs into device files for run; nil means
	// sandbox.ResolveGPUs. Tests replace it to stand in for a card.
	ResolveGPUs func(uuids []string) ([]string, error)
	// ScratchRoot holds each process's run scratch directory; empty means
	// a temporary directory made on first use.
	ScratchRoot string
	// Recorded, when set, answers every permitted tool call instead of
	// running it: aos replay's recorded tool results.
	Recorded func(ctx context.Context, req Request) (Result, error)
	// RecordedSource, when set, answers ReadSource instead of reading the
	// file: aos replay's recorded publication.
	RecordedSource func(ctx context.Context, req Request) ([]byte, error)
	// CommandGroups, when set, is where run keeps a record of each running
	// command's process group (cmdgroup), from its start until the call has
	// stopped the group: the state directory's, so that aos reap can stop
	// what a dead runner left running.
	CommandGroups string
	scratchMu     sync.Mutex
}

// ErrRunUnconfined means run was refused: it cannot be confined here and
// the process may not run unconfined.
var ErrRunUnconfined = errors.New("run refused: it cannot be confined here and the process lacks unconfined_run")

// ErrNetworkDenied means a web tool was refused network access.
var ErrNetworkDenied = errors.New("network access denied by capabilities")

// MaxFetchBytes caps how much of a web_fetch response body is read.
const MaxFetchBytes = 4 << 20

// Why a path is refused, as the denial records it.
const (
	DeniedProtected = "path is in the protected state directory"
	DeniedReadOnly  = "path is in a read-only mount"
	DeniedOutside   = "path outside the granted scopes or mounts"
)

// pathDenied is ErrPathDenied with its reason.
type pathDenied struct{ reason string }

func (e pathDenied) Error() string        { return ErrPathDenied.Error() + ": " + e.reason }
func (e pathDenied) Is(target error) bool { return target == ErrPathDenied }

// DenialReason is why err refused a path, or "" if it did not.
func DenialReason(err error) string {
	var denied pathDenied
	if errors.As(err, &denied) {
		return denied.reason
	}
	var recorded recordedError
	if errors.As(err, &recorded) && recorded.sentinel == ErrPathDenied {
		return strings.TrimPrefix(recorded.text, ErrPathDenied.Error()+": ")
	}
	return ""
}

// recordedError is a tool error read back from a record: its text, and
// the kind of refusal the text shows, so a replayed refusal is logged as
// the original was.
type recordedError struct {
	text     string
	sentinel error
}

func (e recordedError) Error() string        { return e.text }
func (e recordedError) Is(target error) bool { return e.sentinel != nil && target == e.sentinel }

// RecordedError rebuilds a tool error from its recorded text.
func RecordedError(text string) error {
	err := recordedError{text: text}
	switch {
	case strings.HasPrefix(text, ErrPathDenied.Error()):
		err.sentinel = ErrPathDenied
	case strings.Contains(text, ErrNetworkDenied.Error()):
		err.sentinel = ErrNetworkDenied
	case strings.Contains(text, ErrRunUnconfined.Error()):
		err.sentinel = ErrRunUnconfined
	case strings.Contains(text, ErrGPULeaseRequired.Error()):
		err.sentinel = ErrGPULeaseRequired
	case strings.HasPrefix(text, ErrToolDenied.Error()):
		err.sentinel = ErrToolDenied
	}
	return err
}

func (r *Runtime) canRead(path string, req Request) bool {
	return r.readDenied(path, req) == nil
}

// readDenied is why path may not be read, or nil.
func (r *Runtime) readDenied(path string, req Request) error {
	switch {
	case r.protected(path):
		return pathDenied{DeniedProtected}
	case r.inOwnScratch(path, req.PID):
		return nil
	case !r.evaluator.CanRead(path, req.Mounts, req.CapabilitySet):
		return pathDenied{DeniedOutside}
	}
	return nil
}

// writeDenied is why path may not be written, or nil.
func (r *Runtime) writeDenied(path string, req Request) error {
	switch {
	case r.protected(path):
		return pathDenied{DeniedProtected}
	case r.inOwnScratch(path, req.PID):
		return nil
	case capability.InReadOnlyMount(path, req.Mounts):
		return pathDenied{DeniedReadOnly}
	case !r.evaluator.CanWrite(path, req.Mounts, req.CapabilitySet):
		return pathDenied{DeniedOutside}
	}
	return nil
}

// inOwnScratch reports whether path lies in pid's own scratch directory, once
// a run has made it. Its runs already read and write there (runPolicy's Temp),
// so the file tools may too: a script written there with write_file is one a
// run could have written itself. Another process's scratch stays closed.
func (r *Runtime) inOwnScratch(path, pid string) bool {
	root := r.Scratch()
	if root == "" || pid == "" {
		return false
	}
	return capability.Within(capability.ResolvePath(filepath.Join(root, scratchName(pid))), capability.ResolvePath(path))
}

// protected reports whether path is, or lies inside, a protected path.
func (r *Runtime) protected(path string) bool {
	resolved := capability.ResolvePath(path)
	for _, root := range r.Protected {
		if capability.Within(capability.ResolvePath(root), resolved) {
			return true
		}
	}
	return false
}

func NewRuntime() *Runtime {
	return &Runtime{evaluator: capability.Evaluator{}}
}

// ErrToolCancelled reports that the caller's context stopped a tool.
var ErrToolCancelled = errors.New("tool cancelled")

func (r *Runtime) Execute(req Request) (Result, error) {
	return r.ExecuteContext(context.Background(), req)
}

// ExecuteContext runs a tool; cancelling ctx kills a running command.
func (r *Runtime) ExecuteContext(ctx context.Context, req Request) (Result, error) {
	if !r.evaluator.ToolAllowed(req.Tool, req.CapabilitySet) {
		return Result{}, ErrToolDenied
	}
	if r.Recorded != nil {
		return r.Recorded(ctx, req)
	}

	switch req.Tool {
	case "write_file":
		path, err := requiredPath(req)
		if err != nil {
			return Result{}, err
		}
		content, ok := req.Args["content"]
		if !ok {
			return Result{}, errors.New("write_file requires content")
		}
		if err := r.writeDenied(path, req); err != nil {
			return Result{}, err
		}
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return Result{}, err
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			return Result{}, err
		}
		return Result{
			Tool:    req.Tool,
			Summary: "wrote file",
			Output: map[string]string{
				"path":  path,
				"bytes": fmt.Sprintf("%d", len(content)),
			},
		}, nil
	case "read_file":
		path, err := requiredPath(req)
		if err != nil {
			return Result{}, err
		}
		if err := r.readDenied(path, req); err != nil {
			return Result{}, err
		}
		if req.NoReadPaging {
			return readFileWhole(req.Tool, path)
		}
		offset, err := ByteArg(req.Args["offset"], 0, 0)
		if err != nil {
			return Result{}, fmt.Errorf("read_file offset must be a non-negative byte offset: %w", err)
		}
		limit, err := ByteArg(req.Args["limit"], MaxToolOutputBytes, 1)
		if err != nil {
			return Result{}, fmt.Errorf("read_file limit must be a positive number of bytes: %w", err)
		}
		contentBytes, err := os.ReadFile(path)
		if err != nil {
			return Result{}, err
		}
		return Result{
			Tool:    req.Tool,
			Summary: "read file",
			Output:  readFilePage(path, string(contentBytes), offset, min(limit, MaxToolOutputBytes)),
		}, nil
	case "edit_file":
		path, err := requiredPath(req)
		if err != nil {
			return Result{}, err
		}
		oldText := req.Args["old_text"]
		newText := req.Args["new_text"]
		replaceAll := strings.EqualFold(strings.TrimSpace(req.Args["replace_all"]), "true")
		if oldText == "" {
			return Result{}, errors.New("edit_file requires old_text")
		}
		denied := r.readDenied(path, req)
		if denied == nil {
			denied = r.writeDenied(path, req)
		}
		if denied != nil {
			return Result{}, denied
		}
		contentBytes, err := os.ReadFile(path)
		if err != nil {
			return Result{}, err
		}
		content := string(contentBytes)
		count := strings.Count(content, oldText)
		unescaped := false
		if count == 0 {
			// The prompt shows a file line that looks like a runtime line with
			// a backslash in front (framing.Escape). A model that copies it
			// means the line as the file has it. The exact text is tried
			// first, so a file that really holds the backslash still matches.
			if plain := framing.Unescape(oldText); plain != oldText {
				if count = strings.Count(content, plain); count > 0 {
					oldText, newText, unescaped = plain, framing.Unescape(newText), true
				}
			}
		}
		if count == 0 {
			return Result{}, errors.New("edit_file old_text not found")
		}
		if count > 1 && !replaceAll {
			return Result{}, errors.New("edit_file old_text matched multiple times; pass replace_all=true")
		}
		updated := content
		if replaceAll {
			updated = strings.ReplaceAll(content, oldText, newText)
		} else {
			updated = strings.Replace(content, oldText, newText, 1)
		}
		if err := os.WriteFile(path, []byte(updated), 0o644); err != nil {
			return Result{}, err
		}
		output := map[string]string{
			"path":        path,
			"occurrences": fmt.Sprintf("%d", count),
			"bytes":       fmt.Sprintf("%d", len(updated)),
		}
		if unescaped {
			output["unescaped"] = "true"
		}
		return Result{Tool: req.Tool, Summary: "edited file", Output: output}, nil
	case "list_dir":
		path := filepath.Clean(req.Args["path"])
		if path == "." || path == "" {
			path = mountRoot(req.Mounts)
		}
		if err := r.readDenied(path, req); err != nil {
			return Result{}, err
		}
		entries, err := os.ReadDir(path)
		if err != nil {
			return Result{}, err
		}
		names := make([]string, 0, len(entries))
		for _, entry := range entries {
			name := entry.Name()
			if entry.IsDir() {
				name += "/"
			}
			names = append(names, name)
		}
		sort.Strings(names)
		return Result{
			Tool:    req.Tool,
			Summary: "listed directory",
			Output: map[string]string{
				"path":    path,
				"entries": strings.Join(names, "\n"),
			},
		}, nil
	case "find_files":
		root := filepath.Clean(req.Args["root"])
		if root == "." || root == "" {
			root = mountRoot(req.Mounts)
		}
		if err := r.readDenied(root, req); err != nil {
			return Result{}, err
		}
		pattern := strings.ToLower(strings.TrimSpace(req.Args["pattern"]))
		if pattern == "" {
			return Result{}, errors.New("find_files requires pattern")
		}
		var matches []string
		err := filepath.WalkDir(root, func(path string, entry os.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if !r.canRead(path, req) {
				if entry.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return err
			}
			candidate := strings.ToLower(rel)
			if candidate == "." {
				return nil
			}
			if strings.Contains(candidate, pattern) {
				matches = append(matches, path)
			}
			return nil
		})
		if err != nil {
			return Result{}, err
		}
		sort.Strings(matches)
		return Result{
			Tool:    req.Tool,
			Summary: "found files",
			Output: map[string]string{
				"root":    root,
				"pattern": pattern,
				"matches": strings.Join(matches, "\n"),
			},
		}, nil
	case "run":
		began := time.Now()
		command := strings.TrimSpace(req.Args["command"])
		if command == "" {
			return Result{}, errors.New("run requires command")
		}
		asked, err := DurationArg("run timeout", req.Args["timeout"], 60*time.Second)
		if err != nil {
			return Result{}, err
		}
		timeout := asked
		bound := req.CapabilitySet.RunTimeoutBound()
		clamped := timeout > bound
		if clamped {
			timeout = bound
		}
		if missing := gpuEntryMissing(req, command); missing != "" {
			if req.CapabilitySet.UnconfinedRun {
				return Result{}, fmt.Errorf("%w: %s; an unconfined run cannot be kept off the card", ErrGPUEntryRequired, missing)
			}
			req.CapabilitySet.AllowGPU = nil
			req.gpuWithheld = missing
		}
		gpuClamped := false
		if spent := gpuBudgetSpent(req); spent != "" {
			if req.CapabilitySet.UnconfinedRun {
				return Result{}, fmt.Errorf("%w: %s; an unconfined run cannot be kept off the card", ErrGPUBudgetSpent, spent)
			}
			req.CapabilitySet.AllowGPU = nil
			req.gpuWithheld = spent
		} else if req.GPUBudget != nil && len(req.CapabilitySet.AllowGPU) > 0 {
			if left := time.Duration(req.GPUBudget.Left) * time.Second; timeout > left {
				timeout, gpuClamped = left, true
			}
		}
		if missing := gpuLeaseMissing(req, timeout); missing != "" {
			if req.CapabilitySet.UnconfinedRun {
				// Nothing keeps an unconfined command off the card.
				return Result{}, fmt.Errorf("%w: %s; an unconfined run cannot be kept off the card", ErrGPULeaseRequired, missing)
			}
			req.CapabilitySet.AllowGPU = nil
			req.gpuWithheld = missing
		}
		cmdCtx, cancel := context.WithTimeout(ctx, timeout)
		defer cancel()
		cmd, confinement, err := r.runCommand(cmdCtx, req, command)
		if err != nil {
			return Result{}, err
		}
		changes := watchChanges(req.Mounts)
		entryStatus := r.watchEntryStatus(req, command)
		isolateProcessGroup(cmd)
		// Bound the wait for output pipes in case a detached descendant still holds them.
		cmd.WaitDelay = runWaitDelay
		cmd.Stdin = nil
		var stdoutBuf, stderrBuf bytes.Buffer
		cmd.Stdout = &stdoutBuf
		cmd.Stderr = &stderrBuf
		// Run, in its two halves, timed. On Linux the command dies with the
		// thread that starts it (Pdeathsig), so that thread is held until the
		// command has been waited for (lockStartingThread).
		unlockThread := lockStartingThread()
		err = cmd.Start()
		started := time.Now()
		var recordErr error
		if err == nil {
			// The group is on record in the state directory until the call has
			// stopped it, for aos reap should this runner die first.
			var forget func()
			forget, recordErr = r.recordGroup(cmd, req, command)
			if forget != nil {
				defer forget()
			}
		}
		if err == nil && recordErr == nil {
			err = cmd.Wait()
		}
		unlockThread()
		if recordErr != nil {
			return Result{}, recordErr
		}
		waited := time.Now()
		timing := func() *RunTiming {
			t := &RunTiming{StartedAt: began.UTC(), SetupMS: started.Sub(began).Milliseconds(), ExecMS: waited.Sub(started).Milliseconds(), FinishMS: time.Since(waited).Milliseconds()}
			if len(req.CapabilitySet.AllowGPU) > 0 {
				t.GPUMS = t.ExecMS
			}
			return t
		}
		// Nothing a command starts outlives its call: a child it left running
		// in the background (`cmd &`, nohup) is killed with the group now, so it
		// cannot run on past the call's timeout, the agent, or into the gate.
		leftRunning := stopProcessGroup(cmd)
		// The entry's status file, now that nothing of the call runs and
		// before anything of it is returned (EntryOutcome's known limit).
		entry := entryStatus.read(req, r.evaluator)
		exitCode := 0
		if err != nil {
			// A command cut off may have changed files before it stopped; the
			// result carries those changes with the error.
			if ctx.Err() != nil {
				files := changes()
				return Result{Tool: req.Tool, Changes: files, Timing: timing(), Entry: entry}, fmt.Errorf("%w: %w", ErrToolCancelled, ctx.Err())
			}
			if cmdCtx.Err() != nil {
				files := changes()
				if gpuClamped {
					return Result{Tool: req.Tool, Changes: files, Timing: timing(), Entry: entry}, fmt.Errorf("command execution timed out after %s, what was left of the GPU budget of %s (asked for %s)", timeout, req.GPUBudget.Owner, asked)
				}
				if clamped {
					return Result{Tool: req.Tool, Changes: files, Timing: timing(), Entry: entry}, fmt.Errorf("command execution timed out after %s, this process's limit (asked for %s)", timeout, asked)
				}
				return Result{Tool: req.Tool, Changes: files, Timing: timing(), Entry: entry}, fmt.Errorf("command execution timed out after %s", timeout)
			}
			if exitErr, ok := err.(*exec.ExitError); ok {
				exitCode = exitErr.ExitCode()
			} else {
				exitCode = 1
			}
		}
		stdout, stderr := capStreams(stdoutBuf.String(), stderrBuf.String())
		output := map[string]string{
			"command":       echoedCommand(command),
			"stdout":        stdout,
			"stderr":        stderr,
			"exit_code":     fmt.Sprintf("%d", exitCode),
			"confinement":   confinement,
			"timeout":       timeout.String(),
			"timeout_bound": bound.String(),
		}
		if clamped {
			output["timeout_clamped"] = "true"
		}
		if req.gpuWithheld != "" {
			output["gpu"] = "ran without the card: " + req.gpuWithheld
		} else if req.GPUBudget != nil && len(req.CapabilitySet.AllowGPU) > 0 {
			output["gpu_budget"] = fmt.Sprintf("%ds of the GPU budget of %s were left when this run started", int(req.GPUBudget.Left), req.GPUBudget.Owner)
			if gpuClamped {
				output["timeout_clamped"] = "true"
			}
		}
		if entry != nil {
			output["entry_status"] = entry.Status
		}
		if leftRunning {
			output["background"] = "killed: a run call's processes end when it returns; run long commands in the foreground with a timeout"
		}
		result := Result{
			Tool:    req.Tool,
			Summary: fmt.Sprintf("ran command (exit: %d)", exitCode),
			Output:  output,
			Changes: changes(),
			Entry:   entry,
		}
		if req.HashOutputs {
			result.Wrote = redirectHashes(command, mountRoot(req.Mounts))
		}
		if req.HashRan != nil {
			result.Ran = req.HashRan(command, mountRoot(req.Mounts))
		}
		result.Timing = timing()
		return result, nil
	case "web_search":
		query := strings.TrimSpace(req.Args["query"])
		if query == "" {
			return Result{}, errors.New("web_search requires query")
		}
		if !req.CapabilitySet.AllowNetwork {
			return Result{}, fmt.Errorf("%w: web_search needs allow_network", ErrNetworkDenied)
		}
		timeout, err := DurationArg("web_search timeout", req.Args["timeout"], 30*time.Second)
		if err != nil {
			return Result{}, err
		}
		searchURL := instantAnswerEndpoint + "?q=" + url.QueryEscape(query) + "&format=json&no_html=1"
		client := &http.Client{
			Timeout: timeout,
		}
		resp, err := getWithUserAgent(client, searchURL)
		if err != nil {
			return Result{}, fmt.Errorf("web search failed: %w", err)
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return Result{}, fmt.Errorf("failed to read search response: %w", err)
		}
		var result map[string]interface{}
		if err := json.Unmarshal(body, &result); err != nil {
			return Result{}, fmt.Errorf("failed to parse search response: %w", err)
		}
		summary := summarizeInstantAnswer(result)
		if strings.TrimSpace(summary) == "" {
			htmlSummary, htmlURL, _, htmlErr := fallbackHTMLSearch(client, query)
			if htmlErr == nil && strings.TrimSpace(htmlSummary) != "" {
				return Result{
					Tool:    req.Tool,
					Summary: "web search completed",
					Output: map[string]string{
						"query":      query,
						"status":     "200",
						"source":     "duckduckgo_html",
						"search_url": htmlURL,
						"result":     htmlSummary,
					},
				}, nil
			}
		}
		return Result{
			Tool:    req.Tool,
			Summary: "web search completed",
			Output: map[string]string{
				"query":      query,
				"status":     fmt.Sprintf("%d", resp.StatusCode),
				"source":     "duckduckgo_instant_answer",
				"search_url": searchURL,
				"result":     summary,
			},
		}, nil
	case "web_fetch":
		targetURL := strings.TrimSpace(req.Args["url"])
		if targetURL == "" {
			return Result{}, errors.New("web_fetch requires url")
		}
		parsedURL, parseErr := url.Parse(targetURL)
		if parseErr != nil || (parsedURL.Scheme != "http" && parsedURL.Scheme != "https") || parsedURL.Hostname() == "" {
			return Result{}, errors.New("web_fetch requires a valid http or https url")
		}
		if !req.CapabilitySet.AllowNetwork {
			return Result{}, fmt.Errorf("%w: web_fetch needs allow_network", ErrNetworkDenied)
		}
		timeout, err := DurationArg("web_fetch timeout", req.Args["timeout"], 60*time.Second)
		if err != nil {
			return Result{}, err
		}
		client := r.fetchClient(req.CapabilitySet, timeout)
		resp, err := client.Get(targetURL)
		if err != nil {
			if errors.Is(err, ErrNetworkDenied) {
				return Result{}, fmt.Errorf("web fetch refused: %w", err)
			}
			return Result{}, fmt.Errorf("web fetch failed: %w", err)
		}
		defer resp.Body.Close()
		// Cap while reading, so a huge or endless body is never buffered.
		body, err := io.ReadAll(io.LimitReader(resp.Body, MaxFetchBytes+1))
		if err != nil {
			return Result{}, fmt.Errorf("failed to read response: %w", err)
		}
		bodyTruncated := len(body) > MaxFetchBytes
		if bodyTruncated {
			body = body[:MaxFetchBytes]
		}
		contentType := resp.Header.Get("Content-Type")
		fullText := string(body)
		if strings.Contains(strings.ToLower(contentType), "html") || strings.Contains(strings.ToLower(fullText[:min(len(fullText), 512)]), "<html") {
			fullText = simpleHTMLToText(fullText)
		}
		offset := 0
		if raw := strings.TrimSpace(req.Args["offset"]); raw != "" {
			parsed, parseErr := strconv.Atoi(raw)
			if parseErr != nil || parsed < 0 {
				return Result{}, errors.New("web_fetch offset must be a non-negative byte offset")
			}
			offset = min(parsed, len(fullText))
			for offset > 0 && offset < len(fullText) && !utf8.RuneStart(fullText[offset]) {
				offset--
			}
		}
		next := min(offset+MaxToolOutputBytes, len(fullText))
		for next > offset && next < len(fullText) && !utf8.RuneStart(fullText[next]) {
			next--
		}
		text, truncated := capToolOutput(fullText[offset:], fmt.Sprintf("call web_fetch again with offset=%d to continue", next))
		output := map[string]string{
			"url":          targetURL,
			"status":       fmt.Sprintf("%d", resp.StatusCode),
			"content_type": contentType,
			"text":         text,
			"text_bytes":   fmt.Sprintf("%d", len(fullText)),
		}
		if truncated {
			output["truncated"] = "true"
		}
		if bodyTruncated {
			output["body_truncated"] = fmt.Sprintf("true: only the first %d bytes of the response were read", MaxFetchBytes)
		}
		return Result{
			Tool:    req.Tool,
			Summary: "web fetch completed",
			Output:  output,
		}, nil
	default:
		return Result{}, errors.New("unknown tool")
	}
}

func (r *Runtime) ExecuteAndRecord(store *artifact.Store, producerPID string, req Request) (Result, artifact.Artifact, error) {
	result, err := r.Execute(req)
	if err != nil {
		return Result{}, artifact.Artifact{}, err
	}
	record, err := store.CreateJSON("tool_result", producerPID, result, nil, map[string]string{
		"tool": result.Tool,
	})
	if err != nil {
		return Result{}, artifact.Artifact{}, err
	}
	return result, record, nil
}

// requiredPath is the request's path argument, cleaned. A missing or blank
// path is an argument error, not a capability decision: cleaned, it would
// be "." and be refused as outside the grants. (list_dir and find_files
// take an empty path as the mount root.)
func requiredPath(req Request) (string, error) {
	path := req.Args["path"]
	if strings.TrimSpace(path) == "" {
		return "", fmt.Errorf("%s requires path", req.Tool)
	}
	return filepath.Clean(path), nil
}

func mountRoot(mounts []capability.Mount) string {
	if len(mounts) == 0 {
		return "."
	}
	return filepath.Clean(mounts[0].HostPath)
}

// readFilePage is one page of a file read: at most limit bytes from
// offset, both moved back to a rune's start (a page always holds at least
// one rune). A whole file read from its start is path and content, as it
// always was. A page that leaves bytes after it says how to read on,
// in its content and in next_offset; any paged read reports offset and
// size_bytes.
func readFilePage(path, text string, offset, limit int) map[string]string {
	offset = min(offset, len(text))
	for offset > 0 && offset < len(text) && !utf8.RuneStart(text[offset]) {
		offset--
	}
	end := len(text)
	if limit < len(text)-offset {
		end = offset + limit
		for end > offset && !utf8.RuneStart(text[end]) {
			end--
		}
		if end == offset {
			_, size := utf8.DecodeRuneInString(text[offset:])
			end = offset + size
		}
	}
	output := map[string]string{"path": path, "content": text[offset:end]}
	if offset == 0 && end == len(text) {
		return output
	}
	output["offset"] = strconv.Itoa(offset)
	output["size_bytes"] = strconv.Itoa(len(text))
	if end < len(text) {
		output["truncated"] = "true"
		output["next_offset"] = strconv.Itoa(end)
		output["content"] += fmt.Sprintf("\n[truncated: showing bytes %d-%d of %d; call read_file again with offset=%d to continue]", offset, end, len(text), end)
	}
	return output
}

// ByteArg reads a byte count or offset argument: empty is fallback, and
// anything but a whole number of at least least is an error. A number too
// large to hold is the largest int.
func ByteArg(raw string, fallback, least int) (int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return fallback, nil
	}
	n, err := strconv.Atoi(raw)
	if errors.Is(err, strconv.ErrRange) && !strings.HasPrefix(raw, "-") {
		return int(^uint(0) >> 1), nil
	}
	if err != nil {
		return 0, err
	}
	if n < least {
		return 0, fmt.Errorf("got %d", n)
	}
	return n, nil
}

// readFileWhole is read_file from before pages (Request.NoReadPaging).
func readFileWhole(tool, path string) (Result, error) {
	contentBytes, err := os.ReadFile(path)
	if err != nil {
		return Result{}, err
	}
	content, truncated := capToolOutput(string(contentBytes), "use run with head, tail, sed -n, or a script to inspect the rest")
	output := map[string]string{
		"path":    path,
		"content": content,
	}
	if truncated {
		output["truncated"] = "true"
		output["size_bytes"] = fmt.Sprintf("%d", len(contentBytes))
	}
	return Result{Tool: tool, Summary: "read file", Output: output}, nil
}

// capToolOutput truncates s to MaxToolOutputBytes on a UTF-8 boundary and
// appends a notice with the dropped size and how to see more.
func capToolOutput(s, hint string) (string, bool) {
	return capAt(s, MaxToolOutputBytes, hint)
}

// capAt truncates s to limit bytes on a UTF-8 boundary, with the notice.
func capAt(s string, limit int, hint string) (string, bool) {
	if len(s) <= limit {
		return s, false
	}
	cut := limit
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + fmt.Sprintf("\n[truncated: showing %d of %d bytes; %s]", cut, len(s), hint), true
}

// capStreams caps a command's stdout and stderr together at
// MaxToolOutputBytes: each may keep half, and what one leaves unused the
// other may take.
func capStreams(stdout, stderr string) (string, string) {
	const hint = "redirect output to a file and inspect it in smaller pieces"
	if len(stdout)+len(stderr) <= MaxToolOutputBytes {
		return stdout, stderr
	}
	outLimit, errLimit := MaxToolOutputBytes/2, MaxToolOutputBytes/2
	switch {
	case len(stdout) < outLimit:
		errLimit = MaxToolOutputBytes - len(stdout)
	case len(stderr) < errLimit:
		outLimit = MaxToolOutputBytes - len(stderr)
	}
	stdout, _ = capAt(stdout, outLimit, hint)
	stderr, _ = capAt(stderr, errLimit, hint)
	return stdout, stderr
}

func echoedCommand(command string) string {
	capped, _ := capAt(command, maxEchoedCommandBytes, "the full command is in your action")
	return capped
}

// truncateString truncates a string to maxLen characters
func truncateString(s string, maxLen int) string {
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "..."
}

// simpleHTMLToText converts basic HTML to plain text
func simpleHTMLToText(html string) string {
	text := html
	// Remove script tags
	text = removeTag(text, "script")
	// Remove style tags
	text = removeTag(text, "style")
	// Remove all other tags
	text = stripTags(text)
	// Normalize whitespace
	text = normalizeWhitespace(text)
	return text
}

func removeTag(s, tag string) string {
	open := "<" + strings.ToLower(tag)
	close := "</" + strings.ToLower(tag)
	lower := strings.ToLower(s)
	for {
		startOpen := strings.Index(lower, open)
		if startOpen == -1 {
			break
		}
		endOpen := strings.Index(lower[startOpen:], ">")
		if endOpen == -1 {
			break
		}
		contentStart := startOpen + endOpen + 1
		startCloseRel := strings.Index(lower[contentStart:], close)
		if startCloseRel == -1 {
			s = s[:startOpen] + s[contentStart:]
			lower = strings.ToLower(s)
			continue
		}
		startClose := contentStart + startCloseRel
		endClose := strings.Index(lower[startClose:], ">")
		if endClose == -1 {
			s = s[:startOpen] + s[startClose+len(close):]
			lower = strings.ToLower(s)
			continue
		}
		s = s[:startOpen] + s[startClose+endClose+1:]
		lower = strings.ToLower(s)
	}
	return s
}

func stripTags(s string) string {
	var result strings.Builder
	inTag := false
	for _, ch := range s {
		if ch == '<' {
			inTag = true
		} else if ch == '>' {
			inTag = false
		} else if !inTag {
			result.WriteRune(ch)
		}
	}
	return result.String()
}

func normalizeWhitespace(s string) string {
	fields := strings.Fields(s)
	return strings.Join(fields, " ")
}

func getWithUserAgent(client *http.Client, target string) (*http.Response, error) {
	request, err := http.NewRequest(http.MethodGet, target, nil)
	if err != nil {
		return nil, err
	}
	request.Header.Set("User-Agent", "Mozilla/5.0 (compatible; AOS/1.0; +https://example.invalid/aos)")
	request.Header.Set("Accept-Language", "en-US,en;q=0.9")
	return client.Do(request)
}

func summarizeInstantAnswer(result map[string]interface{}) string {
	var summary strings.Builder
	if abstract, ok := result["Abstract"].(string); ok && abstract != "" {
		summary.WriteString("Abstract: " + abstract + "\n")
	}
	if abstractURL, ok := result["AbstractURL"].(string); ok && abstractURL != "" {
		summary.WriteString("URL: " + abstractURL + "\n")
	}
	if abstractSource, ok := result["AbstractSource"].(string); ok && abstractSource != "" {
		summary.WriteString("Source: " + abstractSource + "\n")
	}
	if related, ok := result["RelatedTopics"].([]interface{}); ok {
		count := 0
		for _, topic := range related {
			if count >= 5 {
				break
			}
			entry, ok := topic.(map[string]interface{})
			if !ok {
				continue
			}
			text, _ := entry["Text"].(string)
			firstURL, _ := entry["FirstURL"].(string)
			if text == "" && firstURL == "" {
				continue
			}
			if count == 0 {
				summary.WriteString("\nRelated topics:\n")
			}
			count++
			if text != "" {
				summary.WriteString("  - " + text + "\n")
			}
			if firstURL != "" {
				summary.WriteString("    URL: " + firstURL + "\n")
			}
		}
	}
	return strings.TrimSpace(summary.String())
}

func fallbackHTMLSearch(client *http.Client, query string) (summary string, searchURL string, raw string, err error) {
	searchURL = htmlSearchEndpoint + "?q=" + url.QueryEscape(query)
	resp, err := getWithUserAgent(client, searchURL)
	if err != nil {
		return "", searchURL, "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", searchURL, "", err
	}
	raw = string(body)
	results := extractHTMLSearchResults(raw)
	if len(results) == 0 {
		return "", searchURL, raw, nil
	}
	var builder strings.Builder
	for i, result := range results {
		if i >= 5 {
			break
		}
		builder.WriteString(fmt.Sprintf("%d. %s\n", i+1, result.Title))
		if result.URL != "" {
			builder.WriteString("   URL: " + result.URL + "\n")
		}
		if result.Snippet != "" {
			builder.WriteString("   Snippet: " + result.Snippet + "\n")
		}
	}
	return strings.TrimSpace(builder.String()), searchURL, raw, nil
}

type htmlSearchResult struct {
	Title   string
	URL     string
	Snippet string
}

var (
	resultAnchorPattern  = regexp.MustCompile(`(?is)<a[^>]+class="[^"]*(?:result__a|result-link)[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>`)
	resultSnippetPattern = regexp.MustCompile(`(?is)<a[^>]+class="[^"]*(?:result__snippet|result-snippet)[^"]*"[^>]*>(.*?)</a>|<div[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>`)
)

func extractHTMLSearchResults(html string) []htmlSearchResult {
	anchors := resultAnchorPattern.FindAllStringSubmatch(html, 10)
	if len(anchors) == 0 {
		return nil
	}
	snippets := resultSnippetPattern.FindAllStringSubmatch(html, 10)
	results := make([]htmlSearchResult, 0, len(anchors))
	for i, match := range anchors {
		targetURL := decodeDuckDuckGoRedirect(htmlEntityDecode(match[1]))
		title := normalizeWhitespace(stripTags(htmlEntityDecode(match[2])))
		if title == "" || targetURL == "" {
			continue
		}
		snippet := ""
		if i < len(snippets) {
			snippet = htmlEntityDecode(snippets[i][1])
			if snippet == "" && len(snippets[i]) > 2 {
				snippet = htmlEntityDecode(snippets[i][2])
			}
			snippet = normalizeWhitespace(stripTags(snippet))
		}
		results = append(results, htmlSearchResult{
			Title:   title,
			URL:     targetURL,
			Snippet: snippet,
		})
	}
	return results
}

func decodeDuckDuckGoRedirect(target string) string {
	parsed, err := url.Parse(target)
	if err != nil {
		return target
	}
	if uddg := parsed.Query().Get("uddg"); uddg != "" {
		decoded, err := url.QueryUnescape(uddg)
		if err == nil && decoded != "" {
			return decoded
		}
		return uddg
	}
	return target
}

func htmlEntityDecode(input string) string {
	replacer := strings.NewReplacer(
		"&amp;", "&",
		"&lt;", "<",
		"&gt;", ">",
		"&quot;", "\"",
		"&#39;", "'",
		"&apos;", "'",
		"&nbsp;", " ",
	)
	return replacer.Replace(input)
}
