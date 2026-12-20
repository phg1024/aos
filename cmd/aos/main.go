package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"aos/internal/agentflow"
	"aos/internal/app"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/cmdgroup"
	"aos/internal/inference"
	"aos/internal/inspect"
	"aos/internal/ipc"
	"aos/internal/kernel"
	"aos/internal/lease"
	"aos/internal/runlog"
	"aos/internal/runtime"
	"aos/internal/skills"
	"aos/internal/statedir"
	"aos/internal/tools"
	"aos/internal/workflow"
)

type arrayFlags []string

func (a *arrayFlags) String() string {
	return fmt.Sprintf("%v", []string(*a))
}

func (a *arrayFlags) Set(value string) error {
	*a = append(*a, value)
	return nil
}

func main() {
	if len(os.Args) < 2 {
		printUsage()
		return
	}

	switch os.Args[1] {
	case "run":
		run(os.Args[2:])
	case "inspect":
		inspectRun(os.Args[2:])
	case "reap":
		reapRun(os.Args[2:])
	case "recover":
		recoverRun(os.Args[2:])
	case "replay":
		replayRun(os.Args[2:])
	case "probe-memory":
		probeMemory(os.Args[2:])
	default:
		printUsage()
	}
}

// parseInterspersed parses flags wherever they appear among args and
// returns the other arguments in order, so "inspect DIR --json" works as
// well as "inspect --json DIR".
func parseInterspersed(fs *flag.FlagSet, args []string) []string {
	var positional []string
	for {
		_ = fs.Parse(args)
		if fs.NArg() == 0 {
			return positional
		}
		positional = append(positional, fs.Arg(0))
		args = fs.Args()[1:]
	}
}

// reapRun closes the processes a dead run left without an exit record.
func reapRun(args []string) {
	fs := flag.NewFlagSet("reap", flag.ExitOnError)
	positional := parseInterspersed(fs, args)
	if len(positional) != 1 {
		fmt.Fprintln(os.Stderr, "usage: aos reap <state-dir>")
		os.Exit(2)
	}
	result, err := statedir.ReapAll(positional[0])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for _, stopped := range result.Stopped {
		fmt.Println(statedir.DescribeStopped(stopped) + " (" + stopped.Record.Owner + ")")
	}
	reaped := result.Processes
	if len(reaped) == 0 {
		fmt.Println("nothing to reap: every process has an exit record")
		return
	}
	fmt.Printf("reaped %d orphaned processes (exit 1, retryable, %q): %s\n", len(reaped), statedir.OrphanReason, strings.Join(reaped, ", "))
}

// inspectRun prints what a run did from its state directory alone, with
// no model calls, so it also works after a crash or kill.
func inspectRun(args []string) {
	fs := flag.NewFlagSet("inspect", flag.ExitOnError)
	asJSON := fs.Bool("json", false, "print the report as JSON")
	tail := fs.Int("tail", 20, "number of trailing trace events to show (-1 for all)")
	deadLetter := fs.String("dead-letter", "", "print this dead letter's message, by its ID, as JSON")
	positional := parseInterspersed(fs, args)
	if len(positional) != 1 {
		fmt.Fprintln(os.Stderr, "usage: aos inspect [--json] [--tail N] [--dead-letter ID] <state-dir>  (flags may also follow the path)")
		os.Exit(2)
	}
	if *deadLetter != "" {
		message, err := inspect.DeadLetterBody(positional[0], *deadLetter)
		if err == nil {
			// JSON, so a body's control characters cannot reach the terminal.
			encoder := json.NewEncoder(os.Stdout)
			encoder.SetIndent("", "  ")
			err = encoder.Encode(message)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	report, err := inspect.Load(positional[0], *tail)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if *asJSON {
		if err := report.WriteJSON(os.Stdout); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	report.WriteText(os.Stdout)
}

func run(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	var inputs arrayFlags
	var outputPath string
	var workflowPath string
	var reportPath string
	var stateDir string
	var trace bool
	var verify string
	var timeBudget time.Duration
	var strictTime bool
	var tokenBudget int
	var gpuBudget time.Duration
	var requireWindow bool
	var apiKeyFile string
	fs.Var(&inputs, "input", "input file path (repeatable)")
	fs.StringVar(&outputPath, "output", "", "output file path")
	fs.StringVar(&workflowPath, "workflow", "", "workflow JSON spec path")
	fs.StringVar(&reportPath, "report", "", "optional HTML report output path")
	fs.StringVar(&stateDir, "state-dir", "", "optional state directory for workflow runs")
	fs.BoolVar(&trace, "trace", getenvBool("AOS_TRACE", false), "print real-time agent actions during workflow runs")
	fs.StringVar(&verify, "verify", string(workflow.VerificationNone), "verification policy without --workflow: none, required, or best_effort")
	fs.DurationVar(&timeBudget, "time-budget", 0, "wall-clock budget for a --workflow run (e.g. 15m); agents see the time used and left each step and are told to commit near the end")
	fs.BoolVar(&strictTime, "strict-time-budget", false, "enforce --time-budget: stop the run, cancelling the model call or command in flight, when it runs out")
	fs.IntVar(&tokenBudget, "token-budget", 0, "model tokens (prompt+completion, cached included) the whole --workflow run may use; enforced")
	fs.DurationVar(&gpuBudget, "gpu-budget", 0, "seconds on the cards the whole --workflow run's run commands may hold (e.g. 1h), charged at each command's exec time; a run is cut to what is left, and runs without the card once none is")
	fs.BoolVar(&requireWindow, "require-context-window", getenvBool(inference.RequireContextWindowEnv, false), "refuse to start a --workflow run when no context window is known (AOS_LLM_CONTEXT_WINDOW unset and the server reports none)")
	fs.StringVar(&apiKeyFile, "api-key-file", "", "read the model API key from this file (mode 600 or stricter; one line, whitespace trimmed) instead of "+inference.LLMKeyFileEnv+" or, for the anthropic and openai backends, "+inference.AnthropicKeyFileEnv+" and "+inference.OpenAIKeyFileEnv)
	_ = fs.Parse(args)

	goal := ""
	if fs.NArg() > 0 {
		goal = fs.Arg(0)
	}

	llmConfig, err := inference.LoadBackendConfigWithKeyFile(120*time.Second, apiKeyFile)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	var windowRecord map[string]string
	if workflowPath != "" {
		var err error
		if llmConfig, windowRecord, err = contextWindow(context.Background(), llmConfig, requireWindow, os.Stderr); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	backend := inference.NewBackendFromConfig(llmConfig, inference.BackendOptions{})

	if workflowPath != "" {
		budget := capability.Budget{Seconds: int(timeBudget.Round(time.Second).Seconds()), Tokens: tokenBudget, GPUSeconds: int(gpuBudget.Round(time.Second).Seconds())}
		budget.StrictTime = strictTime && budget.Seconds > 0
		runRecord = buildRecord()
		maps.Copy(runRecord, backendRecord(llmConfig))
		maps.Copy(runRecord, windowRecord)
		ctx, stop := terminationContext(context.Background())
		defer stop()
		if err := runWorkflow(ctx, backend, llmConfig.CompactionPolicy(), budget, workflowPath, []string(inputs), outputPath, reportPath, stateDir, goal, trace); err != nil {
			fmt.Fprintln(os.Stderr, err)
			var failed workflowFailed
			if errors.As(err, &failed) {
				os.Exit(failed.exitCode())
			}
			os.Exit(1)
		}
		return
	}

	policy, err := workflow.ParseVerificationPolicy(verify)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	result, err := app.AssembleFiles(context.Background(), backend, app.AssembleRequest{
		Goal:         goal,
		InputPaths:   []string(inputs),
		OutputPath:   outputPath,
		Verification: policy,
		Model:        llmConfig.Model,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	bytes, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println(string(bytes))
	if app.BestEffortRejected(result) {
		fmt.Fprintf(os.Stderr, "verification best_effort: the verifier rejected the output, which is kept at %s: %s\n", result.OutputPath, result.VerificationReason)
		os.Exit(1)
	}
}

// contextWindow is config with the server's context window when none is
// configured (inference.ResolveContextWindow), and what the run record
// says of it: context_window_source, and context_window_warning when the
// window is unknown, which stderr says too. With require, an unknown
// window is an error and the run does not start. The fallback compaction
// itself (runtime.DefaultCompactionPolicy) is unchanged.
func contextWindow(ctx context.Context, config inference.BackendConfig, require bool, stderr io.Writer) (inference.BackendConfig, map[string]string, error) {
	config, source := inference.ResolveContextWindow(ctx, config, nil)
	record := map[string]string{"context_window_source": source}
	if source != inference.WindowUnknown {
		return config, record, nil
	}
	if require {
		return config, nil, fmt.Errorf("aos run: refusing to start (--require-context-window, %s): %s", inference.RequireContextWindowEnv, inference.NoWindow)
	}
	fmt.Fprintln(stderr, "aos run: WARNING: "+inference.UnknownWindowWarning)
	record["context_window_warning"] = inference.UnknownWindowWarning
	return config, record, nil
}

// backendRetry is how agents retry failed model calls; tests shorten it.
var backendRetry runtime.BackendRetryPolicy

func runWorkflow(ctx context.Context, backend agentflow.JSONCompleter, compaction runtime.CompactionPolicy, budget capability.Budget, workflowPath string, inputs []string, outputPath, reportPath, stateDir, goal string, trace bool) error {
	if err := compaction.Validate(tools.MaxToolResultBytes); err != nil {
		return err
	}
	spec, err := loadWorkflow(workflowPath)
	if err != nil {
		return err
	}

	if stateDir == "" {
		stateDir, err = os.MkdirTemp("", "aos-workflow-*")
		if err != nil {
			return err
		}
	}
	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		return err
	}
	releaseLock, err := statedir.Lock(stateDir)
	if err != nil {
		return err
	}
	defer releaseLock()

	w, err := openWorkflowEngine(stateDir, spec, backend, trace)
	if err != nil {
		return err
	}
	w.engine.Compaction = compaction
	w.engine.Budget = budget
	w.engine.RunRecord = runRecord

	summary, runErr := w.engine.Run(ctx, spec, agentflow.RunRequest{
		Goal:       goal,
		InputPaths: inputs,
		OutputPath: outputPath,
	})
	return w.report(spec, summary, runErr, outputPath, reportPath, stateDir, nil)
}

// loadWorkflow reads, decodes and checks a workflow spec as aos run takes
// it: skill roots resolved beside the file, host paths checked, writable
// mounts made.
func loadWorkflow(workflowPath string) (agentflow.WorkflowSpec, error) {
	specBytes, err := os.ReadFile(workflowPath)
	if err != nil {
		return agentflow.WorkflowSpec{}, err
	}
	spec, err := agentflow.DecodeWorkflowSpec(specBytes)
	if err != nil {
		return spec, fmt.Errorf("%s: %w", workflowPath, err)
	}
	if err := spec.Validate(); err != nil {
		return spec, fmt.Errorf("%s: %w", workflowPath, err)
	}
	ownSkillRoots := resolveSkillRoots(spec.SkillRoots, filepath.Dir(workflowPath))
	if err := agentflow.PreflightHostPaths(spec, ownSkillRoots); err != nil {
		return spec, err
	}
	spec.SkillRoots = dedupeStrings(append(defaultSkillRoots(filepath.Dir(workflowPath)), ownSkillRoots...))
	createWritableMounts(spec)
	return spec, nil
}

// workflowEngine is an engine on a state directory, with the stores it
// runs on and the run's trace and call ledger.
type workflowEngine struct {
	engine   *agentflow.Engine
	kernel   *kernel.Kernel
	store    *artifact.Store
	traceLog *runlog.Log
	callLog  *runlog.Log
	backend  agentflow.JSONCompleter
}

// openWorkflowEngine opens the stores of stateDir, whose lock the caller
// holds, and the engine on them that runs spec with backend. The caller
// sets the budget, compaction and run record.
func openWorkflowEngine(stateDir string, spec agentflow.WorkflowSpec, backend agentflow.JSONCompleter, trace bool) (*workflowEngine, error) {
	k, err := kernel.New(filepath.Join(stateDir, "kernel"))
	if err != nil {
		return nil, err
	}
	store, err := artifact.New(filepath.Join(stateDir, "artifacts"))
	if err != nil {
		return nil, err
	}
	leaseManager, err := lease.New(filepath.Join(stateDir, "leases"), k)
	if err != nil {
		return nil, err
	}
	// The same mailbox bus aos-tui uses, so agents can send, publish and
	// subscribe in batch runs too.
	bus, err := ipc.New(filepath.Join(stateDir, "bus"), k)
	if err != nil {
		return nil, err
	}

	engine := &agentflow.Engine{
		Kernel:    k,
		Artifacts: store,
		Leases:    leaseManager,
		Bus:       bus,
		Tools:     toolRuntime(stateDir),
		Factory: agentflow.StaticBackendFactory{
			Completer: backend,
			Skills:    skills.NewRegistry(spec.SkillRoots),
		},
		BackendRetry: backendRetry,
	}
	// An injected fault (Ch 16 G9), refused unless the workflow allows it.
	if engine.Fault, err = agentflow.ParseFault(os.Getenv(agentflow.FaultEnv)); err != nil {
		return nil, err
	}
	// The trace and the model-call ledger go to disk as the run happens, so
	// a killed run can still be inspected (aos inspect).
	traceLog, err := runlog.Open(runlog.Path(stateDir, runlog.TraceFile))
	if err != nil {
		return nil, err
	}
	callLog, err := runlog.Open(runlog.Path(stateDir, runlog.CallsFile))
	if err != nil {
		return nil, err
	}
	if recorder, ok := backend.(interface{ SetCallLog(*runlog.Log) }); ok {
		recorder.SetCallLog(callLog)
	}
	var stdoutTrace func(agentflow.TraceEvent)
	if trace {
		stdoutTrace = agentflow.NewStdoutTracer()
	}
	engine.Trace = agentflow.Tracers(agentflow.TraceToLog(traceLog), stdoutTrace)
	return &workflowEngine{engine: engine, kernel: k, store: store, traceLog: traceLog, callLog: callLog, backend: backend}, nil
}

// report writes the run's HTML report when asked, prints its result and
// returns what aos run exits with: runErr, a workflowFailed for a root
// that exited non-zero, or nil. extra goes into the printed result.
func (w *workflowEngine) report(spec agentflow.WorkflowSpec, summary agentflow.RunSummary, runErr error, outputPath, reportPath, stateDir string, extra map[string]any) error {
	if runErr != nil && summary.RootPID == "" {
		// Nothing ran: the spec was invalid or the root could not start.
		return runErr
	}

	if reportPath != "" {
		report, err := agentflow.CollectRunReport(w.kernel, w.store, "AOS Workflow Run", summary)
		if err != nil {
			return errors.Join(runErr, err)
		}
		report.Decisions = []string{
			"Executed the user-supplied workflow spec without imposing built-in planner or verifier semantics.",
			"Used the generic multi-step agent loop so agents could iterate through tool and delegate actions until completion.",
		}
		report.Issues = []string{
			"Any model-side action formatting issues would surface as runtime parse or malformed-output failures in the event log.",
		}
		report.Tests = []string{
			"Runtime, workflow, and workflow-spec tests were expected to pass before this live run.",
		}
		if runErr != nil {
			report.Issues = append([]string{"The run stopped on an error: " + runErr.Error()}, report.Issues...)
		}
		if err := os.WriteFile(reportPath, []byte(agentflow.RenderHTML(report)), 0o644); err != nil {
			return errors.Join(runErr, err)
		}
	}

	result := map[string]any{
		"workflow":      spec.Name,
		"root_pid":      summary.RootPID,
		"entry_pid":     summary.EntryPID,
		"result_id":     summary.ResultID,
		"output_path":   outputPath,
		"state_dir":     stateDir,
		"report_path":   reportPath,
		"agent_run_cnt": countAgentRuns(summary.AgentRuns),
		"exit_status":   summary.ExitStatus,
		"trace_path":    w.traceLog.Path(),
		"calls_path":    w.callLog.Path(),
	}
	maps.Copy(result, extra)
	if runErr != nil {
		result["error"] = runErr.Error()
	}
	if summary.Verification != nil {
		result["verification"] = summary.Verification
		result["verification_id"] = summary.VerificationID
	}
	if metered, ok := w.backend.(interface{ Usage() inference.TokenUsage }); ok {
		result["usage"] = metered.Usage()
	}
	bytes, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(bytes))
	if runErr != nil {
		return runErr
	}
	if summary.ExitStatus.Code != 0 {
		return workflowFailed{status: summary.ExitStatus}
	}
	return nil
}

// workflowFailed reports a workflow whose root exited non-zero, after its
// summary and report were written.
type workflowFailed struct {
	status kernel.ExitStatus
}

func (w workflowFailed) Error() string {
	return "workflow failed: " + w.status.Reason
}

// exitCode passes the root's code through when it is a usable process exit
// code, and uses 1 otherwise.
func (w workflowFailed) exitCode() int {
	if w.status.Code >= 1 && w.status.Code <= 125 {
		return w.status.Code
	}
	return 1
}

// createWritableMounts makes each writable mount directory that does not
// exist yet but whose parent does, such as a verifier's own area next to
// the workspace, so a confined run can work in it from the first step.
func createWritableMounts(spec agentflow.WorkflowSpec) {
	for _, agent := range spec.Agents {
		for _, mount := range agent.Mounts {
			if mount.ReadOnly || mount.HostPath == "" {
				continue
			}
			if _, err := os.Stat(mount.HostPath); errors.Is(err, os.ErrNotExist) {
				if _, err := os.Stat(filepath.Dir(mount.HostPath)); err == nil {
					_ = os.Mkdir(mount.HostPath, 0o755)
				}
			}
		}
	}
}

// toolRuntime is the tools runtime for a run on stateDir: no tool reaches
// the state directory or its lock, web_fetch refuses the model endpoint
// unless a capability set allowlists it, and each running command's process
// group is on record in the state directory for aos reap (cmdgroup).
func toolRuntime(stateDir string) *tools.Runtime {
	runtime := tools.NewRuntime()
	runtime.Protected = []string{stateDir, statedir.LockPath(stateDir)}
	runtime.CommandGroups = cmdgroup.Dir(stateDir)
	if parsed, err := url.Parse(inference.LoadBackendConfig(0).BaseURL); err == nil && parsed.Hostname() != "" {
		runtime.ModelHosts = []string{parsed.Hostname()}
	}
	return runtime
}

func resolveSkillRoots(roots []string, baseDir string) []string {
	out := make([]string, 0, len(roots))
	for _, root := range roots {
		root = strings.TrimSpace(root)
		if root == "" {
			continue
		}
		if !filepath.IsAbs(root) {
			root = filepath.Join(baseDir, root)
		}
		out = append(out, filepath.Clean(root))
	}
	return out
}

func defaultSkillRoots(baseDir string) []string {
	return dedupeStrings([]string{
		filepath.Join(baseDir, "skills"),
		filepath.Join(filepath.Dir(baseDir), "skills"),
	})
}

func dedupeStrings(values []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value == "" || seen[value] {
			continue
		}
		seen[value] = true
		out = append(out, value)
	}
	return out
}

func countAgentRuns(runs []agentflow.AgentRun) int {
	total := 0
	for _, run := range runs {
		total++
		total += countAgentRuns(run.Children)
	}
	return total
}

func printUsage() {
	fmt.Println("Usage:")
	fmt.Println("  aos run --input A --input B --input C --output D [--verify none|required|best_effort] \"assemble files A, B, C into D\"")
	fmt.Println("  aos run --workflow workflow.json --input A --output B --report run.html \"complete the task\"")
	fmt.Println("  aos inspect [--json] [--tail N] <state-dir>")
	fmt.Println("  aos reap <state-dir>   exit processes left running by a run that is gone, so they can be recovered")
	fmt.Println("  aos recover --workflow workflow.json [--report run.html] <state-dir>   continue a reaped run from its entry agent's checkpoint")
	fmt.Println("  aos replay [--json] [--keep DIR] <state-dir>   re-run a recorded single-agent run against its record and report the first divergence")
	fmt.Println("  aos probe-memory --workflow W --probes P [--samples N] [--out F] <state-dir>   ask agents what they remember, on a copy")
}

func getenv(key, fallback string) string {
	value := os.Getenv(key)
	if value == "" {
		return fallback
	}
	return value
}

func getenvDuration(key string, fallback time.Duration) time.Duration {
	value := os.Getenv(key)
	if value == "" {
		return fallback
	}
	seconds, err := strconv.Atoi(value)
	if err != nil || seconds <= 0 {
		return fallback
	}
	return time.Duration(seconds) * time.Second
}

func getenvBool(key string, fallback bool) bool {
	value := strings.TrimSpace(strings.ToLower(os.Getenv(key)))
	switch value {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	case "":
		return fallback
	default:
		return fallback
	}
}
