package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"time"

	"aos/internal/agentflow"
	"aos/internal/filelock"
	"aos/internal/inference"
	"aos/internal/runlog"
	"aos/internal/statedir"
	"aos/internal/tools"
)

const recoverUsage = "usage: aos recover --workflow W [--report R] [--trace] [--api-key-file F] [--require-context-window] <state-dir>  (flags may also follow the path)"

// recoverRun continues a workflow run whose aos run died, after aos reap.
func recoverRun(args []string) {
	fs := flag.NewFlagSet("recover", flag.ExitOnError)
	var workflowPath, reportPath, apiKeyFile string
	var trace, requireWindow bool
	fs.StringVar(&workflowPath, "workflow", "", "the workflow JSON spec the run was started with (required)")
	fs.StringVar(&reportPath, "report", "", "optional HTML report output path")
	fs.BoolVar(&trace, "trace", getenvBool("AOS_TRACE", false), "print real-time agent actions")
	fs.BoolVar(&requireWindow, "require-context-window", getenvBool(inference.RequireContextWindowEnv, false), "refuse to continue when no context window is known")
	fs.StringVar(&apiKeyFile, "api-key-file", "", "read the model API key from this file, as aos run does")
	positional := parseInterspersed(fs, args)
	if len(positional) != 1 || workflowPath == "" {
		fmt.Fprintln(os.Stderr, recoverUsage)
		os.Exit(2)
	}
	llmConfig, err := inference.LoadBackendConfigWithKeyFile(120*time.Second, apiKeyFile)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	llmConfig, windowRecord, err := contextWindow(context.Background(), llmConfig, requireWindow, os.Stderr)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	backend := inference.NewBackendFromConfig(llmConfig, inference.BackendOptions{})
	runRecord = buildRecord()
	maps.Copy(runRecord, backendRecord(llmConfig))
	maps.Copy(runRecord, windowRecord)
	ctx, stop := terminationContext(context.Background())
	defer stop()
	if err := recoverWorkflow(ctx, backend, workflowPath, reportPath, positional[0], trace); err != nil {
		fmt.Fprintln(os.Stderr, err)
		var failed workflowFailed
		if errors.As(err, &failed) {
			os.Exit(failed.exitCode())
		}
		os.Exit(1)
	}
}

// ErrCommandsRunning refuses recover while a run command the dead runner
// started is still running.
var ErrCommandsRunning = errors.New("a run command of the dead runner is still running")

// recoverWorkflow continues the latest run in stateDir: the one aos run
// started with workflowPath and that aos reap closed after its runner
// died. It refuses, with the state directory as it was, while a runner
// holds the directory, while a command the dead runner started still runs
// (cmdgroup), before the run is reaped, after it ended, when the
// workflow or this build's record of a run differs from the run's, and
// when the run cannot go on. Otherwise it is runWorkflow's from the entry
// agent's checkpoint on: the same summary, report and error.
func recoverWorkflow(ctx context.Context, backend agentflow.JSONCompleter, workflowPath, reportPath, stateDir string, trace bool) error {
	// A refusal leaves the lock file naming the run that held the
	// directory, as it found it.
	var note []byte
	locked := false
	refuse := func(err error) error {
		if locked && note != nil {
			_ = os.WriteFile(statedir.LockPath(stateDir), note, 0o644)
		}
		return fmt.Errorf("aos recover: refused, nothing changed: %w", err)
	}
	spec, err := loadWorkflow(workflowPath)
	if err != nil {
		return err
	}
	if _, err := os.Stat(filepath.Join(stateDir, "kernel", "processes.json")); err != nil {
		return refuse(fmt.Errorf("%s is not an aos state directory: %w", stateDir, err))
	}
	if !filelock.Supported {
		// Whether the runner is alive cannot be told; reap refuses too.
		return refuse(statedir.ErrLockUnsupported)
	}
	// Who held the directory last, before this lock replaces the note.
	note, _ = os.ReadFile(statedir.LockPath(stateDir))
	previous := lockHolder(note)
	release, err := statedir.Lock(stateDir)
	if err != nil {
		if errors.Is(err, statedir.ErrInUse) {
			err = fmt.Errorf("%w; a live runner is still on it (%s)", err, describeHolder(previous))
		}
		return refuse(err)
	}
	defer release()
	locked = true
	// A command the dead runner left running would run beside the recovered
	// run's: aos reap stops it first.
	live, err := statedir.LiveCommands(stateDir)
	if err != nil {
		return refuse(fmt.Errorf("cannot tell whether the run's commands still run: %w", err))
	}
	if len(live) > 0 {
		more := ""
		if len(live) > 1 {
			more = fmt.Sprintf(" and %d more", len(live)-1)
		}
		return refuse(fmt.Errorf("%w: process group %d of %s (%q)%s (aos reap %s)", ErrCommandsRunning,
			live[0].PGID, live[0].Owner, live[0].Command, more, stateDir))
	}

	w, err := openWorkflowEngine(stateDir, spec, backend, trace)
	if err != nil {
		return err
	}
	plan, err := agentflow.PlanRecovery(w.kernel, w.store, spec)
	if err != nil {
		if errors.Is(err, agentflow.ErrNotReaped) {
			err = fmt.Errorf("%w (aos reap %s)", err, stateDir)
		}
		return refuse(err)
	}
	if records, err := runlog.Read[inference.CallRecord](w.callLog.Path()); err == nil {
		plan.RaiseTokens(ledgerTokens(records, plan.Started.ID))
	}
	if err := plan.Settings.Compaction.Validate(tools.MaxToolResultBytes); err != nil {
		return refuse(err)
	}
	w.engine.Budget = plan.Settings.Budget
	w.engine.Compaction = plan.Settings.Compaction
	w.engine.BackendRetry = plan.Settings.BackendRetry
	w.engine.RunRecord = maps.Clone(runRecord)
	if w.engine.RunRecord == nil {
		w.engine.RunRecord = map[string]string{}
	}
	for name, value := range previous {
		w.engine.RunRecord["previous_runner_"+name] = value
	}
	if recorded, now := plan.Started.Data["build_sha256"], runRecord["build_sha256"]; recorded != "" && now != "" && recorded != now {
		fmt.Fprintf(os.Stderr, "aos recover: note: the run was started by another build (%s); this one (%s) continues it\n", describeBuild(plan.Started.Data), describeBuild(runRecord))
	}

	summary, runErr := w.engine.Recover(ctx, spec, plan)
	if runErr != nil && summary.RootPID == "" {
		// Recover changes nothing before the new root exists.
		return refuse(runErr)
	}
	extra := map[string]any{
		"recovered_from": plan.Root.PID,
		"run_started":    plan.Started.ID,
		"entry_from":     plan.Entry.PID,
	}
	return w.report(spec, summary, runErr, plan.Recorded.Request.OutputPath, reportPath, stateDir, extra)
}

// lockHolder is what a state directory's lock file note says of the run
// that held it last (statedir.Lock): its pid and when it started.
func lockHolder(note []byte) map[string]string {
	holder := map[string]string{}
	for _, line := range strings.Split(string(note), "\n") {
		if name, value, ok := strings.Cut(strings.TrimSpace(line), "="); ok && (name == "pid" || name == "started_at") {
			holder[name] = value
		}
	}
	return holder
}

func describeHolder(holder map[string]string) string {
	if holder["pid"] == "" {
		return "its lock file names no pid"
	}
	return "pid " + holder["pid"] + ", started " + holder["started_at"]
}

// ledgerTokens is what the model-call ledger counts for run: prompt and
// completion tokens of every call that finished, as the run's account
// counts them.
func ledgerTokens(records []inference.CallRecord, run string) int {
	total := 0
	for _, record := range records {
		if record.Run == run && record.Finished() {
			total += record.PromptTokens + record.CompletionTokens
		}
	}
	return total
}
