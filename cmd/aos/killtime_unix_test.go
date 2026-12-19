//go:build unix

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/cmdgroup"
	"aos/internal/kernel"
)

// aos run is SIGKILLed, after one step, a few seconds into a call that writes no record
// while it runs: a long run command, or a model call. After aos reap and
// aos recover, the run's time account counts up to the kill: the reaped
// exits carry died_by, from the dead runner's last heartbeat, and
// run.recovered's used_seconds is at least the time from run.started to
// the kill, and no more than to the reap.
func TestAKilledCallsTimeCountsAcrossRecover(t *testing.T) {
	for _, inFlight := range []string{"run", "model"} {
		t.Run(inFlight, func(t *testing.T) {
			root, err := filepath.EvalSymlinks(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			work, stateDir, workflow := filepath.Join(root, "work"), filepath.Join(root, "state"), filepath.Join(root, "workflow.json")
			os.MkdirAll(work, 0o755)
			spec := `{"name":"timed","entry_agent":"solo","agents":[
				{"id":"solo","system_prompt":"ROLE-solo. Run.","max_steps":8,"mounts":[{"name":"workspace","host_path":"` + work + `"}],
				 "capabilities":{"tools":["run"],"read_paths":["` + work + `"],"write_paths":["` + work + `"]}}]}`
			if err := os.WriteFile(workflow, []byte(spec), 0o644); err != nil {
				t.Fatal(err)
			}
			server := newRoleServer(t, map[string]func(int, string) map[string]any{
				"solo": func(call int, _ string) map[string]any {
					switch {
					case call == 1:
						return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "run", "args": map[string]any{"command": "echo one"}}}
					case call == 2 && inFlight == "run":
						return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "run", "args": map[string]any{"command": "sleep 300", "timeout": "600"}}}
					case call == 2:
						return hang
					}
					return map[string]any{"type": "exit", "exit_status": map[string]any{"code": 0, "reason": "done"}}
				},
			})
			cmd := aos(server, "run", "--workflow", workflow, "--state-dir", stateDir, "go")
			var runErr bytes.Buffer
			cmd.Stderr = &runErr
			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			exited := make(chan error, 1)
			go func() { exited <- cmd.Wait() }()
			deadline := time.Now().Add(60 * time.Second)
			for started := false; !started; {
				switch inFlight {
				case "run":
					if _, err := os.Stat(cmdgroup.Dir(stateDir)); err == nil {
						if records := commandRecords(t, stateDir); len(records) == 1 && records[0].Command != "echo one" {
							t.Cleanup(func() { syscall.Kill(-records[0].PGID, syscall.SIGKILL) })
							started = true
						}
					}
				case "model":
					select {
					case <-server.hung:
						started = true
					default:
					}
				}
				select {
				case err := <-exited:
					t.Fatalf("aos run ended before the call: %v\n%s", err, runErr.String())
				default:
				}
				if time.Now().After(deadline) {
					cmd.Process.Kill()
					t.Fatal("the call never started")
				}
				time.Sleep(20 * time.Millisecond)
			}
			// The call runs on with nothing recorded; then the runner dies.
			time.Sleep(3 * time.Second)
			killedAt := time.Now()
			cmd.Process.Kill()
			<-exited

			if code, stdout, stderr := runAOS(t, server, "reap", stateDir); code != 0 {
				t.Fatalf("reap: %d %s %s", code, stdout, stderr)
			}
			k, err := kernel.New(filepath.Join(stateDir, "kernel"))
			if err != nil {
				t.Fatal(err)
			}
			var reapedAt time.Time
			for _, exit := range eventsOf(t, k, "process.exited") {
				diedBy, err := time.Parse(time.RFC3339Nano, exit.Data["died_by"])
				if err != nil || diedBy.Before(killedAt) {
					t.Fatalf("reaped exit %+v: died_by should be at or after the kill (%s)", exit.Data, killedAt.UTC())
				}
				reapedAt = exit.Timestamp
			}
			if code, stdout, stderr := runAOS(t, server, "recover", "--workflow", workflow, stateDir); code != 0 {
				t.Fatalf("recover: %d %s %s", code, stdout, stderr)
			}
			started := eventsOf(t, k, agentflow.RunStartedEvent)
			recovered := eventsOf(t, k, agentflow.RunRecoveredEvent)
			if len(started) != 1 || len(recovered) != 1 {
				t.Fatalf("%d run.started, %d run.recovered", len(started), len(recovered))
			}
			used, err := strconv.ParseFloat(recovered[0].Data["used_seconds"], 64)
			if err != nil {
				t.Fatal(err)
			}
			before, until := killedAt.Sub(started[0].Timestamp).Seconds(), reapedAt.Sub(started[0].Timestamp).Seconds()
			if used < before || used > until+0.001 || before < 3 {
				t.Fatalf("used_seconds %.3f: want at least the %.3f s before the kill and at most the %.3f s to the reap", used, before, until)
			}
		})
	}
}
