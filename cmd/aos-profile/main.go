// Command aos-profile says where an agent round's wall time went, from the
// records AOS (and a round's driver) already wrote. It reads only; it makes
// no model call and touches no process.
//
//	aos-profile -round DIR [-trace trace.json] [-summary summary.json] [-args]
//	aos-profile -state STATE_DIR [-cardwatch F] [-budget F ...] [-runs DIR] ...
//
// -round takes a Ch 14-style round directory (state/, cardwatch.json,
// budget*/gpu.jsonl, workspace/runs/); -state takes a state directory alone,
// with the driver's files named one by one. It prints a text summary, and
// writes the Chrome/Perfetto trace (open it at ui.perfetto.dev) and the
// JSON summary where asked. It refuses any path under a hidden or scores
// directory. The trace names each tool call but leaves out its arguments,
// which hold paths and text the agents wrote, unless -args is given.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"aos/internal/profile"
)

type list []string

func (l *list) String() string     { return strings.Join(*l, ",") }
func (l *list) Set(v string) error { *l = append(*l, v); return nil }

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("aos-profile", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var budgets list
	roundDir := fs.String("round", "", "a round directory: state/, cardwatch.json, budget*/gpu.jsonl, workspace/runs/")
	stateDir := fs.String("state", "", "an AOS state directory (instead of -round)")
	cardwatch := fs.String("cardwatch", "", "the driver's cardwatch.json (with -state)")
	fs.Var(&budgets, "budget", "a GPU budget file trainrun appends to (with -state; repeatable)")
	runs := fs.String("runs", "", "a directory of trainrun run directories with exit.json (with -state)")
	tracePath := fs.String("trace", "", "write the Chrome/Perfetto trace JSON here")
	summaryPath := fs.String("summary", "", "write the JSON summary here")
	quiet := fs.Bool("q", false, "do not print the text summary")
	withArgs := fs.Bool("args", false, "put each call's argument text (paths, agent-written text) on its trace span; off by default")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if (*roundDir == "") == (*stateDir == "") || fs.NArg() > 0 {
		fmt.Fprintln(stderr, "aos-profile: give exactly one of -round DIR or -state DIR")
		fs.Usage()
		return 2
	}
	var in profile.Inputs
	if *roundDir != "" {
		if *cardwatch != "" || len(budgets) > 0 || *runs != "" {
			fmt.Fprintln(stderr, "aos-profile: -cardwatch, -budget and -runs go with -state; -round finds them")
			return 2
		}
		var err error
		if in, err = profile.RoundInputs(*roundDir); err != nil {
			fmt.Fprintln(stderr, "aos-profile:", err)
			return 1
		}
	} else {
		in = profile.Inputs{StateDir: *stateDir, CardWatch: *cardwatch, BudgetFiles: budgets, RunsDir: *runs}
	}
	for _, out := range []string{*tracePath, *summaryPath} {
		if out != "" && under(out, in) {
			fmt.Fprintf(stderr, "aos-profile: %s is inside the round's records; write it elsewhere\n", out)
			return 2
		}
	}

	records, err := profile.Load(in)
	if err != nil {
		fmt.Fprintln(stderr, "aos-profile:", err)
		if errors.Is(err, profile.ErrForbidden) {
			return 2
		}
		return 1
	}
	round, err := profile.Build(records)
	if err != nil {
		fmt.Fprintln(stderr, "aos-profile:", err)
		return 1
	}
	summary := round.Summarize()
	if *tracePath != "" {
		write := func(w io.Writer) error { return round.WriteTrace(w, profile.TraceOptions{Args: *withArgs}) }
		if err := writeWith(*tracePath, write); err != nil {
			fmt.Fprintln(stderr, "aos-profile:", err)
			return 1
		}
	}
	if *summaryPath != "" {
		err := writeWith(*summaryPath, func(w io.Writer) error {
			enc := json.NewEncoder(w)
			enc.SetIndent("", " ")
			return enc.Encode(summary)
		})
		if err != nil {
			fmt.Fprintln(stderr, "aos-profile:", err)
			return 1
		}
	}
	if !*quiet {
		if err := summary.WriteText(stdout); err != nil {
			return 1
		}
	}
	return 0
}

// under reports whether path is inside the state directory the profiler
// reads: it never writes among a round's records.
func under(path string, in profile.Inputs) bool {
	abs, err := filepath.Abs(path)
	if err != nil {
		return true
	}
	state, err := filepath.Abs(in.StateDir)
	if err != nil {
		return true
	}
	rel, err := filepath.Rel(state, abs)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// writeWith writes a file through a temporary one, so a failed write leaves
// no half file.
func writeWith(path string, write func(io.Writer) error) error {
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if err := write(f); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}
