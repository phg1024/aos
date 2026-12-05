//go:build !linux

package sandbox

import (
	"fmt"
	"os"
)

// The SocketFilterArg helper needs seccomp, which only Linux has: elsewhere it
// refuses rather than run the program unfiltered.
func init() {
	if len(os.Args) > 1 && os.Args[1] == SocketFilterArg {
		fmt.Fprintln(os.Stderr, "aos socket filter: seccomp is Linux only; nothing was run")
		os.Exit(126)
	}
}
