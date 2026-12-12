//go:build linux

package sandbox

import (
	"errors"
	"strings"
	"testing"
)

// Below ABI 6 an ordinary command runs and is told what is open. A device grant does
// not run, since the abstract scope is what makes its seqpacket allowance narrow.
func TestOlderKernelsAndTheScopes(t *testing.T) {
	plain := Policy{Temp: "/t"}
	grant := Policy{Temp: "/t", Devices: []string{"/dev/nvidia0"}}
	if err := checkABI(5, plain); err != nil {
		t.Errorf("ABI 5, no grant: %v", err)
	}
	if err := checkABI(5, grant); !errors.Is(err, ErrUnavailable) {
		t.Errorf("ABI 5, a device grant: %v", err)
	}
	if err := checkABI(6, grant); err != nil {
		t.Errorf("ABI 6, a device grant: %v", err)
	}
	if warning := scopeWarning(5); !strings.Contains(warning, "signal") {
		t.Errorf("ABI 5 warning: %q", warning)
	}
	if warning := scopeWarning(6); warning != "" {
		t.Errorf("ABI 6 warning: %q", warning)
	}
}

// eval5 S5: a read-only mount under /opt, which every command may read, was
// refused as a carve-out Landlock cannot make, so no run could start. It needs
// none. A hidden root inside a granted one, and a read-only root that is also
// writable, are still refused.
func TestCheckABIOnMountsInsideGrants(t *testing.T) {
	scratch := t.TempDir()
	mount := Policy{Read: []string{"/opt/review"}, ReadOnly: []string{"/opt/review"}, Temp: scratch}
	if err := checkABI(6, mount); err != nil {
		t.Errorf("a read-only mount under /opt: %v", err)
	}
	ws := t.TempDir()
	inside := Policy{Read: []string{ws}, Write: []string{ws}, ReadOnly: []string{ws + "/ro"}, Temp: scratch}
	if err := checkABI(6, inside); err != nil {
		t.Errorf("a read-only mount inside a write root: %v", err)
	}
	for name, p := range map[string]Policy{
		"hidden inside a grant":    {Read: []string{ws}, Hidden: []string{ws + "/state"}, Temp: scratch},
		"read-only and writable":   {Write: []string{ws}, ReadOnly: []string{ws}, Temp: scratch},
		"read-only as the scratch": {ReadOnly: []string{scratch}, Temp: scratch},
	} {
		if err := checkABI(6, p); !errors.Is(err, ErrUnavailable) {
			t.Errorf("%s: %v, want ErrUnavailable", name, err)
		}
	}
}
