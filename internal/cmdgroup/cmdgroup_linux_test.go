//go:build linux

package cmdgroup_test

import "testing"

// On Linux a group is also its leader's session's: a group of the same
// number in another session is someone else's.
func TestAGroupInAnotherSessionIsNotOurs(t *testing.T) {
	// exec: some /bin/sh (dash) fork a lone command instead of replacing themselves, which would make two members.
	_, rec := group(t, "exec sleep 30")
	if rec.Session == 0 || rec.Boot == "" {
		t.Fatalf("record %+v has no session or boot", rec)
	}
	if m, _ := members(t, rec); len(m) != 1 {
		t.Fatalf("members %v", m)
	}
	other := rec
	other.Session++
	if m, reused := members(t, other); len(m) != 0 || reused {
		t.Fatalf("another session's record: members %v reused %v", m, reused)
	}
}
