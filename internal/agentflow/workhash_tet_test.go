package agentflow

import (
	"encoding/json"
	"os"
	"testing"
)

// TestWorkHashForTetCampaign hashes a tree another test prepared, so that
// bench/tet-campaign/reference/workhash.py can be checked against hashWork.
// It runs only when AOS_TET_WORKHASH_FIXTURE names a JSON file holding
// {"scopes": [...], "excluded": [...]}, and writes the WorkHash as JSON to
// AOS_TET_WORKHASH_OUT.
func TestWorkHashForTetCampaign(t *testing.T) {
	fixture := os.Getenv("AOS_TET_WORKHASH_FIXTURE")
	if fixture == "" {
		t.Skip("AOS_TET_WORKHASH_FIXTURE is not set")
	}
	data, err := os.ReadFile(fixture)
	if err != nil {
		t.Fatal(err)
	}
	var in struct {
		Scopes   []string `json:"scopes"`
		Excluded []string `json:"excluded"`
	}
	if err := json.Unmarshal(data, &in); err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(hashWork(in.Scopes, in.Excluded))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(os.Getenv("AOS_TET_WORKHASH_OUT"), out, 0o644); err != nil {
		t.Fatal(err)
	}
}
