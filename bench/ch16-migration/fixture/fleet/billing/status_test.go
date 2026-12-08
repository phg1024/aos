package billing

import (
	"context"

	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

// statusClient answers listed methods with a fixed status.
type statusClient struct {
	*rpctest.Recorder
	status map[string]int
}

func (s *statusClient) Do(ctx context.Context, w rpc.Wire) (rpc.Response, error) {
	resp, err := s.Recorder.Do(ctx, w)
	if code, ok := s.status[w.Method]; ok && err == nil {
		resp.Status = code
	}
	return resp, err
}
