// Command fleetd runs a fleet node: it registers with the control plane,
// sends heartbeats and wires the service clients.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"time"

	"fleet.example/fleet/audit"
	"fleet.example/fleet/billing"
	"fleet.example/fleet/config"
	"fleet.example/fleet/inventory"
	"fleet.example/fleet/notify"
	rp "fleet.example/fleet/rpc"
	"fleet.example/fleet/shipping"
)

// node is one fleet node's control-plane session.
type node struct {
	id     string
	region string
	cp     rp.Client
}

func (n *node) request(v any) rp.Request {
	b, _ := json.Marshal(v)
	return rp.Request{Body: b}
}

func (n *node) register(ctx context.Context) error {
	_, err := rp.Call(ctx, n.cp, "control.Register", n.request(map[string]string{"node": n.id, "region": n.region}), rp.Options{Timeout: 5 * time.Second, Retries: 2})
	return err
}

func (n *node) heartbeat(ctx context.Context) error {
	_, err := rp.Call(ctx, n.cp, "control.Heartbeat", n.request(map[string]string{"node": n.id}), rp.Options{Timeout: 2 * time.Second})
	return err
}

func (n *node) deregister(ctx context.Context) error {
	_, err := rp.Call(ctx, n.cp, "control.Deregister", n.request(map[string]string{"node": n.id}), rp.Options{Timeout: 5 * time.Second})
	return err
}

// fetchConfig reads the node's settings from the control plane.
func (n *node) fetchConfig(ctx context.Context) (config.Settings, error) {
	resp, err := rp.Call(ctx, n.cp, "control.Config", n.request(map[string]string{"node": n.id}), rp.Options{Timeout: 5 * time.Second, Retries: 4})
	if err != nil {
		return config.Settings{}, err
	}
	values := map[string]string{}
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &values); err != nil {
			return config.Settings{}, err
		}
	}
	return config.Parse(values)
}

func (n *node) announce(ctx context.Context, services []string) error {
	_, err := rp.Call(ctx, n.cp, "control.Announce", n.request(map[string]any{"node": n.id, "services": services}), rp.Options{Timeout: 3 * time.Second})
	return err
}

// clients are the service clients a node runs.
type clients struct {
	inventory *inventory.Client
	billing   *billing.Client
	shipping  *shipping.Client
	notify    *notify.Notifier
	audit     *audit.Log
}

func wire(c rp.Client, cfg config.Settings) clients {
	inv := inventory.New(c)
	return clients{
		inventory: inv,
		billing:   billing.New(c, cfg, inv),
		shipping:  shipping.New(c, cfg, inv),
		notify:    notify.New(c, cfg.NotifyTimeout),
		audit:     audit.New(c, cfg),
	}
}

// start registers the node, reads its settings and announces its services.
func start(ctx context.Context, n *node) (clients, error) {
	if err := n.register(ctx); err != nil {
		return clients{}, fmt.Errorf("register: %w", err)
	}
	cfg, err := n.fetchConfig(ctx)
	if err != nil {
		return clients{}, fmt.Errorf("config: %w", err)
	}
	cs := wire(n.cp, cfg)
	if err := n.announce(ctx, []string{"inventory", "billing", "shipping", "notify", "audit"}); err != nil {
		return clients{}, fmt.Errorf("announce: %w", err)
	}
	return cs, n.heartbeat(ctx)
}

// loopback answers every call itself: a node run with -dry-run talks to
// no control plane.
type loopback struct{}

func (loopback) Do(context.Context, rp.Wire) (rp.Response, error) {
	return rp.Response{Status: 200}, nil
}

func main() {
	id := flag.String("id", "node-1", "node id")
	region := flag.String("region", "local", "region")
	dry := flag.Bool("dry-run", true, "talk to no control plane")
	flag.Parse()
	if !*dry {
		fmt.Fprintln(os.Stderr, "fleetd: only -dry-run is supported in this build")
		os.Exit(2)
	}
	n := &node{id: *id, region: *region, cp: loopback{}}
	ctx := context.Background()
	if _, err := start(ctx, n); err != nil {
		log.Fatal(err)
	}
	defer n.deregister(ctx)
	fmt.Println("fleetd: started", n.id)
}
