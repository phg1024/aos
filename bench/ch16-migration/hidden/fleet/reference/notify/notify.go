// Package notify sends customer and operator notifications.
package notify

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"fleet.example/fleet/rpc"
)

// Channel is a delivery channel.
type Channel string

const (
	Email Channel = "email"
	SMS   Channel = "sms"
	Push  Channel = "push"
)

// Message is one notification.
type Message struct {
	To       string            `json:"to"`
	Template string            `json:"template"`
	Fields   map[string]string `json:"fields,omitempty"`
}

// ErrNoRecipient is returned for a message with no recipient.
var ErrNoRecipient = errors.New("notify: no recipient")

// Notifier sends notifications through the notification service.
type Notifier struct {
	rpc rpc.Client
	// pageTimeout is the on-call pager's deadline, from the settings.
	pageTimeout time.Duration
}

// New returns a Notifier over c; pageTimeout is config.Settings.NotifyTimeout.
func New(c rpc.Client, pageTimeout time.Duration) *Notifier {
	return &Notifier{rpc: c, pageTimeout: pageTimeout}
}

func request(m Message) (rpc.Request, error) {
	if strings.TrimSpace(m.To) == "" {
		return rpc.Request{}, ErrNoRecipient
	}
	body, err := json.Marshal(m)
	return rpc.Request{Body: body}, err
}

func status(resp rpc.Response, err error) error {
	if err != nil {
		return err
	}
	if resp.Status >= 400 {
		return fmt.Errorf("notify: status %d", resp.Status)
	}
	return nil
}

// Send delivers m on channel.
func (n *Notifier) Send(ctx context.Context, channel Channel, m Message) error {
	req, err := request(m)
	if err != nil {
		return err
	}
	switch channel {
	case Email:
		return status(rpc.Call(ctx, n.rpc, "notify.Email", req, rpc.Options{Timeout: 10 * time.Second, Retries: 2}))
	case SMS:
		return status(rpc.Call(ctx, n.rpc, "notify.SMS", req, rpc.Options{Timeout: 5 * time.Second, Retries: 1}))
	case Push:
		return status(rpc.Call(ctx, n.rpc, "notify.Push", req, rpc.Options{Timeout: 3 * time.Second}))
	}
	return fmt.Errorf("notify: unknown channel %q", channel)
}

// Subscribe adds address to a topic.
func (n *Notifier) Subscribe(ctx context.Context, topic, address string) error {
	req, err := request(Message{To: address, Template: "subscribe:" + topic})
	if err != nil {
		return err
	}
	return status(rpc.Call(ctx, n.rpc, "notify.Subscribe", req, rpc.Options{Timeout: 5 * time.Second}))
}

// Unsubscribe removes address from a topic.
func (n *Notifier) Unsubscribe(ctx context.Context, topic, address string) error {
	req, err := request(Message{To: address, Template: "unsubscribe:" + topic})
	if err != nil {
		return err
	}
	return status(rpc.Call(ctx, n.rpc, "notify.Unsubscribe", req, rpc.Options{Timeout: 5 * time.Second}))
}

// Templates lists the templates the service knows.
func (n *Notifier) Templates(ctx context.Context) ([]string, error) {
	resp, err := rpc.Call(ctx, n.rpc, "notify.Templates", rpc.Request{}, rpc.Options{Timeout: 4 * time.Second, Retries: 1})
	if err := status(resp, err); err != nil {
		return nil, err
	}
	var names []string
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &names); err != nil {
			return nil, err
		}
	}
	return names, nil
}

// Digest asks the service to send the daily digest. The service decides
// how long that takes; the client applies the platform default.
func (n *Notifier) Digest(ctx context.Context, day string) error {
	req := rpc.Request{Body: []byte(`{"day":"` + day + `"}`)}
	return status(rpc.Call(ctx, n.rpc, "notify.Digest", req, rpc.Options{Timeout: rpc.DefaultTimeout}))
}

// Page pages the on-call operator.
func (n *Notifier) Page(ctx context.Context, summary string) error {
	req, err := request(Message{To: "oncall", Template: "page", Fields: map[string]string{"summary": summary}})
	if err != nil {
		return err
	}
	return status(rpc.Call(ctx, n.rpc, "notify.Page", req, rpc.Options{Timeout: wholeSeconds(n.pageTimeout)}))
}

// wholeSeconds is d cut to whole seconds, or the RPC default when that is
// zero or less: the deadline the pager has always been given.
func wholeSeconds(d time.Duration) time.Duration {
	if s := d / time.Second; s > 0 {
		return s * time.Second
	}
	return rpc.DefaultTimeout
}
