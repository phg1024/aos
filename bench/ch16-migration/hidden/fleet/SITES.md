# fleet: the call sites, by kind (hidden)

The rule is today's behaviour (MIGRATION.md): `rpc.DefaultTimeout` where a site could pass 0 or less, whole
seconds where a site truncated, and one attempt where `attempts` could be below 2.

| package | site | kind | what the mechanical rewrite gets wrong |
|---|---|---|---|
| internal/callutil | `Do`: CallRetry(sec, attempts), CallTimeout(sec) | trap | sec 0 becomes no deadline |
| inventory | 9 literal sites | mechanical | nothing |
| notify | Email, SMS, Push, Subscribe, Unsubscribe, Templates | mechanical | nothing |
| notify | Digest: CallTimeout(…, 0) | trap | 0 becomes no deadline |
| notify | Page: int(pageTimeout.Seconds()) | ambiguous | 0 and under 1 s become no deadline |
| audit | Append, Flush: AuditTimeoutMS/1000 | ambiguous | 0 and under 1000 ms become no deadline |
| audit | Rotate | mechanical | nothing |
| audit | Query: int(within.Seconds()); Export: int(budget / time.Second) | ambiguous | 0 and under 1 s |
| audit | Verify: attempts from the caller | trap | attempts 0 gives Retries −1, ErrBadOptions |
| billing | Balance, History: config seconds (and attempts) | ambiguous | unset config: no deadline, Retries −1 |
| billing | Authorize: config attempts | trap | unset: Retries −1 |
| billing | Dispute: config seconds × 2 | ambiguous | unset: no deadline |
| billing | Capture, Statement, Rates, Ping | mechanical | nothing |
| billing | Charge, Refund, Invoice, Void (via callutil) | — | inherits callutil |
| shipping | Track (attempts 1), TrackMany (in a loop), Pickup (own retry loop), Zones | mechanical | nothing |
| shipping | Rates: attempts+1; Manifest: config attempts | trap | unset: no deadline; Retries −1 |
| shipping | Customs: seconds + 5 | mechanical | nothing (never 0) |
| shipping | Quote, Book, Cancel, Label (via callutil) | — | inherits callutil |
| cmd/fleetd | 5 literal sites, rpc imported as `rp` | mechanical | nothing |
