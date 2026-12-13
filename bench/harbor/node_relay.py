"""Relay from the task containers to the node's Strata, for Terminal-Bench runs on a Linux node.

Ch 12's relay ran on the Mac, on 127.0.0.1, reached from Docker Desktop's
containers as host.docker.internal. On Linux docker that name does not
exist, so this variant listens on a docker bridge's gateway address instead
(normally docker0's, 172.17.0.1), which every task container can reach from
its compose network. It never listens on a wildcard address.

What it does to each request:

- refuses any source outside docker0's subnet and the subnets of br-*
  bridges that were not in the route table when the relay started (403).
  The route table (/proc/net/route) is read at each request, so the
  compose networks Harbor makes for each trial, which come after the
  start, are covered as they come and go; a bridge that existed before
  (another project's, such as wandb_default) is never a source, even if
  it is recreated with the same subnet;
- a request from one of the host's own addresses (the local /32 entries
  of /proc/net/fib_trie, read at each request) is served only if it is
  GET /v1/models: the run script's backend check comes from the host, and
  on the node its source is the host's LAN address, not the bridge
  gateway. Anything else from a host address is refused (403), even from
  an address inside a bridge subnet such as the gateway, so only the
  task containers can spend through the key-bearing relay;
- forwards only POST /v1/chat/completions and GET /v1/models (404 for
  anything else);
- drops the client's Authorization and Host headers and sets its own: the
  key comes only from the file named by --key-file (or AOS_LLM_KEY_FILE),
  so it never enters a task container, and it is never printed, logged or
  put in argv or the environment;
- writes one JSON line per request (--log): time, source, method, path,
  status, seconds, request and response bytes, the request body's sha256,
  and, for a chat completion, the sampling fields the client sent (the
  same fields Ch 12's relay logged), the number of messages and the
  User-Agent. Message text is never logged, nor any header but the
  User-Agent. The fields show each arm's reasoning setting as the server
  received it, and the sha256 ties a record to AOS's own call ledger.

Failures are recorded by side:

- upstream: Strata cannot be reached, or fails before or while sending
  its answer. status 502 and "error": the exception's type name; a 502
  reply if the response had not started (once it has, the connection is
  closed and the client sees a cut body);
- client: the client goes away while the answer is being written back
  (an agent killed at its timeout mid-call). status stays Strata's
  status, with "client_error": the exception's type name and
  "upstream_complete": whether Strata's answer had been read to the end.
  No reply is attempted. Records written before this split logged such a
  case as status 502 with "error": "BrokenPipeError" and resp_bytes > 0.

Response bodies are streamed back as they arrive. The relay runs only for
the life of the run script that starts it (run-tb-node.sh); it is not a
service.

Each chat completion's record also carries "usage": the token counts
Strata's answer reported (prompt, completion, cached, total), read from
the streamed answer's usage chunk or a JSON answer's usage field as it
passes; absent if the answer had none. Nothing else of the answer is kept.

Loopback mode (--loopback, for the pi-under-AOS study): the relay listens
on 127.0.0.1 only and serves only 127.0.0.1 sources, for an agent run on
the node itself rather than in a container. Since any local process can
reach 127.0.0.1, every request must also carry the trial's token
(Authorization: Bearer <token>, the token read from --client-token-file,
made fresh for each trial); one without it gets 401. The token is replaced
by the key like any client Authorization, and is never logged. The route
table and host addresses are not used in this mode.

Usage: python3 -I node_relay.py --listen 172.17.0.1 --port 18080 \
           --upstream HOST:PORT [--host-header NAME:PORT] \
           --key-file PATH --log relay.jsonl [--ready FILE]
       python3 -I node_relay.py --loopback --listen 127.0.0.1 --port 0 \
           --client-token-file TOKEN --upstream HOST:PORT \
           --key-file PATH --log relay.jsonl --ready FILE
"""

import argparse
import datetime
import hashlib
import hmac
import http.client
import http.server
import ipaddress
import json
import os
import signal
import socket
import sys
import threading
import time

# The request fields logged for each chat completion; nothing else is.
LOGGED = ("model", "stream", "temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens",
          "reasoning_budget_tokens", "thinking_token_budget", "reasoning_effort", "thinking",
          "chat_template_kwargs")

# The only requests forwarded.
ALLOWED = {("POST", "/v1/chat/completions"), ("GET", "/v1/models")}

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailers", "transfer-encoding", "upgrade", "host", "authorization", "content-length", "cookie"}

MAX_BODY = 64 << 20
ROUTE_TABLE = "/proc/net/route"
FIB_TRIE = "/proc/net/fib_trie"
# The one request served from the host's own addresses.
HOST_ALLOWED = ("GET", "/v1/models")
# Interfaces whose subnets are docker bridges.
BRIDGE_PREFIXES = ("docker", "br-")
UPSTREAM_TIMEOUT = 3700
# The usage fields kept from an answer.
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
# A JSON answer larger than this is not parsed for its usage.
MAX_JSON_USAGE = 8 << 20
KEY_SUFFIXES_REFUSED = (".yaml", ".yml", ".json", ".toml")


class UpstreamError(Exception):
    """A failure on Strata's side; the cause is the original exception."""


def read_upstream(resp):
    """The next piece of Strata's answer; b"" at its end. A body cut short
    of its Content-Length is an upstream failure (http.client's read1 would
    return b"" for it)."""
    try:
        chunk = resp.read1(65536)
    except Exception as exc:
        raise UpstreamError() from exc
    if not chunk and resp.length:
        raise UpstreamError() from http.client.IncompleteRead(b"", resp.length)
    return chunk


def usage_of(obj):
    """The token counts of an answer object (or None): its usage's prompt,
    completion and total tokens, and the cached prompt tokens."""
    usage = obj.get("usage") if isinstance(obj, dict) else None
    if not isinstance(usage, dict):
        return None
    out = {k: usage[k] for k in USAGE_FIELDS if isinstance(usage.get(k), int)}
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        out["cached_tokens"] = details["cached_tokens"]
    return out or None


class UsageScanner:
    """Reads the usage out of an answer as it streams past: the last data
    line of an event stream that has one, or the whole body if it is JSON."""

    def __init__(self, content_type):
        self.json = (content_type or "").split(";")[0].strip().lower() == "application/json"
        self.buf = b""
        self.usage = None

    def feed(self, chunk):
        if self.json:
            if len(self.buf) <= MAX_JSON_USAGE:
                self.buf += chunk
            return
        self.buf += chunk
        *lines, self.buf = self.buf.split(b"\n")
        for line in lines:
            self._line(line)
        if len(self.buf) > MAX_JSON_USAGE:  # a line without an end; not an event stream
            self.buf = b""

    def _line(self, line):
        line = line.strip()
        if not line.startswith(b"data:") or b'"usage"' not in line:
            return
        try:
            found = usage_of(json.loads(line[5:]))
        except ValueError:
            return
        if found:
            self.usage = found

    def done(self):
        if self.json:
            if len(self.buf) <= MAX_JSON_USAGE:
                try:
                    self.usage = usage_of(json.loads(self.buf)) or self.usage
                except ValueError:
                    pass
        elif self.buf:
            self._line(self.buf)
        self.buf = b""
        return self.usage


def is_loopback(addr):
    ip = _ip(addr)
    return ip is not None and ip.is_loopback


class KeyFileError(Exception):
    """The key file cannot be used. The message never holds its content."""


def read_key(path):
    """The key from PATH: one token on one line. Config files are refused, so
    the relay never opens the hermes config or a JSON file that holds the key
    among other things."""
    if not path:
        raise KeyFileError("no key file: pass --key-file or set AOS_LLM_KEY_FILE to a file path")
    if path.lower().endswith(KEY_SUFFIXES_REFUSED):
        raise KeyFileError(f"key file {path!r} looks like a config file; give a file holding only the key")
    if not os.path.isfile(path):
        raise KeyFileError(f"key file {path!r} is not a file (AOS_LLM_KEY_FILE must be a path, never the key)")
    try:
        with open(path, "rb") as f:
            raw = f.read(4097)
    except OSError as exc:
        raise KeyFileError(f"key file {path!r} cannot be read ({exc.strerror})") from None
    if len(raw) > 4096:
        raise KeyFileError(f"key file {path!r} is larger than a key")
    try:
        text = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        raise KeyFileError(f"key file {path!r} is not ASCII") from None
    if not text or len(text.split()) != 1:
        raise KeyFileError(f"key file {path!r} must hold exactly one token")
    return text


def bridge_subnets(route_text):
    """The docker bridges' subnets from the text of /proc/net/route."""
    nets = []
    for _, net in bridge_routes(route_text):
        if net not in nets:
            nets.append(net)
    return nets


def bridge_routes(route_text):
    """(interface, subnet) for each docker bridge route in /proc/net/route's text."""
    routes = []
    for line in route_text.splitlines()[1:]:
        cols = line.split()
        if len(cols) < 8 or not cols[0].startswith(BRIDGE_PREFIXES):
            continue
        try:
            dest = ipaddress.IPv4Address(int(cols[1], 16).to_bytes(4, "little"))
            mask = ipaddress.IPv4Address(int(cols[7], 16).to_bytes(4, "little"))
            net = ipaddress.IPv4Network(f"{dest}/{mask}", strict=False)
        except ValueError:
            continue
        if net.prefixlen > 0:
            routes.append((cols[0], net))
    return routes


def read_routes(path):
    try:
        with open(path) as f:
            return bridge_routes(f.read())
    except OSError:
        return []


def allowed_sources(routes, before):
    """The source subnets: docker0's, and those of br-* bridges whose subnet
    is not in BEFORE (the bridge subnets present when the relay started)."""
    nets = []
    for iface, net in routes:
        if (iface == "docker0" or (iface.startswith("br-") and net not in before)) and net not in nets:
            nets.append(net)
    return nets


def source_subnets(path=ROUTE_TABLE):
    """A function giving the current source subnets, and the pre-existing
    bridge subnets it excludes for good."""
    before = {net for iface, net in read_routes(path) if iface != "docker0"}
    return (lambda: allowed_sources(read_routes(path), before)), before


def host_addresses(fib_text):
    """The host's own IPv4 addresses from the text of /proc/net/fib_trie:
    each leaf followed by a "/32 host LOCAL" line."""
    addrs, leaf = set(), None
    for line in fib_text.splitlines():
        s = line.strip()
        if s.startswith("|-- "):
            leaf = s[4:].strip()
        elif leaf is not None and s.split() == ["/32", "host", "LOCAL"]:
            try:
                addrs.add(ipaddress.IPv4Address(leaf))
            except ValueError:
                pass
    return frozenset(addrs)


def read_host_addresses(path=FIB_TRIE):
    """The host's addresses, or none if the file cannot be read (then a
    host request is judged as any other source)."""
    try:
        with open(path) as f:
            return host_addresses(f.read())
    except OSError:
        return frozenset()


def _ip(addr):
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return None
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip


def inside(addr, nets):
    ip = _ip(addr)
    return ip is not None and any(ip in n for n in nets)


def is_host(addr, hosts):
    ip = _ip(addr)
    return ip is not None and ip in hosts


def check_listen(addr, nets):
    """Refuse a wildcard or a non-bridge listen address."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        raise SystemExit(f"relay: --listen must be an IP address, not {addr!r}")
    if ip.is_unspecified:
        raise SystemExit("relay: refusing a wildcard listen address; give the docker bridge gateway")
    if not inside(addr, nets):
        shown = ", ".join(str(n) for n in nets) or "none found"
        raise SystemExit(f"relay: {addr} is not on a docker bridge (bridge subnets: {shown})")


def make_handler(upstream, host_header, key, log, lock, subnets, hosts, client_token=None):
    """CLIENT_TOKEN set is loopback mode: 127.0.0.1 sources only, each with
    the token; SUBNETS and HOSTS are then unused."""
    host, port = upstream.rsplit(":", 1)
    want_auth = f"Bearer {client_token}".encode() if client_token else None

    class Relay(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _record(self, rec):
            with lock:
                log.write(json.dumps(rec, sort_keys=True) + "\n")
                log.flush()

        def _reply(self, status, text):
            msg = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)
            self.close_connection = True

        def _handle(self):
            started = time.monotonic()
            path = self.path.split("?", 1)[0]
            rec = {"t": datetime.datetime.now(datetime.timezone.utc).isoformat(), "src": self.client_address[0],
                   "method": self.command, "path": path}
            src = self.client_address[0]
            if want_auth is not None:
                if not is_loopback(src):
                    rec.update(status=403, refused="loopback mode: source is not loopback")
                    self._reply(403, "relay: source not allowed")
                    self._record(rec)
                    return
                if not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), want_auth):
                    rec.update(status=401, refused="loopback mode: no trial token")
                    self._reply(401, "relay: trial token required")
                    self._record(rec)
                    return
            elif is_host(src, hosts()):
                rec["host"] = True
                if (self.command, path) != HOST_ALLOWED:
                    rec.update(status=403, refused="host source: only GET /v1/models")
                    self._reply(403, "relay: source not allowed")
                    self._record(rec)
                    return
            elif not inside(src, subnets()):
                rec.update(status=403, refused="source outside the docker bridges")
                self._reply(403, "relay: source not allowed")
                self._record(rec)
                return
            if (self.command, path) not in ALLOWED:
                rec.update(status=404, refused="path not forwarded")
                self._reply(404, "relay: not forwarded")
                self._record(rec)
                return
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                rec.update(status=411, refused="chunked request body")
                self._reply(411, "relay: send Content-Length")
                self._record(rec)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                rec.update(status=413, refused="body length")
                self._reply(413, "relay: bad body length")
                self._record(rec)
                return
            body = self.rfile.read(length) if length else b""
            rec["req_bytes"] = len(body)
            rec["body_sha256"] = hashlib.sha256(body).hexdigest()
            if self.command == "POST":
                try:
                    sent = json.loads(body)
                    rec["fields"] = {k: sent[k] for k in LOGGED if k in sent}
                    rec["messages"] = len(sent.get("messages") or [])
                except (ValueError, AttributeError):
                    rec["fields"] = None
                    rec["body"] = "unparsed"
                rec["ua"] = self.headers.get("User-Agent", "")
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            headers["Host"] = host_header
            headers["Authorization"] = f"Bearer {key}"
            conn = http.client.HTTPConnection(host, int(port), timeout=UPSTREAM_TIMEOUT)
            sent_bytes = 0
            started_reply = eof = False
            try:
                try:
                    conn.request(self.command, self.path, body=body or None, headers=headers)
                    resp = conn.getresponse()
                except Exception as exc:
                    raise UpstreamError() from exc
                rec["status"] = resp.status
                # From here an OSError is the client's (writes to it); reads
                # from Strata raise UpstreamError.
                started_reply = True
                scanner = UsageScanner(resp.getheader("Content-Type")) if self.command == "POST" else None
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = read_upstream(resp)
                    if not chunk:
                        eof = True
                        break
                    sent_bytes += len(chunk)
                    if scanner:
                        scanner.feed(chunk)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except UpstreamError as exc:  # Strata's side: 502, and a 502 reply if none started
                name = type(exc.__cause__).__name__
                rec["status"] = 502
                rec["error"] = name
                if not started_reply:
                    try:
                        self._reply(502, f"relay: upstream error: {name}")
                    except Exception:
                        pass
            except OSError as exc:  # the client's side: it went away while the answer was written
                rec["client_error"] = type(exc).__name__
                rec["upstream_complete"] = eof
            except Exception as exc:  # anything else, as before
                rec["status"] = 502
                rec["error"] = type(exc).__name__
            finally:
                conn.close()
                self.close_connection = True
            if started_reply and scanner:
                usage = scanner.done()
                if usage:
                    rec["usage"] = usage
            rec["resp_bytes"] = sent_bytes
            rec["seconds"] = round(time.monotonic() - started, 3)
            self._record(rec)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _handle

    return Relay


def make_server(listen, port, upstream, host_header, key, log, subnets, hosts=frozenset, client_token=None):
    """SUBNETS and HOSTS are functions giving the current source subnets and
    host addresses; HOSTS defaults to none. CLIENT_TOKEN set is loopback
    mode (see the module's doc)."""
    if client_token is not None and (not client_token or listen != "127.0.0.1"):
        raise ValueError("loopback mode needs a token and listens on 127.0.0.1 only")
    handler = make_handler(upstream, host_header, key, log, threading.Lock(), subnets, hosts, client_token)
    server_cls = http.server.ThreadingHTTPServer
    if ":" in listen:
        class V6(server_cls):
            address_family = socket.AF_INET6
        server_cls = V6
    server = server_cls((listen, port), handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--listen", required=True, help="the docker bridge gateway address")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--upstream", required=True, help="the node's Strata, HOST:PORT")
    ap.add_argument("--host-header", help="Host header for the upstream (default: --upstream)")
    ap.add_argument("--key-file", default=os.environ.get("AOS_LLM_KEY_FILE", ""))
    ap.add_argument("--log", required=True, help="JSON-lines record, appended")
    ap.add_argument("--ready", help="file written once the relay is listening (its address and port)")
    ap.add_argument("--loopback", action="store_true",
                    help="listen on 127.0.0.1, serve 127.0.0.1 sources holding the trial token only")
    ap.add_argument("--client-token-file", help="loopback mode: the file holding the trial's token")
    ap.add_argument("--route-table", default=ROUTE_TABLE, help=argparse.SUPPRESS)
    ap.add_argument("--fib-trie", default=FIB_TRIE, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        key = read_key(a.key_file)
    except KeyFileError as exc:
        raise SystemExit(f"relay: {exc}")
    if a.loopback:
        return main_loopback(a, key)
    if a.client_token_file:
        raise SystemExit("relay: --client-token-file is for --loopback")
    check_listen(a.listen, [net for _, net in read_routes(a.route_table)])
    subnets, before = source_subnets(a.route_table)
    log = open(a.log, "a")
    server = make_server(a.listen, a.port, a.upstream, a.host_header or a.upstream, key, log, subnets,
                         lambda: read_host_addresses(a.fib_trie))
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    print(f"relay {a.listen}:{a.port} -> {a.upstream}; sources: docker0 and new br-* bridges; "
          f"never: {', '.join(sorted(str(n) for n in before)) or 'none'}; "
          f"host addresses ({len(read_host_addresses(a.fib_trie))} now): GET /v1/models only",
          file=sys.stderr, flush=True)
    if a.ready:
        with open(a.ready, "w") as f:
            f.write(f"{a.listen}:{a.port}\n")
    try:
        server.serve_forever()
    finally:
        server.server_close()
        log.close()


def main_loopback(a, key):
    if a.listen != "127.0.0.1":
        raise SystemExit("relay: --loopback listens on 127.0.0.1 only")
    if not a.client_token_file:
        raise SystemExit("relay: --loopback needs --client-token-file (the trial token)")
    try:
        token = read_key(a.client_token_file)
    except KeyFileError as exc:
        raise SystemExit(f"relay: trial token: {exc}")
    if hmac.compare_digest(token.encode(), key.encode()):
        raise SystemExit("relay: the trial token must not be the key")
    log = open(a.log, "a")
    server = make_server(a.listen, a.port, a.upstream, a.host_header or a.upstream, key, log, None,
                         client_token=token)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    port = server.server_address[1]
    print(f"relay 127.0.0.1:{port} -> {a.upstream}; loopback sources with the trial token only",
          file=sys.stderr, flush=True)
    if a.ready:
        tmp = a.ready + ".tmp"
        with open(tmp, "w") as f:
            f.write(f"127.0.0.1:{port}\n")
        os.replace(tmp, a.ready)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        log.close()


if __name__ == "__main__":
    main()
