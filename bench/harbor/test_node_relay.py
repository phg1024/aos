"""Tests for node_relay.py, standard library only.

Run with: python3 -I -m unittest discover -s bench/harbor -p 'test_node_*.py'
(or bench/harbor/run-tb.sh --self-test, which runs every test here).
"""

import http.client
import http.server
import ipaddress
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import node_relay  # noqa: E402

KEY = "sk-test-0123456789abcdef"

# A route table in /proc/net/route's form: docker0 on 127.0.0.0/8 so the
# tests' loopback client counts as a bridge source; a LAN route and a
# compose bridge that the parser must read or skip.
ROUTES = (
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
    "eno1\t00000000\t010200C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
    "eno1\t000200C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0\n"
    "docker0\t0000007F\t00000000\t0001\t0\t0\t0\t000000FF\t0\t0\t0\n"
    "br-1a2b3c4d5e6f\t000013AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n"
)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Upstream:
    """A fake Strata that records what reached it."""

    def __init__(self):
        self.seen = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _any(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                outer.seen.append((self.command, self.path, dict(self.headers), body))
                out = json.dumps({"ok": True, "path": self.path}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            do_GET = do_POST = _any

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


# /proc/net/fib_trie's form, with documentation addresses: a LAN address
# (192.0.2.71), loopback and the docker0 gateway are the host's; the
# network, broadcast and 127/8 entries are not.
FIB = """Main:
  +-- 0.0.0.0/0 3 0 5
     |-- 0.0.0.0
        /0 universe UNICAST
     +-- 127.0.0.0/8 2 0 2
        +-- 127.0.0.0/31 1 0 0
           |-- 127.0.0.0
              /8 host LOCAL
           |-- 127.0.0.1
              /32 host LOCAL
        |-- 127.255.255.255
           /32 link BROADCAST
     +-- 192.0.2.0/24 2 0 2
        |-- 192.0.2.0
           /24 link UNICAST
        |-- 192.0.2.71
           /32 host LOCAL
        |-- 192.0.2.255
           /32 link BROADCAST
     |-- 172.17.0.1
        /32 host LOCAL
Local:
  +-- 0.0.0.0/0 3 0 5
     |-- 192.0.2.71
        /32 host LOCAL
"""

CHAT = {"model": "m", "messages": [{"role": "user", "content": "SECRET-PROMPT-TEXT"}], "temperature": 0.6,
        "top_p": 0.95, "max_tokens": 8192, "reasoning_budget_tokens": 512, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False}}


class PureTest(unittest.TestCase):
    def test_bridge_subnets_reads_docker_and_compose_bridges_only(self):
        nets = node_relay.bridge_subnets(ROUTES)
        self.assertEqual([str(n) for n in nets], ["127.0.0.0/8", "172.19.0.0/16"])

    def test_inside(self):
        nets = [ipaddress.ip_network("172.17.0.0/16")]
        self.assertTrue(node_relay.inside("172.17.0.5", nets))
        self.assertTrue(node_relay.inside("::ffff:172.17.0.5", nets))
        self.assertFalse(node_relay.inside("192.0.2.5", nets))
        self.assertFalse(node_relay.inside("not-an-ip", nets))

    def test_host_addresses_are_the_local_32_entries(self):
        self.assertEqual(sorted(str(a) for a in node_relay.host_addresses(FIB)),
                         ["127.0.0.1", "172.17.0.1", "192.0.2.71"])
        self.assertTrue(node_relay.is_host("::ffff:192.0.2.71", node_relay.host_addresses(FIB)))
        self.assertFalse(node_relay.is_host("192.0.2.72", node_relay.host_addresses(FIB)))
        self.assertEqual(node_relay.read_host_addresses("/nonexistent/fib_trie"), frozenset())

    def test_listen_refuses_wildcards_and_non_bridge_addresses(self):
        nets = [ipaddress.ip_network("172.17.0.0/16")]
        node_relay.check_listen("172.17.0.1", nets)
        for addr in ("0.0.0.0", "::", "192.0.2.2", "localhost"):
            with self.assertRaises(SystemExit):
                node_relay.check_listen(addr, nets)


def route_line(iface, net):
    """A /proc/net/route line for a directly connected subnet."""
    n = ipaddress.ip_network(net)
    hexle = lambda a: "%08X" % int.from_bytes(a.packed, "little")
    return f"{iface}\t{hexle(n.network_address)}\t00000000\t0001\t0\t0\t0\t{hexle(n.netmask)}\t0\t0\t0\n"


HEADER = ROUTES.splitlines(keepends=True)[0]


class SourceTest(unittest.TestCase):
    """Only docker0 and the bridges made after the relay started (the
    trials' compose networks) are sources; pre-existing bridges never are."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "route")

    def table(self, *routes):
        with open(self.path, "w") as f:
            f.write(HEADER + "".join(route_line(i, n) for i, n in routes))

    def test_pre_existing_bridges_are_never_sources(self):
        self.table(("eno1", "192.0.2.0/24"), ("docker0", "172.17.0.0/16"), ("br-0ld0ld0ld0ld", "172.18.0.0/16"),
                   ("docker_gwbridge", "172.21.0.0/16"))
        current, before = node_relay.source_subnets(self.path)
        self.assertEqual(sorted(str(n) for n in before), ["172.18.0.0/16", "172.21.0.0/16"])
        self.assertEqual([str(n) for n in current()], ["172.17.0.0/16"])
        # A trial's compose network appears; the old bridge is also recreated
        # under a new name with its old subnet.
        self.table(("docker0", "172.17.0.0/16"), ("br-0ld0ld0ld0ld", "172.18.0.0/16"),
                   ("br-7e57n3w7e57n", "172.19.0.0/16"), ("br-r3cr3473d000", "172.18.0.0/16"))
        self.assertEqual([str(n) for n in current()], ["172.17.0.0/16", "172.19.0.0/16"])
        self.assertTrue(node_relay.inside("172.19.0.2", current()))
        self.assertFalse(node_relay.inside("172.18.0.2", current()))
        self.assertFalse(node_relay.inside("172.21.0.2", current()))
        # The trial ends and its network goes away.
        self.table(("docker0", "172.17.0.0/16"), ("br-0ld0ld0ld0ld", "172.18.0.0/16"))
        self.assertEqual([str(n) for n in current()], ["172.17.0.0/16"])

    def serve(self):
        current, _ = node_relay.source_subnets(self.path)
        up = Upstream()
        self.addCleanup(up.close)
        log = tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False)
        self.addCleanup(os.unlink, log.name)
        self.addCleanup(log.close)
        server = node_relay.make_server("127.0.0.1", 0, f"127.0.0.1:{up.port}", "s", KEY, log, current)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1], up

    def test_a_source_on_a_pre_existing_bridge_gets_403(self):
        self.table(("docker0", "172.17.0.0/16"), ("br-0ld0ld0ld0ld", "127.0.0.0/8"))
        port, up = self.serve()
        status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 403)
        self.assertEqual(up.seen, [])

    def test_a_source_on_a_bridge_made_after_the_start_is_served(self):
        self.table(("docker0", "172.17.0.0/16"))
        port, up = self.serve()
        status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 403)  # no bridge for it yet
        self.table(("docker0", "172.17.0.0/16"), ("br-7e57n3w7e57n", "127.0.0.0/8"))
        status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 200)
        self.assertEqual(len(up.seen), 1)


class KeyFileTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, text):
        p = os.path.join(self.dir.name, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_reads_one_token(self):
        self.assertEqual(node_relay.read_key(self.write("strata.key", KEY + "\n")), KEY)

    def test_refusals_never_show_the_content(self):
        cases = [
            "",  # no path
            "/nonexistent/strata.key",
            KEY,  # the key itself where a path belongs
            self.write("empty.key", "\n"),
            self.write("two.key", f"{KEY} {KEY}\n"),
            self.write("config.yaml", f"api_key: {KEY}\n"),
            self.write("strata.json", json.dumps({"key": KEY})),
        ]
        for path in cases:
            with self.assertRaises(node_relay.KeyFileError) as cm:
                node_relay.read_key(path)
            msg = str(cm.exception)
            if path != KEY:
                self.assertNotIn(KEY, msg, path)
        # The key passed as a path is quoted back only as a path that is not
        # a file; the run script never passes it so, and the relay refuses.
        self.assertIn("never the key", str(self._err(KEY)))

    def _err(self, path):
        try:
            node_relay.read_key(path)
        except node_relay.KeyFileError as exc:
            return exc


class InProcessTest(unittest.TestCase):
    def setUp(self):
        self.up = Upstream()
        self.addCleanup(self.up.close)
        self.logf = tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False)
        self.addCleanup(os.unlink, self.logf.name)
        self.addCleanup(self.logf.close)
        self.nets = [ipaddress.ip_network("127.0.0.0/8")]

    def start(self, nets_fn, hosts_fn=frozenset):
        server = node_relay.make_server("127.0.0.1", 0, f"127.0.0.1:{self.up.port}", "strata.test:8080",
                                        KEY, self.logf, nets_fn, hosts_fn)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def records(self, n):
        # The relay writes its record after the reply has gone out, so the
        # client can see the answer before the line is in the log: wait for
        # the N records the test made, then check none follow.
        for _ in range(200):
            self.logf.flush()
            with open(self.logf.name) as f:
                recs = [json.loads(l) for l in f if l.strip()]
            if len(recs) >= n:
                return recs
            time.sleep(0.05)
        self.fail(f"relay wrote {len(recs)} records, want {n}")

    def test_forwards_chat_with_its_own_authorization_and_host(self):
        port = self.start(lambda: self.nets)
        body = json.dumps(CHAT).encode()
        status, data = request(port, "POST", "/v1/chat/completions", body,
                               {"Authorization": "Bearer from-the-container", "Content-Type": "application/json",
                                "User-Agent": "aos-test", "Cookie": "c=1"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["path"], "/v1/chat/completions")
        method, path, headers, sent = self.up.seen[-1]
        self.assertEqual((method, path, sent), ("POST", "/v1/chat/completions", body))
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        self.assertEqual(headers["Host"], "strata.test:8080")
        self.assertNotIn("Cookie", headers)
        (rec,) = self.records(1)
        self.assertEqual(rec["status"], 200)
        self.assertEqual(rec["src"], "127.0.0.1")
        self.assertEqual(rec["messages"], 1)
        self.assertEqual(rec["ua"], "aos-test")
        self.assertEqual(rec["fields"]["reasoning_budget_tokens"], 512)
        self.assertEqual(rec["fields"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("messages", rec["fields"])
        import hashlib
        self.assertEqual(rec["body_sha256"], hashlib.sha256(body).hexdigest())
        text = Path(self.logf.name).read_text()
        self.assertNotIn("SECRET-PROMPT-TEXT", text)
        self.assertNotIn(KEY, text)

    def test_models_get_is_forwarded(self):
        port = self.start(lambda: self.nets)
        status, _ = request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(self.up.seen[-1][1], "/v1/models")

    def test_other_paths_are_not_forwarded(self):
        port = self.start(lambda: self.nets)
        for method, path in [("GET", "/v1/status"), ("GET", "/props"), ("POST", "/v1/completions"),
                             ("GET", "/v1/chat/completions"), ("POST", "/v1/models"), ("POST", "/slots/0?action=erase")]:
            status, _ = request(port, method, path, b"{}" if method == "POST" else None)
            self.assertEqual(status, 404, (method, path))
        self.assertEqual(self.up.seen, [])
        self.assertTrue(all(r["status"] == 404 for r in self.records(6)))

    def test_sources_outside_the_bridges_are_refused(self):
        port = self.start(lambda: [ipaddress.ip_network("172.17.0.0/16")])
        status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 403)
        self.assertEqual(self.up.seen, [])
        (rec,) = self.records(1)
        self.assertEqual((rec["status"], rec["src"]), (403, "127.0.0.1"))
        self.assertNotIn("fields", rec)

    def test_a_host_source_gets_only_the_models_get(self):
        # The node's case: the host's own address, outside every bridge.
        port = self.start(lambda: [ipaddress.ip_network("172.17.0.0/16")],
                          lambda: frozenset({ipaddress.ip_address("127.0.0.1")}))
        status, data = request(port, "GET", "/v1/models", headers={"Authorization": "Bearer from-the-host"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["path"], "/v1/models")
        self.assertEqual(self.up.seen[-1][2]["Authorization"], f"Bearer {KEY}")
        status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 403)
        status, _ = request(port, "GET", "/v1/status")
        self.assertEqual(status, 403)
        self.assertEqual([s[1] for s in self.up.seen], ["/v1/models"])
        got, post, other = self.records(3)
        self.assertEqual((got["src"], got["host"], got["method"], got["path"], got["status"]),
                         ("127.0.0.1", True, "GET", "/v1/models", 200))
        self.assertNotIn("refused", got)
        self.assertEqual((post["host"], post["status"], post["refused"]),
                         (True, 403, "host source: only GET /v1/models"))
        self.assertNotIn("fields", post)
        self.assertEqual(other["status"], 403)

    def test_a_host_address_inside_a_bridge_still_cannot_post(self):
        # The bridge gateway is a host address in a bridge subnet; the host
        # rule comes first, so a POST from it is refused too.
        port = self.start(lambda: self.nets, lambda: frozenset({ipaddress.ip_address("127.0.0.1")}))
        status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 403)
        self.assertEqual(request(port, "GET", "/v1/models")[0], 200)
        self.assertEqual([s[1] for s in self.up.seen], ["/v1/models"])

    def test_upstream_down_gives_502_without_detail(self):
        port = self.start(lambda: self.nets)
        self.up.close()
        status, data = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
        self.assertEqual(status, 502)
        self.assertNotIn(KEY.encode(), data)


class Streaming:
    """A fake Strata that sends part of its answer, waits for the test, then
    either sends the rest (much more than a socket buffer) or cuts the
    connection. CHUNKED picks the framing."""

    def __init__(self, cut=False, chunked=False):
        self.go = threading.Event()
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                piece, rest = b"x" * 1000, 64
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                else:
                    self.send_header("Content-Length", str(len(piece) * (1 + rest)))
                self.end_headers()
                frame = (lambda b: b"%x\r\n%s\r\n" % (len(b), b)) if chunked else (lambda b: b)
                try:
                    self.wfile.write(frame(piece))
                    self.wfile.flush()
                    outer.go.wait(10)
                    if cut:
                        self.connection.shutdown(socket.SHUT_RDWR)
                        return
                    for _ in range(rest):
                        self.wfile.write(frame(piece * 1))
                        self.wfile.flush()
                        time.sleep(0.005)
                    if chunked:
                        self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass
                self.close_connection = True

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.go.set()
        self.server.shutdown()
        self.server.server_close()


class FailureSideTest(unittest.TestCase):
    """A client that goes away mid-answer is the client's failure, recorded
    with Strata's status; Strata cutting its answer short is a 502."""

    def setUp(self):
        self.logf = tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False)
        self.addCleanup(os.unlink, self.logf.name)
        self.addCleanup(self.logf.close)

    def start(self, up):
        self.addCleanup(up.close)
        server = node_relay.make_server("127.0.0.1", 0, f"127.0.0.1:{up.port}", "s", KEY, self.logf,
                                        lambda: [ipaddress.ip_network("127.0.0.0/8")])
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def record(self):
        for _ in range(200):
            self.logf.flush()
            text = Path(self.logf.name).read_text()
            if text.strip():
                (rec,) = [json.loads(l) for l in text.splitlines()]
                return rec
            time.sleep(0.05)
        self.fail("no relay record")

    def post_raw(self, port):
        body = json.dumps(CHAT).encode()
        s = socket.create_connection(("127.0.0.1", port), timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: r\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        return s, body

    def test_a_client_gone_mid_answer_keeps_strata_status(self):
        up = Streaming()
        port = self.start(up)
        s, body = self.post_raw(port)
        self.assertTrue(s.recv(4096).startswith(b"HTTP/1.1 200"))
        # Gone at once, as a killed process's socket: a reset, not a FIN.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()
        up.go.set()
        rec = self.record()
        self.assertEqual(rec["status"], 200)
        self.assertIn(rec["client_error"], ("BrokenPipeError", "ConnectionResetError"))
        self.assertIs(rec["upstream_complete"], False)
        self.assertNotIn("error", rec)
        self.assertGreater(rec["resp_bytes"], 0)
        import hashlib
        self.assertEqual(rec["body_sha256"], hashlib.sha256(body).hexdigest())
        self.assertIn("seconds", rec)

    def test_strata_cutting_its_answer_is_a_502(self):
        for chunked in (True, False):
            with self.subTest(chunked=chunked):
                self.logf.seek(0)
                self.logf.truncate()
                up = Streaming(cut=True, chunked=chunked)
                port = self.start(up)
                s, _ = self.post_raw(port)
                up.go.set()
                got = b""
                while True:
                    part = s.recv(65536)
                    if not part:
                        break
                    got += part
                s.close()
                self.assertTrue(got.startswith(b"HTTP/1.1 200"))  # the answer had started
                self.assertNotIn(b"0\r\n\r\n", got[-5:])  # and is left cut, not ended
                rec = self.record()
                self.assertEqual((rec["status"], rec["error"]), (502, "IncompleteRead"))
                self.assertNotIn("client_error", rec)
                self.assertEqual(rec["resp_bytes"], 1000)


SSE_ANSWER = (b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
              b'data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":30,"total_tokens":1230,'
              b'"prompt_tokens_details":{"cached_tokens":1100}}}\n\ndata: [DONE]\n\n')


class UsageUpstream:
    """A fake Strata answering each chat with an event stream that ends in a usage chunk."""

    def __init__(self):
        self.seen = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _any(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                outer.seen.append((self.command, self.path, dict(self.headers), body))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(SSE_ANSWER)))
                self.end_headers()
                # In pieces that split lines, as a network would.
                for i in range(0, len(SSE_ANSWER), 37):
                    self.wfile.write(SSE_ANSWER[i:i + 37])
                    self.wfile.flush()

            do_GET = do_POST = _any

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class UsageTest(unittest.TestCase):
    def test_a_stream_split_anywhere_gives_its_usage(self):
        for size in (1, 7, 64, len(SSE_ANSWER)):
            sc = node_relay.UsageScanner("text/event-stream")
            for i in range(0, len(SSE_ANSWER), size):
                sc.feed(SSE_ANSWER[i:i + size])
            self.assertEqual(sc.done(), {"prompt_tokens": 1200, "completion_tokens": 30, "total_tokens": 1230,
                                         "cached_tokens": 1100}, size)

    def test_a_json_answer_gives_its_usage(self):
        sc = node_relay.UsageScanner("application/json; charset=utf-8")
        sc.feed(b'{"choices":[],"usage":{"prompt_tokens":5,')
        sc.feed(b'"completion_tokens":2}}')
        self.assertEqual(sc.done(), {"prompt_tokens": 5, "completion_tokens": 2})

    def test_no_usage_is_none(self):
        sc = node_relay.UsageScanner("text/event-stream")
        sc.feed(b'data: {"choices":[]}\n\ndata: not json "usage"\n\n')
        self.assertIsNone(sc.done())


TOKEN = "trial-token-0123456789"


class LoopbackTest(InProcessTest.__bases__[0]):
    """Loopback mode: 127.0.0.1 sources holding the trial token only; the token never reaches Strata or the log."""

    def setUp(self):
        self.up = UsageUpstream()
        self.addCleanup(self.up.close)
        self.logf = tempfile.NamedTemporaryFile("w+", suffix=".jsonl", delete=False)
        self.addCleanup(os.unlink, self.logf.name)
        self.addCleanup(self.logf.close)
        server = node_relay.make_server("127.0.0.1", 0, f"127.0.0.1:{self.up.port}", "strata.test:8080",
                                        KEY, self.logf, None, client_token=TOKEN)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_address[1]

    records = InProcessTest.records

    def test_the_trial_token_is_needed_and_replaced_by_the_key(self):
        body = json.dumps(CHAT).encode()
        for auth in (None, "Bearer wrong", f"Bearer {TOKEN}x", TOKEN):
            headers = {"Authorization": auth} if auth else {}
            status, _ = request(self.port, "POST", "/v1/chat/completions", body, headers)
            self.assertEqual(status, 401, auth)
        self.assertEqual(self.up.seen, [])
        status, data = request(self.port, "POST", "/v1/chat/completions", body, {"Authorization": f"Bearer {TOKEN}"})
        self.assertEqual((status, data), (200, SSE_ANSWER))
        self.assertEqual(self.up.seen[0][2]["Authorization"], f"Bearer {KEY}")
        status, _ = request(self.port, "GET", "/v1/models", None, {"Authorization": f"Bearer {TOKEN}"})
        self.assertEqual(status, 200)
        recs = self.records(6)
        self.assertEqual([r["status"] for r in recs], [401, 401, 401, 401, 200, 200])
        self.assertEqual(recs[0]["refused"], "loopback mode: no trial token")
        self.assertEqual(recs[4]["usage"], {"prompt_tokens": 1200, "completion_tokens": 30, "total_tokens": 1230,
                                            "cached_tokens": 1100})
        self.assertNotIn("usage", recs[5])
        text = Path(self.logf.name).read_text()
        self.assertNotIn(TOKEN, text)
        self.assertNotIn(KEY, text)
        self.assertNotIn("SECRET-PROMPT-TEXT", text)

    def test_loopback_mode_listens_on_127_0_0_1_only(self):
        for listen, token in (("0.0.0.0", TOKEN), ("172.17.0.1", TOKEN), ("127.0.0.1", "")):
            with self.assertRaises(ValueError):
                node_relay.make_server(listen, 0, "127.0.0.1:1", "s", KEY, self.logf, None, client_token=token)


class ProcessTest(unittest.TestCase):
    """The relay as the run script starts it: the key only from a file, and
    never in its output or log."""

    def test_runs_from_a_key_file_and_never_shows_the_key(self):
        up = Upstream()
        self.addCleanup(up.close)
        with tempfile.TemporaryDirectory() as d:
            keyf = os.path.join(d, "strata.key")
            with open(keyf, "w") as f:
                f.write(KEY + "\n")
            routes = os.path.join(d, "route")
            with open(routes, "w") as f:
                f.write(ROUTES)
            fib = os.path.join(d, "fib_trie")
            with open(fib, "w") as f:
                f.write("Main:\n")
            log, ready = os.path.join(d, "relay.jsonl"), os.path.join(d, "ready")
            port = free_port()
            env = {k: v for k, v in os.environ.items() if "KEY" not in k}
            env["AOS_LLM_KEY_FILE"] = keyf
            proc = subprocess.Popen(
                [sys.executable, "-I", str(HERE / "node_relay.py"), "--listen", "127.0.0.1", "--port", str(port),
                 "--upstream", f"127.0.0.1:{up.port}", "--log", log, "--ready", ready, "--route-table", routes,
                 "--fib-trie", fib],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for _ in range(100):
                    if os.path.exists(ready) or proc.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(os.path.exists(ready), proc.stderr.read() if proc.poll() is not None else "")
                self.assertNotIn(KEY, " ".join(proc.args))
                status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode())
                self.assertEqual(status, 200)
                self.assertEqual(up.seen[-1][2]["Authorization"], f"Bearer {KEY}")
            finally:
                proc.terminate()
                out, err = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, err)
            self.assertNotIn(KEY.encode(), out + err)
            self.assertNotIn(KEY, Path(log).read_text())
            self.assertEqual(len(Path(log).read_text().splitlines()), 1)

    def test_loopback_mode_runs_from_files_and_writes_its_port(self):
        up = UsageUpstream()
        self.addCleanup(up.close)
        with tempfile.TemporaryDirectory() as d:
            keyf, tokf = os.path.join(d, "strata.key"), os.path.join(d, "trial.token")
            Path(keyf).write_text(KEY + "\n")
            Path(tokf).write_text(TOKEN + "\n")
            log, ready = os.path.join(d, "relay.jsonl"), os.path.join(d, "ready")
            env = {k: v for k, v in os.environ.items() if "KEY" not in k}
            proc = subprocess.Popen(
                [sys.executable, "-I", str(HERE / "node_relay.py"), "--loopback", "--listen", "127.0.0.1", "--port", "0",
                 "--client-token-file", tokf, "--key-file", keyf, "--upstream", f"127.0.0.1:{up.port}",
                 "--log", log, "--ready", ready],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for _ in range(100):
                    if os.path.exists(ready) or proc.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(os.path.exists(ready), proc.stderr.read() if proc.poll() is not None else "")
                port = int(Path(ready).read_text().strip().rsplit(":", 1)[1])
                status, _ = request(port, "POST", "/v1/chat/completions", json.dumps(CHAT).encode(),
                                    {"Authorization": f"Bearer {TOKEN}"})
                self.assertEqual(status, 200)
            finally:
                proc.terminate()
                out, err = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, err)
            for secret in (KEY, TOKEN):
                self.assertNotIn(secret.encode(), out + err)
                self.assertNotIn(secret, Path(log).read_text())
            self.assertEqual(json.loads(Path(log).read_text())["usage"]["cached_tokens"], 1100)

    def test_loopback_mode_refuses_the_key_as_token_and_other_addresses(self):
        with tempfile.TemporaryDirectory() as d:
            keyf = os.path.join(d, "strata.key")
            Path(keyf).write_text(KEY)
            base = [sys.executable, "-I", str(HERE / "node_relay.py"), "--loopback", "--upstream", "127.0.0.1:1",
                    "--key-file", keyf, "--log", os.path.join(d, "l")]
            for extra, want in (([ "--listen", "127.0.0.1", "--client-token-file", keyf], "must not be the key"),
                                (["--listen", "172.17.0.1", "--client-token-file", keyf], "127.0.0.1 only"),
                                (["--listen", "127.0.0.1"], "trial token")):
                r = subprocess.run(base + extra, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(r.returncode, 0, extra)
                self.assertIn(want, r.stderr, extra)
                self.assertNotIn(KEY, r.stdout + r.stderr)

    def test_refuses_a_wildcard_listen(self):
        with tempfile.TemporaryDirectory() as d:
            keyf = os.path.join(d, "strata.key")
            with open(keyf, "w") as f:
                f.write(KEY)
            routes = os.path.join(d, "route")
            with open(routes, "w") as f:
                f.write(ROUTES)
            r = subprocess.run(
                [sys.executable, "-I", str(HERE / "node_relay.py"), "--listen", "0.0.0.0", "--upstream", "127.0.0.1:1",
                 "--key-file", keyf, "--log", os.path.join(d, "l"), "--route-table", routes],
                capture_output=True, text=True, timeout=30)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("wildcard", r.stderr)
            self.assertNotIn(KEY, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
