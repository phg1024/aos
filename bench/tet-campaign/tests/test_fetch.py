"""Tests for phase0/data/fetch_dataset.py against a local HTTP server standing in for Drive. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'

The server plays one answer per request from a script: a zip, Drive's
confirmation page, a page with no form, a 500, a file that is not a zip, one
too large, a slow one, the license text or an HTML page. The fetcher runs as
on the node, `python3 -I fetch_dataset.py`, with its test overrides: the base
URL on 127.0.0.1 and small size bounds.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FETCH = Path(__file__).resolve().parents[1] / "phase0" / "data" / "fetch_dataset.py"
ZIP_ID, LICENSE_ID = "1AbCdEfGhIjKlMnOpQrStUvWx", "1PHCpUEbjsrSyDEqXk2kzBMqL7tuSU7t0"
BOUNDS = (20_000, 60_000)


def make_zip(size: int = 40_000) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("nerf_synthetic/lego/pad.bin", os.urandom(size))
    return buf.getvalue()


ZIP = make_zip()
PAGE = (b'<html><form id="download-form" action="https://drive.usercontent.google.com/download" method="get">'
        b'<input type="hidden" name="id" value="x"><input type="hidden" name="export" value="download">'
        b'<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="abc-123_X">'
        b'</form></html>')
LICENSE = b"Creative Commons Attribution 3.0\n" + b"x" * 19_000


class Server:
    """Answers each request with the next entry of `script`, and records what was asked."""

    def __init__(self):
        server = self
        self.script, self.asked = [], []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                server.asked.append(self.path)
                kind = server.script.pop(0) if server.script else "404"
                if kind == "500":
                    self.send_response(500)
                    self.end_headers()
                    return
                if kind == "404":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = {"zip": ZIP, "page": PAGE, "bare": b"<html>Quota exceeded</html>", "notzip": b"\0" * 40_000,
                        "big": b"\0" * 200_000, "license": LICENSE, "licensepage": b"<!DOCTYPE html>" + b"x" * 5000,
                        "slow": ZIP}[kind]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if kind == "slow":
                    for i in range(0, len(body), 4096):
                        self.wfile.write(body[i:i + 4096])
                        self.wfile.flush()
                        time.sleep(0.2)
                else:
                    self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}/download"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.server = Server()
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Path(self.tmp.name) / "store"

    def tearDown(self):
        self.server.close()
        self.tmp.cleanup()

    def fetch(self, script, *args, store=None, **env):
        self.server.script = list(script)
        self.server.asked.clear()
        full = {k: v for k, v in os.environ.items() if not k.startswith("AOS_")}
        full.update({"AOS_DATASTORE": str(store or self.store), "AOS_FETCH_BASE_URL": self.server.base,
                     "AOS_FETCH_TEST_BOUNDS": f"{BOUNDS[0]},{BOUNDS[1]}", **env})
        return subprocess.run([sys.executable, "-I", str(FETCH), *args], env=full, capture_output=True,
                              text=True, timeout=120)

    def leftovers(self):
        return sorted(p.name for p in self.store.glob("*")) if self.store.exists() else []

    def query(self, i):
        return {k: v[0] for k, v in parse_qs(urlparse(self.server.asked[i]).query).items()}

    def test_direct(self):
        r = self.fetch(["zip"], ZIP_ID)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.query(0), {"id": ZIP_ID, "export": "download", "confirm": "t"})
        record = json.loads((self.store / "nerf_synthetic.json").read_text())
        self.assertEqual((record["bytes"], record["sha256"], record["drive_file_id"]),
                         (len(ZIP), hashlib.sha256(ZIP).hexdigest(), ZIP_ID))
        self.assertEqual(self.leftovers(), ["nerf_synthetic.json", "nerf_synthetic.zip"])

    def test_confirmation_page_then_zip(self):
        r = self.fetch(["page", "zip"], ZIP_ID)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.query(1), {"id": ZIP_ID, "export": "download", "confirm": "t", "uuid": "abc-123_X"})
        self.assertIn("trying once more", r.stderr)
        self.assertEqual((self.store / "nerf_synthetic.zip").read_bytes(), ZIP)

    def test_refusals_leave_nothing(self):
        for script, why in ((["page", "page"], "want 20000 to 60000"), (["bare"], "not Drive's confirmation page"),
                            (["notzip"], "not a zip"), (["big"], "passed 60000 bytes"),
                            (["500", "500", "500"], "3 attempts failed"), (["404"], "HTTP 404")):
            with self.subTest(script=script):
                r = self.fetch(script, ZIP_ID)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn(why, r.stderr)
                self.assertEqual(self.leftovers(), [])
        self.assertEqual(len(self.server.asked), 1)  # the 404 was not retried

    def test_retries_a_server_error(self):
        r = self.fetch(["500", "zip"], ZIP_ID)
        self.assertEqual((r.returncode, len(self.server.asked)), (0, 2), r.stderr)

    def test_tries_only_once_more(self):
        self.fetch(["page", "page", "zip"], ZIP_ID)
        self.assertEqual(len(self.server.asked), 2)

    def test_out_of_time(self):
        r = self.fetch(["slow"], ZIP_ID, AOS_FETCH_SECONDS="1")
        self.assertEqual(r.returncode, 4, r.stderr)
        self.assertEqual(self.leftovers(), [])

    def test_write_once_and_its_record(self):
        self.assertEqual(self.fetch(["zip"], ZIP_ID).returncode, 0)
        r = self.fetch(["zip"], ZIP_ID)
        self.assertEqual((r.returncode, self.server.asked), (0, []))
        self.assertIn("already in place", r.stdout)
        with open(self.store / "nerf_synthetic.zip", "ab") as f:
            f.write(b"x")
        r = self.fetch(["zip"], ZIP_ID)
        self.assertEqual((r.returncode, self.server.asked), (1, []))
        self.assertIn("its record says", r.stderr)
        (self.store / "nerf_synthetic.zip").unlink()
        r = self.fetch(["zip"], ZIP_ID)
        self.assertEqual((r.returncode, self.server.asked), (1, []))
        self.assertIn("without nerf_synthetic.zip", r.stderr)

    def test_a_zip_that_appears_meanwhile_is_not_replaced(self):
        self.store.mkdir()
        partial, target = self.store / "x.partial", self.store / "nerf_synthetic.zip"
        partial.write_bytes(b"new")
        target.write_bytes(b"old")
        sys.path.insert(0, str(FETCH.parent))
        import fetch_dataset
        with self.assertRaises(FileExistsError):
            fetch_dataset.publish(partial, target)
        self.assertEqual(target.read_bytes(), b"old")

    def test_license_only_when_asked(self):
        r = self.fetch(["zip", "license"], ZIP_ID)
        self.assertEqual((r.returncode, len(self.server.asked)), (0, 1))
        r = self.fetch(["license"], ZIP_ID, "--license-id", LICENSE_ID)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.query(0), {"id": LICENSE_ID, "export": "download"})
        self.assertEqual((self.store / "license_CC_BY.txt").read_bytes(), LICENSE)
        record = json.loads((self.store / "license_CC_BY.json").read_text())
        self.assertEqual(record["sha256"], hashlib.sha256(LICENSE).hexdigest())
        r = self.fetch(["license"], ZIP_ID, "--license-id", LICENSE_ID)
        self.assertEqual((r.returncode, self.server.asked), (0, []))

    def test_a_license_page_is_refused(self):
        r = self.fetch(["zip", "licensepage"], ZIP_ID, "--license-id", LICENSE_ID)
        self.assertEqual(r.returncode, 1)
        self.assertIn("a page or binary", r.stderr)
        self.assertEqual(self.leftovers(), ["nerf_synthetic.json", "nerf_synthetic.zip"])

    def test_usage(self):
        self.assertEqual(self.fetch([], "../evil").returncode, 2)
        self.assertEqual(self.fetch([], ZIP_ID, "--license-id", "x/y").returncode, 2)
        self.assertEqual(self.fetch([], ZIP_ID, store="relative").returncode, 2)
        r = self.fetch([], ZIP_ID, AOS_FETCH_BASE_URL="http://example.com:80/download")
        self.assertEqual(r.returncode, 2)
        self.assertIn("127.0.0.1", r.stderr)


if __name__ == "__main__":
    unittest.main()
