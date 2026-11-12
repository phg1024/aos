"""Downloads nerf_synthetic.zip once to the DataStore, with the host's python3 and nothing else.
A download: it runs only after the user approves it.

    python3 -I fetch_dataset.py DRIVE_FILE_ID [--license-id DRIVE_FILE_ID]

DRIVE_FILE_ID is the zip's id in the NeRF authors' Google Drive data folder,
the one the bmild/nerf README links. The zip lands at
$AOS_DATASTORE/nerf_synthetic.zip (an absolute path) with nerf_synthetic.json
beside it (bytes, sha256, Drive id, time). Drive's direct endpoint is asked
with confirm=t; if it answers with its page for files too large to scan, the
confirm and uuid fields are taken from that page and the download is tried
once more. The download streams to <zip>.partial, hashed as it is written,
and must be 1.10 to 1.30 GB (the plan's 1.18 GB) and a zip; a stream that
passes the upper bound is cut off. Only then is it put in place, with a link
that fails if anything is already there, so a zip is written once and never
replaced. A failed download leaves nothing behind. An existing zip is never
fetched again: its hash is checked against its record.

--license-id also fetches the folder's license_CC_BY.txt to
$AOS_DATASTORE/license_CC_BY.txt, with license_CC_BY.json, under the same
rules: write-once, 1 to 100 KB, text and not an HTML page. Off by default:
it is a download of its own.

Each request is retried up to 3 times on a network error or a 5xx answer.
Each read times out after 60 s, and the whole fetch after AOS_FETCH_SECONDS
(default 3000, inside data_job.sh's 3600).
Exit status: 0 in place and matching its record, 1 a failed, refused or
mismatched download, 2 usage, 4 out of time.

For tests only, AOS_FETCH_BASE_URL replaces Drive's endpoint and must be on
127.0.0.1; with it, AOS_FETCH_TEST_BOUNDS ("min,max" bytes) replaces the
zip's size bounds and retries do not wait.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DRIVE = "https://drive.usercontent.google.com/download"
DRIVE_ID = re.compile(r"^[A-Za-z0-9_-]{20,}$")
FORM_FIELD = re.compile(r'name="(confirm|uuid)"\s+value="([A-Za-z0-9_-]+)"')
ZIP_BYTES = (1_100_000_000, 1_300_000_000)
LICENSE_BYTES = (1_000, 100_000)
CHUNK = 1 << 20
READ_TIMEOUT = 60
ATTEMPTS = 3


class Refused(Exception):
    pass


class OutOfTime(Exception):
    pass


class Fetcher:
    def __init__(self, base: str, deadline: float, backoff: float):
        self.base, self.deadline, self.backoff = base, deadline, backoff

    def url(self, file_id: str, extra: dict) -> str:
        return self.base + "?" + urllib.parse.urlencode({"id": file_id, "export": "download", **extra})

    def get(self, url: str, dest: Path, max_bytes: int) -> tuple:
        """Streams url to dest (replacing it); returns (bytes, sha256). Stops past max_bytes."""
        last = None
        for attempt in range(ATTEMPTS):
            if attempt:
                time.sleep(self.backoff * attempt)
            try:
                return self.stream(url, dest, max_bytes)
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    raise Refused(f"HTTP {e.code} for {url}")
                last = f"HTTP {e.code}"
            except (urllib.error.URLError, OSError) as e:
                last = f"{type(e).__name__}: {e}"
            if time.monotonic() > self.deadline:
                raise OutOfTime(f"out of time fetching {url}")
        raise Refused(f"{ATTEMPTS} attempts failed for {url}: {last}")

    def stream(self, url: str, dest: Path, max_bytes: int) -> tuple:
        digest, size = hashlib.sha256(), 0
        with urllib.request.urlopen(url, timeout=READ_TIMEOUT) as resp, open(dest, "wb") as out:
            while block := resp.read(CHUNK):
                size += len(block)
                if size > max_bytes:
                    raise Refused(f"the answer passed {max_bytes} bytes; stopped")
                if time.monotonic() > self.deadline:
                    raise OutOfTime(f"out of time after {size} bytes")
                digest.update(block)
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
        return size, digest.hexdigest()


def confirm_fields(page: Path) -> dict:
    """The hidden confirm and uuid fields of Drive's page for files too large to scan; empty without them."""
    with open(page, "rb") as f:
        text = f.read(1 << 20).decode("utf-8", "replace")
    fields = dict(FORM_FIELD.findall(text))
    return fields if "confirm" in fields else {}


def publish(partial: Path, final: Path) -> None:
    """Puts partial at final only if nothing is there (a link refuses an existing name), then drops partial."""
    os.link(partial, final)
    os.unlink(partial)


def write_once(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text)
    publish(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def in_place(target: Path, record: Path) -> bool:
    """True when target is there and matches its record; False when neither is; Refused otherwise."""
    if not target.exists():
        if record.exists():
            raise Refused(f"{record} exists without {target.name}; check it by hand")
        return False
    if not record.exists():
        raise Refused(f"{target} exists with no record; check it by hand")
    want = json.loads(record.read_text())["sha256"]
    got = file_sha256(target)
    if got != want:
        raise Refused(f"{target} has sha256 {got}, its record says {want}")
    print(f"fetch_dataset: {target.name} already in place, sha256 {got}")
    return True


def fetch_zip(f: Fetcher, store: Path, file_id: str, bounds: tuple) -> dict:
    target, record = store / "nerf_synthetic.zip", store / "nerf_synthetic.json"
    if in_place(target, record):
        return json.loads(record.read_text())
    partial = target.with_name(target.name + ".partial")
    try:
        size, sha = f.get(f.url(file_id, {"confirm": "t"}), partial, bounds[1])
        if size < bounds[0]:
            fields = confirm_fields(partial)
            if not fields:
                raise Refused(f"got {size} bytes, not the zip and not Drive's confirmation page")
            print("fetch_dataset: Drive asked for confirmation; trying once more", file=sys.stderr)
            size, sha = f.get(f.url(file_id, fields), partial, bounds[1])
        if not bounds[0] <= size <= bounds[1]:
            raise Refused(f"got {size} bytes, want {bounds[0]} to {bounds[1]}")
        if not zipfile.is_zipfile(partial):
            raise Refused("the download is not a zip")
        publish(partial, target)
    finally:
        if partial.exists():
            partial.unlink()
    rec = {"file": target.name, "bytes": size, "sha256": sha, "drive_file_id": file_id,
           "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    write_once(record, json.dumps(rec) + "\n")
    return rec


def fetch_license(f: Fetcher, store: Path, file_id: str) -> dict:
    target, record = store / "license_CC_BY.txt", store / "license_CC_BY.json"
    if in_place(target, record):
        return json.loads(record.read_text())
    partial = target.with_name(target.name + ".partial")
    try:
        size, sha = f.get(f.url(file_id, {}), partial, LICENSE_BYTES[1])
        if size < LICENSE_BYTES[0]:
            raise Refused(f"got {size} bytes for the license, want {LICENSE_BYTES[0]} to {LICENSE_BYTES[1]}")
        head = partial.read_bytes()[:4096].lower()
        if b"<html" in head or b"<!doctype" in head or b"\0" in head:
            raise Refused("the license download is a page or binary, not the text")
        publish(partial, target)
    finally:
        if partial.exists():
            partial.unlink()
    rec = {"file": target.name, "bytes": size, "sha256": sha, "drive_file_id": file_id,
           "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    write_once(record, json.dumps(rec) + "\n")
    return rec


def setup(env) -> tuple:
    """(base URL, zip bounds, retry backoff), from the environment's test overrides if any."""
    base = env.get("AOS_FETCH_BASE_URL")
    if base is None:
        return DRIVE, ZIP_BYTES, 5.0
    if not re.match(r"^http://127\.0\.0\.1:\d+/", base):
        raise ValueError("AOS_FETCH_BASE_URL is for tests and must be on 127.0.0.1")
    bounds = ZIP_BYTES
    if env.get("AOS_FETCH_TEST_BOUNDS"):
        lo, hi = (int(v) for v in env["AOS_FETCH_TEST_BOUNDS"].split(","))
        bounds = (lo, hi)
    return base, bounds, 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("drive_file_id")
    ap.add_argument("--license-id")
    args = ap.parse_args(argv)
    store = os.environ.get("AOS_DATASTORE", "")
    if not store.startswith("/"):
        print("fetch_dataset: AOS_DATASTORE must be an absolute path", file=sys.stderr)
        return 2
    for name in ("drive_file_id", "license_id"):
        value = getattr(args, name)
        if value is not None and not DRIVE_ID.match(value):
            print(f"fetch_dataset: that is not a Drive file id: {value}", file=sys.stderr)
            return 2
    try:
        base, bounds, backoff = setup(os.environ)
        seconds = float(os.environ.get("AOS_FETCH_SECONDS", "3000"))
    except ValueError as e:
        print(f"fetch_dataset: {e}", file=sys.stderr)
        return 2
    f = Fetcher(base, time.monotonic() + seconds, backoff)
    try:
        Path(store).mkdir(parents=True, exist_ok=True)
        print(json.dumps(fetch_zip(f, Path(store), args.drive_file_id, bounds)))
        if args.license_id:
            print(json.dumps(fetch_license(f, Path(store), args.license_id)))
    except OutOfTime as e:
        print(f"fetch_dataset: {e}", file=sys.stderr)
        return 4
    except (Refused, OSError, ValueError, KeyError) as e:
        print(f"fetch_dataset: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
