#!/bin/bash
# Downloads nerf_synthetic.zip once, to the DataStore. A download: it runs only after the user approves it.
#
#   fetch_dataset.sh DRIVE_FILE_ID
#
# DRIVE_FILE_ID is the zip's id in the NeRF authors' Google Drive data folder, the one the bmild/nerf
# README links; copy it from the folder, together with the folder's license_CC_BY.txt for Book.
# The zip lands at $AOS_DATASTORE/nerf_synthetic.zip (an absolute path) with nerf_synthetic.json beside
# it (size, sha256, source, time). If Drive answers with its page for files too large to scan, the
# confirm and uuid fields are taken from that page and the download is tried once more. A failed
# download leaves nothing behind. An existing zip is never overwritten: its hash is checked against
# the record.
# Exit status: 0 the zip is in place and matches its record, 1 a failed or mismatched download, 2 usage.
set -u
id=${1:?usage: fetch_dataset.sh DRIVE_FILE_ID}
: "${AOS_DATASTORE:?AOS_DATASTORE is the DataStore directory}"
[[ $AOS_DATASTORE == /* ]] || { echo "fetch_dataset: AOS_DATASTORE must be absolute" >&2; exit 2; }
[[ $id =~ ^[A-Za-z0-9_-]{20,}$ ]] || { echo "fetch_dataset: that is not a Drive file id: $id" >&2; exit 2; }
zip=$AOS_DATASTORE/nerf_synthetic.zip
record=$AOS_DATASTORE/nerf_synthetic.json
# The plan's size, 1.18 GB, within a margin; anything else is Drive's page or a different file.
min_bytes=1100000000 max_bytes=1300000000

hash_of() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
size_of() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }

if [[ -e $zip ]]; then
  [[ -r $record ]] || { echo "fetch_dataset: $zip exists with no record; check it by hand" >&2; exit 1; }
  want=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha256"])' "$record") || exit 1
  got=$(hash_of "$zip")
  [[ $got == "$want" ]] || { echo "fetch_dataset: $zip has sha256 $got, its record says $want" >&2; exit 1; }
  echo "fetch_dataset: already in place, sha256 $got"
  exit 0
fi

partial=$zip.partial
trap 'rm -f "$partial"' EXIT
fail() { echo "fetch_dataset: $*" >&2; exit 1; }
# Drive's direct endpoint; confirm=t usually skips the page it shows for files too large to scan.
url="https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
fetch() {
  rm -f "$partial"
  curl --fail --location --silent --show-error --retry 3 --output "$partial" "$1" || fail "curl failed for $1"
}
fetch "$url"
bytes=$(size_of "$partial")
if (( bytes < min_bytes )); then
  # Drive's page carries a form whose hidden confirm and uuid fields let the download through.
  fields=$(python3 -I -c '
import re, sys
page = open(sys.argv[1], "rb").read(1 << 20).decode("utf-8", "replace")
got = dict(re.findall(r"name=\"(confirm|uuid)\"\s+value=\"([A-Za-z0-9_-]+)\"", page))
if "confirm" not in got:
    sys.exit(1)
print("&confirm=%s" % got["confirm"] + ("&uuid=%s" % got["uuid"] if "uuid" in got else ""))' "$partial") ||
    fail "got $bytes bytes, not the zip and not Drive's confirmation page"
  echo "fetch_dataset: Drive asked for confirmation; trying once more" >&2
  fetch "https://drive.usercontent.google.com/download?id=$id&export=download$fields"
  bytes=$(size_of "$partial")
fi
(( bytes >= min_bytes && bytes <= max_bytes )) || fail "got $bytes bytes, want about 1.18 GB"
python3 -I -c 'import sys, zipfile; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)' "$partial" ||
  fail "the download is not a zip"
sum=$(hash_of "$partial")
mv "$partial" "$zip"
printf '{"file": "nerf_synthetic.zip", "bytes": %s, "sha256": "%s", "drive_file_id": "%s", "fetched_utc": "%s"}\n' \
  "$bytes" "$sum" "$id" "$(date -u +%FT%TZ)" > "$record"
cat "$record"
