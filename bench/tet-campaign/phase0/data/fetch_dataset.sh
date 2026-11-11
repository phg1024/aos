#!/bin/bash
# Downloads nerf_synthetic.zip once, to the DataStore. A download: it runs only after the user approves it.
#
#   fetch_dataset.sh DRIVE_FILE_ID
#
# DRIVE_FILE_ID is the zip's id in the NeRF authors' Google Drive data folder, the one the bmild/nerf
# README links; copy it from the folder, together with the folder's license_CC_BY.txt for Book.
# The zip lands at $AOS_DATASTORE/nerf_synthetic.zip with nerf_synthetic.json beside it (size, sha256,
# source, time). An existing zip is never overwritten: its hash is checked against the record.
# Exit status: 0 the zip is in place and matches its record, 1 a failed or mismatched download, 2 usage.
set -u
id=${1:?usage: fetch_dataset.sh DRIVE_FILE_ID}
: "${AOS_DATASTORE:?AOS_DATASTORE is the DataStore directory}"
[[ $id =~ ^[A-Za-z0-9_-]{20,}$ ]] || { echo "fetch_dataset: that is not a Drive file id: $id" >&2; exit 2; }
zip=$AOS_DATASTORE/nerf_synthetic.zip
record=$AOS_DATASTORE/nerf_synthetic.json
# The plan's size, 1.18 GB, within a margin; anything else is the virus-scan page or a different file.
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
rm -f "$partial"
# Drive's direct endpoint; confirm=t skips the page it shows instead of files too large to scan.
url="https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
curl --fail --location --silent --show-error --retry 3 --output "$partial" "$url" || { rm -f "$partial"; exit 1; }
bytes=$(size_of "$partial")
if (( bytes < min_bytes || bytes > max_bytes )); then
  echo "fetch_dataset: got $bytes bytes, want about 1.18 GB; kept as $partial for a look" >&2
  exit 1
fi
if ! python3 -I -c 'import sys, zipfile; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)' "$partial"; then
  echo "fetch_dataset: $partial is not a zip" >&2
  exit 1
fi
sum=$(hash_of "$partial")
mv "$partial" "$zip"
printf '{"file": "nerf_synthetic.zip", "bytes": %s, "sha256": "%s", "drive_file_id": "%s", "fetched_utc": "%s"}\n' \
  "$bytes" "$sum" "$id" "$(date -u +%FT%TZ)" > "$record"
cat "$record"
