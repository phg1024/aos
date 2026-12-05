"""Unpacks the Chapter 14 archives once, after checking every one against the shas home lab reported. Standard library.

    python3 -I unpack.py --raw <S>/data/raw --sums SUMS --data <S>/data

SUMS is in sha256sum's format ("<sha256>  <name>", names relative to --raw). Every file it lists must be
present with that sha256, or nothing is unpacked. The archives are recognized by name:

    300w.zip.NNN (all parts)   the 300-W private set, split byte-wise: joined, then
                               unzipped to DATA/private/            (DATA/private/300W/01_Indoor, 02_Outdoor)
    300W-3D.zip                to DATA/staging/  (DATA/staging/300W-3D/AFW, ...; its Code/ is skipped)
    ibug.zip                   to DATA/staging/ibug/
    the 300-VW archive         to DATA/300VW/    (DATA/300VW/300VW_Dataset_2015_12_14/<id>/, ReadMe.txt)
    extra.zip                  to DATA/300VW-extra/ (the excluded test frames). It is taken from SUMS if
                               listed there, otherwise from inside the 300-VW archive.

The 300-VW archive is the one .zip in SUMS whose name contains "300vw", ignoring case, other than
extra.zip. Exactly one of each archive is required.

prep_300w.py reads DATA/staging and DATA/private. place.py and sizing read DATA/300VW.

It refuses:
- an existing target;
- a member path that is absolute or climbs out with "..";
- a file in SUMS that is missing or has the wrong hash.

macOS debris (__MACOSX/, ._* and .DS_Store) is skipped and counted. node/raw.sha256 holds home lab's
shas for the seven archives, and the unpack job uses it by default.

zipfile checks each member's CRC as it extracts. DATA/UNPACK.json records the verified shas, the member
counts and the top-level names. Exit status: 0 unpacked, 1 a check failed, 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile


class UnpackError(RuntimeError):
    pass


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sums(path: str) -> dict:
    sums = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([0-9a-f]{64})\s+\*?(.+)$", line)
            if not m:
                raise UnpackError(f"{path}:{n}: not '<sha256>  <name>'")
            name = m.group(2)
            if name.startswith("/") or ".." in name.split("/"):
                raise UnpackError(f"{path}:{n}: {name} is not a plain name under --raw")
            sums[name] = m.group(1)
    if not sums:
        raise UnpackError(f"{path} lists nothing")
    return sums


def classify(names) -> dict:
    parts = sorted(n for n in names if re.fullmatch(r"(?i)(.*/)?300w\.zip\.\d{3}", n))
    by = {"private_parts": parts}
    for key, pat in (("w3d", r"(?i)(.*/)?300w-3d\.zip"), ("ibug", r"(?i)(.*/)?ibug\.zip"),
                     ("extra", r"(?i)(.*/)?extra\.zip")):
        hits = [n for n in names if re.fullmatch(pat, n)]
        if len(hits) > 1:
            raise UnpackError(f"more than one {key} archive: {hits}")
        by[key] = hits[0] if hits else None
    vw = [n for n in names if n.lower().endswith(".zip") and "300vw" in n.lower() and n != by["extra"]]
    if len(vw) != 1:
        raise UnpackError(f"expected one 300-VW archive in SUMS, found {vw}")
    by["vw"] = vw[0]
    missing = [k for k in ("w3d", "ibug") if not by[k]] + ([] if parts else ["300w.zip parts"])
    if missing:
        raise UnpackError(f"SUMS lacks {missing}")
    return by


def debris(name: str) -> bool:
    parts = [p for p in name.split("/") if p]
    return any(p == "__MACOSX" or p.startswith("._") or p == ".DS_Store" for p in parts)


def safe_members(z: zipfile.ZipFile, skip=lambda name: False) -> tuple:
    out, skipped = [], 0
    for info in z.infolist():
        name = info.filename
        if name.startswith("/") or "\\" in name or ".." in name.split("/"):
            raise UnpackError(f"{z.filename}: unsafe member {name}")
        if debris(name):
            skipped += 1
        elif not skip(name):
            out.append(info)
    return out, skipped


def extract(path: str, dest: str, skip=lambda name: False) -> dict:
    with zipfile.ZipFile(path) as z:
        members, skipped = safe_members(z, skip)
        for info in members:
            z.extract(info, dest)  # reads the member and checks its CRC
    tops = sorted({m.filename.split("/")[0] for m in members})
    files = sum(1 for m in members if not m.is_dir())
    return {"members": len(members), "files": files, "debris_skipped": skipped, "top": tops}


def unpack(raw: str, sums_path: str, data: str) -> dict:
    sums = read_sums(sums_path)
    bad = []
    for name, digest in sorted(sums.items()):
        p = os.path.join(raw, name)
        if not os.path.isfile(p):
            bad.append(f"{name}: missing")
        elif sha256(p) != digest:
            bad.append(f"{name}: sha256 differs")
    if bad:
        raise UnpackError("; ".join(bad))
    by = classify(sums)
    targets = {k: os.path.join(data, k) for k in ("private", "staging", "300VW", "300VW-extra")}
    exists = [t for t in targets.values() if os.path.exists(t)]
    if exists:
        raise UnpackError(f"already there, never overwritten: {exists}")
    rec = {"sums": sums, "archives": by, "out": {}}
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        joined = os.path.join(tmp, "300w.zip")
        with open(joined, "wb") as out:
            for part in by["private_parts"]:
                with open(os.path.join(raw, part), "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 20)
        rec["out"]["private"] = extract(joined, targets["private"] + ".tmp")
    os.replace(targets["private"] + ".tmp", targets["private"])
    staging_tmp = targets["staging"] + ".tmp"
    rec["out"]["300W-3D"] = extract(os.path.join(raw, by["w3d"]), staging_tmp,
                                    skip=lambda n: "/code/" in ("/" + n.lower()))
    rec["out"]["ibug"] = extract(os.path.join(raw, by["ibug"]), os.path.join(staging_tmp, "ibug"))
    os.replace(staging_tmp, targets["staging"])
    rec["out"]["300VW"] = extract(os.path.join(raw, by["vw"]), targets["300VW"] + ".tmp")
    os.replace(targets["300VW"] + ".tmp", targets["300VW"])
    extra = os.path.join(raw, by["extra"]) if by["extra"] else None
    if extra is None:
        found = [os.path.join(dp, n) for dp, _, ns in os.walk(targets["300VW"]) for n in ns if n.lower() == "extra.zip"]
        if len(found) != 1:
            raise UnpackError(f"extra.zip: not in SUMS, and {len(found)} copies inside the 300-VW archive")
        extra = found[0]
    rec["out"]["300VW-extra"] = extract(extra, targets["300VW-extra"] + ".tmp")
    rec["out"]["300VW-extra"]["from"] = os.path.relpath(extra, data)
    os.replace(targets["300VW-extra"] + ".tmp", targets["300VW-extra"])
    with open(os.path.join(data, "UNPACK.json"), "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--sums", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args(argv)
    try:
        rec = unpack(a.raw, a.sums, a.data)
    except (UnpackError, zipfile.BadZipFile, OSError) as e:
        print(f"unpack: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: v["members"] for k, v in rec["out"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
