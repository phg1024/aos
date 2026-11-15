"""The model endpoint's identity, checked before and after each round. Standard library only.

    python3 -I identity.py CAMPAIGN_DIR --base-url URL --model ID --key-file FILE

URL is the base AOS takes (AOS_LLM_BASE_URL), to which AOS adds /v1/chat/completions
(internal/inference/vllm.go); one that already ends in /v1 is refused, as AOS would ask
/v1/v1/chat/completions of it. Asks URL/v1/models for the served models and keeps the entry whose id is ID,
without the fields a server fills in per request (created). The first call
writes CAMPAIGN_DIR/identity.json; every later one compares against it. The
key is read from FILE, which must be the user's alone (mode 600), and is sent
only in the Authorization header: it is never printed, logged or put in an
argument. Prints identity=same|recorded|changed|unreachable, with a reason.
Exit status: 0 same or recorded, 1 changed, 3 unreachable or not served, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import urllib.error
import urllib.request
from pathlib import Path

VOLATILE = ("created",)


def models_url(base_url: str) -> str:
    """base_url/v1/models, for the base AOS adds /v1/chat/completions to; a base ending in /v1 is refused."""
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        raise ValueError(f"{base_url} ends in /v1: AOS adds /v1/chat/completions to the base, so give it without /v1")
    return base + "/v1/models"


def served(base_url: str, key: str, timeout: float = 20.0) -> list:
    req = urllib.request.Request(models_url(base_url), headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["data"]


def identity(models: list, model: str):
    for entry in models:
        if entry.get("id") == model:
            return {k: v for k, v in sorted(entry.items()) if k not in VOLATILE}
    return None


def read_key(path: Path) -> str:
    info = os.stat(path)
    if stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
        raise PermissionError(f"{path} must be this user's, mode 600")
    key = path.read_text().strip()
    if not key:
        raise ValueError(f"{path} is empty")
    return key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("campaign")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-file", required=True)
    args = ap.parse_args(argv)
    try:
        key = read_key(Path(args.key_file))
    except (OSError, ValueError) as e:
        print(f"identity=unreachable reason=key file: {e}")
        return 3
    try:
        found = identity(served(args.base_url, key), args.model)
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
        # str(e) of urllib's errors holds the reason, never the request's headers.
        print(f"identity=unreachable reason={type(e).__name__}: {e}")
        return 3
    if found is None:
        print(f"identity=unreachable reason={args.model} is not served")
        return 3
    record = Path(args.campaign) / "identity.json"
    if not record.exists():
        with open(record, "x") as f:
            f.write(json.dumps(found, indent=2, sort_keys=True) + "\n")
        print("identity=recorded")
        return 0
    if json.loads(record.read_text()) != found:
        print(f"identity=changed reason=now {json.dumps(found, sort_keys=True)}")
        return 1
    print("identity=same")
    return 0


if __name__ == "__main__":
    sys.exit(main())
