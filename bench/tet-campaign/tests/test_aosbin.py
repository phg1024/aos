"""campaign/aosbin.py, the aos binary's record. Standard library.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_aosbin.py'
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "campaign"))

import aosbin  # noqa: E402


class RecordTest(unittest.TestCase):
    def test_the_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "aos-0123456789ab"
            binary.write_bytes(b"\x7fELF an aos")
            sha = hashlib.sha256(binary.read_bytes()).hexdigest()
            self.assertEqual(aosbin.record(binary), {"path": str(binary), "sha256": sha, "commit": None,
                                                     "go_version": None, "shipped": False})  # no ship-aos.sh file
            meta = Path(tmp) / "aos-0123456789ab.json"
            meta.write_text(json.dumps({"commit": "0123456789ab" + "c" * 28, "sha256": sha, "go_version": "go1.26.3"}))
            r = aosbin.record(binary)
            self.assertEqual((r["commit"][:12], r["go_version"], r["shipped"]), ("0123456789ab", "go1.26.3", True))
            binary.write_bytes(b"\x7fELF another")  # replaced since it was shipped
            self.assertFalse(aosbin.record(binary)["shipped"])
            meta.write_text("not json")
            self.assertIsNone(aosbin.record(binary)["commit"])


if __name__ == "__main__":
    unittest.main()
