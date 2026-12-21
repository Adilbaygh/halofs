"""Verify the two private input snapshots against the reference MANIFEST.json."""
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs(root=ROOT, *, allow_absent=False):
    """Require both exact snapshots, or neither when only packaging public results."""
    config = yaml.safe_load((root / "configs/default.yaml").read_text(encoding="utf-8"))["data"]
    paths = [root / config[k] for k in ("try_file", "ehaloph_file")]
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    records = manifest["raw_inputs"]
    expected = {r["file"]: r for r in records}
    if len(records) != 2 or len(expected) != 2 or set(expected) != {p.name for p in paths}:
        raise ValueError("raw_inputs must name the two configured inputs exactly once")
    for rec in records:
        if (not re.fullmatch("[0-9a-f]{64}", rec["sha256"]) or type(rec["bytes"]) is not int
                or rec["bytes"] <= 0 or not rec["source"]):
            raise ValueError(f"Invalid input metadata for {rec['file']}")
    if allow_absent and not any(p.exists() for p in paths):
        return False
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} missing. See docs/README_repro.md, Source data.")
        rec = expected[path.name]
        if path.stat().st_size != rec["bytes"] or sha256(path) != rec["sha256"]:
            raise ValueError(f"{path.name} differs from MANIFEST.json (size or SHA-256 mismatch)")
    return True


if __name__ == "__main__":
    try:
        verify_inputs()
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"Input verification failed: {exc}")
    print("Both raw inputs match the reference sizes and SHA-256 checksums.")
