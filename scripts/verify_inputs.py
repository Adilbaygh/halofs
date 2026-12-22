"""Verify the two private input snapshots against the reference MANIFEST.json.

    python scripts/verify_inputs.py                       # the published snapshots only
    python scripts/verify_inputs.py --allow-other-inputs  # other versions too, described

Without the option, both files named in configs/default.yaml must have the names, sizes and SHA-256
checksums given in MANIFEST.json (raw_inputs). With it, other versions of the two files are accepted, for
example a newer eHALOPH export under the name given in configs/default.yaml: the check gives the size and
SHA-256 of each file and says whether the code reads the same data as in the published run.
Each record of raw_inputs names its setting (try_file or ehaloph_file), and each file is compared only with
the published snapshot of its own setting; the two settings must name two different files.
"""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("try_file", "ehaloph_file")


def _digest(stream):
    """(bytes, SHA-256) of a binary stream."""
    h, size = hashlib.sha256(), 0
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
        size += len(block)
    return size, h.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return _digest(stream)[1]


def table_digest(path, member):
    """(bytes, SHA-256) of the TRY table that the code reads: `member` of a zip archive, or the file itself."""
    if path.suffix != ".zip":
        with path.open("rb") as stream:
            return _digest(stream)
    try:
        with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
            return _digest(stream)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{path.name}: cannot read {member} in it ({exc})") from exc


def _valid(rec):
    return (isinstance(rec, dict) and isinstance(rec.get("sha256"), str)
            and re.fullmatch("[0-9a-f]{64}", rec["sha256"]) is not None
            and type(rec.get("bytes")) is int and rec["bytes"] > 0)


def _describe(key, path, rec):
    """How one source file compares with the published snapshot of its own setting (rec, from raw_inputs)."""
    size, digest = path.stat().st_size, sha256(path)
    same = rec["file"] if (rec["bytes"], rec["sha256"]) == (size, digest) else None
    note = {"setting": key, "file": path.name, "bytes": size, "sha256": digest, "published_file": same}
    table = rec.get("table")
    if table is not None and same is None:
        note["published_table"] = table_digest(path, table["name"]) == (table["bytes"], table["sha256"])
    if same:
        text = f"the published {same}"
    elif note.get("published_table"):
        text = f"another file, but {table['name']} in it is the published table"
    else:
        text = "not the published version"
    print(f"{path.name} ({key}): {size:,} bytes, SHA-256 {digest}: {text}")
    return note, bool(same or note.get("published_table"))


def verify_inputs(root=ROOT, *, allow_absent=False, allow_other=False, report=None):
    """Require both exact snapshots, or neither when only packaging public results.

    allow_other: accept other versions of the two files as well (both must exist). Each file is described on
    the screen and, as a dict, in the list `report` if one is given; the result is True only if the code reads
    the same data as in the published run (for TRY, the same table, also inside another archive).
    """
    config = yaml.safe_load((root / "configs/default.yaml").read_text(encoding="utf-8"))["data"]
    paths = [root / config[k] for k in KEYS]
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError("try_file and ehaloph_file must name two different files")
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    records = manifest["raw_inputs"]
    expected = {r.get("setting"): r for r in records if isinstance(r, dict)}
    if len(records) != 2 or set(expected) != set(KEYS) or len({r["file"] for r in records}) != 2:
        raise ValueError("raw_inputs must give the two published files, one for each setting (try_file, ehaloph_file)")
    if not allow_other and any(path.name != expected[key]["file"] for key, path in zip(KEYS, paths)):
        raise ValueError("raw_inputs must name the two configured inputs exactly once, each under its own setting")
    for rec in records:
        table = rec.get("table")
        if not _valid(rec) or not rec["source"] or table is not None and not (_valid(table) and table.get("name")):
            raise ValueError(f"Invalid input metadata for {rec['file']}")
    if allow_absent and not any(p.exists() for p in paths):
        return False
    if allow_other:
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{', '.join(missing)} missing. See README.md, Source data for a full rerun.")
        notes = [_describe(key, path, expected[key]) for key, path in zip(KEYS, paths)]
        if report is not None:
            report.extend(note for note, _ in notes)
        same = all(ok for _, ok in notes)
        print("The code reads the same source data as in the published run." if same else
              "Other source data: the results can differ from the published ones (docs/README_repro.md).")
        return same
    for key, path in zip(KEYS, paths):
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} missing. See README.md, Source data for a full rerun.")
        rec = expected[key]
        if path.stat().st_size != rec["bytes"] or sha256(path) != rec["sha256"]:
            raise ValueError(f"{path.name} differs from MANIFEST.json (size or SHA-256 mismatch)")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the two source-data files against MANIFEST.json.")
    parser.add_argument("--allow-other-inputs", action="store_true",
                        help="accept other versions of the two files and say how they differ")
    args = parser.parse_args()
    try:
        verify_inputs(allow_other=args.allow_other_inputs)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"Input verification failed: {exc}")
    if not args.allow_other_inputs:
        print("Both raw inputs match the reference sizes and SHA-256 checksums.")
