"""Checks on invented records only. No TRY or eHALOPH input required."""
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import verify_inputs as inputs  # noqa: E402

spec = importlib.util.spec_from_file_location("package_export", SCRIPTS / "17_export_package.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)

PRED = "rep,fold,k,method,clf,row,y_true,y_pred\n0,1,2,minimax,rf,3,0,1\n"
SPLIT = {"rep": 0, "fold": 1, "seed": 43, "test_rows": [3], "inner_test_rows": [[0], [1], [2]]}


def test_prediction_export_is_idempotent(tmp_path):
    src = tmp_path / "exp_main_predictions.csv"
    src.write_text(PRED.replace("row,y_true", "row,species,y_true").replace(",3,0,1", ',3,"Foo, bar",0,1'))
    dst = tmp_path / "exp_new_predictions.csv"
    export.copy_without_species(src, dst)
    assert dst.read_text() == PRED
    export.copy_without_species(dst, src)
    assert src.read_text() == PRED


def test_split_export_is_idempotent(tmp_path):
    src = tmp_path / "exp_main_splits.json"
    src.write_text(json.dumps([{**SPLIT, "test_species": ["Foo bar"]}]))
    dst = tmp_path / "exp_new_splits.json"
    export.copy_without_species(src, dst)
    assert json.loads(dst.read_text()) == [SPLIT]
    export.copy_without_species(dst, src)
    assert src.read_bytes() == dst.read_bytes()


@pytest.mark.parametrize("suffix,text", [
    ("predictions.csv", PRED.replace("row,", "row,other,")),
    ("predictions.csv", PRED.replace("minimax", "Foo bar")),
    ("predictions.csv", PRED.replace(",3,0,1", ",3,0,1,2")),
    ("splits.json", json.dumps([{**SPLIT, "other": 99}])),
    ("splits.json", json.dumps([{**SPLIT, "inner_test_rows": [["Foo bar"]]}])),
])
def test_reject_unexpected_fields_and_values(tmp_path, suffix, text):
    src = tmp_path / ("exp_main_" + suffix)
    src.write_text(text)
    with pytest.raises(ValueError):
        export.copy_without_species(src, tmp_path / "out")


def test_verify_reference_inputs(tmp_path):
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "default.yaml").write_text("data: {try_file: a, ehaloph_file: b}\n")
    records = [{"setting": key, "file": f, "source": "fixture", "bytes": 1,
                "sha256": hashlib.sha256(f.encode()).hexdigest()} for key, f in zip(inputs.KEYS, ("a", "b"))]
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"raw_inputs": records}))
    assert inputs.verify_inputs(tmp_path, allow_absent=True) is False
    with pytest.raises(FileNotFoundError):
        inputs.verify_inputs(tmp_path)
    (tmp_path / "a").write_text("a")
    with pytest.raises(FileNotFoundError):
        inputs.verify_inputs(tmp_path, allow_absent=True)
    (tmp_path / "b").write_text("b")
    assert inputs.verify_inputs(tmp_path) is True
    (tmp_path / "a").write_text("x")  # same byte length but a different SHA-256
    with pytest.raises(ValueError, match="mismatch"):
        inputs.verify_inputs(tmp_path, allow_absent=True)


def _zip(path, member, data, year=2026):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo(member, (year, 12, 4, 0, 0, 0)), data)


def test_verify_other_inputs(tmp_path, capsys):
    """Other versions of the source files: described, accepted only with allow_other."""
    member, table = "Dataset/Species_mean_traits.xlsx", b"table"
    _zip(tmp_path / "a.zip", member, table)
    (tmp_path / "b").write_bytes(b"b")

    def record(name, **extra):
        data = (tmp_path / name).read_bytes()
        return {"file": name, "source": "fixture", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                **extra}

    digest = {"name": member, "bytes": len(table), "sha256": hashlib.sha256(table).hexdigest()}
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"raw_inputs": [
        record("a.zip", setting="try_file", table=digest), record("b", setting="ehaloph_file")]}))
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "default.yaml").write_text("data: {try_file: new.zip, ehaloph_file: b}\n")
    with pytest.raises(ValueError, match="configured inputs"):
        inputs.verify_inputs(tmp_path)  # without allow_other, only the published names
    (tmp_path / "b").unlink()
    assert inputs.verify_inputs(tmp_path, allow_absent=True, allow_other=True) is False
    (tmp_path / "b").write_bytes(b"b")
    with pytest.raises(FileNotFoundError, match="new.zip"):
        inputs.verify_inputs(tmp_path, allow_absent=True, allow_other=True)
    (tmp_path / "new.zip").write_bytes((tmp_path / "a.zip").read_bytes())  # the published archive, renamed
    report = []
    assert inputs.verify_inputs(tmp_path, allow_other=True, report=report) is True
    assert [r["published_file"] for r in report] == ["a.zip", "b"] and "published_table" not in report[0]
    _zip(tmp_path / "new.zip", member, table, year=2027)  # the same table in an archive packed anew
    report = []
    assert inputs.verify_inputs(tmp_path, allow_other=True, report=report) is True
    assert report[0]["published_file"] is None and report[0]["published_table"] is True
    assert "is the published table" in capsys.readouterr().out
    (tmp_path / "b").write_bytes(b"c")  # a newer export under the same name
    report = []
    assert inputs.verify_inputs(tmp_path, allow_other=True, report=report) is False
    assert report[1] == {"setting": "ehaloph_file", "file": "b", "bytes": 1,
                         "sha256": hashlib.sha256(b"c").hexdigest(), "published_file": None}
    assert "b (ehaloph_file): 1 bytes" in capsys.readouterr().out
    _zip(tmp_path / "new.zip", member, b"other table")
    report = []
    assert inputs.verify_inputs(tmp_path, allow_other=True, report=report) is False
    assert report[0]["published_table"] is False
    _zip(tmp_path / "new.zip", "Dataset/other.xlsx", table)
    with pytest.raises(ValueError, match="cannot read"):
        inputs.verify_inputs(tmp_path, allow_other=True)
    (cfg / "default.yaml").write_text("data: {try_file: t.xlsx, ehaloph_file: b}\n")
    (tmp_path / "t.xlsx").write_bytes(table)  # the table itself instead of the archive
    report = []
    inputs.verify_inputs(tmp_path, allow_other=True, report=report)
    assert report[0]["published_table"] is True


def _two_inputs(tmp_path, records=None):
    """Published fixture files a.zip (TRY) and b (eHALOPH) and their raw_inputs records."""
    _zip(tmp_path / "a.zip", "Dataset/Species_mean_traits.xlsx", b"table")
    (tmp_path / "b").write_bytes(b"b")
    if records is None:
        records = []
        for key, name in zip(inputs.KEYS, ("a.zip", "b")):
            data = (tmp_path / name).read_bytes()
            records.append({"setting": key, "file": name, "source": "fixture", "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest()})
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"raw_inputs": records}))
    (tmp_path / "configs").mkdir()
    return records


def test_each_input_is_compared_with_its_own_setting(tmp_path):
    """A copy of the published eHALOPH export given as the TRY file is not the published TRY snapshot."""
    _two_inputs(tmp_path)
    (tmp_path / "copy_of_b").write_bytes(b"b")
    (tmp_path / "configs/default.yaml").write_text("data: {try_file: copy_of_b, ehaloph_file: b}\n")
    report = []
    assert inputs.verify_inputs(tmp_path, allow_other=True, report=report) is False
    assert [r["published_file"] for r in report] == [None, "b"]
    (tmp_path / "configs/default.yaml").write_text("data: {try_file: b, ehaloph_file: a.zip}\n")  # swapped
    with pytest.raises(ValueError, match="own setting"):
        inputs.verify_inputs(tmp_path)
    report = []
    assert inputs.verify_inputs(tmp_path, allow_other=True, report=report) is False
    assert [r["published_file"] for r in report] == [None, None]


@pytest.mark.parametrize("other", [False, True])
def test_one_file_for_both_settings_is_rejected(tmp_path, other):
    _two_inputs(tmp_path)
    (tmp_path / "configs/default.yaml").write_text("data: {try_file: b, ehaloph_file: ./b}\n")
    with pytest.raises(ValueError, match="two different files"):
        inputs.verify_inputs(tmp_path, allow_other=other)


@pytest.mark.parametrize("settings", [(None, None), ("try_file", "try_file"), ("try_file", "other")])
def test_raw_inputs_need_one_record_per_setting(tmp_path, settings):
    records = _two_inputs(tmp_path)
    for rec, key in zip(records, settings):
        rec.pop("setting")
        if key:
            rec["setting"] = key
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"raw_inputs": records}))
    (tmp_path / "configs/default.yaml").write_text("data: {try_file: a.zip, ehaloph_file: b}\n")
    with pytest.raises(ValueError, match="one for each setting"):
        inputs.verify_inputs(tmp_path, allow_absent=True)


def _project_copy(tmp_path, monkeypatch, *options, extra=()):
    """A project root for export.main(): the published configuration and scripts, fixture files and the extra files
    named, and a MANIFEST.json with the published keys whose file list describes these files."""
    root = SCRIPTS.parent
    monkeypatch.setattr(export, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["17_export_package.py", "--public", *options])
    for rel in ("configs/default.yaml", "MANIFEST.json", "scripts/07_paper_tables.py",
                "scripts/18_supplementary.py", "scripts/verify_inputs.py", "scripts/17_export_package.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((root / rel).read_bytes())
    for name in ["README.md", "LICENSE", "CITATION.cff", ".gitignore", ".gitattributes",
                 "pyproject.toml", "requirements.txt", "requirements-lock.txt", "run_revision5.sh", "run_r24.sh",
                 "data/raw/README.md", "results/supplementary/Supplementary_Material.docx",
                 *["scripts/" + f for f in export.SCRIPTS], *["configs/" + f for f in export.CONFIGS],
                 *["docs/" + f for f in export.DOCS], *["results/figures/" + f for f in export.FIGURES],
                 *["results/tables/" + f for f in export.OTHER_TABLES + export.EHALOPH_VALUE_FILES]]:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_text("fixture")
    for variant in export.VARIANTS:
        for suffix in export.SUFFIXES:
            row = {"predictions.csv": PRED, "splits.json": json.dumps([SPLIT])}.get(suffix, "fixture")
            (tmp_path / "results/tables" / f"exp_{variant}_{suffix}").write_text(row)
    for rel in extra:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("fixture\n")
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["files"] = [{"path": p.relative_to(tmp_path).as_posix(), "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(tmp_path.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"]
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    return root


def _other_raw_inputs(tmp_path):
    """Other versions of both source files, under the names that configs/default.yaml gives."""
    config = yaml.safe_load((tmp_path / "configs/default.yaml").read_text(encoding="utf-8"))["data"]
    raw = [tmp_path / config[key] for key in inputs.KEYS]
    raw[0].parent.mkdir(parents=True, exist_ok=True)
    _zip(raw[0], "Dataset/Species_mean_traits.xlsx", b"fixture")
    raw[1].write_text("fixture")
    return raw


@pytest.mark.parametrize("other", [False, True])
def test_package_root_and_manifest(tmp_path, monkeypatch, other):
    root = _project_copy(tmp_path, monkeypatch, *["--allow-other-inputs"] * other)
    if other:  # other versions of both source files
        raw = _other_raw_inputs(tmp_path)
    export.main()
    [archive] = (tmp_path / "results/package").glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        base = "halofs_reproducibility_package/"
        man = json.loads(z.read(base + "MANIFEST.json"))
        assert man["public"] and not man["export"]["raw_inputs_verified"]
        used = man["export"].get("raw_inputs_used")
        if other:
            assert [u["file"] for u in used] == [p.name for p in raw]
            assert not any(u["published_file"] or u.get("published_table") for u in used)
        else:
            assert used is None
        assert man["raw_inputs"] == json.loads((root / "MANIFEST.json").read_text())["raw_inputs"]
        names = {rec["path"] for rec in man["files"]}
        assert {"LICENSE", "CITATION.cff", "scripts/07_paper_tables.py", "scripts/18_supplementary.py",
                "scripts/verify_inputs.py", "configs/default.yaml", "results/tables/paper_tables.xlsx",
                "run_r24.sh", "scripts/23_synthetic_paired_ci.py", "results/tables/r24_box_coverage.csv"} <= names
        assert not set(man["left_out_with_public"]["files"]) & names
        assert not {n for n in names if n.startswith("data/raw/")} - {"data/raw/README.md"}
        for rec in man["files"]:
            assert hashlib.sha256(z.read(base + rec["path"])).hexdigest() == rec["sha256"]


def test_public_package_takes_only_listed_code_and_logs(tmp_path, monkeypatch, capsys):
    """--public exports a .py file of src/ or tests/, a file of results/r24/ and a rev5_*.log or r24_*.log file
    only if MANIFEST.json lists it, and prints the names of the others."""
    kept = ["src/halofs/__init__.py", "tests/conftest.py", "results/logs/rev5_main.log",
            "results/r24/listed_result.csv", "results/logs/r24_listed.log"]
    local = ["src/halofs/local_check.py", "tests/test_local.py", "results/logs/rev5_local.log",
             "results/r24/local_cache.csv", "results/logs/r24_local.log"]
    _project_copy(tmp_path, monkeypatch, extra=kept)
    listed = {f["path"] for f in json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))["files"]}
    assert set(kept) <= listed and not set(local) & listed
    for rel in local:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("fixture\n")
    export.main()
    [archive] = (tmp_path / "results/package").glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        names = {rec["path"] for rec in json.loads(z.read("halofs_reproducibility_package/MANIFEST.json"))["files"]}
    assert set(kept) <= names and not set(local) & names
    printed = capsys.readouterr().out
    assert "Left out, not listed in MANIFEST.json" in printed and all(rel in printed for rel in local)


def test_every_file_of_the_archive_reaches_the_public_package(tmp_path, monkeypatch):
    """Every file that MANIFEST.json lists reaches the public package. The first build of version 1.1.0 left out the
    three tables added on 24 December, which OTHER_TABLES did not name, so that 18_supplementary.py and two tests
    stopped in that package, although its own manifest listed no missing file."""
    root = _project_copy(tmp_path, monkeypatch)
    listed = [rec["path"] for rec in json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))["files"]]
    for rel in listed:
        if not (tmp_path / rel).exists():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text("fixture\n")
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["files"] = [{"path": p.relative_to(tmp_path).as_posix(), "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in sorted(tmp_path.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"]
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    export.main()
    [archive] = (tmp_path / "results/package").glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        names = {rec["path"] for rec in json.loads(z.read("halofs_reproducibility_package/MANIFEST.json"))["files"]}
    assert sorted(set(listed) - names) == []


def _previous_export(tmp_path):
    """A file of an earlier export, which a refused export must leave as it was."""
    old = tmp_path / "results/package/halofs_reproducibility_package/MANIFEST.json"
    old.parent.mkdir(parents=True)
    old.write_text("previous export")
    return old


@pytest.mark.parametrize("change", ["missing module", "other size", "same size, other bytes"])
def test_export_stops_when_a_listed_file_is_missing_or_changed(tmp_path, monkeypatch, capsys, change):
    """A module listed in MANIFEST.json that is missing, or a result file changed after the archive, stops the export
    with exit code 2 before the previous export is replaced (without the check the module was left out silently and
    the changed file was packaged with a new checksum, so that the package agreed with its own manifest)."""
    module, result = "src/halofs/__init__.py", "results/tables/exp_main_folds.csv"
    _project_copy(tmp_path, monkeypatch, extra=[module])
    old = _previous_export(tmp_path)
    if change == "missing module":
        (tmp_path / module).unlink()
    else:
        (tmp_path / result).write_text("fixture, changed" if change == "other size" else "fixturE")
    with pytest.raises(SystemExit) as stopped:
        export.main()
    assert stopped.value.code == 2
    expected = f"{module} missing" if change == "missing module" else f"{result} differs"
    assert expected in capsys.readouterr().err
    assert old.read_text() == "previous export"
    assert not list((tmp_path / "results/package").glob("*.zip"))


def test_rerun_export_needs_the_listed_files_but_not_their_checksums(tmp_path, monkeypatch, capsys):
    """--from-rerun (a new computation) packages a changed result with its new checksum, but a listed module that is
    missing still stops the export."""
    module, result = "src/halofs/__init__.py", "results/tables/exp_main_folds.csv"
    _project_copy(tmp_path, monkeypatch, "--from-rerun", "--allow-other-inputs", extra=[module])
    _other_raw_inputs(tmp_path)
    (tmp_path / result).write_text("rerun")
    export.main()
    [archive] = (tmp_path / "results/package").glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        man = json.loads(z.read("halofs_reproducibility_package/MANIFEST.json"))
    assert man["export"]["from_full_rerun"]
    assert {"path": result, "bytes": 5, "sha256": hashlib.sha256(b"rerun").hexdigest()} in man["files"]
    (tmp_path / module).unlink()
    with pytest.raises(SystemExit) as stopped:
        export.main()
    assert stopped.value.code == 2 and f"{module} missing" in capsys.readouterr().err
    assert archive.exists()


def test_manifest_check(tmp_path):
    """verify_public_results.py --check-manifest: size and SHA-256 of every listed file."""
    audit = importlib.import_module("verify_public_results")
    (tmp_path / "results").mkdir()
    data = b"a,b\n1,2\n"
    (tmp_path / "results/x.csv").write_bytes(data)
    rec = {"path": "results/x.csv", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"files": [rec]}))
    assert audit.check_manifest(tmp_path) == 1
    (tmp_path / "results/x.csv").write_bytes(data.replace(b"\n", b"\r\n"))     # CRLF line ends
    with pytest.raises(SystemExit, match="results/x.csv differs"):
        audit.check_manifest(tmp_path)
    (tmp_path / "results/x.csv").unlink()
    with pytest.raises(SystemExit, match="results/x.csv missing"):
        audit.check_manifest(tmp_path)
