"""Checks on invented records only. No TRY or eHALOPH input required."""
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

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
    records = [{"file": f, "source": "fixture", "bytes": 1, "sha256": hashlib.sha256(f.encode()).hexdigest()}
               for f in ("a", "b")]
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


def test_package_root_and_manifest(tmp_path, monkeypatch):
    root = SCRIPTS.parent
    monkeypatch.setattr(export, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["17_export_package.py", "--public"])
    for rel in ("configs/default.yaml", "MANIFEST.json", "scripts/07_paper_tables.py",
                "scripts/18_supplementary.py", "scripts/verify_inputs.py", "scripts/17_export_package.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((root / rel).read_bytes())
    for name in ["README.md", "LICENSE", "CITATION.cff", ".gitignore", ".gitattributes",
                 "pyproject.toml", "requirements.txt", "requirements-lock.txt", "run_revision5.sh",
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
    export.main()
    [archive] = (tmp_path / "results/package").glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        base = "halofs_reproducibility_package/"
        man = json.loads(z.read(base + "MANIFEST.json"))
        assert man["public"] and not man["export"]["raw_inputs_verified"]
        assert man["raw_inputs"] == json.loads((root / "MANIFEST.json").read_text())["raw_inputs"]
        names = {rec["path"] for rec in man["files"]}
        assert {"LICENSE", "CITATION.cff", "scripts/07_paper_tables.py", "scripts/18_supplementary.py",
                "scripts/verify_inputs.py", "configs/default.yaml", "results/tables/paper_tables.xlsx"} <= names
        assert not set(man["left_out_with_public"]["files"]) & names
        for rec in man["files"]:
            assert hashlib.sha256(z.read(base + rec["path"])).hexdigest() == rec["sha256"]
