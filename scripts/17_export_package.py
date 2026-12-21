"""Reproducibility package (manuscript, "Supplementary Materials").

Builds the folder results/package/halofs_reproducibility_package/ and a zip archive of it:
  README_repro.md, RULES.md (from docs/), MANIFEST.json (SHA-256 of the files, software versions, sources),
  code/ (src, tests, the files in SCRIPTS, CONFIGS and DOCS, pyproject.toml, requirements.txt,
  requirements-lock.txt, run_revision5.sh), data/ (species_table.csv, label_checks.xlsx; left out with --public),
  results/ (tables, figures, logs, Supplementary_Material.docx). With --public the species names are also left out
  of the fold-level files exp_*_predictions.csv (column species) and exp_*_splits.json (key test_species), because
  comparing the classes of the threshold and cap variants species by species would narrow some eHALOPH values;
  every other field is copied unchanged.
Absolute paths in the logs are replaced by "."; the package contains no author names (so it is also
suitable for blind review).
The raw TRY and eHALOPH files are not included (terms of use of the sources); their checksums are in MANIFEST.

Run:  python scripts/17_export_package.py [--date 2026-12-05] [--public]
"""
import argparse
import datetime
import hashlib
import json
import platform
import shutil
import sys
import zipfile
from importlib import metadata

from _common import ROOT, load_config

VARIANTS = ["main", "mM_only", "ssd_combined", "cap2000", "thr_lo", "thr_hi", "no_pct", "no_syn",
            "tau0.2", "tau0.3", "tau0.4", "tau0.5", "tau0.6", "tau0.7"]
SUFFIXES = ["folds.csv", "selections.csv", "kstar.csv", "meta.json", "details.jsonl", "predictions.csv", "splits.json"]
OTHER_TABLES = ["ablation_fixed.csv", "ablation_fixed.json", "synthetic_correlated_k2.csv", "synthetic_correlated_k2.json",
                "synthetic_regimes.csv", "synthetic_regimes_summary.csv", "synthetic_regimes.json",
                "stability_ties_main.json", "label_checks.json", "full_fit.json", "runtime.json", "paper_tables.xlsx"]
FIGURES = ["fig1_BA_vs_k.png", "fig2_regret_stability.png"]
# Scripts behind the published numbers; the other scripts of the project are earlier versions.
SCRIPTS = ["_common.py", "06_experiments.py", "07_paper_tables.py", "09_synthetic_correlated.py", "10_runtime.py",
           "11_full_fit.py", "13_ablation_fixed.py", "14_label_checks.py", "15_synthetic_regimes.py",
           "16_stability_ties.py", "17_export_package.py", "18_supplementary.py", "run_toy_example.py"]
CONFIGS = ["default.yaml", "synthetic_regimes.yaml"]
# Sources of the two package guides; kept in code/docs/ so that this script also runs inside the package.
DOCS = ["README_repro.md", "RULES.md"]
# The two files with the species-level eHALOPH values of all matched species, left out by --public
# (eHALOPH has no open licence).
EHALOPH_VALUE_FILES = ["species_table.csv", "label_checks.xlsx"]
# Fold-level files that name the test species, and the field with the names; --public leaves the field out.
SPECIES_FIELDS = {"_predictions.csv": "species", "_splits.json": "test_species"}
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "PyYAML", "openpyxl", "matplotlib", "pytest",
            "python-docx"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_without_species(src, dst):
    """Copy a fold-level file without the species names; every other field keeps its exact text."""
    text = src.read_text(encoding="utf-8")
    if src.name.endswith("_predictions.csv"):
        assert '"' not in text, f"{src.name}: quoted fields are not handled"
        lines = text.split("\n")
        assert lines[-1] == "", f"{src.name}: no newline at the end"
        rows = [line.split(",") for line in lines[:-1]]
        i = rows[0].index(SPECIES_FIELDS["_predictions.csv"])
        assert all(len(r) == len(rows[0]) for r in rows), src.name
        dst.write_text("".join(",".join(r[:i] + r[i + 1:]) + "\n" for r in rows), encoding="utf-8")
    else:
        splits = json.loads(text)
        assert json.dumps(splits) == text, f"{src.name}: not in the format written by 06_experiments.py"
        for s in splits:
            del s[SPECIES_FIELDS["_splits.json"]]
        dst.write_text(json.dumps(splits), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    ap.add_argument("--public", action="store_true",
                    help="leave out the two files with the species-level eHALOPH values of all matched species (" + ", ".join(EHALOPH_VALUE_FILES) + ") "
                         "and the species names of the fold-level predictions and splits")
    args = ap.parse_args()
    cfg = load_config("configs/default.yaml")
    out = ROOT / "results/package"
    pkg = out / "halofs_reproducibility_package"
    if pkg.exists():
        shutil.rmtree(pkg)       # only the folder that this script creates is overwritten
    (pkg / "code").mkdir(parents=True)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for d in ["src", "tests"]:
        shutil.copytree(ROOT / d, pkg / "code" / d, ignore=ign)
    for d, names in [("scripts", SCRIPTS), ("configs", CONFIGS), ("docs", DOCS)]:
        (pkg / "code" / d).mkdir()
        for f in names:
            shutil.copy2(ROOT / d / f, pkg / "code" / d / f)
    for f in ["pyproject.toml", "requirements.txt", "requirements-lock.txt", "run_revision5.sh"]:   # README_repro.md: package guide
        shutil.copy2(ROOT / f, pkg / "code" / f)
    (pkg / "code/data/raw").mkdir(parents=True)
    shutil.copy2(ROOT / "data/raw/README.md", pkg / "code/data/raw/README.md")
    for f in ["README_repro.md", "RULES.md"]:
        shutil.copy2(ROOT / "docs" / f, pkg / f)
    (pkg / "data").mkdir()
    T = ROOT / "results/tables"
    for f in EHALOPH_VALUE_FILES:
        if not args.public:
            shutil.copy2(T / f, pkg / "data" / f)
    (pkg / "results/tables").mkdir(parents=True)
    missing = []
    names = [f"exp_{v}_{s}" for v in VARIANTS for s in SUFFIXES] + OTHER_TABLES
    for f in names:
        if (T / f).exists():
            if args.public and f.endswith(tuple(SPECIES_FIELDS)):
                copy_without_species(T / f, pkg / "results/tables" / f)
            else:
                shutil.copy2(T / f, pkg / "results/tables" / f)
        elif not f.endswith(("predictions.csv", "details.jsonl", "splits.json")) or f.startswith("exp_main"):
            missing.append(f)
    (pkg / "results/figures").mkdir(parents=True)
    for f in FIGURES:
        shutil.copy2(ROOT / "results/figures" / f, pkg / "results/figures" / f)
    (pkg / "results/logs").mkdir(parents=True)
    for f in sorted((ROOT / "results/logs").glob("rev5_*.log")):   # absolute paths are replaced by "."
        txt = f.read_text(encoding="utf-8", errors="replace").replace(str(ROOT), ".")
        (pkg / "results/logs" / f.name).write_text(txt, encoding="utf-8")
    sup = ROOT / "results/supplementary/Supplementary_Material.docx"
    if sup.exists():
        (pkg / "results/supplementary").mkdir(parents=True)
        shutil.copy2(sup, pkg / "results/supplementary" / sup.name)
    else:
        missing.append("results/supplementary/Supplementary_Material.docx")
    d = cfg["data"]
    raw = []
    for key, src in [("try_file", "TRY File Archive No. 81 (Diaz et al., 2022), version 1.0 (12 April 2022), "
                                  "doi:10.17871/TRY.81; downloaded 2026-12-04"),
                     ("ehaloph_file", "eHALOPH (https://ehaloph.uc.pt) full export of 2026-12-04; tab-separated")]:
        p = ROOT / d[key]
        raw.append({"file": p.name, "source": src, "bytes": p.stat().st_size, "sha256": sha256(p)})
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    files = [{"path": str(p.relative_to(pkg)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(pkg.rglob("*")) if p.is_file()]
    manifest = {"package": "halofs reproducibility package", "created": args.date, "public": args.public,
                "left_out_with_public": {"files": [f"data/{f}" for f in EHALOPH_VALUE_FILES],
                                         "fields": {f"results/tables/exp_*{s}": k for s, k in SPECIES_FIELDS.items()}},
                "python": sys.version.split()[0], "platform": platform.platform(), "packages": versions,
                "raw_inputs": raw, "config": "code/configs/default.yaml",
                "seeds": {"global": cfg["seed"], "outer_split": "seed + rep (42, 43, 44)",
                          "fold": "seed + 100*rep + fold", "pi_bootstrap": "fold seed", "scenarios": "fold seed + 1",
                          "heldout_scenarios": "fold seed + 7", "random_subsets_outer": "default_rng(fold seed)",
                          "random_subsets_inner": "default_rng(fold seed + 12345)",
                          "inner_split": "fold seed", "random_forest": "fold seed",
                          "tie_breaking_draws": 2026,
                          "synthetic_correlated": "replicate r: data 1000 + r; split, pi bootstrap and "
                                                  "classifier r; scenarios r + 1; held-out scenarios r + 5",
                          "runtime": "default_rng(0)",
                          "synthetic_regimes": "SeedSequence([2026, regime, rep]).spawn(4): loadings, training sample, "
                                               "population, selector"},
                "missing_expected_files": missing, "files": files}
    (pkg / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    zp = out / f"halofs_reproducibility_package_{args.date}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out))
    print(f"{len(files)} files, missing: {missing}")
    print("->", zp, round(zp.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
