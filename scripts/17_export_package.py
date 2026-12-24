"""Build a top-level, rerunnable package with its own checksum manifest.

Default and --public remove species-level tables and names in prediction/split files, and take the .py files of
src/ and tests/, the files of results/r24/ and the rev5_*.log and r24_*.log files only if the reference MANIFEST.json
lists them, so that a local file that is not part of the archive is not exported (the names left out are printed).
--private is explicit and requires the two raw inputs and private tables.
--from-rerun is used by run_revision5.sh for a new computation.
--allow-other-inputs accepts source files other than the published snapshots (scripts/verify_inputs.py) and
records them in the export section (raw_inputs_used); run_revision5.sh passes it when OTHER_INPUTS=1.
Before the old export is replaced, every file listed in MANIFEST.json must exist and, without --from-rerun, have the
size and SHA-256 checksum recorded there; otherwise the script stops with exit code 2 and leaves results/package as it
was, so that a missing module or a changed result cannot enter a package whose own manifest would then agree with it.
The public licence and citation identify the authors. This is not a blind-review archive.
"""
import argparse
import csv
import datetime
import json
import platform
import shutil
import sys
import zipfile
from importlib import metadata
from pathlib import Path

from verify_inputs import ROOT, sha256, verify_inputs

VARIANTS = ["main", "mM_only", "ssd_combined", "cap2000", "thr_lo", "thr_hi", "no_pct", "no_syn",
            "tau0.2", "tau0.3", "tau0.4", "tau0.5", "tau0.6", "tau0.7"]
SUFFIXES = ["folds.csv", "selections.csv", "kstar.csv", "meta.json", "details.jsonl", "predictions.csv", "splits.json"]
OTHER_TABLES = ["ablation_fixed.csv", "ablation_fixed.json", "synthetic_correlated_k2.csv", "synthetic_correlated_k2.json",
                "synthetic_regimes.csv", "synthetic_regimes_summary.csv", "synthetic_regimes.json",
                "stability_ties_main.json", "label_checks.json", "full_fit.json", "runtime.json", "paper_tables.xlsx",
                "posthoc_checks.json", "iterative_cap.json",
                # version 1.1.0 (peer review of December 2026): Tables S12-S16
                "r24_try_variants.csv", "r24_try_rows.json", "r24_ubrank_counts.csv", "r24_ubrank_cases.csv",
                "r24_box_coverage.csv", "r24_box_selection.csv", "r24_lower_bounds.csv", "r24_ubrank_budgets.csv",
                "r24_ubrank_variants.csv", "synthetic_regimes_ubrank.json",
                "synthetic_regimes_ubrank_summary.csv", "synthetic_regimes_regret_overall.csv",
                "synthetic_regimes_paired_overall.csv", "synthetic_regimes_paired_by_regime.csv",
                "synthetic_regimes_ubrank_paired_overall.csv", "synthetic_regimes_ubrank_paired_by_regime.csv",
                "interval_box_simulation.json", "interval_box_simulation_summary.csv"]
FIGURES = ["fig1_BA_vs_k.png", "fig2_regret_stability.png"]
# Scripts behind the published numbers.
SCRIPTS = ["_common.py", "verify_public_results.py", "verify_inputs.py", "06_experiments.py", "07_paper_tables.py", "09_synthetic_correlated.py", "10_runtime.py",
           "11_full_fit.py", "13_ablation_fixed.py", "14_label_checks.py", "15_synthetic_regimes.py",
           "16_stability_ties.py", "17_export_package.py", "18_supplementary.py", "19_posthoc_checks.py",
           "20_iterative_cap.py", "run_toy_example.py",
           # version 1.1.0 (peer review of December 2026)
           "21_synthetic_regimes_ubrank.py", "22_interval_box_simulation.py", "23_synthetic_paired_ci.py",
           "r24_common.py", "r24_experiments.py", "r24_tables.py", "r24_try_rows.py", "r24_calibration.py",
           "r24_supplement_tables.py"]
CONFIGS = ["default.yaml", "synthetic_regimes.yaml"]
# Guide files in docs/.
DOCS = ["README_repro.md", "RULES.md"]
# The two files with the species-level eHALOPH values of all matched species, left out by --public
# (eHALOPH has no open licence).
EHALOPH_VALUE_FILES = ["species_table.csv", "label_checks.xlsx"]
# Fold-level files that name the test species, and the field with the names; --public leaves the field out.
SPECIES_FIELDS = {"_predictions.csv": "species", "_splits.json": "test_species"}
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "PyYAML", "openpyxl", "matplotlib", "pytest",
            "python-docx"]


PREDICTION_COLUMNS = ["rep", "fold", "k", "method", "clf", "row", "y_true", "y_pred"]
SPLIT_KEYS = {"rep", "fold", "seed", "test_rows", "inner_test_rows"}
PREDICTION_METHODS = {"minimax", "maximin", "midpoint", "mrmr", "mrmr_g", "all"}


def _indices(values):
    return isinstance(values, list) and all(type(i) is int and i >= 0 for i in values)


def copy_without_species(src, dst):
    """Accept either known schema. Fail closed instead of passing unexpected fields through."""
    if src.name.endswith("_predictions.csv"):
        with src.open(encoding="utf-8", newline="") as source, dst.open("w", encoding="utf-8", newline="") as target:
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            named = PREDICTION_COLUMNS[:6] + ["species"] + PREDICTION_COLUMNS[6:]
            if header not in (PREDICTION_COLUMNS, named):
                raise ValueError(f"{src.name}: unexpected prediction header")
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(PREDICTION_COLUMNS)
            n = 0
            for n, row in enumerate(reader, 1):
                if len(row) != len(header):
                    raise ValueError(f"{src.name}: wrong field count on row {n}")
                if header == named:
                    del row[6]
                if (row[3] not in PREDICTION_METHODS or row[4] not in {"logreg", "rf"}
                        or any(not (x.isascii() and x.isdecimal()) for x in row[:3] + row[5:])):
                    raise ValueError(f"{src.name}: unexpected prediction value on row {n}")
                writer.writerow(row)
            if not n:
                raise ValueError(f"{src.name}: no prediction rows")
        return
    if not src.name.endswith("_splits.json"):
        raise ValueError(f"{src.name}: unknown fold-level file")
    splits = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(splits, list) or not splits:
        raise ValueError(f"{src.name}: empty or invalid splits")
    for split in splits:
        if (not isinstance(split, dict) or set(split) not in (SPLIT_KEYS, SPLIT_KEYS | {"test_species"})
                or not _indices([split["rep"], split["fold"], split["seed"]])
                or not _indices(split["test_rows"]) or not isinstance(split["inner_test_rows"], list)
                or not all(_indices(a) for a in split["inner_test_rows"])):
            raise ValueError(f"{src.name}: invalid split schema or row indices")
        split.pop("test_species", None)
    dst.write_text(json.dumps(splits), encoding="utf-8")


def reference_problems(reference, from_rerun):
    """Files listed in the reference MANIFEST.json that are missing or, unless the export follows a new computation
    (--from-rerun), differ from the recorded size and SHA-256 checksum (RULES.md, rule 34)."""
    problems = []
    for rec in reference.get("files", []):
        path = ROOT / rec["path"]
        if not path.is_file():
            problems.append(f"{rec['path']} missing")
        elif not from_rerun and (("bytes" in rec and path.stat().st_size != rec["bytes"])
                                 or sha256(path) != rec["sha256"]):
            problems.append(f"{rec['path']} differs")
    return problems


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=datetime.date.fromisoformat, default=datetime.date.today())
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--public", action="store_true", help="omit species names from predictions/splits (default)")
    mode.add_argument("--private", action="store_true", help="include private derived data for local use only")
    ap.add_argument("--from-rerun", action="store_true", help="record the environment of a fresh full run")
    ap.add_argument("--allow-other-inputs", action="store_true",
                    help="accept other versions of the source files and record them (raw_inputs_used)")
    args = ap.parse_args()
    public = not args.private
    inputs = []
    try:
        verified = verify_inputs(ROOT, allow_absent=public and not args.from_rerun,
                                 allow_other=args.allow_other_inputs, report=inputs)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        ap.error(f"Input verification failed: {exc}")
    reference = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    problems = reference_problems(reference, args.from_rerun)
    if problems:
        more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
        ap.error("files listed in MANIFEST.json are missing or changed, so nothing was exported and the previous "
                 f"export is kept: {', '.join(problems[:5])}{more}")
    out = ROOT / "results/package"
    pkg = out / ("halofs_reproducibility_package" if public else "halofs_private")
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    # A single project root keeps _common.ROOT, configs, docs and results in sync.
    def include(rel):
        destination = pkg / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, destination)

    # Files found by a pattern: with --public only those listed in the reference MANIFEST.json.
    listed, left_out = {f["path"] for f in reference.get("files", [])}, []

    def listed_or_private(rel):
        if not public or rel.as_posix() in listed:
            return True
        left_out.append(rel.as_posix())
        return False

    for d in ("src", "tests"):
        for p in sorted((ROOT / d).rglob("*.py")):
            if listed_or_private(p.relative_to(ROOT)):
                include(p.relative_to(ROOT))
    for d, files in [("scripts", SCRIPTS), ("configs", CONFIGS), ("docs", DOCS)]:
        for filename in files:
            include(Path(d) / filename)
    for filename in ("README.md", "LICENSE", "CITATION.cff", ".gitignore", ".gitattributes",
                     "pyproject.toml", "requirements.txt", "requirements-lock.txt", "run_revision5.sh", "run_r24.sh",
                     "data/raw/README.md", "results/supplementary/Supplementary_Material.docx"):
        include(filename)
    tables = Path("results/tables")
    (pkg / tables).mkdir(parents=True)
    names = [f"exp_{v}_{s}" for v in VARIANTS for s in SUFFIXES] + OTHER_TABLES
    if not public:
        names.extend(EHALOPH_VALUE_FILES)
    for name in names:
        rel = tables / name
        if public and name.endswith(tuple(SPECIES_FIELDS)):
            copy_without_species(ROOT / rel, pkg / rel)
        else:
            include(rel)
    for filename in FIGURES:
        include(Path("results/figures") / filename)
    # results of the checks of version 1.1.0 on the real data (scripts/r24_*.py, run_r24.sh)
    for p in sorted((ROOT / "results/r24").rglob("*")):
        if p.is_file() and listed_or_private(p.relative_to(ROOT)):
            include(p.relative_to(ROOT))
    logs = Path("results/logs")
    (pkg / logs).mkdir()
    for f in sorted([*(ROOT / logs).glob("rev5_*.log"), *(ROOT / logs).glob("r24_*.log")]):
        if not listed_or_private(f.relative_to(ROOT)):
            continue
        txt = f.read_text(encoding="utf-8", errors="replace").replace(str(ROOT), ".")
        (pkg / logs / f.name).write_text(txt, encoding="utf-8")
    # Packaging a clone does not establish a new analytical run or new raw data provenance.
    manifest = {k: reference[k] for k in ("package", "created", "raw_inputs", "seeds", "python", "platform", "packages")}
    if args.from_rerun:
        manifest.update(environment(), created=args.date.isoformat())
        manifest["retained_reference_files"] = ["results/tables/runtime.json"]
    else:
        for key in ("updated", "retained_reference_files"):
            if key in reference:
                manifest[key] = reference[key]
    export = {"date": args.date.isoformat(), "environment": environment(),
              "from_full_rerun": args.from_rerun, "raw_inputs_verified": verified,
              "reference_manifest_sha256": sha256(ROOT / "MANIFEST.json")}
    if args.allow_other_inputs:
        export["raw_inputs_used"] = inputs
    manifest.update(public=public, config="configs/default.yaml",
                    left_out_with_public={"files": [f"results/tables/{f}" for f in EHALOPH_VALUE_FILES],
                                          "fields": {f"results/tables/exp_*{s}": k for s, k in SPECIES_FIELDS.items()}},
                    export=export, missing_expected_files=[])
    files = [{"path": p.relative_to(pkg).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
             for p in sorted(pkg.rglob("*")) if p.is_file()]
    manifest["files"] = files
    (pkg / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    zp = out / f"{pkg.name}_{args.date}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out))
    if left_out:
        print(f"Left out, not listed in MANIFEST.json: {', '.join(left_out)}")
    print(f"{len(files)} files. Raw inputs verified: {verified}")
    print("->", zp, round(zp.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
