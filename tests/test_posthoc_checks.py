"""Post hoc checks of the archived results (scripts/19_posthoc_checks.py, RULES.md, rule 28), the column order of
the classifier inputs (rule 27) and the files of Table S11 (scripts/20_iterative_cap.py, rule 33)."""
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from halofs.evaluation.cv import evaluate_subset

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"


def test_posthoc_numbers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    out = importlib.import_module("19_posthoc_checks").checks()
    rk = out["upper_ranking_and_k1"]
    assert (rk["main"]["minimax_equals_upper_ranking"], rk["main"]["cases_k_below_m"]) == (40, 40)
    assert (rk["main"]["folds_k1_interval_criteria_agree"], rk["mM_only"]["folds_k1_interval_criteria_agree"]) == (15, 13)
    assert sum(v["minimax_equals_upper_ranking"] for v in rk.values()) == 311
    main = out["main"]
    assert [main[k]["folds_heldout_max_above_R_star"] for k in (2, 3)] == [8, 5]
    assert [main[k]["midpoint_ties"]["share_of_gap_removed"] for k in (2, 3)] == pytest.approx([0.918, 0.892], abs=5e-4)
    assert main[2]["difference_from_minimax_e3"]["midpoint"]["ci95"] == pytest.approx([-0.388, 1.268], abs=5e-4)


def test_corrected_interval_uses_the_variance_of_the_corrected_test(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    posthoc = importlib.import_module("19_posthoc_checks")
    d = np.array([0.4, -0.1, 0.9, 0.3, 0.0, 0.6])
    lo, hi = posthoc.corrected_ci(d, 280, 70)
    se = np.sqrt((1 / 6 + 70 / 280) * d.var(ddof=1))
    assert (lo, hi) == pytest.approx((d.mean() - stats.t.ppf(0.975, 5) * se, d.mean() + stats.t.ppf(0.975, 5) * se))


def test_logistic_regression_ignores_column_order():
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(120, 4))
    y = (X[:, 0] + rng.normal(scale=0.5, size=120) > 1.5).astype(int) + (X[:, 2] > 2).astype(int)
    a = evaluate_subset(X[:90], y[:90], X[90:], y[90:], [0, 2, 3], "logreg")
    b = evaluate_subset(X[:90], y[:90], X[90:], y[90:], [3, 0, 2], "logreg")
    assert a["pred"] == b["pred"]


def test_main_selections_are_in_ascending_order():
    sel = pd.read_csv(TABLES / "exp_main_selections.csv")
    order = sel.features.map(lambda f: [int(x) for x in f.strip("[]").split(",") if x.strip()])
    assert order.map(lambda f: f == sorted(f)).all()


def test_upper_tie_break_sums_singleton_scores(monkeypatch):
    """Rule 28(d): the sum of F_U({g}) picks (0, 2); the coverage score F_U(S) ties both subsets (0.9)."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    posthoc = importlib.import_module("19_posthoc_checks")
    d = {"U": [[1.0, 0.1, 0.6], [0.8, 0.1, 0.7]],
         "ties": {"midpoint": [[0, 1], [0, 2]]},
         "methods": {"midpoint": {"groups": [0, 1], "regret_test": 0.3},
                     "minimax": {"groups": [0, 2], "regret_test": 0.1}}}
    assert posthoc.tie_break(d) == ((0, 2), 0.1)


def _run(script, *args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, encoding="utf-8",
                          env=env, cwd=cwd, timeout=300)


@pytest.mark.parametrize("args", [["--caps", "10", "50"], ["--stages", "main"], ["--caps", "200", "500"],
                                  ["--stages", "main", "full", "--out", "results/tables/iterative_cap.json"]])
def test_partial_iteration_check_does_not_replace_table_s11(args):
    """Other limits or only some stages stop before any computation when they would write iterative_cap.json."""
    path = TABLES / "iterative_cap.json"
    before = path.read_bytes()
    run = _run(ROOT / "scripts/20_iterative_cap.py", *args, cwd=ROOT)
    assert run.returncode == 2
    assert "iterative_cap.json is the input of Table S11" in run.stderr and "--out" in run.stderr
    assert path.read_bytes() == before


def test_supplement_needs_the_complete_iteration_check(tmp_path):
    """18_supplementary.py stops if iterative_cap.json is missing or lacks a stage, before it writes anything."""
    (tmp_path / "scripts").mkdir()
    for name in ("_common.py", "18_supplementary.py"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    tables = tmp_path / "results/tables"
    tables.mkdir(parents=True)
    for name in ("paper_tables.xlsx", "label_checks.json", "posthoc_checks.json"):
        shutil.copy(TABLES / name, tables / name)
    script = tmp_path / "scripts/18_supplementary.py"
    run = _run(script, cwd=tmp_path)
    assert run.returncode == 1 and "results/tables/iterative_cap.json is missing" in run.stderr
    check = json.loads((TABLES / "iterative_cap.json").read_text(encoding="utf-8"))
    del check["stages"]["sweep"]
    (tables / "iterative_cap.json").write_text(json.dumps(check), encoding="utf-8")
    run = _run(script, cwd=tmp_path)
    assert run.returncode == 1 and "does not hold the complete check" in run.stderr
    assert not list((tmp_path / "results/supplementary").glob("*.docx"))


@pytest.mark.parametrize("script, args, table", [
    ("21_synthetic_regimes_ubrank.py", ["--only", "0", "--reps", "2"], "S15"),
    ("21_synthetic_regimes_ubrank.py", ["--reps", "2", "--check"], "S15"),
    ("21_synthetic_regimes_ubrank.py", ["--only", "0", "1"], "S15"),
    ("22_interval_box_simulation.py", ["--reps", "2", "--verify", "1"], "S16"),
    ("22_interval_box_simulation.py", ["--verify", "10"], "S16"),
    ("22_interval_box_simulation.py", ["--reps", "2", "--out", "interval_box_simulation"], "S16")])
def test_short_synthetic_run_does_not_replace_the_published_files(script, args, table):
    """A run of fewer regimes or replicates stops before any computation when it would write the result files
    of Table S15 or S16 (a timing test once did, and the supplement then mixed its counts with the published ones)."""
    out = "synthetic_regimes_ubrank" if script.startswith("21_") else "interval_box_simulation"
    before = {p.name: p.read_bytes() for p in TABLES.glob(out + "*")}
    run = _run(ROOT / "scripts" / script, *args, cwd=ROOT)
    assert run.returncode == 2
    assert f"are the input of Table {table}" in run.stderr and "--out" in run.stderr
    assert {p.name: p.read_bytes() for p in TABLES.glob(out + "*")} == before


@pytest.mark.parametrize("name, change", [
    ("synthetic_regimes_ubrank.json", lambda d: {**d, "reps": 2}),
    ("synthetic_regimes_ubrank.json", lambda d: {**d, "regimes_run": [0]}),
    ("synthetic_regimes_ubrank.json", lambda d: {k: v for k, v in d.items() if k != "check_against_published"}),
    ("interval_box_simulation.json", lambda d: {**d, "reps": 2}),
    ("interval_box_simulation.json", lambda d: {**d, "verified_reps_per_regime": 1, "verified_checks": 64})])
def test_supplement_needs_the_complete_synthetic_runs(tmp_path, name, change):
    """18_supplementary.py stops, before it writes anything, if the file of Table S15 or S16 holds a shorter run
    than the published one; the species-level tables are not copied."""
    (tmp_path / "scripts").mkdir()
    for f in ("_common.py", "18_supplementary.py"):
        shutil.copy(ROOT / "scripts" / f, tmp_path / "scripts" / f)
    shutil.copytree(TABLES, tmp_path / "results/tables",
                    ignore=shutil.ignore_patterns("species_table.csv", "label_checks.xlsx"))
    (tmp_path / "results/r24").mkdir()
    shutil.copy(ROOT / "results/r24/calibration_folds.csv", tmp_path / "results/r24")
    path = tmp_path / "results/tables" / name
    path.write_text(json.dumps(change(json.loads(path.read_text(encoding="utf-8")))), encoding="utf-8")
    run = _run(tmp_path / "scripts/18_supplementary.py", cwd=tmp_path)
    assert run.returncode == 1 and f"results/tables/{name} does not hold the complete check" in run.stderr
    assert not list((tmp_path / "results/supplementary").glob("*.docx"))


def test_supplement_needs_the_tables_of_version_1_1_0(tmp_path):
    """18_supplementary.py stops, before it writes anything, if a result file of Tables S12-S16 (version 1.1.0)
    is missing; the species-level tables are not copied."""
    (tmp_path / "scripts").mkdir()
    for name in ("_common.py", "18_supplementary.py"):
        shutil.copy(ROOT / "scripts" / name, tmp_path / "scripts" / name)
    shutil.copytree(TABLES, tmp_path / "results/tables",
                    ignore=shutil.ignore_patterns("r24_box_coverage.csv", "species_table.csv", "label_checks.xlsx"))
    run = _run(tmp_path / "scripts/18_supplementary.py", cwd=tmp_path)
    assert run.returncode == 1 and "results/tables/r24_box_coverage.csv is missing" in run.stderr
    assert not list((tmp_path / "results/supplementary").glob("*.docx"))
