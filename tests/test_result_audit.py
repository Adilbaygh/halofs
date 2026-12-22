"""Regression checks on the public tables provided in the manuscript package."""
import importlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"


def test_restricted_fold_correction():
    """Compute the paired t statistic independently of script 07 and its helper."""
    base = pd.read_csv(TABLES / "exp_main_folds.csv")
    selected = base.query('k == 4 and clf == "logreg" and method in ["minimax", "mrmr"]')
    df = selected.pivot(index=["rep", "fold"], columns="method", values="regret_test")
    pairs = df.dropna(subset=["minimax", "mrmr"])
    sizes = pd.read_csv(TABLES / "exp_main_kstar.csv").set_index(["rep", "fold"]).loc[pairs.index]
    d = pairs.mrmr - pairs.minimax
    ratio = sizes.n_test.sum() / sizes.n_train.sum()
    statistic = d.mean() / np.sqrt((1 / len(d) + ratio) * d.var(ddof=1))
    p = 2 * t.sf(abs(statistic), df=len(d)-1)
    book = openpyxl.load_workbook(TABLES / "paper_tables.xlsx", read_only=True, data_only=True)
    try:
        rows = book["4_regret"].values
        names = next(rows)
        row = next(dict(zip(names,r)) for r in rows if r[:2] == (4, "mRMR"))
        assert row["n_folds"] == len(d)
        assert row["p_test_vs_minimax"] == pytest.approx(p, abs=1e-12)
    finally:
        book.close()


def test_audit_rejects_wrong_regret(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    audit = importlib.import_module("verify_public_results")
    with (TABLES / "exp_main_details.jsonl").open(encoding="utf-8") as f:
        d = json.loads(next(f))
    audit.replay(d, Counter())
    d["R_star"] += 0.01
    with pytest.raises(ValueError, match="R_star"):
        audit.replay(d, Counter())


def test_undefined_stability_is_stored_as_null(monkeypatch):
    """Every set holds both candidate traits, so the d = 5 and group-level denominators are zero (rule 23)."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    experiments = importlib.import_module("06_experiments")
    sel = pd.DataFrame({"k": [2, 2], "method": ["minimax"] * 2, "features": [[0, 1], [0, 1]]})
    out, extra = experiments.stability_report(sel, 3, [0, 1], np.eye(3), [[0], [1]])
    row = json.loads(json.dumps(out, allow_nan=False))["2"]["minimax"]
    assert extra == []
    assert row == {"n_sets": 2, "nogueira_d6": 1.0, "nogueira_d5": None, "sechidis_d5": None,
                   "nogueira_groups": None}
    assert experiments._stability_value(0.0) == 0.0        # a zero index is defined and kept


def test_stored_stability_matches_published_selections(monkeypatch):
    """The stability indices of every exp_<tag>_meta.json, recomputed from exp_<tag>_selections.csv (rule 30)."""
    import yaml
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    experiments = importlib.import_module("06_experiments")
    traits = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))["data"]["traits"]
    col = {name: j for j, name in enumerate(traits)}
    metas = sorted(TABLES.glob("exp_*_meta.json"))
    assert len(metas) == 14
    for path in metas:
        meta = json.loads(path.read_text(encoding="utf-8"))
        sel = pd.read_csv(TABLES / path.name.replace("_meta.json", "_selections.csv"))
        sel["features"] = sel["features"].map(json.loads)
        groups = [[col[name] for name in group] for group in meta["groups"]]
        grouped = {j for group in groups for j in group}
        universe = [col[name] for name in meta["stability_universe"] if col[name] in grouped]
        out, extra = experiments.stability_report(sel, len(traits), universe, np.array(meta["similarity_C"]),
                                                  groups)
        assert [traits[j] for j in universe + extra] == meta["stability_universe"], path.name
        got = json.loads(json.dumps(out, allow_nan=False))
        assert got.keys() == meta["stability"].keys(), path.name
        for k, by_method in meta["stability"].items():
            assert got[k].keys() == by_method.keys(), (path.name, k)
            for method, row in by_method.items():
                for name, value in row.items():
                    new = got[k][method][name]
                    assert (new is None) == (value is None), (path.name, k, method, name)
                    if value is not None:      # stored with 4 decimals
                        assert new == pytest.approx(value, abs=1.0001e-4), (path.name, k, method, name)


def test_published_result_files_are_strict_json():
    """JSON has no NaN or Infinity (RFC 8259; rule 30): every result file must parse without them."""
    def refuse(name):
        raise ValueError(f"{name} is not valid JSON")

    files = sorted(TABLES.glob("*.json")) + sorted(TABLES.glob("*.jsonl"))
    assert files
    for path in files:
        with path.open(encoding="utf-8") as f:
            texts = [f.read()] if path.suffix == ".json" else [line for line in f if line.strip()]
        for text in texts:
            json.loads(text, parse_constant=refuse)


def test_label_checks_give_counts_only():
    """label_checks.json counts the values removed by the plausibility filter and names no species
    (README_repro.md, "Source data"); the counts by limit add up to the totals."""
    checks = json.loads((TABLES / "label_checks.json").read_text(encoding="utf-8"))

    def keys(value):
        if isinstance(value, dict):
            return set(value) | {k for v in value.values() for k in keys(v)}
        return {k for v in value for k in keys(v)} if isinstance(value, list) else set()

    assert not {"species", "eh_species", "token"} & keys(checks)
    assert sum(checks["records_excluded_by_rule"].values()) == checks["records_excluded_all"]
    assert sum(checks["records_excluded_matched_by_rule"].values()) == checks["records_excluded_matched"]
    assert isinstance(checks["matched_all_values_excluded_count"], int)
    assert isinstance(checks["percent_over_10pct_count"], int)


def test_figure1_reference_uses_the_folds_of_each_budget():
    """Figure 1 compares the methods with all six traits on the same outer folds at each k: 15 folds at k = 1-3,
    the 10 folds with four groups in the training part at k = 4 (sheet 2b_fig1_reference; RULES.md, rule 31)."""
    res = pd.read_csv(TABLES / "exp_main_folds.csv").query('clf == "logreg"')
    all6 = res[res.method == "all"].set_index(["rep", "fold"]).BA
    book = openpyxl.load_workbook(TABLES / "paper_tables.xlsx", read_only=True, data_only=True)
    try:
        rows = book["2b_fig1_reference"].values
        names = next(rows)
        sheet = [dict(zip(names, r)) for r in rows]
    finally:
        book.close()
    assert [(r["k"], r["n_folds"]) for r in sheet] == [(1, 15), (2, 15), (3, 15), (4, 10)]
    for r in sheet:
        at_k = res[(res.k == r["k"]) & (res.method != "all")]
        folds = {m: sorted(map(tuple, g[["rep", "fold"]].values.tolist())) for m, g in at_k.groupby("method")}
        assert len(folds) == 6 and all(f == folds["minimax"] for f in folds.values())
        ba = all6.loc[pd.MultiIndex.from_tuples(folds["minimax"], names=["rep", "fold"])]
        assert r["BA_mean"] == pytest.approx(ba.mean(), abs=1e-12)
        assert r["BA_SE"] == pytest.approx(ba.std(ddof=1) / np.sqrt(len(ba)), abs=1e-12)
    assert abs(sheet[3]["BA_mean"] - all6.mean()) > 0.01   # at k = 4 the 15-fold mean is not the reference


def test_detection_by_missingness_matches_the_replicates():
    """Sheet 10c_hit_by_missing_A: the mean share of the two strongest synthetic blocks found by each method at each
    level of missingness of the strong block, over all successful replicates (Section 6; RULES.md, rule 25)."""
    reps = pd.read_csv(TABLES / "synthetic_regimes.csv")
    ok = reps[~reps.failed.astype(bool)]
    book = openpyxl.load_workbook(TABLES / "paper_tables.xlsx", read_only=True, data_only=True)
    try:
        rows = book["10c_hit_by_missing_A"].values
        names = next(rows)
        sheet = [dict(zip(names, r)) for r in rows]
    finally:
        book.close()
    assert [(r["k"], r["missing_A"]) for r in sheet] == [(k, m) for k in (1, 2) for m in (0.3, 0.45, 0.6)]
    for r in sheet:
        at = ok[(ok.k == r["k"]) & np.isclose(ok.missing_A, r["missing_A"])]
        assert r["replicates"] == len(at.drop_duplicates(["regime", "rep"])) == 360
        methods = at.groupby("method").hit_AB.mean()
        assert len(methods) == 5
        for m, value in methods.items():
            assert r[f"hit_AB_{m}"] == pytest.approx(value, abs=1e-12)
    two = [r for r in sheet if r["k"] == 2]
    assert [round(100 * r["hit_AB_minimax"]) for r in two] == [96, 79, 52]   # quoted in Section 6
    assert [round(100 * r["hit_AB_mrmr"]) for r in two] == [98, 96, 91]
