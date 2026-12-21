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
