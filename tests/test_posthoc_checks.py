"""Post hoc checks of the archived results (scripts/19_posthoc_checks.py, RULES.md, rule 28) and the column
order of the classifier inputs (rule 27)."""
import importlib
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
