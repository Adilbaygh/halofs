"""The log transform at the classifier input is determined from the training part only."""
import numpy as np

from halofs.evaluation.cv import evaluate_subset


def _data(seed=0, n=150):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    Z = rng.normal(size=(n, 2)) + 0.8 * y[:, None]
    return np.exp(1.5 * Z), y, np.arange(n) % 5 != 0  # positive, strongly skewed


def test_log_equals_manual_log_for_skewed_traits():
    X, y, tr = _data()
    te = ~tr
    r_log = evaluate_subset(X[tr], y[tr], X[te], y[te], [0, 1], "logreg", 0, log=True)
    r_man = evaluate_subset(np.log(X[tr]), y[tr], np.log(X[te]), y[te], [0, 1], "logreg", 0, log=False)
    assert r_log["BA"] == r_man["BA"] and r_log["MacroF1"] == r_man["MacroF1"]


def test_mask_uses_training_part_only():
    X, y, tr = _data(1)
    te = ~tr
    Xs = np.log(X)                      # symmetric in the training part -> no log transform
    Xs = Xs - Xs.min() + 1.0            # positive
    Xt = Xs.copy()
    Xt[np.flatnonzero(te)[:3], 0] = 1e6  # outliers in the test part do not change the mask
    r_log = evaluate_subset(Xs[tr], y[tr], Xt[te], y[te], [0, 1], "logreg", 0, log=True)
    r_raw = evaluate_subset(Xs[tr], y[tr], Xt[te], y[te], [0, 1], "logreg", 0, log=False)
    assert r_log["BA"] == r_raw["BA"]


def test_nan_kept_and_imputed_after_log():
    X, y, tr = _data(2)
    X[::7, 0] = np.nan
    te = ~tr
    r = evaluate_subset(X[tr], y[tr], X[te], y[te], [0, 1], "rf", 0, log=True)
    assert 0.0 <= r["BA"] <= 1.0
