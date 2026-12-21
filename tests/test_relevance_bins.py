"""Revision of 4 December 2026: the quantile edges are computed from the observed values."""
import numpy as np

from halofs.preprocessing import make_imputer
from halofs.relevance import fit_bins, normalized_relevance, observed_bins


def _column_with_missing(n=400, miss=0.65, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    x = rng.normal(size=n) + 0.8 * (y - 1)
    x[rng.random(n) < miss] = np.nan
    return x[:, None], y


def test_imputed_quantiles_collapse_but_observed_bins_keep_four():
    X, y = _column_with_missing()
    Xi = make_imputer("median").fit_transform(X)
    assert fit_bins(Xi[:, 0], 4).size == 1          # old bug: the 3 quantiles collapse to a single value
    edges = observed_bins(X, 4)[0]
    assert edges.size == 3                           # 4 intervals
    assert np.unique(np.digitize(Xi[:, 0], edges)).size == 4


def test_relevance_uses_given_bins_and_stays_in_unit_interval():
    X, y = _column_with_missing(seed=1)
    Xi = make_imputer("median").fit_transform(X)
    r_new = normalized_relevance(Xi, y, 4, observed_bins(X, 4))
    r_old = normalized_relevance(Xi, y, 4)
    assert 0.0 <= r_new[0] <= 1.0 and 0.0 <= r_old[0] <= 1.0
    assert r_new[0] != r_old[0]


def test_fully_observed_column_unchanged():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 300)
    X = (rng.normal(size=300) + y)[:, None]
    assert np.allclose(normalized_relevance(X, y, 4), normalized_relevance(X, y, 4, observed_bins(X, 4)))


def test_all_missing_column_gives_zero_relevance():
    y = np.array([0, 1, 2] * 20)
    X = np.full((60, 1), np.nan)
    Xi = make_imputer("median").fit_transform(X)
    assert normalized_relevance(Xi, y, 4, observed_bins(X, 4))[0] == 0.0
