"""Numerical edge cases (review of 22 December 2026, RULES.md, rules 11 and 26): selections given as NumPy arrays,
budgets checked before selections, logarithms of integer input, traits with a single observed value, exact tests of
constant columns, and the counterexample of Table S3 to ranking by upper scores at m = 4, k = 2."""
import warnings

import numpy as np
import pytest

from halofs.evaluation.heldout import heldout_regret
from halofs.grouping import pairwise_spearman_abs
from halofs.optimization import solve_minimax_regret
from halofs.optimization.brute_force import box_vertices, brute_regrets
from halofs.optimization.coverage import feasible_sets
from halofs.optimization.minimax import regret_of
from halofs.preprocessing import apply_log
from halofs.relevance import normalized_relevance
from halofs.scenarios import assemble_coefficients, coefficient_components

L = np.array([[0.1, 0.2, 0.0], [0.0, 0.3, 0.1]])
U = np.array([[0.4, 0.5, 0.2], [0.2, 0.6, 0.3]])
W = np.array([0.5, 0.5])
SC = np.stack([U, (L + U) / 2])


def test_heldout_regret_accepts_numpy_and_list_selections():
    ref = heldout_regret(SC, (0,), 2, W)
    assert ref[0] > 0
    for S in (np.array([0]), [0], np.array([0], dtype=np.int32)):
        assert heldout_regret(SC, S, 2, W) == ref   # {0}, not an empty selection
    assert heldout_regret(SC, np.array([0, 1]), 2, W) == heldout_regret(SC, (0, 1), 2, W)
    assert all(np.isnan(heldout_regret(SC, np.array([], dtype=int), 2, W)))


@pytest.mark.parametrize("S", [0, np.int64(0), np.array(0), "0", b"0", 1.0])
def test_scalars_and_strings_are_not_selections(S):
    with pytest.raises(ValueError):
        heldout_regret(SC, S, 2, W)
    with pytest.raises(ValueError):
        regret_of(S, L, U, W, 2)


@pytest.mark.parametrize("k", ["1", 1.0, True, 0, 4])
def test_regret_of_checks_the_budget_first(k):
    with pytest.raises(ValueError, match="k"):
        regret_of((0,), L, U, W, k)


def test_regret_of_accepts_numpy_selections():
    assert regret_of(np.array([2, 0]), L, U, W, 2) == regret_of((0, 2), L, U, W, 2)


def test_apply_log_of_integer_input():
    X = np.array([[1, 3], [2, 4], [3, 5], [4, 6]])
    Y = apply_log(X, np.array([True, False]))
    assert Y.dtype == float
    np.testing.assert_allclose(Y[:, 0], np.log([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(Y[:, 1], [3.0, 4.0, 5.0, 6.0])
    assert X.dtype.kind == "i" and X[1, 0] == 2   # the input is not changed


def single_valued(value):
    """Trait 0 has one distinct observed value and 30 missing entries; trait 1 varies."""
    y = np.repeat([0, 1, 2], 30)
    return np.column_stack((np.where(y < 2, value, np.nan), np.arange(90.0) + 1)), y


@pytest.mark.parametrize("imputer", ["median", "knn", "iterative"])
@pytest.mark.parametrize("value", [0.1, 0.3, 1.1, 2.0])
def test_single_observed_value_carries_no_information(imputer, value):
    X, y = single_valued(value)
    q, Xi, r, rho = coefficient_components(X, y, imputer, 4, 0)
    assert np.all(Xi[:, 0] == value)              # imputed entries keep the observed value
    np.testing.assert_array_equal(Xi[:, 1], X[:, 1])
    assert r[0] == 0.0 and rho[0, 1] == 0.0 and rho[1, 0] == 0.0
    A = assemble_coefficients(q, Xi, r, rho, [0, 1], np.array([0.5, 0.5]))
    assert np.all(A[:, 0] == 0.0)


def test_nearby_distinct_values_are_kept():
    y = np.repeat([0, 1, 2], 30)
    x = np.where(y < 2, 0.1, np.nan)
    x[1] = 0.1 + 1e-9                              # two distinct observed values: no constant trait
    X = np.column_stack((x, np.arange(90.0) + 1))
    _, Xi, _, _ = coefficient_components(X, y, "median", 4, 0)
    obs = ~np.isnan(x)
    np.testing.assert_array_equal(Xi[obs, 0], x[obs])
    assert np.ptp(Xi[:, 0]) > 0


def test_constant_representative_gives_a_zero_column_under_any_ablation():
    Xi = np.column_stack((np.full(6, 0.1), np.arange(6.0)))
    assert np.std(Xi[:, 0]) != 0.0                 # floating-point std of a repeated 0.1 (why np.ptp is used)
    q, r, rho = np.ones(2), np.array([0.0, 0.5]), np.eye(2)
    for ablate in ((), ("r",), ("r", "rho"), ("q", "r", "rho")):
        A = assemble_coefficients(q, Xi, r, rho, [0, 1], np.array([1.0, 1.0]), ablate)
        assert np.all(A[:, 0] == 0.0), ablate


def test_constant_trait_has_zero_relevance_and_correlation_without_warnings():
    y = np.repeat([0, 1], 15)
    X = np.column_stack((np.full(30, 0.1), np.linspace(0.0, 1.0, 30)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # no ConstantInputWarning or RuntimeWarning
        assert normalized_relevance(X, y, 4)[0] == 0.0
        assert pairwise_spearman_abs(X, min_pairs=5)[0, 1] == 0.0


def test_table_s3_counterexample_to_upper_ranking():
    """L = 0, m = 4, k = 2: the two groups with the largest upper scores are not the minimax subset."""
    U4 = np.array([[1.0, 0.0, 0.8, 0.0], [0.0, 0.9, 0.0, 0.7], [1.0, 0.0, 0.8, 0.0], [0.0, 0.9, 0.0, 0.7]])
    L4, w = np.zeros_like(U4), np.full(4, 0.25)
    np.testing.assert_allclose(w @ U4, [0.50, 0.45, 0.40, 0.35])   # ranking by F_U({g}) gives {1, 2}
    res = solve_minimax_regret(L4, U4, w, 2)
    assert res.best_set == (0, 2)
    assert res.best_regret == pytest.approx(0.45, abs=1e-12)
    expected = dict(zip(feasible_sets(4, 2), [0.75, 0.45, 0.85, 0.85, 0.50, 0.95]))
    for S, R in zip(res.sets, res.regrets):
        assert R == pytest.approx(expected[S], abs=1e-12)
    np.testing.assert_allclose(res.regrets, brute_regrets(L4, U4, w, 2), atol=1e-12)   # 2^16 end-point assignments
    assert regret_of((0, 1), L4, U4, w, 2) == pytest.approx(0.75, abs=1e-12)


def test_table_s3_box_has_256_distinct_vertices():
    """Table S3: eight of the 16 entries have L = U = 0, so the 2^16 end-point assignments give 2^8 = 256 distinct
    vertices, and the regrets over the distinct vertices equal those over all assignments."""
    U4 = np.array([[1.0, 0.0, 0.8, 0.0], [0.0, 0.9, 0.0, 0.7], [1.0, 0.0, 0.8, 0.0], [0.0, 0.9, 0.0, 0.7]])
    L4, w = np.zeros_like(U4), np.full(4, 0.25)
    V = box_vertices(L4, U4)
    assert V.shape == (2 ** 16, 4, 4)
    assert int((L4 != U4).sum()) == 8
    distinct = np.unique(V.reshape(len(V), -1), axis=0).reshape(-1, 4, 4)
    assert len(distinct) == 2 ** 8 == 256
    scores = np.stack([distinct[:, :, list(S)].max(axis=2) @ w for S in feasible_sets(4, 2)], axis=1)
    regrets = (scores.max(axis=1, keepdims=True) - scores).max(axis=0)
    np.testing.assert_allclose(regrets, [0.75, 0.45, 0.85, 0.85, 0.50, 0.95], atol=1e-12)
