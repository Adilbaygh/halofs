"""Regression cases for scenario correlations and minimax tie-breaking."""
import numpy as np
import pytest

from halofs.grouping import spearman_abs
from halofs.optimization import solve_minimax_regret


def test_spearman_two_varying_columns():
    x = np.array([[1., 3.], [2., 1.], [3., 2.]])
    np.testing.assert_allclose(spearman_abs(x), [[1., 0.5], [0.5, 1.]])


@pytest.mark.parametrize("position", [0, 1, 2])
def test_spearman_constant_column_preserves_other_correlations(position):
    x = np.array([[1., 3.], [2., 1.], [3., 2.]])
    x = np.insert(x, position, 0.1, axis=1)
    expected = np.zeros((3, 3))
    varying = [i for i in range(3) if i != position]
    expected[np.ix_(varying, varying)] = [[1., 0.5], [0.5, 1.]]
    np.testing.assert_allclose(spearman_abs(x), expected)


def test_spearman_zero_or_one_varying_column():
    x = np.ones((5, 3))
    np.testing.assert_array_equal(spearman_abs(x), np.zeros((3, 3)))
    x[:, 1] = np.arange(5)
    np.testing.assert_array_equal(spearman_abs(x), np.diag([0., 1., 0.]))


def test_minimax_strict_minimum_precedes_better_midpoint():
    # With k=2 and L=0 the regret is the average of the omitted column.
    # R(0,1) < R(0,2) by 2e-10, even though (0,2) has a higher midpoint score.
    u = np.array([[0.8, 0.8, 0.], [0., 0., 0.7999999996]])
    result = solve_minimax_regret(np.zeros_like(u), u, np.array([0.5, 0.5]), k=2)
    assert result.best_set == (0, 1)
    assert result.best_regret == result.regrets.min() == 0.3999999998


def test_minimax_exact_ties_use_midpoint_then_group_order():
    u = np.array([[0.8, 0.8, 0.], [0., 0., 0.8]])
    result = solve_minimax_regret(np.zeros_like(u), u, np.array([0.5, 0.5]), k=2)
    assert result.best_set == (0, 2)
    np.testing.assert_array_equal(result.regrets, [0.4, 0.4, 0.4])
