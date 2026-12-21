"""Small verification example (Supplementary Table S3) and its table values."""
from fractions import Fraction

import numpy as np
import pytest

from halofs.optimization import (separate_difference, solve_maximin, solve_midpoint,
                                 solve_minimax_regret)

L = np.array([[0.4, 0.3, 0.7], [0.5, 0.1, 0.6], [0.6, 0.7, 0.1]])
U = np.array([[0.5, 0.5, 0.8], [1.0, 0.6, 1.0], [0.9, 0.9, 0.5]])
W = np.full(3, 1 / 3)


def test_D_matrix_eq10():
    res = solve_minimax_regret(L, U, W, 2, keep_matrix=True)
    expected = np.array([[0, -3 / 10, -3 / 10], [-1 / 30, 0, -1 / 10], [-2 / 15, -1 / 5, 0]])
    assert res.sets == [(0, 1), (0, 2), (1, 2)]
    np.testing.assert_allclose(res.D, expected, atol=1e-12)


def test_table_and_decisions():
    res = solve_minimax_regret(L, U, W, 2)
    np.testing.assert_allclose(res.worst_scores, [0.5333, 0.6333, 0.6667], atol=1e-4)
    np.testing.assert_allclose(res.mid_scores, [0.6667, 0.7667, 0.7833], atol=1e-4)
    np.testing.assert_allclose(res.regrets, [0.3, 0.1, 0.2], atol=1e-12)
    assert res.best_set == (0, 2)
    assert solve_maximin(L, W, 2)[0] == (1, 2)
    assert solve_midpoint(L, U, W, 2)[0] == (1, 2)


def test_separate_bound():
    v = separate_difference((0, 2), (1, 2), L, U, W)
    assert Fraction(v).limit_denominator(100) == Fraction(-4, 15)
    assert v <= -0.1 + 1e-12
