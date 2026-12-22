"""Floating-point near-ties in R follow the documented tie rule (RULES.md, rule 15)."""
import numpy as np

from halofs.optimization.minimax import _argmin_regret


def test_rounding_level_differences_count_as_ties():
    r = np.array([np.nextafter(0.4, 1.0), 0.4, 0.5])
    mid = np.array([0.9, 0.1, 0.0])
    assert _argmin_regret(r, mid) == 0  # equal up to rounding: the larger midpoint score wins
    r[0] = 0.4 + 2e-10                  # far above the tolerance: a real difference is kept
    assert _argmin_regret(r, mid) == 1


def test_ties_use_midpoint_then_group_order():
    r = np.array([0.3, 0.3, 0.3])
    assert _argmin_regret(r, np.array([0.2, 0.5, 0.5])) == 1
