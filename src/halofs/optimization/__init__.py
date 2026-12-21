"""Optimization core: from the feasible set F_k through eqs. (4)-(12) to the complexity O(N_k^2 p k)."""

from .coverage import coverage_score, feasible_sets
from .exact_diff import exact_difference, separate_difference
from .minimax import MinimaxResult, solve_minimax_regret, solve_maximin, solve_midpoint
from .bounds import midpoint_and_halfwidth, regret_upper_bound

__all__ = [
    "coverage_score",
    "feasible_sets",
    "exact_difference",
    "separate_difference",
    "MinimaxResult",
    "solve_minimax_regret",
    "solve_maximin",
    "solve_midpoint",
    "midpoint_and_halfwidth",
    "regret_upper_bound",
]
