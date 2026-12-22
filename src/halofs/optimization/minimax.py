"""Corollary 1 and related results: minimax regret solution (eqs. (6), (11)), certificate Gamma,
maximin rule, midpoint optimum and the exact solution algorithm (Section 3.3).
Complexity: O(N_k^2 p k).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .coverage import as_group_tuple, coverage_score, feasible_sets
from .exact_diff import exact_difference


@dataclass
class MinimaxResult:
    sets: list[tuple[int, ...]]          # all candidates in F_k
    regrets: np.ndarray                  # R(S), eq. (11)
    best_index: int
    best_set: tuple[int, ...]            # S*
    best_regret: float                   # R*
    certificate: float | None            # certificate Gamma(S*); None if there is only one decision
    worst_scores: np.ndarray             # F_L(S)
    mid_scores: np.ndarray               # F_{A_mid}(S)
    D: np.ndarray | None = field(default=None, repr=False)  # full D(S,T) (optional)


def check_tolerance(tol) -> float:
    """A tolerance must be a finite nonnegative number; a boolean is not accepted (RULES.md, rule 26)."""
    if (isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating))
            or not np.isfinite(tol) or tol < 0):
        raise ValueError("tol must be a finite nonnegative number")
    return float(tol)


def _check_inputs(L, U, w, tol: float = 1e-12):
    """Inputs of the solvers: finite L and U of the same shape p x m (p, m >= 1) with 0 <= L <= U <= 1, and p
    finite, nonnegative weights w that sum to 1 (RULES.md, rule 26). NaN would pass the comparisons silently.
    U is required; the maximin rule, which uses only L, passes L as U."""
    if U is None:
        raise ValueError("U is required for interval calculations")
    tol = check_tolerance(tol)
    L = np.asarray(L, dtype=float)
    U = np.asarray(U, dtype=float)
    if L.ndim != 2 or L.shape != U.shape:
        raise ValueError("L and U must have the same shape")
    if L.size == 0:
        raise ValueError("L and U must have at least one row (trait) and one column (group)")
    if not (np.isfinite(L).all() and np.isfinite(U).all()):
        raise ValueError("L and U must be finite")
    if np.any(L > U + tol) or L.min() < -tol or U.max() > 1 + tol:
        raise ValueError("condition 0 <= L <= U <= 1 is violated")
    w = np.asarray(w, dtype=float)
    if w.shape != (L.shape[0],) or not np.isfinite(w).all() or np.any(w < 0) or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("w must hold p finite nonnegative weights that sum to 1")
    return L, U, w


def _argmin_regret(regrets: np.ndarray, mid: np.ndarray, rtol: float = 1e-12) -> int:
    """Index of S*: smallest R; on ties, the larger midpoint score; then the predefined order.

    Regrets within rtol * max(1, |R_min|) of the minimum count as ties, so that floating-point rounding
    does not decide between subsets. A real difference below this tolerance would count as a tie as well;
    larger ones, such as 2e-10, are kept.
    """
    r = np.asarray(regrets, dtype=float)
    r_min = float(r.min())
    tied = np.flatnonzero(r <= r_min + rtol * max(1.0, abs(r_min)))
    return int(min(tied, key=lambda i: (-mid[i], i)))


def solve_minimax_regret(L: np.ndarray, U: np.ndarray, w: np.ndarray, k: int,
                         keep_matrix: bool = False, tol: float = 1e-12) -> MinimaxResult:
    """Eq. (6) with eq. (11): S* in argmin_S max_T {-D(S,T)}, with the certificate Gamma(S*)."""
    L, U, w = _check_inputs(L, U, w, tol)
    p, m = L.shape
    sets = feasible_sets(m, k)
    N = len(sets)
    mid = (L + U) / 2.0

    regrets = np.full(N, -np.inf)  # R(S) >= 0 because T = S is also considered
    gammas = np.full(N, np.inf)
    D_full = np.empty((N, N)) if keep_matrix else None
    for i, S in enumerate(sets):
        for j, T in enumerate(sets):
            d = 0.0 if i == j else exact_difference(S, T, L, U, w)
            regrets[i] = max(regrets[i], -d)
            if i != j:
                gammas[i] = min(gammas[i], d)
            if D_full is not None:
                D_full[i, j] = d

    worst = np.array([coverage_score(L, S, w) for S in sets])
    mids = np.array([coverage_score(mid, S, w) for S in sets])
    # tol above validates the box; ties in R are resolved by _argmin_regret (RULES.md, rule 15).
    best = _argmin_regret(regrets, mids)
    cert = None if N == 1 else float(gammas[best])
    return MinimaxResult(sets, regrets, best, sets[best], float(regrets[best]) + 0.0, cert,
                         worst, mids, D_full)


def solve_maximin(L: np.ndarray, w: np.ndarray, k: int) -> tuple[tuple[int, ...], float]:
    """Maximin rule: S_low in argmax_S F_L(S)."""
    L, _, w = _check_inputs(L, L, w)
    sets = feasible_sets(L.shape[1], k)
    scores = [coverage_score(L, S, w) for S in sets]
    i = int(np.argmax(scores))
    return sets[i], float(scores[i])


def solve_midpoint(L: np.ndarray, U: np.ndarray, w: np.ndarray,
                   k: int) -> tuple[tuple[int, ...], float]:
    """S_mid: exact optimum for the midpoint matrix (used in eq. (12))."""
    L, U, w = _check_inputs(L, U, w)
    mid = (L + U) / 2.0
    sets = feasible_sets(mid.shape[1], k)
    scores = [coverage_score(mid, S, w) for S in sets]
    i = int(np.argmax(scores))
    return sets[i], float(scores[i])


def regret_of(S: Sequence[int], L: np.ndarray, U: np.ndarray, w: np.ndarray, k: int) -> float:
    """Eq. (11): R(S) for a set S of at most k distinct groups, such as the groups of an mRMR subset. Then
    R(S) >= 0: a feasible k-set that contains S covers at least as much (Corollary 1)."""
    L, U, w = _check_inputs(L, U, w)
    candidates = feasible_sets(L.shape[1], k)   # checks the budget first (an integer 1 <= k <= m)
    S = as_group_tuple(S)
    if any(isinstance(g, (bool, np.bool_)) or not isinstance(g, (int, np.integer)) for g in S):
        raise ValueError("S must contain integer group indices")
    S = tuple(sorted(int(g) for g in S))
    if len(set(S)) != len(S) or len(S) > k or any(not 0 <= g < L.shape[1] for g in S):
        raise ValueError(f"S must hold at most k = {k} distinct groups of 0..{L.shape[1] - 1}: {S}")
    return max(0.0 if T == S else -exact_difference(S, T, L, U, w) for T in candidates)
