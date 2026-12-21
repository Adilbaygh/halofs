"""Theorem 1: exact difference formula that accounts for shared groups (eqs. (7)-(10)),
and the separate (conservative) bound.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .coverage import coverage_score, row_max


def row_deltas(S: Sequence[int], T: Sequence[int], L: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Eqs. (7)-(9): delta_j(S, T) for each row."""
    S_set, T_set = set(S), set(T)
    P = sorted(S_set - T_set)
    Q = sorted(T_set - S_set)
    C0 = sorted(S_set & T_set)
    x = row_max(L, P)
    y = row_max(U, Q)
    v = row_max(L, C0)
    h = row_max(U, C0)
    d_low = np.maximum(x, v) - np.maximum(y, v)
    d_high = np.maximum(x, h) - np.maximum(y, h)
    return np.minimum(d_low, d_high)


def exact_difference(S: Sequence[int], T: Sequence[int], L: np.ndarray,
                     U: np.ndarray, w: np.ndarray) -> float:
    """Eq. (10): D(S, T) = min_{A in U} [F_A(S) - F_A(T)] = sum_j w_j delta_j(S, T)."""
    return float(np.asarray(w) @ row_deltas(S, T, L, U))


def separate_difference(S: Sequence[int], T: Sequence[int], L: np.ndarray,
                        U: np.ndarray, w: np.ndarray) -> float:
    """Separate (conservative) bound: F_L(S) - F_U(T) <= D(S, T); it ignores shared groups."""
    return coverage_score(L, S, w) - coverage_score(U, T, w)
