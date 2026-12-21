"""Regret bound that depends on the interval width (eq. (12))."""

from __future__ import annotations

import numpy as np


def midpoint_and_halfwidth(L: np.ndarray, U: np.ndarray, w: np.ndarray):
    """A_mid, e and eps_bar = sum_j w_j max_g e_jg, as used in eq. (12)."""
    L = np.asarray(L, dtype=float)
    U = np.asarray(U, dtype=float)
    a_mid = (L + U) / 2.0
    e = (U - L) / 2.0
    eps_bar = float(np.asarray(w) @ e.max(axis=1))
    return a_mid, e, eps_bar


def regret_upper_bound(L: np.ndarray, U: np.ndarray, w: np.ndarray) -> float:
    """Eq. (12): R* <= R(S_mid) <= 2 * eps_bar."""
    return 2.0 * midpoint_and_halfwidth(L, U, w)[2]
