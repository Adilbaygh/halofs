"""Software check: direct enumeration of all vertices of the interval box.
For small problems only (p*m <= ~16)."""

from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np

from .coverage import feasible_sets


def box_vertices(L: np.ndarray, U: np.ndarray, max_entries: int = 16) -> np.ndarray:
    """All 2^(p*m) assignments of an end point (L or U) to every entry, with shape (2^(p*m), p, m).

    These are the vertices of the box, but an entry with L = U gives the same matrix for both of its end points,
    so the number of distinct vertices is 2 to the power of the number of entries with L != U (Table S3).
    """
    p, m = L.shape
    if p * m > max_entries:
        raise ValueError(f"p*m={p*m} is too large (limit {max_entries})")
    bits = np.array(list(product([0, 1], repeat=p * m)), dtype=bool).reshape(-1, p, m)
    return np.where(bits, U[None], L[None])


def _scores(V: np.ndarray, S: Sequence[int], w: np.ndarray) -> np.ndarray:
    return V[:, :, list(S)].max(axis=2) @ w


def brute_difference(S, T, L, U, w) -> float:
    V = box_vertices(L, U)
    return float((_scores(V, S, w) - _scores(V, T, w)).min())


def brute_regrets(L: np.ndarray, U: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Direct computation of eq. (5): R(S) = max_A [V(A) - F_A(S)]."""
    V = box_vertices(L, U)
    sets = feasible_sets(L.shape[1], k)
    S_scores = np.stack([_scores(V, S, w) for S in sets], axis=1)  # (n_vert, N)
    best = S_scores.max(axis=1, keepdims=True)
    return (best - S_scores).max(axis=0)
