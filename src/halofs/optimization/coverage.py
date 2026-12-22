"""Coverage function (eq. (4)) and the feasible set of decisions F_k.

Convention: the coefficient matrix A has shape (p, m);
row j -- original trait, column g -- group (its representative trait). Indices start at 0.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

import numpy as np


def is_integer(x) -> bool:
    """True for a Python or NumPy integer; False for a boolean, a float or anything else."""
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def as_group_tuple(S) -> tuple:
    """A selection S as a tuple: any iterable of group indices, such as a tuple, a list or a NumPy array.

    A string, a bytes object, a scalar or a 0-d array is not a selection and raises ValueError (RULES.md, rule 26);
    the caller checks the indices themselves. An empty tuple is returned unchanged (no selection).
    """
    if isinstance(S, (str, bytes)):
        raise ValueError(f"S must be an iterable of group indices, not {type(S).__name__}")
    try:
        return tuple(S)
    except TypeError:
        raise ValueError(f"S must be an iterable of group indices: {S!r}") from None


def feasible_sets(m: int, k: int) -> list[tuple[int, ...]]:
    """Feasible set F_k = {S subset {0..m-1} : |S| = k}, in lexicographic order.

    k and m must be integers (a boolean or a float such as 2.0 is rejected, RULES.md, rule 26) with 1 <= k <= m.
    """
    if not (is_integer(m) and is_integer(k)):
        raise ValueError(f"k and m must be integers, k={k!r}, m={m!r}")
    if not 1 <= k <= m:
        raise ValueError(f"1 <= k <= m is required, k={k}, m={m}")
    return list(combinations(range(int(m)), int(k)))


def row_max(M: np.ndarray, idx: Iterable[int]) -> np.ndarray:
    """Row-wise maximum over the columns idx; 0 for an empty idx, as in eqs. (7)-(9)."""
    idx = list(idx)
    if not idx:
        return np.zeros(M.shape[0])
    return M[:, idx].max(axis=1)


def coverage_score(A: np.ndarray, S: Sequence[int], w: np.ndarray) -> float:
    """Eq. (4): F_A(S) = sum_j w_j max_{g in S} a_jg,  F_A(empty) = 0."""
    return float(np.asarray(w) @ row_max(np.asarray(A, dtype=float), S))


def default_weights(p: int) -> np.ndarray:
    """Default choice: w_j = 1/p."""
    return np.full(p, 1.0 / p)
