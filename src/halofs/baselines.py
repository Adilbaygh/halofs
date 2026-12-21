"""Section 4: comparison methods (all traits, mRMR, group-constrained mRMR, random)."""

from __future__ import annotations

import numpy as np

from .preprocessing import make_imputer
from .relevance import fit_bins, mutual_information


def all_features(p: int) -> list[int]:
    return list(range(p))


def random_subset(p: int, k: int, rng: np.random.Generator) -> list[int]:
    return sorted(rng.choice(p, size=k, replace=False).tolist())


def mrmr(X: np.ndarray, y: np.ndarray, k: int, n_bins: int = 5) -> list[int]:
    """Peng et al. (2005): greedy selection with the MID criterion."""
    Xi = make_imputer("median").fit_transform(X)
    # quantile edges from the observed values (same rule as relevance.observed_bins)
    D = np.column_stack([np.digitize(Xi[:, j], fit_bins(X[:, j], n_bins))
                         for j in range(Xi.shape[1])])
    rel = np.array([mutual_information(D[:, j], y) for j in range(D.shape[1])])
    sel = [int(np.argmax(rel))]
    while len(sel) < k:
        best, best_val = None, -np.inf
        for j in range(D.shape[1]):
            if j in sel:
                continue
            red = np.mean([mutual_information(D[:, j], D[:, s]) for s in sel])
            if rel[j] - red > best_val:
                best, best_val = j, rel[j] - red
        sel.append(best)
    return sorted(sel)


def mrmr_groups(X: np.ndarray, y: np.ndarray, rep_columns: list[int], k: int,
                n_bins: int = 5) -> list[int]:
    """Group-constrained mRMR (mRMR-G): exactly k representatives are selected by the MID criterion
    from the SAME representatives as in the interval methods (one representative trait j_g per group),
    hence exactly k distinct groups. Returns: ORIGINAL column indices of the selected representatives.

    Plain mrmr() selects k TRAITS; if two of them fall into the same group, the number of distinct
    groups covered is less than k (manuscript, Section 4).
    """
    rep_columns = [int(c) for c in rep_columns]
    if not 1 <= k <= len(rep_columns):
        raise ValueError(f"k={k}, number of representatives: {len(rep_columns)}")
    sel = mrmr(X[:, rep_columns], y, k, n_bins)
    return sorted(rep_columns[j] for j in sel)
