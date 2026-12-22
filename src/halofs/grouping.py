"""Section 2.2: Spearman distance and complete-linkage clustering."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr


def spearman_abs(X: np.ndarray) -> np.ndarray:
    """|rho_jl|; constant columns get zero throughout, varying columns have diagonal 1 (see Section 2.2)."""
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    # A repeated non-integer value can have a nonzero floating-point std.
    # Exclude constant and empty columns before calling scipy.stats.spearmanr.
    observed = ~np.isnan(X)
    lower = np.min(X, axis=0, where=observed, initial=np.inf)
    upper = np.max(X, axis=0, where=observed, initial=-np.inf)
    varying = np.flatnonzero(upper > lower)
    rho = np.zeros((p, p))
    if varying.size > 1:
        data = X if varying.size == p else X[:, varying]
        r = np.asarray(spearmanr(data, nan_policy="omit").statistic, dtype=float)
        if varying.size == 2:  # SciPy returns a single off-diagonal coefficient.
            value = r.item()
            r = np.array([[1.0, value], [value, 1.0]])
        rho[np.ix_(varying, varying)] = np.nan_to_num(np.abs(r), nan=0.0)
    rho[varying, varying] = 1.0
    return rho


def pairwise_spearman_abs(X: np.ndarray, min_pairs: int = 20) -> np.ndarray:
    """|rho_jl| from pairwise complete observations (for data with NaN).

    On median-imputed data the correlation is shrunk towards zero (the imputed
    values are all equal), so grouping is based on the observed pairs.
    If there are fewer than min_pairs common observations, rho = 0 (the pair is not grouped); a trait that is
    constant on the common observations also gives rho = 0 (np.ptp: a repeated non-integer value can have a nonzero
    floating-point std, and scipy.stats.spearmanr would warn and return NaN).
    """
    p = X.shape[1]
    rho = np.eye(p)
    for j in range(p):
        for l in range(j + 1, p):
            m = ~np.isnan(X[:, j]) & ~np.isnan(X[:, l])
            if m.sum() >= min_pairs and np.ptp(X[m, j]) > 0 and np.ptp(X[m, l]) > 0:
                rho[j, l] = rho[l, j] = abs(float(spearmanr(X[m, j], X[m, l]).statistic))
            else:
                rho[j, l] = rho[l, j] = 0.0
    return np.nan_to_num(rho, nan=0.0)


def cluster_features(X: np.ndarray, cut: float, corr: np.ndarray | None = None) -> list[list[int]]:
    """Spearman distance d_jl = 1 - |rho_jl|; the groups {G_1..G_m} form a partition of {0..p-1}.

    cut = 1 - tau_rho: |rho| >= tau_rho for all pairs within a group (complete linkage).
    If corr is given (for example pairwise_spearman_abs), it is used.
    """
    p = X.shape[1]
    if p == 1:
        return [[0]]
    d = 1.0 - (spearman_abs(X) if corr is None else corr)
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="complete")
    lab = fcluster(Z, t=cut, criterion="distance")
    groups: dict[int, list[int]] = {}
    for j, g in enumerate(lab):
        groups.setdefault(g, []).append(j)
    return sorted(groups.values(), key=lambda g: g[0])
