"""Section 2.2: Spearman distance and complete-linkage clustering."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr


def spearman_abs(X: np.ndarray) -> np.ndarray:
    """|rho_jl|; correlation 0 for a constant column, 1 with itself (see Section 2.2)."""
    p = X.shape[1]
    const = np.nanstd(X, axis=0) == 0
    rho = np.eye(p)
    if p > 1:
        r = spearmanr(X, nan_policy="omit").statistic
        r = np.atleast_2d(np.asarray(r, dtype=float))
        if r.shape != (p, p):  # spearmanr returns a scalar when p == 2
            r = np.array([[1.0, float(r)], [float(r), 1.0]])
        rho = np.nan_to_num(np.abs(r), nan=0.0)
    rho[const, :] = 0.0
    rho[:, const] = 0.0
    np.fill_diagonal(rho, (~const).astype(float))
    return rho


def pairwise_spearman_abs(X: np.ndarray, min_pairs: int = 20) -> np.ndarray:
    """|rho_jl| from pairwise complete observations (for data with NaN).

    On median-imputed data the correlation is shrunk towards zero (the imputed
    values are all equal), so grouping is based on the observed pairs.
    If there are fewer than min_pairs common observations, rho = 0 (the pair is not grouped).
    """
    p = X.shape[1]
    rho = np.eye(p)
    for j in range(p):
        for l in range(j + 1, p):
            m = ~np.isnan(X[:, j]) & ~np.isnan(X[:, l])
            if m.sum() >= min_pairs and np.std(X[m, j]) > 0 and np.std(X[m, l]) > 0:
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
