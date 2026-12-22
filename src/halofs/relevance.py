"""Section 2.2: normalized mutual-information relevance r_j and the group representative."""

from __future__ import annotations

import numpy as np


def fit_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile edges on the training part (discretization)."""
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.array([])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return edges


def observed_bins(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Quantile edges for each column, computed ONLY from the observed values (before imputation).

    If the quantiles are taken from the imputed column, a trait with observed fraction below 0.5
    (for example, under median imputation) gets coinciding 25/50/75 % quantiles, which np.unique
    merges -- 2 intervals remain instead of n_bins = 4. The edges are therefore taken from the matrix
    before imputation and then applied to the imputed values (revision of 4 December 2026).
    """
    return [fit_bins(X[:, j], n_bins) for j in range(X.shape[1])]


def entropy(y: np.ndarray) -> float:
    _, cnt = np.unique(y, return_counts=True)
    pr = cnt / cnt.sum()
    return float(-(pr * np.log(pr)).sum())


def mutual_information(xd: np.ndarray, y: np.ndarray) -> float:
    """Mutual information I(X;Y) = sum p(v,c) log p(v,c)/(p(v)p(c)); terms with p(v,c) = 0 are 0."""
    n = len(y)
    vs, vi = np.unique(xd, return_inverse=True)
    cs, ci = np.unique(y, return_inverse=True)
    joint = np.zeros((len(vs), len(cs)))
    np.add.at(joint, (vi, ci), 1.0)
    joint /= n
    pv = joint.sum(axis=1, keepdims=True)
    pc = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pv @ pc)[nz])).sum())


def normalized_relevance(X: np.ndarray, y: np.ndarray, n_bins: int,
                         bins: list[np.ndarray] | None = None) -> np.ndarray:
    """Normalized relevance r_j = I(X_j;Y) / H(Y) in [0, 1]. X must be imputed (no NaN).

    bins -- edges from the observed values before imputation (observed_bins);
    if not given, the edges are taken from X itself (correct only for fully observed data).
    """
    H = entropy(y)
    if H <= 0:
        raise ValueError("H(Y) > 0 is required (at least two classes)")
    r = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        edges = bins[j] if bins is not None else fit_bins(X[:, j], n_bins)
        if edges.size == 0 or np.nanmin(X[:, j]) == np.nanmax(X[:, j]):
            continue  # constant trait (exact test: np.nanstd of a repeated 0.1 is about 1e-17): information 0
        r[j] = mutual_information(np.digitize(X[:, j], edges), y) / H
    return np.clip(r, 0.0, 1.0)


def representatives(groups: list[list[int]], q: np.ndarray, r: np.ndarray) -> list[int]:
    """Representative: j_g in argmax_{j in G_g} q_j r_j; ties go to the smaller index (predefined order)."""
    reps = []
    for G in groups:
        score = q[G] * r[G]
        reps.append(G[int(np.argmax(score))])  # argmax returns the first maximum
    return reps
