"""Preprocessing learned only on the training part, and the observed fraction q_j."""

from __future__ import annotations

import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer


def observed_fraction(X: np.ndarray) -> np.ndarray:
    """Observed fraction q_j = (1/n_tr) sum_i m_ij, where m_ij = 1 if the value is observed."""
    return (~np.isnan(X)).mean(axis=0)


def log_transform_mask(X: np.ndarray, skew_threshold: float = 1.0) -> np.ndarray:
    """Detect positive, strongly skewed traits (on the training part)."""
    from scipy.stats import skew
    mask = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        col = X[~np.isnan(X[:, j]), j]
        if col.size > 2 and np.all(col > 0) and abs(skew(col)) > skew_threshold:
            mask[j] = True
    return mask


def apply_log(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Natural logarithm of the columns in mask, on a float copy (the logarithms of an integer array would
    otherwise be truncated to integers); the input is not changed."""
    X = np.array(X, dtype=float, copy=True)
    X[:, mask] = np.log(X[:, mask])
    return X


def make_imputer(method: str, seed: int = 0):
    """Imputation method. The class label is NOT used as an input."""
    if method == "median":
        return SimpleImputer(strategy="median", keep_empty_features=True)
    if method == "knn":
        return KNNImputer(n_neighbors=5, keep_empty_features=True)
    if method == "iterative":
        return IterativeImputer(random_state=seed, max_iter=10, keep_empty_features=True)
    raise ValueError(f"Unknown imputation method: {method}")


def mask_extra(X: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Scenarios (Section 2.2): hide an extra fraction frac of the observed values."""
    if frac <= 0:
        return X
    X = X.copy()
    obs = np.argwhere(~np.isnan(X))
    n_hide = int(round(frac * len(obs)))
    if n_hide:
        pick = obs[rng.choice(len(obs), n_hide, replace=False)]
        X[pick[:, 0], pick[:, 1]] = np.nan
    return X


def filter_min_observed(X: np.ndarray, q_min: float) -> np.ndarray:
    """Drop traits with too few observations; returns the indices of the kept columns."""
    return np.flatnonzero(observed_fraction(X) >= q_min)
