"""Stability index of Nogueira, Sechidis and Brown (2018) (Section 4) and the
correlation-aware measure of Sechidis et al. (2020).

The trait universe d is the number of columns of the indicator matrix. Supplementary Table S7
reports two variants: d = 6 (all original traits; a trait that fails the q_min filter is never selected
and its column is zero) and d = 5 (the candidate traits that pass the filter; used in the manuscript).
"""

from __future__ import annotations

import numpy as np


def nogueira_stability(Z: np.ndarray) -> float:
    """Z -- (B_e, d) matrix of selection indicators. NaN unless 0 < k_bar < d."""
    Z = np.asarray(Z, dtype=float)
    Be, d = Z.shape
    if Be < 2:
        raise ValueError("B_e must be > 1")
    p_hat = Z.mean(axis=0)
    s2 = Be / (Be - 1) * p_hat * (1 - p_hat)
    k_bar = p_hat.sum()
    if not 0 < k_bar < d:
        return float("nan")  # zero denominator: reported separately
    return float(1 - s2.mean() / ((k_bar / d) * (1 - k_bar / d)))


def sechidis_stability(Z: np.ndarray, C: np.ndarray) -> float:
    """Sechidis, Papangelou, Nogueira, Weatherall, Brown (2020), definition as in the stabm package:

        Phi = 1 - tr(C S) / tr(C Sigma),

    S_ij = m/(m-1) (h_ij/m - h_i h_j / m^2) -- sample covariance of the selection indicators,
    Sigma -- covariance expected when sets of the same size are selected at random:
        Sigma_ii = q/(m d) (1 - q/(m d)),
        Sigma_ij = ((1/m) sum_b |V_b|^2 - q/m) / (d^2 - d) - q^2 / (m^2 d^2),  i != j,
    q = sum_b |V_b|, m -- number of sets, d -- number of traits. C -- trait similarity
    matrix (diagonal 1). With C = I, Phi equals the Nogueira index.
    """
    Z = np.asarray(Z, dtype=float)
    C = np.asarray(C, dtype=float)
    m, d = Z.shape
    if m < 2:
        raise ValueError("at least two sets are required")
    if C.shape != (d, d):
        raise ValueError("C must have shape (d, d)")
    h = Z.sum(axis=0)
    S = m / (m - 1) * (Z.T @ Z / m - np.outer(h, h) / m ** 2)
    q = h.sum()
    sizes = Z.sum(axis=1)
    off = ((sizes ** 2).mean() - q / m) / (d * d - d) - q ** 2 / (m ** 2 * d ** 2)
    Sigma = np.full((d, d), off)
    np.fill_diagonal(Sigma, q / (m * d) * (1 - q / (m * d)))
    den = float(np.trace(C @ Sigma))
    if den <= 0:
        return float("nan")
    return float(1 - np.trace(C @ S) / den)


def similarity_matrix(abs_rho: np.ndarray, threshold: float) -> np.ndarray:
    """C: pairs with |rho| >= threshold are similar (C_ij = |rho_ij|), all others 0; diagonal 1.

    stabm rule: values below the threshold are set to 0. 06_experiments.py uses threshold = tau_rho of
    the run (0.5 in the main analysis, as in the manuscript; the row's tau_rho in the grouping sweep of
    Table S4), i.e. traits that can fall into the same group are interchangeable.
    """
    C = np.where(np.asarray(abs_rho, dtype=float) >= threshold, abs_rho, 0.0)
    np.fill_diagonal(C, 1.0)
    return C


def indicators(selections: list[list[int]], d: int) -> np.ndarray:
    Z = np.zeros((len(selections), d))
    for b, sel in enumerate(selections):
        Z[b, list(sel)] = 1
    return Z


def group_indicators(selections: list[list[int]], ref_groups: list[list[int]]) -> np.ndarray:
    """Group-level indicators: each selected ORIGINAL trait is mapped to its (fixed) reference
    group from the full data. Group numbers from different folds are not compared with each
    other -- the matching goes through the trait name. ValueError if a trait that is not in
    any reference group is selected.
    """
    where = {int(j): g for g, G in enumerate(ref_groups) for j in G}
    Z = np.zeros((len(selections), len(ref_groups)))
    for b, sel in enumerate(selections):
        for j in sel:
            if int(j) not in where:
                raise ValueError(f"trait {j} is not in the reference groups")
            Z[b, where[int(j)]] = 1
    return Z
