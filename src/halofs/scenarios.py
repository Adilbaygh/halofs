"""Section 2.2: scenario coefficients (eq. (2)) and interval bounds (eq. (3))."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .grouping import spearman_abs
from .preprocessing import make_imputer, mask_extra, observed_fraction
from .relevance import normalized_relevance, observed_bins
from .resampling import block_bootstrap


@dataclass
class IntervalModel:
    L: np.ndarray            # (p, m) lower bounds l_jg
    U: np.ndarray            # (p, m) upper bounds u_jg
    scenarios: np.ndarray    # (B_s, p, m) all a^(b)
    meta: list[dict]         # for each scenario: resample, imputer, extra_mask


def scenario_coefficients(Xs: np.ndarray, ys: np.ndarray, reps: list[int], pi: np.ndarray,
                          imputer: str, n_bins: int, seed: int, ablate: tuple = ()) -> np.ndarray:
    """Eq. (2): a_jg = q_{j_g} r_{j_g} pi_g |rho_{j, j_g}|, 0 <= a_jg <= 1.

    ablate -- ablation experiment: the factors "q", "r", "rho" are replaced by 1
    ("pi" is replaced in pipeline.fit_selector). If "rho" is removed, all rows of column g
    get the same value q r pi (traits that the group does not cover are no longer distinguished).
    """
    return assemble_coefficients(*coefficient_components(Xs, ys, imputer, n_bins, seed), reps, pi, ablate)


def coefficient_components(Xs: np.ndarray, ys: np.ndarray, imputer: str, n_bins: int, seed: int):
    """Parts of eq. (2) that do not depend on k: q, the imputed matrix Xi, r, |rho|.

    A trait whose observed values are all equal keeps that value in its imputed entries (RULES.md, rule 11): the
    iterative imputer can return values that differ from it in the last digits, which r and |rho| would then treat
    as signal. The median and 5-nearest-neighbour imputers already return the observed value.
    """
    Xs = np.asarray(Xs, dtype=float)
    q = observed_fraction(Xs)
    Xi = make_imputer(imputer, seed).fit_transform(Xs)
    observed = ~np.isnan(Xs)
    lo = np.min(Xs, axis=0, where=observed, initial=np.inf)
    hi = np.max(Xs, axis=0, where=observed, initial=-np.inf)
    single = lo == hi   # one distinct observed value (an unobserved trait has lo = inf, hi = -inf)
    if single.any():
        Xi[:, single] = lo[single]
    r = normalized_relevance(Xi, ys, n_bins, observed_bins(Xs, n_bins))  # edges from the observed values
    rho = spearman_abs(Xi)
    return q, Xi, r, rho


def assemble_coefficients(q: np.ndarray, Xi: np.ndarray, r: np.ndarray, rho: np.ndarray,
                          reps: list[int], pi: np.ndarray, ablate: tuple = ()) -> np.ndarray:
    """Eq. (2): a_jg = q_{j_g} r_{j_g} pi_g |rho_{j, j_g}| (same as scenario_coefficients)."""
    p = Xi.shape[1]
    A = np.zeros((p, len(reps)))
    for g, jg in enumerate(reps):
        if q[jg] == 0 or np.ptp(Xi[:, jg]) == 0:
            continue  # representative is constant or unobserved: the whole column is zero
        qq = 1.0 if "q" in ablate else q[jg]
        rr = 1.0 if "r" in ablate else r[jg]
        rh = np.ones(p) if "rho" in ablate else rho[:, jg]
        A[:, g] = qq * rr * pi[g] * rh
    return np.clip(A, 0.0, 1.0)


def build_intervals(X: np.ndarray, y: np.ndarray, blocks: np.ndarray, reps: list[int],
                    pi: np.ndarray, n_resamples: int, imputers: list[str],
                    extra_mask: list[float], eta: float, n_bins: int,
                    seed: int = 0, ablate: tuple = ()) -> IntervalModel:
    """Eq. (3): l = max{0, min_b a - eta}, u = min{1, max_b a + eta}."""
    rng = np.random.default_rng(seed)
    mats, meta = [], []
    for b in range(n_resamples):
        idx = block_bootstrap(blocks, y, rng)
        for imp, frac in product(imputers, extra_mask):
            Xs = mask_extra(X[idx], frac, rng)
            mats.append(scenario_coefficients(Xs, y[idx], reps, pi, imp, n_bins, seed + b, ablate))
            meta.append({"resample": b, "imputer": imp, "extra_mask": frac})
    S = np.stack(mats)
    L = np.maximum(0.0, S.min(axis=0) - eta)
    U = np.minimum(1.0, S.max(axis=0) + eta)
    return IntervalModel(L, U, S, meta)
