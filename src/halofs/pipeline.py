"""Full pipeline of the exact solution algorithm (Section 3.3); the step numbers below are this module's own.

All steps are run ONLY on the training part; the outer test part stays hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grouping import cluster_features, pairwise_spearman_abs
from .optimization import (MinimaxResult, regret_upper_bound, solve_maximin,
                           solve_midpoint, solve_minimax_regret)
from .optimization.coverage import default_weights
from .preprocessing import (apply_log, filter_min_observed, log_transform_mask,
                            make_imputer, observed_fraction)
from .relevance import normalized_relevance, observed_bins, representatives
from .scenarios import IntervalModel, build_intervals
from .stability import baseline_selection_frequency


@dataclass
class FittedSelector:
    kept: np.ndarray                 # original columns that pass the q_min filter
    log_mask: np.ndarray
    groups: list[list[int]]          # indices within kept
    reps: list[int]                  # representatives j_g (indices within kept)
    pi: np.ndarray
    intervals: IntervalModel
    result: MinimaxResult
    k: int
    extras: dict = field(default_factory=dict)

    def features(self, which: str = "minimax") -> list[int]:
        """ORIGINAL column indices of the selected representatives."""
        S = {"minimax": self.result.best_set,
             "maximin": self.extras["maximin_set"],
             "midpoint": self.extras["midpoint_set"]}[which]
        return [int(self.kept[self.reps[g]]) for g in S]

    def group_set(self, features: list[int]) -> tuple[int, ...] | None:
        """Original columns -> the set of their groups; None if a column did not pass the q_min filter."""
        pos = {int(f): i for i, f in enumerate(self.kept)}
        out = set()
        for f in features:
            if int(f) not in pos:
                return None
            j = pos[int(f)]
            out.add(next(g for g, G in enumerate(self.groups) if j in G))
        return tuple(sorted(out))


def fit_groups(X: np.ndarray, cfg: dict):
    """Steps 1-2: q_min filter, log transform and groups (on the training part only).

    Returns: kept, log_mask, Xk (log-transformed, NaNs kept), groups.
    """
    c = cfg["selection"]
    kept = filter_min_observed(X, c["q_min"])
    Xk = X[:, kept]
    log_mask = log_transform_mask(Xk, c.get("skew_threshold", 1.0)) if c.get("log_transform", True) \
        else np.zeros(Xk.shape[1], dtype=bool)
    Xk = apply_log(Xk, log_mask)
    cut = 1.0 - c["tau_rho"] if "tau_rho" in c else c["cluster_cut"]
    if c.get("grouping_corr", "pairwise") == "pairwise":
        groups = cluster_features(Xk, cut, pairwise_spearman_abs(Xk, c.get("min_pairs", 20)))
    else:  # old variant: based on median-imputed data
        groups = cluster_features(make_imputer("median").fit_transform(Xk), cut)
    return kept, log_mask, Xk, groups


def n_groups(X: np.ndarray, cfg: dict) -> int:
    """Number of groups m in the training part (the upper bound for k)."""
    return len(fit_groups(X, cfg)[3])


def fit_selector(X: np.ndarray, y: np.ndarray, blocks: np.ndarray, k: int,
                 cfg: dict, seed: int = 0) -> FittedSelector:
    c = cfg["selection"]
    # 1-2. Sufficiently observed traits, log transform, groups
    kept, log_mask, Xk, groups = fit_groups(X, cfg)
    m = len(groups)
    if not 1 <= k <= m:
        raise ValueError(f"k={k}, but the number of groups is m={m}")
    # Representatives: r on median-imputed values, quantile edges from the observed values
    Xmed = make_imputer("median").fit_transform(Xk)
    q = observed_fraction(Xk)
    r = normalized_relevance(Xmed, y, c["n_bins"], observed_bins(Xk, c["n_bins"]))
    reps = representatives(groups, q, r)
    # 3. pi_g and scenarios
    ablate = tuple(c.get("ablate", ()))
    pi = baseline_selection_frequency(Xk, y, blocks, reps, k, c["B_baseline"], c["n_bins"], seed)
    if "pi" in ablate:
        pi = np.ones_like(pi)
    sc = cfg["scenarios"]
    iv = build_intervals(Xk, y, blocks, reps, pi, sc["n_resamples"], sc["imputers"],
                         sc["extra_mask"], sc["eta"], c["n_bins"], seed + 1, ablate=ablate)
    # 4-6. L, U and the exact minimax regret
    p = Xk.shape[1]
    w = default_weights(p)
    res = solve_minimax_regret(iv.L, iv.U, w, k)
    S_low, _ = solve_maximin(iv.L, w, k)
    S_mid, _ = solve_midpoint(iv.L, iv.U, w, k)
    extras = {"maximin_set": S_low, "midpoint_set": S_mid,
              "regret_bound_2eps": regret_upper_bound(iv.L, iv.U, w), "w": w}
    return FittedSelector(kept, log_mask, groups, reps, pi, iv, res, k, extras)
