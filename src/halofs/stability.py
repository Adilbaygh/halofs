"""Section 2.2: baseline Top-k selection and the group selection frequency pi_g(k)."""

from __future__ import annotations

import numpy as np

from .preprocessing import make_imputer, observed_fraction
from .relevance import normalized_relevance, observed_bins
from .resampling import block_bootstrap


def baseline_selection_frequency(X: np.ndarray, y: np.ndarray, blocks: np.ndarray,
                                 reps: list[int], k: int, B: int, n_bins: int,
                                 seed: int = 0) -> np.ndarray:
    """Baseline selection frequency: H_b = Top_k{q^(b)_{j_g} r^(b)_{j_g}}, pi_g = (1/B) sum_b 1{g in H_b}.

    Groups and representatives are kept fixed. Ties go to the smaller g (stable sort).
    """
    rng = np.random.default_rng(seed)
    m = len(reps)
    counts = np.zeros(m)
    for _ in range(B):
        idx = block_bootstrap(blocks, y, rng)
        Xb = X[idx][:, reps]
        q = observed_fraction(Xb)
        Xi = make_imputer("median").fit_transform(Xb)
        r = normalized_relevance(Xi, y[idx], n_bins, observed_bins(Xb, n_bins))
        score = q * r
        top = np.argsort(-score, kind="stable")[:k]
        counts[top] += 1
    return counts / B
