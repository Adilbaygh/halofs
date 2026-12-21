"""Salt tolerance classes: eq. (1) and species with a single admissible class (Section 2.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def possible_classes(L_i: float, U_i: float, thresholds: list[float]) -> set[int]:
    """Eq. (1): Y_i = {c : [L_i, U_i] ∩ [tau_{c-1}, tau_c) != ∅}, c = 1..C.

    thresholds -- interior thresholds tau_1 < ... < tau_{C-1}; tau_0=-inf, tau_C=+inf.
    """
    tau = [-np.inf, *thresholds, np.inf]
    if np.any(np.diff(tau) <= 0):
        raise ValueError("Class thresholds must be strictly increasing")
    return {c for c in range(1, len(tau)) if L_i < tau[c] and U_i >= tau[c - 1]}


def assign_labels(df: pd.DataFrame, thresholds: list[float],
                  lo: str = "L", hi: str = "U") -> pd.DataFrame:
    """Only species with a single admissible class (|Y_i| = 1) enter the main training set."""
    sets = [possible_classes(a, b, thresholds) for a, b in zip(df[lo], df[hi])]
    out = df.copy()
    out["class_set"] = sets
    out["label"] = [next(iter(s)) if len(s) == 1 else np.nan for s in sets]
    labelled = out.dropna(subset=["label"]).astype({"label": int})
    if labelled["label"].nunique() < 2:
        raise ValueError("At least two classes are required for the supervised experiment (Section 2.1)")
    return labelled
