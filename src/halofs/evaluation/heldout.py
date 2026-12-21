"""Actual decision loss on independent scenarios (from the outer test part).

The selection is made on the box U = [L, U] of the training part, so R(S) on that
same box favours the minimax method by construction. Here, for the evaluation, new
scenarios a^(b) are built from the species of the TEST part (the training groups,
representatives, pi and log transform are kept):

    reg_b(S) = max_{|T| = k} F_{A^(b)}(T) - F_{A^(b)}(S),

and the mean and the maximum over the scenarios are returned.
"""

from __future__ import annotations

import numpy as np

from ..optimization.coverage import coverage_score, feasible_sets
from ..preprocessing import apply_log
from ..scenarios import build_intervals


def heldout_scenarios(fs, X_te: np.ndarray, y_te: np.ndarray, blocks_te: np.ndarray,
                      cfg: dict, n_resamples: int = 20, seed: int = 0) -> np.ndarray:
    Xk = apply_log(X_te[:, fs.kept], fs.log_mask)
    sc = cfg["scenarios"]
    iv = build_intervals(Xk, y_te, blocks_te, fs.reps, fs.pi, n_resamples, sc["imputers"],
                         [0.0], 0.0, cfg["selection"]["n_bins"], seed,
                         ablate=tuple(cfg["selection"].get("ablate", ())))
    return iv.scenarios  # (B, p, m)


def heldout_regret(scen: np.ndarray, S: tuple[int, ...] | None, k: int,
                   w: np.ndarray, relative: bool = False) -> tuple[float, float]:
    """(mean, max) of reg_b(S); NaN if S is None or empty.

    relative=True: reg_b(S) / max_T F_b(T) -- scale-free relative loss (in the ablation the
    definition of the coefficients changes, so absolute values are not comparable).
    """
    if not S:
        return np.nan, np.nan
    m = scen.shape[2]
    sets = feasible_sets(m, k)
    regs = []
    for A in scen:
        best = max(coverage_score(A, T, w) for T in sets)
        reg = best - coverage_score(A, S, w)
        regs.append((reg / best if best > 0 else 0.0) if relative else reg)
    regs = np.asarray(regs)
    return float(regs.mean()), float(regs.max())


def box_coverage(scen: np.ndarray, L: np.ndarray, U: np.ndarray, tol: float = 1e-12) -> dict:
    """Extent to which independent (test) scenario matrices fall inside the training box [L, U].

    Returns:
      frac_inside       -- fraction of matrices whose p x m coefficients all lie in the box;
      frac_below/above  -- fraction of coefficients (over all b, j, g) that lie below L /
                           above U;
      outside_by_group  -- for each group column, the fraction of coefficients outside the box;
      outside_by_trait  -- the same fraction for each row (candidate trait).
    The certificate (Gamma, R*) holds only for matrices inside this box.
    """
    scen = np.asarray(scen, dtype=float)
    below = scen < np.asarray(L)[None] - tol
    above = scen > np.asarray(U)[None] + tol
    out = below | above
    return {"frac_inside": float((~out.reshape(len(scen), -1).any(axis=1)).mean()),
            "frac_below": float(below.mean()), "frac_above": float(above.mean()),
            "outside_by_group": out.mean(axis=(0, 1)).round(4).tolist(),
            "outside_by_trait": out.mean(axis=(0, 2)).round(4).tolist()}
