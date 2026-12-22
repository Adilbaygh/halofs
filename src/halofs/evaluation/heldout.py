"""Actual decision loss on independent scenarios (from the outer test part).

The selection is made on the box U = [L, U] of the training part, so R(S) on that
same box favours the minimax method by construction. Here, for the evaluation, new
scenarios a^(b) are built from the species of the TEST part (the training groups,
representatives, pi and log transform are kept):

    reg_b(S) = max_{|T| = k} F_{A^(b)}(T) - F_{A^(b)}(S),

and the mean and the maximum over the scenarios are returned. Both functions check their inputs as the
solvers do (RULES.md, rule 26): finite scenario matrices of shape (B, p, m) with entries in [0, 1], valid
weights, an integer budget k and, for box_coverage, a finite box 0 <= L <= U <= 1 of shape (p, m).
"""

from __future__ import annotations

import numpy as np

from ..optimization.coverage import as_group_tuple, coverage_score, feasible_sets, is_integer
from ..optimization.minimax import check_tolerance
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


def _check_scenarios(scen) -> np.ndarray:
    """Scenario matrices a^(b): a finite array of shape (B, p, m), B, p, m >= 1, with entries in [0, 1]
    (the coefficients (2) are clipped to [0, 1])."""
    scen = np.asarray(scen, dtype=float)
    if scen.ndim != 3 or 0 in scen.shape:
        raise ValueError("scenarios must have the shape (B, p, m) with B, p, m >= 1")
    if not np.isfinite(scen).all():
        raise ValueError("scenarios must be finite")
    if scen.min() < 0 or scen.max() > 1:
        raise ValueError("scenario coefficients must lie in [0, 1]")
    return scen


def heldout_regret(scen: np.ndarray, S: tuple[int, ...] | None, k: int,
                   w: np.ndarray, relative: bool = False) -> tuple[float, float]:
    """(mean, max) of reg_b(S); NaN if S is None or empty (no selection, as in the published results).

    relative=True: reg_b(S) / max_T F_b(T) -- scale-free relative loss (in the ablation the
    definition of the coefficients changes, so absolute values are not comparable).
    S must hold at most k distinct integer group indices of 0..m-1, as in regret_of; a tuple, a list or a NumPy
    array of them (np.array([0]) is the selection {0}, not an empty one); a scalar or a string raises ValueError.
    """
    if S is None:
        return np.nan, np.nan
    S = as_group_tuple(S)
    if not S:
        return np.nan, np.nan
    scen = _check_scenarios(scen)
    p, m = scen.shape[1:]
    sets = feasible_sets(m, k)
    w = np.asarray(w, dtype=float)
    if w.shape != (p,) or not np.isfinite(w).all() or np.any(w < 0) or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("w must hold p finite nonnegative weights that sum to 1")
    if (any(not is_integer(g) for g in S) or len(set(S)) != len(S) or len(S) > k
            or any(not 0 <= g < m for g in S)):
        raise ValueError(f"S must hold at most k = {k} distinct integer groups of 0..{m - 1}: {S}")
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
    scen = _check_scenarios(scen)
    tol = check_tolerance(tol)
    L = np.asarray(L, dtype=float)
    U = np.asarray(U, dtype=float)
    if L.shape != scen.shape[1:] or U.shape != L.shape:
        raise ValueError("L and U must have the shape (p, m) of the scenario matrices")
    if not (np.isfinite(L).all() and np.isfinite(U).all()):
        raise ValueError("L and U must be finite")
    if np.any(L > U + tol) or L.min() < -tol or U.max() > 1 + tol:
        raise ValueError("condition 0 <= L <= U <= 1 is violated")
    below = scen < L[None] - tol
    above = scen > U[None] + tol
    out = below | above
    return {"frac_inside": float((~out.reshape(len(scen), -1).any(axis=1)).mean()),
            "frac_below": float(below.mean()), "frac_above": float(above.mean()),
            "outside_by_group": out.mean(axis=(0, 1)).round(4).tolist(),
            "outside_by_trait": out.mean(axis=(0, 2)).round(4).tolist()}
