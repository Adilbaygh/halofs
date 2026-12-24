"""Version 1.1.0 (peer review of December 2026): a simulation at the level of the interval box,
with lower bounds that range from zero (as in the TRY/eHALOPH data) to well above zero.

Model (fixed before the run; seed 20261223):
  groups and traits  m groups, p = 2m traits; group g has a representative row 2g and one member row 2g + 1;
                     uniform weights w_j = 1/p.
  true matrix        a_jg = c_g rho_jg with group strength c_g ~ U(0.2, 1); rho_jg = 1 for the representative row,
                     U(0.5, 0.9) for the member row and U(0, nu) for the rows of the other groups, where nu sets how
                     much the groups' coverage overlaps.
  estimate           c_hat_g = c_g + sigma_g zeta_g with sigma_g = s cbar u_g, cbar = 0.6, u_g ~ U(0.5, 1.5) (groups
                     differ in reliability) and zeta_g ~ N(0, 1).
  scenarios          a(b)_jg = clip((c_hat_g + sigma_g z_bg) clip(rho_jg + 0.05 e_bjg, 0, 1), 0, 1), b = 1..270,
                     with z, e ~ N(0, 1); the box is L = min_b a(b), U = max_b a(b) (eq. (3) with eta = 0).
                     The relative spread s sets the lower-bound level: s = 1 gives lower bounds near zero, s = 0.125
                     lower bounds near half the upper bounds.
  selectors          minimax (Corollary 1 with Theorem 1; ties as in halofs: larger midpoint score, then the order of
                     the subsets), upper-bound ranking (the k groups with the largest F_U({g}); ties by group order),
                     maximin (largest F_L(S)) and midpoint (largest F_(L+U)/2(S)); ties of the last two by the
                     order of the subsets, as in halofs.
  outcome            true regret reg(S) = max_{|T|=k} F_A(T) - F_A(S) for the true matrix A, also as a percentage of
                     max_T F_A(T); box regret R(S) of eq. (11).
Grid: m in {4, 6, 8, 10}, k in {2, 3}, nu in {0.2, 0.5}, s in {1, 0.5, 0.25, 0.125}; reps replicates per regime.
The minimax, maximin and midpoint subsets are computed by a vectorized form of eqs. (7)-(11); on the first --verify
replicates of every regime they are recomputed with halofs.optimization and the run stops on any difference.
Equal subsets there do not show that an optimum is unique, so every replicate also records how many subsets share
the optimal value of each criterion (within 1e-12; for minimax before and after its midpoint-score rule), whether
UB-rank's k-th and (k+1)-th single-group upper scores tie and whether L = 0 in every entry; the summary gives their
shares, the share of replicates in which a selector's box regret exceeds R*, and the two-sided p value of the paired
t-test behind each 95 % interval (df = replicates - 1), from which the JSON file counts the regimes with a
significant difference, unadjusted and after Holm's correction over the 64 regimes.

Run:  python scripts/22_interval_box_simulation.py [--reps 1000] [--keep FILE]
      -> results/tables/interval_box_simulation_summary.csv, interval_box_simulation.json
"""
import argparse
import itertools
import json
from itertools import combinations

import numpy as np
import pandas as pd
from _common import ROOT
from joblib import Parallel, delayed

from halofs.optimization.minimax import solve_maximin, solve_midpoint, solve_minimax_regret

SEED = 20261223
B_SCEN = 270
CBAR = 0.6
GRID = dict(m=[4, 6, 8, 10], k=[2, 3], nu=[0.2, 0.5], s=[1.0, 0.5, 0.25, 0.125])
METHODS = ["minimax", "ubrank", "maximin", "midpoint"]


def subsets(m, k):
    sets = list(combinations(range(m), k))
    M = np.zeros((len(sets), m), dtype=bool)
    for i, S in enumerate(sets):
        M[i, list(S)] = True
    return sets, M


def scores(X, M, w):
    """F_X(S) for every subset (rows of M); X >= 0, so an empty maximum is 0 as in halofs.row_max."""
    return np.where(M[:, None, :], X[None, :, :], 0.0).max(axis=2) @ w


def regrets(L, U, M, w):
    """R(S) of eq. (11) for every subset, from D(S, T) of eqs. (7)-(10)."""
    S_ = M[:, None, :]
    T_ = M[None, :, :]
    P, Q, C0 = S_ & ~T_, ~S_ & T_, S_ & T_

    def rmax(mask, X):
        return np.where(mask[..., None, :], X[None, None, :, :], 0.0).max(axis=3)
    x, y, v, h = rmax(P, L), rmax(Q, U), rmax(C0, L), rmax(C0, U)
    delta = np.minimum(np.maximum(x, v) - np.maximum(y, v), np.maximum(x, h) - np.maximum(y, h))
    D = delta @ w
    np.fill_diagonal(D, 0.0)
    return (-D).max(axis=1)


def argmin_regret(r, mid, rtol=1e-12):
    r_min = float(r.min())
    tied = np.flatnonzero(r <= r_min + rtol * max(1.0, abs(r_min)))
    mid_t = mid[tied]
    top = mid_t.max()
    return int(tied[np.flatnonzero(mid_t >= top - rtol * max(1.0, abs(top)))[0]])


def n_tied_max(x, rtol=1e-12):
    """Number of subsets whose score is within rtol of the largest (the tolerance of argmax_first)."""
    top = float(x.max())
    return int(np.count_nonzero(x >= top - rtol * max(1.0, abs(top))))


def n_tied_regret(r, mid, rtol=1e-12):
    """Number of subsets tied at the smallest R(S), and of those also tied at the largest midpoint score (the
    tolerances of argmin_regret)."""
    r_min = float(r.min())
    tied = np.flatnonzero(r <= r_min + rtol * max(1.0, abs(r_min)))
    mid_t = mid[tied]
    top = mid_t.max()
    return len(tied), int(np.count_nonzero(mid_t >= top - rtol * max(1.0, abs(top))))


def argmax_first(x, rtol=1e-12):
    """First subset (in the order of the subsets) whose score is the largest. Scores within rtol count as tied:
    the vectorized sums may differ from halofs' sums in the last bit, and the maximin scores are exactly tied when
    the lower bounds of the competing groups are zero."""
    top = float(x.max())
    return int(np.flatnonzero(x >= top - rtol * max(1.0, abs(top)))[0])


def draw(m, nu, s, rng):
    p = 2 * m
    c = rng.uniform(0.2, 1.0, m)
    rho = rng.uniform(0.0, nu, (p, m))
    for g in range(m):
        rho[2 * g, g] = 1.0
        rho[2 * g + 1, g] = rng.uniform(0.5, 0.9)
    A = c[None, :] * rho
    sig = s * CBAR * rng.uniform(0.5, 1.5, m)
    c_hat = c + sig * rng.normal(size=m)
    cs = c_hat[None, :] + sig[None, :] * rng.normal(size=(B_SCEN, m))
    rs = np.clip(rho[None, :, :] + 0.05 * rng.normal(size=(B_SCEN, p, m)), 0.0, 1.0)
    scen = np.clip(cs[:, None, :] * rs, 0.0, 1.0)
    return A, scen.min(axis=0), scen.max(axis=0)


def run_regime(ri, m, k, nu, s, reps, verify):
    sets, M = subsets(m, k)
    p = 2 * m
    w = np.full(p, 1.0 / p)
    own = np.zeros((p, m), dtype=bool)
    for g in range(m):
        own[2 * g, g] = True
    rows = []
    ties = {"minimax": 0, "maximin": 0, "midpoint": 0}
    checks_L_zero = 0
    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, ri, rep]))
        A, L, U = draw(m, nu, s, rng)
        mid = (L + U) / 2.0
        R = regrets(L, U, M, w)
        F_mid, F_L, F_A = scores(mid, M, w), scores(L, M, w), scores(A, M, w)
        idx = {"minimax": argmin_regret(R, F_mid), "maximin": argmax_first(F_L), "midpoint": argmax_first(F_mid)}
        fu = w @ U
        ub = tuple(sorted(int(g) for g in np.argsort(-fu, kind="stable")[:k]))
        idx["ubrank"] = sets.index(ub)
        fu_sorted = np.sort(fu)[::-1]
        n_mm, n_mm_final = n_tied_regret(R, F_mid)
        L_zero = bool(np.all(L == 0))
        if rep < verify:   # the package's own solvers must give the same subsets (or subsets tied with them) and R*
            checks_L_zero += int(L_zero)
            res = solve_minimax_regret(L, U, w, k)
            pkg = {"minimax": sets.index(res.best_set), "maximin": sets.index(solve_maximin(L, w, k)[0]),
                   "midpoint": sets.index(solve_midpoint(L, U, w, k)[0])}
            crit = {"minimax": -R, "maximin": F_L, "midpoint": F_mid}
            if np.max(np.abs(res.regrets - R)) > 1e-12:
                raise RuntimeError(f"R(S) differs from halofs in regime {ri}, replicate {rep}")
            for meth, i in pkg.items():
                if i != idx[meth]:
                    gap = abs(crit[meth][i] - crit[meth][idx[meth]])
                    if gap > 1e-12 or (meth == "minimax" and abs(F_mid[i] - F_mid[idx[meth]]) > 1e-12):
                        raise RuntimeError(f"{meth} differs from halofs in regime {ri}, replicate {rep}")
                    ties[meth] += 1
        best = float(F_A.max())
        pos = U > 0
        row = dict(regime=ri, m=m, k=k, nu=nu, s=s, rep=rep, best_true=best, R_star=float(R[idx["minimax"]]),
                   L_pos_share=float(np.mean(L[pos] > 0)) if pos.any() else 0.0,
                   own_L_over_U=float(np.mean(L[own] / np.where(U[own] > 0, U[own], 1.0))),
                   A_in_box_entries=float(np.mean((A >= L) & (A <= U))),
                   A_in_box=bool(np.all((A >= L) & (A <= U))),
                   L_zero=L_zero, tied_minimax=n_mm > 1, tied_minimax_final=n_mm_final > 1,
                   tied_maximin=n_tied_max(F_L) > 1, tied_midpoint=n_tied_max(F_mid) > 1,
                   tied_ubrank=bool(fu_sorted[k - 1] - fu_sorted[k] <= 1e-12 * max(1.0, abs(fu_sorted[k - 1]))))
        for meth in METHODS:
            i = idx[meth]
            row[f"set_{meth}"] = "-".join(map(str, sets[i]))
            row[f"true_{meth}"] = best - float(F_A[i])
            row[f"box_{meth}"] = float(R[i])
        rows.append(row)
    return rows, ties, checks_L_zero


def ci_t(d, level=0.95):
    from scipy import stats
    d = np.asarray(d, float)
    if np.all(d == d[0]):
        return float(d[0]), float(d[0])
    half = stats.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean() - half), float(d.mean() + half)


def p_t(d):
    """Two-sided p value of the paired t-test of mean(d) = 0 (the test behind ci_t)."""
    from scipy import stats
    d = np.asarray(d, float)
    if np.all(d == d[0]):
        return 1.0 if d[0] == 0 else 0.0
    return float(stats.ttest_1samp(d, 0.0).pvalue)


def holm(p, alpha=0.05):
    """Holm's step-down rejections at family-wise level alpha."""
    p = np.asarray(p, float)
    rej = np.zeros(len(p), dtype=bool)
    for i, j in enumerate(np.argsort(p, kind="stable")):
        if p[j] > alpha / (len(p) - i):
            break
        rej[j] = True
    return rej


def summarize(df):
    out = []
    for keys, g in df.groupby(["regime", "m", "k", "nu", "s"]):
        r = dict(zip(["regime", "m", "k", "nu", "s"], keys), reps=len(g),
                 L_pos_share=g.L_pos_share.mean(), own_L_over_U=g.own_L_over_U.mean(),
                 A_in_box_entries=g.A_in_box_entries.mean(), A_in_box=g.A_in_box.mean(), R_star=g.R_star.mean())
        for meth in METHODS:
            r[f"true_{meth}_pct"] = 100 * (g[f"true_{meth}"] / g.best_true).mean()
            r[f"box_{meth}"] = g[f"box_{meth}"].mean()
            r[f"optimal_{meth}"] = (g[f"true_{meth}"] <= 1e-12).mean()
        for meth in METHODS[1:]:
            d = 100 * (g[f"true_{meth}"] - g["true_minimax"]) / g.best_true
            lo, hi = ci_t(d)
            r[f"differs_{meth}"] = (g[f"set_{meth}"] != g["set_minimax"]).mean()
            r[f"diff_{meth}_pct"], r[f"diff_{meth}_lo"], r[f"diff_{meth}_hi"] = d.mean(), lo, hi
            r[f"minimax_better_{meth}"] = int((d > 1e-10).sum())
            r[f"minimax_worse_{meth}"] = int((d < -1e-10).sum())
        # appended columns: ties, box regret above R*, p values
        r["L_zero_share"] = g.L_zero.mean()
        for c in ("minimax", "minimax_final", "maximin", "midpoint", "ubrank"):
            r[f"tied_{c}"] = g[f"tied_{c}"].mean()
        for meth in METHODS[1:]:
            d = 100 * (g[f"true_{meth}"] - g["true_minimax"]) / g.best_true
            r[f"p_{meth}"] = p_t(d)
            r[f"box_above_{meth}"] = (g[f"box_{meth}"] > g["box_minimax"] + 1e-12).mean()
        out.append(r)
    return pd.DataFrame(out)


def regime_tests(summ, alpha=0.05):
    """Regimes in which the minimax subset had a significantly lower (better) or higher (worse) true regret than
    each selector: unadjusted (the 95 % interval excludes 0) and after Holm's correction over the regimes."""
    res = {}
    for meth in METHODS[1:]:
        d, p = summ[f"diff_{meth}_pct"].to_numpy(), summ[f"p_{meth}"].to_numpy()
        rej = holm(p, alpha)
        res[meth] = {"regimes": len(summ),
                     "unadjusted": {"minimax_better": int((summ[f"diff_{meth}_lo"] > 0).sum()),
                                    "minimax_worse": int((summ[f"diff_{meth}_hi"] < 0).sum())},
                     "holm": {"minimax_better": int((rej & (d > 0)).sum()), "minimax_worse": int((rej & (d < 0)).sum())},
                     "mean_lower_than_minimax": int((d < 0).sum())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--verify", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--keep", default=None, help="CSV file for the per-replicate results")
    ap.add_argument("--out", default="interval_box_simulation",
                    help="name of the result files in results/tables; a run with other --reps or --verify needs "
                         "another name")
    args = ap.parse_args()
    if args.out == ap.get_default("out") and (args.reps, args.verify) != (ap.get_default("reps"),
                                                                       ap.get_default("verify")):
        ap.error(f"results/tables/{args.out}.json and _summary.csv are the input of Table S16 and hold the "
                 f"complete run ({ap.get_default('reps'):,} replicates per regime, "
                 f"{ap.get_default('verify')} of them verified); write a run with other --reps or --verify to "
                 "other files with --out")
    grid = list(itertools.product(GRID["m"], GRID["k"], GRID["nu"], GRID["s"]))
    out = Parallel(n_jobs=args.jobs)(delayed(run_regime)(ri, *g, args.reps, args.verify) for ri, g in enumerate(grid))
    df = pd.DataFrame([r for o in out for r in o[0]])
    tie_cases = {meth: int(sum(o[1][meth] for o in out)) for meth in ("minimax", "maximin", "midpoint")}
    checks_L_zero = int(sum(o[2] for o in out))
    if args.keep:
        df.to_csv(args.keep, index=False)
    summ = summarize(df)
    T = ROOT / "results/tables"
    T.mkdir(parents=True, exist_ok=True)
    summ.to_csv(T / f"{args.out}_summary.csv", index=False)
    overall = {}
    for s, g in df.groupby("s"):
        o = {"replicates": len(g), "L_pos_share": round(g.L_pos_share.mean(), 4),
             "own_L_over_U": round(g.own_L_over_U.mean(), 4), "A_in_box_entries": round(g.A_in_box_entries.mean(), 4)}
        for meth in METHODS[1:]:
            d = 100 * (g[f"true_{meth}"] - g["true_minimax"]) / g.best_true
            o[meth] = {"differs": round(float((g[f"set_{meth}"] != g["set_minimax"]).mean()), 4),
                       "mean_diff_pct": round(float(d.mean()), 4), "ci95": [round(x, 4) for x in ci_t(d)]}
        for meth in METHODS[1:]:
            o[meth]["box_above_R_star"] = round(float((g[f"box_{meth}"] > g["box_minimax"] + 1e-12).mean()), 4)
        o["L_zero_share"] = round(float(g.L_zero.mean()), 4)
        o["tied"] = {c: round(float(g[f"tied_{c}"].mean()), 4)
                     for c in ("minimax", "minimax_final", "maximin", "midpoint", "ubrank")}
        overall[str(s)] = o
    meta = dict(model=__doc__.split("Grid:")[0].strip(), seed=SEED, scenarios=B_SCEN, grid=GRID, reps=args.reps,
                verified_reps_per_regime=args.verify,
                verified_cases_tied_with_another_subset=tie_cases, by_spread=overall,
                verified_checks=int(len(grid) * min(args.verify, args.reps)), verified_checks_L_zero=checks_L_zero,
                ties_note=("verified_cases_tied_with_another_subset counts only the checks in which halofs returned "
                           "another subset with the same value of the criterion; equal subsets do not show that the "
                           "optimum was unique: 'tied' gives the shares of replicates in which several subsets shared "
                           "the optimal value (minimax before and after its midpoint-score rule; for UB-rank a tie "
                           "between the k-th and (k+1)-th single-group upper scores)"),
                regime_tests=regime_tests(summ))
    (T / f"{args.out}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("verified replicates in which halofs chose another subset with the same score (within 1e-12):", tie_cases)
    print("verified replicates with L = 0 in every entry:", checks_L_zero, "of", meta["verified_checks"])
    print("regimes with a significant difference (unadjusted, Holm):", json.dumps(meta["regime_tests"]))
    print(json.dumps(overall, indent=1))


if __name__ == "__main__":
    main()
