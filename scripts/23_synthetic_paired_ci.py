"""Version 1.1.0 (peer review of December 2026): paired differences in population regret between each selector
and the minimax subset in the 27 synthetic regimes, with 95 % intervals (Table S15).

Part 1 reads the published per-replicate file results/tables/synthetic_regimes.csv (15_synthetic_regimes.py,
replicates that did not fail):
  overall, for k = 1 and 2: the mean population regret of every method; the mean paired difference (method minus
  minimax, x 1e-3) with a stratified bootstrap interval (replicates resampled within each regime, 10,000 draws,
  percentiles 2.5 and 97.5) and a t interval; the replicates in which the minimax subset is better or worse
  (|difference| > 1e-12);
  per regime: the mean regret of every method and the mean paired difference with a bootstrap interval (10,000
  draws; no interval is drawn when all differences are equal).
Part 2 reads results/tables/synthetic_regimes_ubrank.csv, the per-replicate file of 21_synthetic_regimes_ubrank.py,
  which is not archived (3.5 MB; run 21_ first, about 30 min on 4 cores), and compares the upper-bound ranking
  with the minimax subset: overall, a stratified bootstrap interval (10,000 draws) and a t interval of the mean
  paired difference, the differences in box regret and BA and the summaries of the lower bounds; per regime,
  t intervals. Without that file part 2 is skipped and its archived results are left as they are.
Parts 1 and 2 each start numpy.random.default_rng(20261223); the draws follow the order of the computations below.
With --check nothing is written: the results are compared with the files in results/tables (same rows and columns,
largest absolute difference at most --tol, default 1e-9) and the script exits with code 1 on any difference. Part 2
reads the rerun of 21_, so where that rerun gives another selection (on Windows 11, UB-rank in one replicate at
k = 1; docs/README_repro.md) its counts and intervals differ and --check fails at every --tol below the largest
difference (1.23 there).

Run:  python scripts/23_synthetic_paired_ci.py [--check [--tol TOL]] [--outdir DIR]
      -> results/tables/synthetic_regimes_regret_overall.csv, synthetic_regimes_paired_overall.csv,
         synthetic_regimes_paired_by_regime.csv, synthetic_regimes_ubrank_paired_overall.csv,
         synthetic_regimes_ubrank_paired_by_regime.csv
"""
import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
from _common import ROOT
from scipy import stats

T = ROOT / "results/tables"
SEED = 20261223
NB = 10000
METHODS = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr"]


def part1(df):
    """Paired differences of the published selectors (results/tables/synthetic_regimes.csv)."""
    rng = np.random.default_rng(SEED)

    def strat_boot_mean(d, strata, nb=NB):
        """Percentile interval of the mean, replicates resampled within each regime."""
        d = np.asarray(d, float)
        strata = np.asarray(strata)
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        means = np.empty(nb)
        for b in range(nb):
            idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
            means[b] = d[idx].mean()
        return np.percentile(means, [2.5, 97.5])

    def boot_mean(d, nb=NB):
        d = np.asarray(d, float)
        if np.all(d == d[0]):
            return np.array([d[0], d[0]])
        idx = rng.integers(0, len(d), (nb, len(d)))
        return np.percentile(d[idx].mean(axis=1), [2.5, 97.5])

    ok = df[~df.failed].copy()
    wide = ok.pivot_table(index=["regime", "n_train", "missing_A", "signal", "rep", "k"], columns="method",
                          values="pop_regret", aggfunc="first")
    W = wide.reset_index()
    print("replicates per k:", W.groupby("k").size().to_dict())
    rows = []
    for k, wk in W.groupby("k"):
        for m in METHODS:
            rows.append(dict(k=k, method=m, n=len(wk), mean_regret_e3=1e3 * wk[m].mean()))
    regret = pd.DataFrame(rows)
    rows = []
    for k, wk in W.groupby("k"):
        for m in METHODS[1:]:
            d = 1e3 * (wk[m] - wk["minimax"]).to_numpy()
            lo_b, hi_b = strat_boot_mean(d, wk["regime"].to_numpy())
            tci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
            rows.append(dict(k=k, method=m, n=len(d), mean_diff_e3=d.mean(), boot_lo=lo_b, boot_hi=hi_b,
                             t_lo=tci[0], t_hi=tci[1], n_nonzero=int((np.abs(d) > 1e-12).sum()),
                             n_minimax_better=int((d > 1e-12).sum()), n_minimax_worse=int((d < -1e-12).sum())))
    paired = pd.DataFrame(rows)
    rows = []
    for (k, ri), wr in W.groupby(["k", "regime"]):
        base = dict(k=k, regime=ri, n_train=wr.n_train.iloc[0], missing_A=wr.missing_A.iloc[0],
                    signal=wr.signal.iloc[0], n=len(wr))
        for m in METHODS:
            base[f"regret_{m}_e3"] = 1e3 * wr[m].mean()
        for m in METHODS[1:]:
            d = 1e3 * (wr[m] - wr["minimax"]).to_numpy()
            lo, hi = boot_mean(d)
            base[f"diff_{m}_e3"] = d.mean()
            base[f"diff_{m}_lo"] = lo
            base[f"diff_{m}_hi"] = hi
            base[f"nonzero_{m}"] = int((np.abs(d) > 1e-12).sum())
        rows.append(base)
    by_regime = pd.DataFrame(rows)
    summ = pd.read_csv(T / "synthetic_regimes_summary.csv")   # the archived per-regime means
    chk = by_regime.merge(summ, on=["k", "n_train", "missing_A", "signal"])
    mx = max(abs(chk[f"regret_{m}_e3"] / 1e3 - chk[f"pop_regret_{m}"]).max() for m in METHODS)
    print("largest absolute difference from the per-regime means of synthetic_regimes_summary.csv:", mx)
    print(regret.pivot(index="method", columns="k", values="mean_regret_e3").loc[METHODS].round(4).to_string())
    print(paired.round(4).to_string(index=False))
    for k in (1, 2):
        pr = by_regime[by_regime.k == k]
        sig = {m: int(((pr[f"diff_{m}_lo"] > 0) | (pr[f"diff_{m}_hi"] < 0)).sum()) for m in METHODS[1:]}
        print(f"k = {k}: regimes whose 95 % interval excludes 0: {sig}")
    return {"synthetic_regimes_regret_overall.csv": regret, "synthetic_regimes_paired_overall.csv": paired,
            "synthetic_regimes_paired_by_regime.csv": by_regime}


def part2(df):
    """The upper-bound ranking against the minimax subset (per-replicate file of 21_synthetic_regimes_ubrank.py)."""
    key = ["regime", "rep", "k"]
    per_rep = ["n_train", "missing_A", "signal", "m", "diff_minimax_ubrank", "R_star", "L_pos_share", "L_max",
               "U_max", "L_over_U"]
    if not (df.groupby(key)[per_rep].nunique(dropna=False) <= 1).all().all():
        raise SystemExit("synthetic_regimes_ubrank.csv: a replicate column differs between the methods")
    info = df.drop_duplicates(key).set_index(key)[per_rep].sort_index()
    wide = {v: df.pivot_table(index=key, columns="method", values=v, aggfunc="first").sort_index()
            for v in ("pop_regret", "box_regret", "BA")}
    sets = df.pivot_table(index=key, columns="method", values="groups", aggfunc="first").sort_index()
    if not ((sets.ubrank != sets.minimax) == info.diff_minimax_ubrank.astype(bool)).all():
        raise SystemExit("synthetic_regimes_ubrank.csv: diff_minimax_ubrank does not match the selected groups")
    rng = np.random.default_rng(SEED)

    def strat_boot(d):   # d: indexed by regime and replicate; replicates resampled within each regime
        regs = sorted(d.index.get_level_values(0).unique())
        M = np.stack([d.xs(r, level=0).to_numpy() for r in regs])   # regimes x replicates
        idx = rng.integers(0, M.shape[1], size=(NB, *M.shape))
        boot = M[np.arange(M.shape[0])[None, :, None], idx].mean(axis=(1, 2))
        return np.quantile(boot, [0.025, 0.975])

    def tci(x):
        x = np.asarray(x, float)
        if np.all(x == x[0]):
            return (x[0], x[0])
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return (x.mean() - h, x.mean() + h)

    rows, reg_rows = [], []
    for k in (1, 2):
        sel = (slice(None), slice(None), k)
        inf = info.loc[sel]
        d = 1e3 * (wide["pop_regret"].loc[sel, "ubrank"] - wide["pop_regret"].loc[sel, "minimax"])
        d.index = d.index.droplevel("k")
        db = 1e3 * (wide["box_regret"].loc[sel, "ubrank"] - wide["box_regret"].loc[sel, "minimax"])
        dba = wide["BA"].loc[sel, "ubrank"] - wide["BA"].loc[sel, "minimax"]
        lo, hi = strat_boot(d)
        tlo, thi = tci(d)
        rows.append(dict(k=k, replicates=len(d), ubrank_differs=int(inf.diff_minimax_ubrank.sum()),
                         pop_minimax_e3=1e3 * wide["pop_regret"].loc[sel, "minimax"].mean(),
                         pop_ubrank_e3=1e3 * wide["pop_regret"].loc[sel, "ubrank"].mean(),
                         diff_e3=d.mean(), boot_lo=lo, boot_hi=hi, t_lo=tlo, t_hi=thi,
                         nonzero=int((d.abs() > 1e-12).sum()), minimax_better=int((d > 1e-12).sum()),
                         minimax_worse=int((d < -1e-12).sum()),
                         box_diff_e3=db.mean(), box_diff_pos=int((db > 1e-12).sum()), box_diff_min=db.min(),
                         BA_diff=dba.mean(),
                         L_pos_share=inf.L_pos_share.mean(), L_pos_min=inf.L_pos_share.min(),
                         l_over_u_mean=inf.L_over_U.mean(), l_over_u_min=inf.L_over_U.min(),
                         l_over_u_max=inf.L_over_U.max(), L_max=inf.L_max.max(), U_max=inf.U_max.max()))
        for r, g in d.groupby(level=0):
            ii = inf.xs(r, level=0)
            lo_r, hi_r = tci(g)
            reg_rows.append(dict(k=k, regime=r, n_train=int(ii.n_train.iloc[0]), missing_A=ii.missing_A.iloc[0],
                                 signal=ii.signal.iloc[0], ubrank_differs=int(ii.diff_minimax_ubrank.sum()),
                                 diff_e3=g.mean(), t_lo=lo_r, t_hi=hi_r, minimax_better=int((g > 1e-12).sum()),
                                 minimax_worse=int((g < -1e-12).sum()), l_over_u=ii.L_over_U.mean(),
                                 L_pos_share=ii.L_pos_share.mean()))
    overall = pd.DataFrame(rows)
    by_regime = pd.DataFrame(reg_rows)
    print(overall.round(4).T.to_string())
    for k in (1, 2):
        b = by_regime[by_regime.k == k]
        print(f"k = {k}: regimes with a differing replicate {int((b.ubrank_differs > 0).sum())} of 27; "
              f"t interval excludes 0: minimax better {int((b.t_lo > 0).sum())}, ubrank better {int((b.t_hi < 0).sum())}")
    return {"synthetic_regimes_ubrank_paired_overall.csv": overall,
            "synthetic_regimes_ubrank_paired_by_regime.csv": by_regime}


def compare(name, new):
    """Largest absolute difference between a computed table and its archived file; None if they do not match."""
    path = T / name
    if not path.is_file():
        print(f"FAILED {name}: archived file missing")
        return None
    old = pd.read_csv(path)
    new = pd.read_csv(io.StringIO(new.to_csv(index=False)))
    if list(old.columns) != list(new.columns) or old.shape != new.shape:
        print(f"FAILED {name}: columns or rows differ")
        return None
    diff = 0.0
    for c in old.columns:
        if old[c].dtype.kind in "fi" and new[c].dtype.kind in "fi":
            a, b = old[c].to_numpy(float), new[c].to_numpy(float)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                print(f"FAILED {name}: missing values differ in {c}")
                return None
            m = ~np.isnan(a)
            diff = max(diff, float(np.max(np.abs(a[m] - b[m]), initial=0.0)))
        elif not old[c].astype(str).equals(new[c].astype(str)):
            print(f"FAILED {name}: column {c} differs")
            return None
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with the archived files and write nothing")
    ap.add_argument("--tol", type=float, default=1e-9, help="largest absolute difference allowed by --check")
    ap.add_argument("--outdir", default=None, help="folder for the results (default results/tables)")
    args = ap.parse_args()
    out = part1(pd.read_csv(T / "synthetic_regimes.csv"))
    src2 = T / "synthetic_regimes_ubrank.csv"
    if src2.is_file():
        out.update(part2(pd.read_csv(src2)))
    else:
        print("Part 2 skipped: results/tables/synthetic_regimes_ubrank.csv is not there "
              "(run python scripts/21_synthetic_regimes_ubrank.py first, about 30 min on 4 cores)")
    if args.check:
        bad = 0
        for name, df in out.items():
            d = compare(name, df)
            if d is None or d > args.tol:
                bad += 1
                if d is not None:
                    print(f"FAILED {name}: largest absolute difference {d:.3g}")
            else:
                print(f"PASS {name}: largest absolute difference {d:.3g}")
        raise SystemExit(1 if bad else 0)
    od = Path(args.outdir) if args.outdir else T
    od.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(od / name, index=False)
        print("->", od / name)


if __name__ == "__main__":
    main()
