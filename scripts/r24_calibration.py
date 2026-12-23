"""Margin eta of the uncertainty box, eq. (3), chosen on training data only (version 1.1.0, peer review of December
2026; docs/RULES.md, rule 39; Table S14). Main analysis, all selectors including UB-rank ("upper" in the files).

For every outer fold (fold seed s = 42 + 100*rep + fold) and budget k:
  1. the outer training part is split into the three inner folds of the choice of k* (genus-grouped, random_state s);
  2. on every inner training part the selector is fitted with the inner design of 06_experiments.py (B = 50;
     10 resamples x {median, KNN} x extra masking {0, 0.1, 0.2} = 60 scenarios; seeds s and s + 1). If it has fewer
     than k groups, all of them are taken, as in the inner CV;
  3. validation matrices are formed on the inner validation part as the held-out matrices are formed on a test part:
     20 genus bootstrap resamples x {median, KNN, iterative}, seed s + 7, with the groups, representatives, pi and log
     mask of the inner training part;
  4. eta is the smallest margin of GRID with which at least 90 % of the entries of all validation matrices of the three
     inner folds lie in [max(0, l - eta), min(1, u + eta)];
  5. this eta is applied to the box of the outer training part (the 270 scenarios of the main analysis), and the
     selectors that use the box are applied again. mRMR and mRMR-G do not use the box.
The test part serves only for the evaluation. The table over all margins of GRID (part "by_margin") uses no choice.

Run:  python scripts/r24_calibration.py     (run_r24.sh; under a minute with 8 processes)
Reads results/r24/ranking_main_{details.jsonl,matrices.npz}, written by r24_experiments.py; the matrices are not
archived, so run the first line of r24_experiments.py before. Writes results/r24/calibration_*:
  validation.csv  per outer fold, k and inner fold: sizes, entries and matrices inside the inner box for every margin;
  folds.csv       per outer fold, k, margin of GRID and selector: choice, regrets, coverage of the held-out matrices
                  (the chosen margin is marked);
  matrices.npz    inner bounds and validation matrices ("r<rep>f<fold>k<k>i<inner>_*"), not archived;
  summary.json    the chosen margins, means over the folds and stability.
"""
import r24_common as r24   # first: it sets one thread per process before numpy is loaded

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from halofs.evaluation.heldout import box_coverage, heldout_regret  # noqa: E402
from halofs.optimization import solve_maximin, solve_midpoint, solve_minimax_regret  # noqa: E402
from halofs.optimization.minimax import regret_of  # noqa: E402

exp, OUT = r24.exp, r24.OUT
GRID = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
TARGET = 0.90
TOL = 1e-12      # as in evaluation/heldout.py: box_coverage


def with_margin(L, U, eta):
    """Eq. (3) with the margin eta, from the bounds with eta = 0 (the smallest and largest scenario coefficients)."""
    return np.maximum(0.0, L - eta), np.minimum(1.0, U + eta)


def inside(scen, L, U):
    """Which entries of the matrices lie in the box."""
    return (scen >= L - TOL) & (scen <= U + TOL)


def smallest_margin(shares, target=TARGET):
    """The first margin of GRID whose share of covered entries reaches the target; None if there is none."""
    return next((eta for eta, share in zip(GRID, shares) if share >= target), None)


def select(L, U, w, k):
    """Choices of the selectors that use the box, with the minimax result."""
    res = solve_minimax_regret(L, U, w, k)
    return res, {"minimax": res.best_set, "maximin": solve_maximin(L, w, k)[0], "midpoint": solve_midpoint(L, U, w, k)[0],
                 "upper": r24.upper_ranking(U, w, k)}


def validation(data, cfg, split, budgets):
    """Steps 1-3 for one outer fold: rows of validation.csv and the inner bounds and validation matrices."""
    X, y, blocks = data
    tr, _, rep, fold, seed = split
    X, y, blocks = X[tr], y[tr], blocks[tr]
    inner_cfg = exp.light(cfg)
    rows, arrays = [], {}
    with warnings.catch_warnings(), r24.options(len(tr), 0):       # only its cache is used
        warnings.simplefilter("ignore")
        for i, (itr, ite) in enumerate(exp.outer_splits(y, blocks, cfg["evaluation"]["inner_splits"], seed)):
            m = len(exp.fit_groups(X[itr], inner_cfg)[3])
            for k in budgets:
                fs = exp.fit_selector(X[itr], y[itr], blocks[itr], min(k, m), inner_cfg, seed)
                scen = exp.heldout_scenarios(fs, X[ite], y[ite], blocks[ite], cfg, r24.N_TEST, seed + 7)
                L, U = fs.intervals.L, fs.intervals.U
                row = dict(rep=rep, fold=fold, k=k, inner=i, n_train=len(itr), n_validation=len(ite), groups=m,
                           scenarios=len(fs.intervals.scenarios), matrices=len(scen), entries=scen.size)
                for eta in GRID:
                    ok = inside(scen, *with_margin(L, U, eta))
                    row[f"entries_inside_{eta:g}"] = int(ok.sum())
                    row[f"matrices_inside_{eta:g}"] = int(ok.all(axis=(1, 2)).sum())
                rows.append(row)
                arrays.update({f"r{rep}f{fold}k{k}i{i}_{name}": a for name, a in (("L", L), ("U", U), ("validation", scen))})
    return rows, arrays


def evaluate(d, z, chosen, traits):
    """Step 5 for one fold and budget, with every margin of GRID: rows of folds.csv."""
    key = f"r{d['rep']}f{d['fold']}k{d['k']}"
    L0, U0, scen, k = z[f"{key}_L"], z[f"{key}_U"], z[f"{key}_test"], d["k"]
    w = np.full(len(L0), 1.0 / len(L0))
    base = {m: tuple(d["methods"][m]["groups"]) for m in r24.METHODS}
    rows = []
    for eta in GRID:
        L, U = with_margin(L0, U0, eta)
        res, sets = select(L, U, w, k)
        if eta == 0 and any(sets[m] != base[m] for m in sets):
            raise ValueError(f"{key}: the choices with eta = 0 are not those of the main run")
        cov = box_coverage(scen, L, U)
        for m in r24.METHODS:
            S = sets.get(m, base[m])
            mean, worst = heldout_regret(scen, S, k, w)
            feats = [d["reps"][g] for g in S] if m in sets else d["methods"][m]["features"]
            rows.append(dict(rep=d["rep"], fold=d["fold"], k=k, m=d["m"], eta=eta, chosen=eta == chosen, method=m,
                             groups=" ".join(map(str, S)), features=" ".join(str(traits.index(f)) for f in feats),
                             changed=S != base[m], regret_box=regret_of(S, L, U, w, k), regret_test=mean,
                             regret_test_max=worst, R_star=res.best_regret, cov_inside=cov["frac_inside"],
                             cov_below=cov["frac_below"], cov_above=cov["frac_above"],
                             positive_lower_bounds=int((L > 0).sum()), upper_bounds_at_1=int((U >= 1).sum())))
    return rows


def means(g, X, cfg):
    """Means over the folds for one budget and one margin per fold, by selector, with the stability of the choices."""
    from r24_experiments import stability_of
    one = g[g.method == "minimax"]
    sel = pd.DataFrame({"k": g.k, "method": g.method, "features": [[int(j) for j in f.split()] for f in g.features]})
    stab = stability_of(sel, X, cfg)[0][int(g.k.iloc[0])]
    return {"folds": len(one), "entrywise_coverage": 1 - (one.cov_below + one.cov_above).mean(),
            "above_u": one.cov_above.mean(), "below_l": one.cov_below.mean(), "matrices_inside": one.cov_inside.mean(),
            "R_star_e3": 1e3 * one.R_star.mean(),
            "folds_some_heldout_regret_of_minimax_above_R_star": int((one.regret_test_max > one.R_star + TOL).sum()),
            "positive_lower_bounds": one.positive_lower_bounds.mean(), "upper_bounds_at_1": int(one.upper_bounds_at_1.sum()),
            "selectors": {m: {"box_regret_e3": 1e3 * x.regret_box.mean(), "heldout_regret_e3": 1e3 * x.regret_test.mean(),
                              "choices_changed": int(x.changed.sum()), "nogueira": stab[m]["nogueira_d5"],
                              "sechidis": stab[m]["sechidis_d5"], "nogueira_groups": stab[m]["nogueira_groups"]}
                          for m, x in g.groupby("method", sort=False)}}


def rounded(x):
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 6) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, np.integer) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--overwrite", action="store_true", help="replace the files of an earlier run")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if not args.overwrite and (OUT / "calibration_summary.json").exists():
        ap.error("results/r24 already holds the calibration: replace it with --overwrite")
    if not (OUT / "ranking_main_matrices.npz").exists():
        ap.error("results/r24/ranking_main_matrices.npz is missing (it is not archived): run python "
                 "scripts/r24_experiments.py --upper-ranking --keep-training --variant main first")
    t0 = time.time()
    lines = (OUT / "ranking_main_details.jsonl").read_text(encoding="utf-8").splitlines()
    details = {(d["rep"], d["fold"], d["k"]): d for d in map(json.loads, lines)}
    cfg, data, splits = r24.load("main")
    traits = cfg["data"]["traits"]
    done = Parallel(n_jobs=args.jobs)(delayed(validation)(data, cfg, s, sorted(k for r, f, k in details if (r, f) == s[2:4]))
                                      for s in splits)
    val = pd.DataFrame([row for rows, _ in done for row in rows])
    pooled = val.groupby(["rep", "fold", "k"]).sum()
    chosen = {q: smallest_margin([p[f"entries_inside_{eta:g}"] / p["entries"] for eta in GRID]) for q, p in pooled.iterrows()}
    with np.load(OUT / "ranking_main_matrices.npz") as z:
        folds = pd.DataFrame([row for q, d in details.items() for row in evaluate(d, z, chosen[q], traits)])
    val.to_csv(OUT / "calibration_validation.csv", index=False, lineterminator="\n")
    folds.to_csv(OUT / "calibration_folds.csv", index=False, lineterminator="\n")
    np.savez_compressed(OUT / "calibration_matrices.npz", **{n: a for _, arrays in done for n, a in arrays.items()})
    budgets = sorted(val.k.unique())
    summary = {
        "grid": GRID, "target_entrywise_coverage": TARGET, "minutes": round((time.time() - t0) / 60, 1),
        "seeds": "inner split s, pi s, inner scenarios s + 1, validation matrices s + 7, with s = 42 + 100 rep + fold",
        "chosen_margin": {k: {f"rep {r} fold {f}": chosen[r, f, j] for r, f, j in chosen if j == k} for k in budgets},
        "validation_coverage": {k: {f"{eta:g}": pooled.xs(k, level="k").pipe(
            lambda p, e=eta: (p[f"entries_inside_{e:g}"] / p["entries"]).mean()) for eta in GRID} for k in budgets},
        "calibrated": {k: means(folds[(folds.k == k) & folds.chosen], data[0], cfg) for k in budgets},
        "by_margin": {k: {f"{eta:g}": means(folds[(folds.k == k) & (folds.eta == eta)], data[0], cfg) for eta in GRID}
                      for k in budgets}}
    (OUT / "calibration_summary.json").write_text(json.dumps(rounded(summary), indent=1) + "\n", encoding="utf-8",
                                                  newline="\n")
    print(json.dumps(rounded({k: summary[k] for k in ("minutes", "chosen_margin", "validation_coverage")}), indent=1))
    for k in budgets:
        for name, s in [("calibrated", summary["calibrated"][k]), *summary["by_margin"][k].items()]:
            print(f"k={k} eta {name:10s} folds {s['folds']} entries {s['entrywise_coverage']:.3f} above {s['above_u']:.3f}"
                  f" below {s['below_l']:.3f} matrices {s['matrices_inside']:.3f} R* {s['R_star_e3']:.2f}e-3 | "
                  + "; ".join(f"{m} {x['heldout_regret_e3']:.2f} ({x['choices_changed']})" for m, x in s["selectors"].items()))


if __name__ == "__main__":
    main()
