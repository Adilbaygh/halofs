"""Pre-specified synthetic regimes: when do the criteria (minimax, maximin, midpoint) differ?

Regimes (configs/synthetic_regimes.yaml, specified before the results were seen):
  n_train   -- width of the uncertainty (small sample -> wide intervals),
  missing_A -- missingness in the strong block A (the "risky" block),
  signal    -- overall signal level;
each regime has reps replicates and k = 1, 2. In each replicate one generator (the loadings) produces
the training sample and an independent large "population" sample (n_population).

Random streams (revision of 5 December 2026): for each replicate, four independent streams from
SeedSequence([seed, regime, rep]) -- loadings, training sample, population and selector (pi and scenario
bootstrap, imputation, classifier). Previously seed = 2026 + 1000*regime + rep and seed, seed+1, seed+2
were used; the streams of consecutive replicates overlapped (the population stream of rep r started
identically to the training-sample stream of rep r+1).
A lighter selector, as in 09_synthetic_correlated.py: 15 bootstrap samples x 2 imputation methods x
extra masking {0, 0.1, 0.2} (RULES.md, rule 14) = 90 scenarios (previously masking was off: 30 scenarios).

For every method (minimax, maximin, midpoint, mrmr_g, mrmr):
  pop_regret   -- regret under the population coefficients: the training groups, representatives,
                  pi and log transform are kept, the coefficients (eq. (2)) are computed on the population
                  with each imputation method; reg(S) = max_{|T|=k} F(T) - F(S), averaged over the
                  imputation methods. With mrmr (trait-level) fewer than k distinct groups are possible;
  pop_optimal  -- pop_regret ~ 0 (the population optimum was selected);
  hit_AB       -- number of the two strongest signal blocks (A, B) represented among the selected
                  features, divided by k;
  BA           -- logistic model trained on the training sample, evaluated on the population.
For every replicate: whether the criteria differ (minimax != maximin, etc.), box width, 2*eps,
population coefficients falling inside the training box [L, U].

Run:  python scripts/15_synthetic_regimes.py  ->  results/tables/synthetic_regimes.csv, _summary.csv, .json
"""
import argparse
import copy
import itertools
import json

import numpy as np
import pandas as pd
import yaml
from _common import ROOT, load_config
from joblib import Parallel, delayed

from halofs.baselines import mrmr, mrmr_groups
from halofs.evaluation.cv import evaluate_subset
from halofs.optimization.coverage import coverage_score, feasible_sets
from halofs.pipeline import fit_selector
from halofs.preprocessing import apply_log
from halofs.scenarios import assemble_coefficients, coefficient_components

P_PER, N_FAC = 3, 4
METHODS = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr"]


def sample(load, signal, missing_A, sc, n, rng):
    y = rng.integers(0, 3, n)
    F = rng.normal(size=(n, N_FAC)) + np.outer(y - 1, signal * np.asarray(sc["effects"], dtype=float))
    p = N_FAC * P_PER
    X = np.empty((n, p))
    for j in range(p):
        X[:, j] = load[j] * F[:, j // P_PER] + np.sqrt(1 - load[j] ** 2) * rng.normal(size=n)
    X = np.exp(0.6 * X)
    miss = np.where(np.arange(p) < P_PER, missing_A, sc["missing_other"])
    X[rng.random((n, p)) < miss[None, :]] = np.nan
    return X, y, rng.integers(0, sc["n_blocks"], n)


def streams(sc, ri, rep):
    """Four independent streams of a replicate: loadings, training, population, selector seed."""
    g_load, g_tr, g_pop, g_sel = np.random.SeedSequence([int(sc["seed"]), ri, rep]).spawn(4)
    seed = int(g_sel.generate_state(1)[0] % (2 ** 31 - 10))   # the selector uses seed and seed + 1
    return np.random.default_rng(g_load), np.random.default_rng(g_tr), np.random.default_rng(g_pop), seed


def one(ri, regime, rep, sc, cfg, ks):
    n, mA, s = regime
    r_load, r_tr, r_pop, seed = streams(sc, ri, rep)
    load = r_load.uniform(0.75, 0.9, N_FAC * P_PER)
    X, y, b = sample(load, s, mA, sc, n, r_tr)
    Xp, yp, _ = sample(load, s, mA, sc, sc["n_population"], r_pop)
    nb = cfg["selection"]["n_bins"]
    opts = dict(log=cfg["selection"].get("log_transform", True), skew_threshold=cfg["selection"].get("skew_threshold", 1.0))
    rows, comps = [], None
    for k in ks:
        try:
            fs = fit_selector(X, y, b, k, cfg, seed)
        except ValueError:
            rows.append(dict(regime=ri, n_train=n, missing_A=mA, signal=s, rep=rep, k=k, method=None, failed=True))
            continue
        if comps is None:   # groups, representatives and the log mask do not depend on k
            Xk = apply_log(Xp[:, fs.kept], fs.log_mask)
            comps = [coefficient_components(Xk, yp, imp, nb, seed) for imp in cfg["scenarios"]["imputers"]]
        A_pop = [assemble_coefficients(*c, fs.reps, fs.pi) for c in comps]
        L, U, w = fs.intervals.L, fs.intervals.U, fs.extras["w"]
        sets = feasible_sets(L.shape[1], k)
        best = [max(coverage_score(A, T, w) for T in sets) for A in A_pop]
        inside = [float(np.mean((A >= L - 1e-12) & (A <= U + 1e-12))) for A in A_pop]
        rep_cols = [int(fs.kept[r]) for r in fs.reps]
        subsets = {"minimax": fs.features("minimax"), "maximin": fs.features("maximin"),
                   "midpoint": fs.features("midpoint"), "mrmr_g": mrmr_groups(X, y, rep_cols, k, nb),
                   "mrmr": [int(fs.kept[j]) for j in mrmr(X[:, fs.kept], y, k, nb)]}
        gs = {m: fs.group_set(f) for m, f in subsets.items()}
        common = dict(regime=ri, n_train=n, missing_A=mA, signal=s, rep=rep, k=k, failed=False, m=len(fs.groups),
                      A_candidate=bool(any(int(c) < P_PER for c in fs.kept)),
                      width=float(np.mean((U - L)[U > 0])) if np.any(U > 0) else 0.0,
                      two_eps=float(fs.extras["regret_bound_2eps"]),
                      pop_entries_in_box=float(np.mean(inside)),
                      diff_minimax_maximin=gs["minimax"] != gs["maximin"],
                      diff_minimax_midpoint=gs["minimax"] != gs["midpoint"],
                      diff_maximin_midpoint=gs["maximin"] != gs["midpoint"])
        for m, feats in subsets.items():
            S = gs[m]
            reg = float(np.mean([bb - coverage_score(A, S, w) for A, bb in zip(A_pop, best)]))
            tg = {int(f) // P_PER for f in feats}
            rows.append(dict(common, method=m, features=feats, groups=list(S),
                             true_blocks=sorted(tg), n_groups=len(S),
                             pop_regret=reg, pop_optimal=reg <= 1e-12,
                             hit_AB=len(tg & {0, 1}) / k,
                             BA=evaluate_subset(X, y, Xp, yp, feats, "logreg", seed, **opts)["BA"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--regimes", default="configs/synthetic_regimes.yaml")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = copy.deepcopy(load_config(args.config))
    sc = yaml.safe_load(open(ROOT / args.regimes, encoding="utf-8"))
    cfg["selection"]["q_min"] = sc["selector"]["q_min"]
    cfg["scenarios"]["n_resamples"] = sc["selector"]["n_resamples"]
    cfg["scenarios"]["imputers"] = sc["selector"]["imputers"]
    cfg["scenarios"]["extra_mask"] = sc["selector"].get("extra_mask", cfg["scenarios"]["extra_mask"])
    reps = args.reps or sc["reps"]
    g = sc["grid"]
    regimes = list(itertools.product(g["n_train"], g["missing_A"], g["signal"]))
    out = Parallel(n_jobs=args.jobs)(delayed(one)(ri, r, rep, sc, cfg, sc["k"])
                                     for ri, r in enumerate(regimes) for rep in range(reps))
    df = pd.DataFrame([row for o in out for row in o])
    T = ROOT / "results/tables"
    T.mkdir(parents=True, exist_ok=True)
    df.to_csv(T / "synthetic_regimes.csv", index=False)
    ok = df[~df.failed]
    per_rep = ok.drop_duplicates(["regime", "rep", "k"])
    dis = per_rep.groupby(["k", "n_train", "missing_A", "signal"]).agg(
        reps=("rep", "size"), A_candidate=("A_candidate", "mean"), width=("width", "mean"), two_eps=("two_eps", "mean"),
        pop_in_box=("pop_entries_in_box", "mean"), diff_mm_maximin=("diff_minimax_maximin", "mean"),
        diff_mm_mid=("diff_minimax_midpoint", "mean"), diff_maximin_mid=("diff_maximin_midpoint", "mean"))
    piv = ok.pivot_table(index=["k", "n_train", "missing_A", "signal"], columns="method",
                         values=["pop_regret", "pop_optimal", "hit_AB", "BA"], aggfunc="mean")
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    summ = dis.join(piv).reset_index()
    summ.to_csv(T / "synthetic_regimes_summary.csv", index=False)
    # summary over the regimes: the methods are compared on the replicates in which the criteria differ
    agg = {}
    for k, gk in ok.groupby("k"):
        reps_k = gk.drop_duplicates(["regime", "rep"])
        differ = reps_k[reps_k.diff_minimax_maximin | reps_k.diff_minimax_midpoint | reps_k.diff_maximin_midpoint]
        key = set(zip(differ.regime, differ.rep))
        sub = gk[[(a, b) in key for a, b in zip(gk.regime, gk.rep)]]
        agg[int(k)] = dict(
            replicates=int(len(reps_k)), failed=int(df[(df.k == k) & df.failed].shape[0]),
            replicates_with_disagreement=int(len(differ)),
            regimes_with_any_disagreement=int(differ.regime.nunique()), regimes=len(regimes),
            mean_all={m: {c: round(float(gk[gk.method == m][c].mean()), 5) for c in ("pop_regret", "pop_optimal", "hit_AB", "BA")}
                      for m in METHODS},
            mean_when_criteria_differ={m: {c: round(float(sub[sub.method == m][c].mean()), 5)
                                           for c in ("pop_regret", "pop_optimal", "hit_AB", "BA")}
                                       for m in METHODS} if len(sub) else None)
    meta = dict(config=sc, n_regimes=len(regimes), reps=reps, summary=agg)
    (T / "synthetic_regimes.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(json.dumps(agg, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
