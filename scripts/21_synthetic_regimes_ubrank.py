"""Version 1.1.0 (peer review of December 2026): the 27 pre-specified synthetic regimes of
scripts/15_synthetic_regimes.py rerun with the upper-bound ranking added as a sixth selector.

Everything is computed exactly as in 15_synthetic_regimes.py (same regimes, replicates, random streams, selector
settings and population), so the five published selectors (minimax, maximin, midpoint, mrmr_g, mrmr) must
reproduce results/tables/synthetic_regimes.csv. With --check the script compares them with that file in the
regimes and replicates that were run and stops before writing anything if a row or a flag differs, a balanced
accuracy differs by more than 1e-9, a number of any selector, UB-rank included, is missing or infinite, or a
selection differs in more pairs of replicate and budget than --max-pairs allows (default 0). On another system
rounding can change a selection: a median-imputed value can fall just below the quantile edge it equals and move
its column to the lower bin (on Windows 11, 3 of the 2,160 pairs; docs/README_repro.md). Such pairs are listed,
and the numbers and flags that depend on a selection that differs are not compared there. It records the largest
difference of each other number (pop_regret, width, two_eps, pop_entries_in_box, hit_AB), which can exceed
rounding on another system, and stops on these only when --tol is given. Added:
  ubrank      -- the k groups with the largest upper score F_U({g}) = sum_j w_j u_jg, ties by group order
                 (the post hoc rule of scripts/19_posthoc_checks.py);
  box_regret  -- R(S) of eq. (11) in the training box, for every method (mRMR: of its distinct groups);
  per replicate: share of the box entries with u > 0 whose lower bound is positive (L_pos_share), the largest
                 lower and upper bound, the mean of l/u over the entries with u > 0, and whether the minimax subset
                 differs from the upper-bound ranking (diff_minimax_ubrank).
With --keep FILE the training bounds L and U (6 decimals) of every replicate and budget are written as JSON lines.

Run:  python scripts/21_synthetic_regimes_ubrank.py [--check [--max-pairs N] [--tol T]]
      -> results/tables/synthetic_regimes_ubrank.csv, _summary.csv, .json
"""
import argparse
import copy
import importlib.util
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
from halofs.optimization.minimax import regret_of
from halofs.pipeline import fit_selector
from halofs.preprocessing import apply_log
from halofs.scenarios import assemble_coefficients, coefficient_components

_spec = importlib.util.spec_from_file_location("synth15", ROOT / "scripts" / "15_synthetic_regimes.py")
synth15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth15)
sample, streams, P_PER = synth15.sample, synth15.streams, synth15.P_PER

METHODS = ["minimax", "maximin", "midpoint", "ubrank", "mrmr_g", "mrmr"]
PUBLISHED = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr"]


def upper_ranking(U, w, k):
    """The k groups with the largest upper score F_U({g}); ties by group order."""
    order = np.argsort(-(np.asarray(w) @ np.asarray(U)), kind="stable")
    return tuple(sorted(int(g) for g in order[:k]))


def one(ri, regime, rep, sc, cfg, ks, keep):
    n, mA, s = regime
    r_load, r_tr, r_pop, seed = streams(sc, ri, rep)
    load = r_load.uniform(0.75, 0.9, synth15.N_FAC * P_PER)
    X, y, b = sample(load, s, mA, sc, n, r_tr)
    Xp, yp, _ = sample(load, s, mA, sc, sc["n_population"], r_pop)
    nb = cfg["selection"]["n_bins"]
    opts = dict(log=cfg["selection"].get("log_transform", True), skew_threshold=cfg["selection"].get("skew_threshold", 1.0))
    rows, comps, kept_bounds = [], None, []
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
        S_ub = upper_ranking(U, w, k)
        subsets = {"minimax": fs.features("minimax"), "maximin": fs.features("maximin"),
                   "midpoint": fs.features("midpoint"), "ubrank": [int(fs.kept[fs.reps[g]]) for g in S_ub],
                   "mrmr_g": mrmr_groups(X, y, rep_cols, k, nb),
                   "mrmr": [int(fs.kept[j]) for j in mrmr(X[:, fs.kept], y, k, nb)]}
        gs = {m: fs.group_set(f) for m, f in subsets.items()}
        pos = U > 0
        common = dict(regime=ri, n_train=n, missing_A=mA, signal=s, rep=rep, k=k, failed=False, m=len(fs.groups),
                      A_candidate=bool(any(int(c) < P_PER for c in fs.kept)),
                      width=float(np.mean((U - L)[U > 0])) if np.any(U > 0) else 0.0,
                      two_eps=float(fs.extras["regret_bound_2eps"]),
                      pop_entries_in_box=float(np.mean(inside)),
                      diff_minimax_maximin=gs["minimax"] != gs["maximin"],
                      diff_minimax_midpoint=gs["minimax"] != gs["midpoint"],
                      diff_maximin_midpoint=gs["maximin"] != gs["midpoint"],
                      diff_minimax_ubrank=gs["minimax"] != gs["ubrank"],
                      R_star=float(fs.result.best_regret),
                      L_pos_share=float(np.mean(L[pos] > 0)) if pos.any() else 0.0,
                      L_max=float(L.max()), U_max=float(U.max()),
                      L_over_U=float(np.mean(L[pos] / U[pos])) if pos.any() else 0.0)
        if keep:
            kept_bounds.append(dict(regime=ri, rep=rep, k=k, L=np.round(L, 6).tolist(), U=np.round(U, 6).tolist()))
        for m, feats in subsets.items():
            S = gs[m]
            reg = float(np.mean([bb - coverage_score(A, S, w) for A, bb in zip(A_pop, best)]))
            tg = {int(f) // P_PER for f in feats}
            rows.append(dict(common, method=m, features=feats, groups=list(S),
                             true_blocks=sorted(tg), n_groups=len(S),
                             pop_regret=reg, pop_optimal=reg <= 1e-12,
                             box_regret=float(regret_of(S, L, U, w, k)),
                             hit_AB=len(tg & {0, 1}) / k,
                             BA=evaluate_subset(X, y, Xp, yp, feats, "logreg", seed, **opts)["BA"]))
    return rows, kept_bounds


SELECTIONS = ["features", "groups", "true_blocks"]
NUMBERS = ["pop_regret", "BA", "width", "two_eps", "pop_entries_in_box", "hit_AB"]
FLAGS = ["diff_minimax_maximin", "diff_minimax_midpoint", "diff_maximin_midpoint", "pop_optimal", "failed", "m"]
FINITE = NUMBERS + ["box_regret", "R_star", "L_pos_share", "L_max", "U_max", "L_over_U"]
BA_TOL = 1e-9
PAIR = ["regime", "rep", "k"]
OF_SELECTION = ["pop_regret", "BA", "hit_AB", "pop_optimal"]   # depend on the selection of the method
OF_PAIR = ["diff_minimax_maximin", "diff_minimax_midpoint", "diff_maximin_midpoint"]   # on those of the pair


def check_published(df, regimes_run=None, reps=None, archive=None, tol=None, max_pairs=0):
    """The five published selectors must reproduce results/tables/synthetic_regimes.csv in the regimes and
    replicates that were run (all by default). Returns, for the JSON file, the number of rows in which each
    selection or flag differs, the largest difference of each number and the rows whose selection differs
    (other_selection); stops with a list of the problems if a row or a flag differs, BA differs by more than BA_TOL
    (or tol, if smaller), another number differs by more than tol (only when tol is given), a number is missing or
    infinite (in the archive or the rerun, or for any selector of the rerun, UB-rank included), or a selection
    differs in more than max_pairs pairs of replicate and budget. Where a selection differs, pop_regret, BA, hit_AB
    and pop_optimal of that row and the three diff_* flags of its pair are not compared."""
    old = pd.read_csv(archive or ROOT / "results/tables/synthetic_regimes.csv")
    if regimes_run is not None:
        old = old[old.regime.isin(list(regimes_run))]
    if reps is not None:
        old = old[old.rep < reps]
    new = df[df.method.isin(PUBLISHED)].copy()
    key = PAIR + ["method"]
    a = old.set_index(key).sort_index()
    b = new.set_index(key).sort_index()
    if len(a) != len(b) or not a.index.equals(b.index):
        raise SystemExit(f"--check: rows differ: archive {len(a)}, rerun {len(b)}; nothing was written")
    out, problems = {}, []
    changed = np.zeros(len(a), dtype=bool)
    for c in SELECTIONS:
        d = np.array(a[c].astype(str) != b[c].astype(str), dtype=bool)
        out[c] = int(d.sum())
        changed |= d
    pairs = sorted({tuple(int(v) for v in ix[:3]) for ix in a.index[changed]})
    in_pair = np.array(a.index.droplevel("method").isin(pairs), dtype=bool) if pairs else np.zeros(len(a), dtype=bool)
    for c in NUMBERS:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        both = np.isfinite(x) & np.isfinite(y)
        if not both.all():
            problems.append(f"{c}: {int((~both).sum())} values missing or infinite")
        same = both & ~changed if c in OF_SELECTION else both
        out[c] = float(np.max(np.abs(x[same] - y[same]), initial=0.0))
        limit = BA_TOL if c == "BA" else None
        if tol is not None:
            limit = tol if limit is None else min(limit, tol)
        if limit is not None and out[c] > limit:
            problems.append(f"{c}: largest difference {out[c]:.3g} > {limit:g}")
    for c in FLAGS:
        d = np.array(a[c].astype(str) != b[c].astype(str), dtype=bool)
        if c in OF_SELECTION:
            d &= ~changed
        elif c in OF_PAIR:
            d &= ~in_pair
        out[c] = int(d.sum())
    out["other_selection"] = [dict(zip(key, (int(ix[0]), int(ix[1]), int(ix[2]), ix[3])), archive=str(u), rerun=str(v))
                              for ix, u, v in zip(a.index[changed], a.features[changed], b.features[changed])]
    if len(pairs) > max_pairs:
        problems += [f"{c}: {out[c]} rows differ" for c in SELECTIONS if out[c]]
        problems.append(f"selections differ in {len(pairs)} pairs of replicate and budget (regime, rep, k), "
                        f"more than --max-pairs {max_pairs}: " + ", ".join(map(str, pairs[:10]))
                        + (", ..." if len(pairs) > 10 else ""))
    problems += [f"{c}: {out[c]} rows differ" for c in FLAGS if out[c]]
    ok = df[~df.failed.astype(bool)]
    for c in FINITE:
        bad = ~np.isfinite(ok[c].to_numpy(float))
        if bad.any():
            problems.append(f"{c}: {int(bad.sum())} values missing or infinite in the rerun "
                            f"({', '.join(sorted(map(str, ok.method[bad].unique())))})")
    if problems:
        raise SystemExit("--check: the published selectors do not reproduce results/tables/synthetic_regimes.csv; "
                         "nothing was written:\n  " + "\n  ".join(problems))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--regimes", default="configs/synthetic_regimes.yaml")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--only", type=int, nargs="*", default=None, help="regime indices to run (timing tests)")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--keep", default=None, help="JSON lines file for the training bounds L and U")
    ap.add_argument("--out", default="synthetic_regimes_ubrank",
                    help="name of the result files in results/tables; a run of fewer regimes or replicates than "
                         "the design needs another name")
    ap.add_argument("--check", action="store_true", help="compare with the archive; stop before writing on a difference")
    ap.add_argument("--max-pairs", type=int, default=0,
                    help="with --check, the number of pairs of replicate and budget in which a selection may differ "
                         "(rounding at a bin edge on another system; docs/README_repro.md)")
    ap.add_argument("--tol", type=float, default=None,
                    help="with --check, also stop if a number other than BA differs by more than this "
                         "(default: only record the largest differences)")
    args = ap.parse_args()
    if args.max_pairs < 0:
        ap.error("--max-pairs must be 0 or more")
    cfg = copy.deepcopy(load_config(args.config))
    sc = yaml.safe_load(open(ROOT / args.regimes, encoding="utf-8"))
    cfg["selection"]["q_min"] = sc["selector"]["q_min"]
    cfg["scenarios"]["n_resamples"] = sc["selector"]["n_resamples"]
    cfg["scenarios"]["imputers"] = sc["selector"]["imputers"]
    cfg["scenarios"]["extra_mask"] = sc["selector"].get("extra_mask", cfg["scenarios"]["extra_mask"])
    reps = args.reps or sc["reps"]
    g = sc["grid"]
    regimes = list(itertools.product(g["n_train"], g["missing_A"], g["signal"]))
    todo = [(ri, r) for ri, r in enumerate(regimes) if args.only is None or ri in args.only]
    if args.out == ap.get_default("out") and (reps != sc["reps"] or len(todo) != len(regimes)):
        ap.error(f"results/tables/{args.out}.csv, _summary.csv and .json are the input of Table S15 and hold the "
                 f"complete run ({len(regimes)} regimes x {sc['reps']} replicates); write a run of fewer "
                 "regimes or replicates to other files with --out")
    out = Parallel(n_jobs=args.jobs)(delayed(one)(ri, r, rep, sc, cfg, sc["k"], bool(args.keep))
                                     for ri, r in todo for rep in range(reps))
    df = pd.DataFrame([row for o in out for row in o[0]])
    checked = (check_published(df, [ri for ri, _ in todo], reps, tol=args.tol, max_pairs=args.max_pairs)
               if args.check else None)
    if args.keep:
        with open(args.keep, "w", encoding="utf-8") as fh:
            for o in out:
                for rec in o[1]:
                    fh.write(json.dumps(rec) + "\n")
    T = ROOT / "results/tables"
    T.mkdir(parents=True, exist_ok=True)
    df.to_csv(T / f"{args.out}.csv", index=False)
    ok = df[~df.failed]
    per_rep = ok.drop_duplicates(["regime", "rep", "k"])
    dis = per_rep.groupby(["k", "n_train", "missing_A", "signal"]).agg(
        reps=("rep", "size"), m=("m", "mean"), L_pos_share=("L_pos_share", "mean"), L_max=("L_max", "max"),
        U_max=("U_max", "max"), L_over_U=("L_over_U", "mean"), pop_in_box=("pop_entries_in_box", "mean"),
        diff_mm_ubrank=("diff_minimax_ubrank", "mean"), diff_mm_maximin=("diff_minimax_maximin", "mean"),
        diff_mm_mid=("diff_minimax_midpoint", "mean"))
    piv = ok.pivot_table(index=["k", "n_train", "missing_A", "signal"], columns="method",
                         values=["pop_regret", "box_regret", "pop_optimal", "hit_AB", "BA"], aggfunc="mean")
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    summ = dis.join(piv).reset_index()
    summ.to_csv(T / f"{args.out}_summary.csv", index=False)
    agg = {}
    for k, gk in ok.groupby("k"):
        reps_k = gk.drop_duplicates(["regime", "rep"])
        agg[int(k)] = dict(replicates=int(len(reps_k)),
                           replicates_minimax_differs_from_ubrank=int(reps_k.diff_minimax_ubrank.sum()),
                           mean_L_pos_share=round(float(reps_k.L_pos_share.mean()), 5),
                           max_L=round(float(reps_k.L_max.max()), 6), max_U=round(float(reps_k.U_max.max()), 6),
                           mean_all={m: {c: round(float(gk[gk.method == m][c].mean()), 6)
                                         for c in ("pop_regret", "box_regret", "pop_optimal", "hit_AB", "BA")}
                                     for m in METHODS})
    meta = dict(config=sc, n_regimes=len(regimes), regimes_run=sorted({ri for ri, _ in todo}), reps=reps, summary=agg)
    if checked is not None:
        meta["check_against_published"] = checked
    (T / f"{args.out}.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(json.dumps(meta.get("check_against_published", {}), indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
