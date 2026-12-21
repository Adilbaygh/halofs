"""Ablation evaluated with a SINGLE, fixed score (manuscript Section 5.4, Supplementary Table S8).

In the earlier ablation (06_experiments.py --ablate), removing the factor q, r, pi or |rho|
changed the evaluation score together with the selection criterion. Here every ablated
selector only SELECTS, and all selections are evaluated with one full model:
  * regret_box_full  -- R(S) on the training box with the full coefficients;
  * regret_test_full -- mean regret on independent test scenarios with the full coefficients;
  * BA (logistic model and random forest), agreement with the full selection,
    stability (Nogueira d = 5, Sechidis).
Groups and representatives do not depend on the ablation (they are determined before the
coefficients) -- this is checked. Folds and seeds are the same as in 06_experiments.py (main).

Run:  python scripts/13_ablation_fixed.py --repeats 3  ->  results/tables/ablation_fixed.csv, .json
"""
import argparse
import copy
import json
import warnings

import numpy as np
import pandas as pd
from _common import ROOT, load_config
from joblib import Parallel, delayed

from halofs.data.build import build_dataset, to_arrays
from halofs.evaluation.cv import evaluate_subset, outer_splits
from halofs.evaluation.heldout import heldout_regret, heldout_scenarios
from halofs.evaluation.stability_index import indicators, nogueira_stability, sechidis_stability, similarity_matrix
from halofs.grouping import pairwise_spearman_abs
from halofs.optimization.minimax import regret_of
from halofs.pipeline import fit_selector, n_groups

VARIANTS = {"full": (), "no_q": ("q",), "no_r": ("r",), "no_pi": ("pi",), "no_rho": ("rho",)}


def one(X, y, b, tr, te, cfg, rep, fold, seed, ks, n_test):
    rows = []
    opts = dict(log=cfg["selection"].get("log_transform", True), skew_threshold=cfg["selection"].get("skew_threshold", 1.0))
    m = n_groups(X[tr], cfg)
    for k in ks:
        if k > m:
            warnings.warn(f"Skipping infeasible ablation (rep={rep}, fold={fold}, k={k}, m={m})",
                          RuntimeWarning, stacklevel=2)
            continue
        try:
            full = fit_selector(X[tr], y[tr], b[tr], k, cfg, seed)
        except ValueError as exc:
            raise ValueError(f"Ablation selection failed (rep={rep}, fold={fold}, k={k}): {exc}") from exc
        L, U, w = full.intervals.L, full.intervals.U, full.extras["w"]
        scen = heldout_scenarios(full, X[te], y[te], b[te], cfg, n_test, seed + 7)
        for name, abl in VARIANTS.items():
            if abl:
                c = copy.deepcopy(cfg)
                c["selection"]["ablate"] = list(abl)
                fs = fit_selector(X[tr], y[tr], b[tr], k, c, seed)
                if fs.groups != full.groups or fs.reps != full.reps:
                    raise RuntimeError("the ablation must not change the groups or the representatives")
            else:
                fs = full
            S = tuple(fs.result.best_set)
            feats = fs.features("minimax")
            Rt, Rt_max = heldout_regret(scen, S, k, w)
            row = dict(rep=rep, fold=fold, k=k, variant=name, groups=list(S), features=feats,
                       same_as_full=S == tuple(full.result.best_set),
                       regret_box_full=regret_of(S, L, U, w, k), regret_test_full=Rt, regret_test_full_max=Rt_max)
            for clf in cfg["evaluation"]["classifiers"]:
                row[f"BA_{clf}"] = evaluate_subset(X[tr], y[tr], X[te], y[te], feats, clf, seed, **opts)["BA"]
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--k", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--test-scenarios", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = build_dataset(ROOT, cfg)
    X, y, b = to_arrays(ds, cfg)
    tasks = []
    for rep in range(args.repeats):
        for fold, (tr, te) in enumerate(outer_splits(y, b, cfg["evaluation"]["outer_splits"], cfg["seed"] + rep)):
            tasks.append((tr, te, rep, fold, cfg["seed"] + 100 * rep + fold))
    out = Parallel(n_jobs=args.jobs)(delayed(one)(X, y, b, tr, te, cfg, rep, fold, s, args.k, args.test_scenarios)
                                     for tr, te, rep, fold, s in tasks)
    df = pd.DataFrame([r for o in out for r in o])
    if df.empty:
        raise ValueError("No feasible ablation folds for the requested k values")
    T = ROOT / "results/tables"
    T.mkdir(parents=True, exist_ok=True)
    df.to_csv(T / "ablation_fixed.csv", index=False)
    probe = fit_selector(X, y, b, 1, cfg, cfg["seed"])
    uni = [int(j) for j in probe.kept]
    pos = {j: i for i, j in enumerate(uni)}
    C = similarity_matrix(pairwise_spearman_abs(X, cfg["selection"].get("min_pairs", 20)), cfg["selection"]["tau_rho"])
    C = C[np.ix_(uni, uni)]
    summ = []
    for (k, v), g in df.groupby(["k", "variant"], sort=False):
        Z = indicators([[pos[int(j)] for j in f] for f in g.features], len(uni))
        summ.append(dict(k=int(k), variant=v, n_folds=len(g), same_as_full=int(g.same_as_full.sum()),
                         regret_box_full=round(g.regret_box_full.mean(), 6),
                         regret_test_full=round(g.regret_test_full.mean(), 6),
                         BA_logreg=round(g.BA_logreg.mean(), 4), BA_rf=round(g.BA_rf.mean(), 4),
                         nogueira_d5=round(nogueira_stability(Z), 4), sechidis_d5=round(sechidis_stability(Z, C), 4)))
    (T / "ablation_fixed.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
