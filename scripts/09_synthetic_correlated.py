"""Synthetic experiment with known groups of correlated traits.

Structure (in every replicate):
  * 4 latent factors with 3 traits each (p = 12), |rho| ~ 0.6-0.8 within a group;
  * the class (3 classes) depends only on factors 1 and 2: factor 1 is strong, factor 2 weak;
  * the traits of group 1 are heavily missing (55 %), the others 15 %;
  * genus blocks (60) -- grouped bootstrap as in the real data.
Evaluation: correct recovery of the groups (ARI on retained traits), share of informative groups found,
decision loss on independent scenarios, BA and stability (Nogueira).
Methods: minimax, maximin, midpoint, mRMR-G (k groups among the representatives), mRMR (k traits
among the candidate traits). Ablation (revision of 5 December 2026): minimax selectors with q, r, pi
or |rho| removed only SELECT; their selection is evaluated by the recovery of the known informative blocks,
BA and the regret on test scenarios with the FULL coefficients (a single common score).

Run:  python scripts/09_synthetic_correlated.py --reps 20
"""
import argparse
import copy
import json

import numpy as np
import pandas as pd
from _common import ROOT, load_config
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from halofs.baselines import mrmr, mrmr_groups
from halofs.evaluation.cv import evaluate_subset, outer_splits
from halofs.evaluation.heldout import heldout_regret, heldout_scenarios
from halofs.evaluation.stability_index import indicators, nogueira_stability
from halofs.pipeline import fit_selector

P_PER, N_FAC = 3, 4
TRUE_GROUPS = [list(range(f * P_PER, (f + 1) * P_PER)) for f in range(N_FAC)]
INFORMATIVE = {0, 1}  # factors


def make_data(n, seed, effect=(1.0, 0.5), miss=(0.55, 0.15)):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    F = rng.normal(size=(n, N_FAC))
    F[:, 0] += effect[0] * (y - 1)
    F[:, 1] += effect[1] * (y - 1)
    load = rng.uniform(0.75, 0.9, size=N_FAC * P_PER)
    X = np.empty((n, N_FAC * P_PER))
    for j in range(X.shape[1]):
        f = j // P_PER
        X[:, j] = load[j] * F[:, f] + np.sqrt(1 - load[j] ** 2) * rng.normal(size=n)
    X = np.exp(0.6 * X)  # positive and skewed (like the real traits)
    for j in range(X.shape[1]):
        X[rng.random(n) < (miss[0] if j < P_PER else miss[1]), j] = np.nan
    blocks = rng.integers(0, 60, n)
    return X, y, blocks


def true_groups_of(fs, feats):
    return {int(f) // P_PER for f in feats}


def grouping_ari(kept, groups):
    """Compute ARI on the traits retained by q_min. Groups use indices local to kept."""
    kept = np.asarray(kept, dtype=int)
    labels = np.full(len(kept), -1, dtype=int)
    for g, group in enumerate(groups):
        for j in group:
            if not 0 <= j < len(kept) or labels[j] != -1:
                raise ValueError("Groups must partition the retained traits")
            labels[j] = g
    if np.any(labels == -1):
        raise ValueError("Groups must cover all retained traits")
    return adjusted_rand_score(kept // P_PER, labels)


def one_rep(r, cfg, n, k):
    X, y, blocks = make_data(n, 1000 + r)
    tr, te = outer_splits(y, blocks, 4, r)[0]
    fs = fit_selector(X[tr], y[tr], blocks[tr], k, cfg, r)
    ari = grouping_ari(fs.kept, fs.groups)
    scen = heldout_scenarios(fs, X[te], y[te], blocks[te], cfg, 10, r + 5)
    w = fs.extras["w"]
    out = {"rep": r, "m": len(fs.groups), "ARI": ari}
    nb = cfg["selection"]["n_bins"]
    subsets = {"minimax": fs.features("minimax"), "maximin": fs.features("maximin"),
               "midpoint": fs.features("midpoint"),
               "mrmr": [int(fs.kept[j]) for j in mrmr(X[tr][:, fs.kept], y[tr], k, nb)],
               "mrmr_g": mrmr_groups(X[tr], y[tr], [int(fs.kept[r]) for r in fs.reps], k, nb)}
    for a in ("q", "r", "pi", "rho"):          # ablation: ablated selection, full score
        c = copy.deepcopy(cfg)
        c["selection"]["ablate"] = [a]
        fa = fit_selector(X[tr], y[tr], blocks[tr], k, c, r)
        assert fa.groups == fs.groups and fa.reps == fs.reps
        subsets[f"minimax_no_{a}"] = fa.features("minimax")
    rows = []
    for m, feats in subsets.items():
        S = fs.group_set(feats)
        Rt, _ = heldout_regret(scen, S, k, w)
        tg = true_groups_of(fs, feats)
        rows.append({**out, "method": m, "features": feats, "true_groups": sorted(tg),
                     "hit_informative": len(tg & INFORMATIVE) / len(INFORMATIVE),
                     "both_informative": float(INFORMATIVE <= tg),
                     "distinct_true_groups": len(tg),
                     "regret_test": Rt,
                     "BA": evaluate_subset(X[tr], y[tr], X[te], y[te], feats, "logreg", r,
                                           log=cfg["selection"].get("log_transform", True),
                                           skew_threshold=cfg["selection"].get("skew_threshold", 1.0))["BA"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n", type=int, default=350)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg = copy.deepcopy(cfg)
    cfg["selection"]["q_min"] = 0.3
    cfg["scenarios"]["n_resamples"] = 15
    cfg["scenarios"]["imputers"] = ["median", "knn"]
    out = Parallel(n_jobs=args.jobs)(delayed(one_rep)(r, cfg, args.n, args.k) for r in range(args.reps))
    df = pd.DataFrame([row for o in out for row in o])
    od = ROOT / "results/tables"
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / f"synthetic_correlated_k{args.k}.csv", index=False)
    p = N_FAC * P_PER
    summ = df.groupby("method").agg(BA=("BA", "mean"), regret_test=("regret_test", "mean"),
                                    hit_informative=("hit_informative", "mean"),
                                    both_informative=("both_informative", "mean"),
                                    distinct_true_groups=("distinct_true_groups", "mean")).round(4)
    # stability at the level of the true groups (a change of representative within a group is not an error)
    summ["stability_groups"] = [round(nogueira_stability(indicators(list(df[df.method == m].true_groups), N_FAC)), 4)
                                for m in summ.index]
    summ["stability_features"] = [round(nogueira_stability(indicators(list(df[df.method == m].features), p)), 4)
                                  for m in summ.index]
    meta = {"n": args.n, "k": args.k, "reps": args.reps, "p": p, "mean_m": float(df.m.mean()),
            "mean_ARI": round(float(df.drop_duplicates("rep").ARI.mean()), 4), "summary": summ.reset_index().to_dict("records")}
    (od / f"synthetic_correlated_k{args.k}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
