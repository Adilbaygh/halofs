"""Sensitivity of stability to the tie-breaking rule (manuscript Section 5.3, Supplementary Table S7).

For every outer fold and k, 06_experiments.py stores ALL optimal subsets of every criterion
(exp_{tag}_details.jsonl, "ties"). In the main results, ties are broken by a pre-specified
rule: midpoint and maximin -- the first subset in the order of the groups (np.argmax);
minimax -- the smallest R, then the larger midpoint score, then the order.
Two alternative rules are checked here:
  (a) random: in every fold one of the tied optimal subsets is drawn uniformly at random
      (--draws times, seed 2026); distribution of the stability (mean, 2.5-97.5 %);
  (b) permuted group order: for each of the p! trait orders, the groups are ordered by their
      smallest trait in that order and the first tied subset is taken (min..max).
The stability measures are the same as in 06: Nogueira (d = 5 candidate traits), Sechidis (2020),
group-level Nogueira (reference groups from the full data).

Run:  python scripts/16_stability_ties.py --tag main  ->  results/tables/stability_ties_main.json
"""
import argparse
import itertools
import json

import numpy as np
from _common import ROOT, load_config

from halofs.evaluation.stability_index import (group_indicators, indicators, nogueira_stability,
                                               sechidis_stability)

CRITERIA = {"midpoint": "midpoint", "maximin": "maximin", "minimax": "minimax_after_tiebreak",
            "minimax_R_only": "minimax_regret"}


def measures(sets, uni, C, ref):
    pos = {j: i for i, j in enumerate(uni)}
    Zu = indicators([[pos[j] for j in s] for s in sets], len(uni))
    return {"nogueira_d5": nogueira_stability(Zu), "sechidis_d5": sechidis_stability(Zu, C),
            "nogueira_groups": nogueira_stability(group_indicators(sets, ref))}


def summary(vals):
    v = np.asarray(vals, dtype=float)    # unrounded: 18_supplementary.py rounds for display
    return {"mean": float(np.nanmean(v)), "q025": float(np.nanquantile(v, 0.025)),
            "q975": float(np.nanquantile(v, 0.975)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args()
    cfg = load_config(args.config)
    traits = cfg["data"]["traits"]
    col = {t: i for i, t in enumerate(traits)}
    T = ROOT / "results/tables"
    meta = json.loads((T / f"exp_{args.tag}_meta.json").read_text(encoding="utf-8"))
    uni = [col[t] for t in meta["stability_universe"]]
    C_all = np.asarray(meta["similarity_C"], dtype=float)
    C = C_all[np.ix_(uni, uni)]
    ref = [[col[t] for t in G] for G in meta["groups"]]
    ref += [[j] for j in uni if not any(j in G for G in ref)]
    det = [json.loads(line) for line in open(T / f"exp_{args.tag}_details.jsonl", encoding="utf-8")]
    rng = np.random.default_rng(2026)
    perms = list(itertools.permutations(range(len(traits))))
    out = {"draws": args.draws, "n_permutations": len(perms), "universe": meta["stability_universe"], "k": {}}
    for k in sorted({d["k"] for d in det}):
        dk = sorted([d for d in det if d["k"] == k], key=lambda d: (d["rep"], d["fold"]))
        if len(dk) < 2:
            continue
        res_k = {}
        for name, key in CRITERIA.items():
            # every fold: tied optimal subsets -> original columns of the representative traits
            tied = [[sorted(col[d["reps"][g]] for g in S) for S in d["ties"][key]] for d in dk]
            n_tied = [len(t) for t in tied]
            if name == "minimax":
                chosen = [sorted(col[t] for t in d["methods"]["minimax"]["features"]) for d in dk]
            elif name == "minimax_R_only":
                chosen = None
            else:
                chosen = [sorted(col[t] for t in d["methods"][name]["features"]) for d in dk]
            base = measures(chosen, uni, C, ref) if chosen else None
            draws = [measures([t[rng.integers(len(t))] for t in tied], uni, C, ref) for _ in range(args.draws)]
            # group order: when the trait order changes, a group's rank is the smallest rank of its traits
            perm_vals = []
            for pm in perms:
                rank = {j: pm[j] for j in range(len(traits))}
                pick = []
                for d, t in zip(dk, tied):
                    gkey = {g: min(rank[col[x]] for x in G) for g, G in enumerate(d["groups"])}
                    gsets = [S for S in d["ties"][key]]
                    first = min(gsets, key=lambda S: sorted(gkey[g] for g in S))
                    pick.append(sorted(col[d["reps"][g]] for g in first))
                perm_vals.append(measures(pick, uni, C, ref))
            res_k[name] = {"folds_with_ties": int(sum(n > 1 for n in n_tied)), "n_tied": n_tied,
                           "deterministic": None if base is None else {m: float(v) for m, v in base.items()},
                           "random": {m: summary([dv[m] for dv in draws]) for m in draws[0]},
                           "group_order": {m: summary([pv[m] for pv in perm_vals]) for m in perm_vals[0]}}
        out["k"][int(k)] = res_k
    path = T / f"stability_ties_{args.tag}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, r in out["k"].items():
        for name, v in r.items():
            print(f"k={k} {name:15s} ties in {v['folds_with_ties']:2d} folds | det {v['deterministic']} | "
                  f"random N5 {v['random']['nogueira_d5']} | order N5 {v['group_order']['nogueira_d5']}")
    print("->", path)


if __name__ == "__main__":
    main()
