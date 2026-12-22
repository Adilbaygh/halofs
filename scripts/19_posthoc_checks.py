"""Post hoc checks of the archived results (review of 22 December 2026). Read-only; no source data are used.

Run:  python scripts/19_posthoc_checks.py   (after 06_experiments.py and 07_paper_tables.py)
Writes results/tables/posthoc_checks.json; run_revision5.sh keeps the printed summary in
results/logs/rev5_posthoc.log.

None of these checks was pre-specified. Like scripts/verify_public_results.py, they use the interval
endpoints archived in exp_<tag>_details.jsonl (six decimals) and the uniform weights w_j = 1/p.
  1. Upper ranking: in how many fold-budget cases with k < m the minimax subset is the set of the k groups
     with the largest upper score F_U({g}) = sum_j w_j u_jg, the mean upper coefficient (ties: group order).
  2. k = 1: in how many outer folds the minimax, maximin and midpoint subsets are the same group.
  3. Main analysis, k = 2 and 3: outer folds in which the held-out regret of the minimax subset exceeds R* for
     at least one held-out matrix. Corollary 1 bounds the regret only for matrices inside the training box.
  4. Main analysis, k = 2 and 3: ties of the midpoint optimum broken by the largest sum of the singleton upper
     scores F_U({g}) over the groups g of the subset (not the coverage score F_U(S)), then by the group order,
     instead of by the group order alone. The held-out regret of a subset depends only on its groups, so the
     regret of the new choice is taken from a method that chose the same groups in that fold (the script stops
     if none did).
  5. Main analysis: mean difference of held-out regret from the minimax subset with its 95 % confidence
     interval from the corrected resampled t-test (Section 4; the p values are those of sheet 4_regret).
"""
import json

import numpy as np
import pandas as pd
from _common import ROOT
from scipy import stats

from halofs.evaluation.stats import corrected_ttest

T = ROOT / "results/tables"
VARIANTS = ["main", "mM_only", "ssd_combined", "cap2000", "thr_lo", "thr_hi", "no_pct", "no_syn"]
INTERVAL = ["minimax", "maximin", "midpoint"]
COMPETITORS = ["maximin", "midpoint", "mrmr", "mrmr_g"]
EPS = 1e-12


def details(tag):
    lines = (T / f"exp_{tag}_details.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def groups(d, method):
    return tuple(sorted(int(g) for g in d["methods"][method]["groups"]))


def upper_scores(d):
    """F_U({g}) for every group g, with w_j = 1/p."""
    U = np.asarray(d["U"], dtype=float)
    return np.full(U.shape[0], 1.0 / U.shape[0]) @ U


def upper_ranking(d):
    """The k groups with the largest upper score; ties by group order."""
    order = np.argsort(-upper_scores(d), kind="stable")
    return tuple(sorted(int(g) for g in order[:d["k"]]))


def corrected_ci(diff, n_train, n_test, level=0.95):
    """Confidence interval of the mean paired difference, with the variance of the corrected t-test."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    J = len(diff)
    half = stats.t.ppf(0.5 + level / 2, J - 1) * np.sqrt((1 / J + n_test / n_train) * diff.var(ddof=1))
    return float(diff.mean() - half), float(diff.mean() + half)


def tie_break(d):
    """Midpoint optimum when its ties are broken by the largest sum of F_U({g}) over the groups g of the
    subset, then by group order: (groups, held-out regret)."""
    tied = [tuple(sorted(s)) for s in d["ties"]["midpoint"]]
    if groups(d, "midpoint") not in tied:
        raise ValueError(f"{(d['rep'], d['fold'], d['k'])}: archived midpoint subset missing from its ties")
    c = upper_scores(d)
    alt = min(tied, key=lambda s: (-sum(c[g] for g in s), s))
    known = [x["regret_test"] for m, x in d["methods"].items() if groups(d, m) == alt]
    if not known or np.ptp(known) > EPS:
        raise ValueError(f"{(d['rep'], d['fold'], d['k'])}: no archived held-out regret for {alt}")
    return alt, known[0]


def checks():
    """Compute and print the checks; returns the dictionary that main() writes."""
    out = {"note": "Post hoc checks, not pre-specified; archived endpoints (six decimals), w_j = 1/p.",
           "upper_ranking_and_k1": {}}
    print("1-2. Minimax subset vs the k groups with the largest upper score (cases with k < m);"
          " k = 1: folds where minimax, maximin and midpoint agree")
    for tag in VARIANTS:
        D = details(tag)
        cases = [d for d in D if d["k"] < d["m"]]
        same = sum(upper_ranking(d) == groups(d, "minimax") for d in cases)
        k1 = [d for d in D if d["k"] == 1]
        agree = sum(len({groups(d, m) for m in INTERVAL}) == 1 for d in k1)
        out["upper_ranking_and_k1"][tag] = {"cases_k_below_m": len(cases), "minimax_equals_upper_ranking": same,
                                            "folds_k1": len(k1), "folds_k1_interval_criteria_agree": agree}
        print(f"   {tag:13s} upper ranking {same}/{len(cases)}; k = 1 agreement {agree}/{len(k1)}")
    total = [sum(v[c] for v in out["upper_ranking_and_k1"].values())
             for c in ("minimax_equals_upper_ranking", "cases_k_below_m")]
    print(f"   all eight data sets: {total[0]}/{total[1]}")

    D = details("main")
    sizes = pd.read_csv(T / "exp_main_kstar.csv").set_index(["rep", "fold"])
    sheet = pd.read_excel(T / "paper_tables.xlsx", sheet_name="4_regret")
    names = {"maximin": "Maximin", "midpoint": "Midpoint", "mrmr": "mRMR", "mrmr_g": "mRMR-G"}
    out["main"] = {}
    for k in (1, 2, 3):
        rows = [d for d in D if d["k"] == k]
        res = {"folds": len(rows)}
        if k > 1:
            mm = [d["methods"]["minimax"] for d in rows]
            res["folds_R_star_positive"] = sum(x["regret_box"] > EPS for x in mm)
            res["folds_heldout_max_above_R_star"] = sum(x["regret_test_max"] > x["regret_box"] + EPS for x in mm)
            alt = [tie_break(d) for d in rows]
            mean = 1e3 * np.mean([[d["methods"]["minimax"]["regret_test"], d["methods"]["midpoint"]["regret_test"], a[1]]
                                  for d, a in zip(rows, alt)], axis=0)
            res["midpoint_ties"] = {
                "folds_with_ties": sum(len(d["ties"]["midpoint"]) > 1 for d in rows),
                "folds_choice_changed": sum(a[0] != groups(d, "midpoint") for d, a in zip(rows, alt)),
                "folds_new_choice_equals_minimax": sum(a[0] == groups(d, "minimax") for d, a in zip(rows, alt)),
                "mean_heldout_regret_e3": {"minimax": round(mean[0], 6), "midpoint": round(mean[1], 6),
                                           "midpoint_upper_tie_break": round(mean[2], 6)},
                "share_of_gap_removed": round((mean[1] - mean[2]) / (mean[1] - mean[0]), 4)}
        res["difference_from_minimax_e3"] = {}
        base = {(d["rep"], d["fold"]): d["methods"]["minimax"]["regret_test"] for d in rows}
        for m in COMPETITORS:
            keys = [(d["rep"], d["fold"]) for d in rows]
            diff = 1e3 * np.array([d["methods"][m]["regret_test"] - base[key] for d, key in zip(rows, keys)])
            part = sizes.loc[keys]
            lo, hi = corrected_ci(diff, part.n_train.mean(), part.n_test.mean())
            p = corrected_ttest(diff, part.n_train.mean(), part.n_test.mean())[1]
            ref = sheet.loc[(sheet.k == k) & (sheet.method == names[m]), "p_test_vs_minimax"]
            if len(ref) != 1 or not np.isclose(p, ref.iloc[0], rtol=1e-6, atol=1e-12, equal_nan=True):
                raise ValueError(f"k={k}, {m}: p value {p} differs from sheet 4_regret")
            res["difference_from_minimax_e3"][m] = {"mean": round(float(diff.mean()), 6),
                                                   "ci95": [round(lo, 6), round(hi, 6)],
                                                   "p": round(p, 6) if np.isfinite(p) else None}
        out["main"][k] = res
        print(f"\nMain analysis, k = {k} ({len(rows)} folds)")
        if k > 1:
            print(f"   3. held-out regret of the minimax subset above R* for some held-out matrix:"
                  f" {res['folds_heldout_max_above_R_star']}/{len(rows)} folds"
                  f" ({res['folds_R_star_positive']} folds with R* > 0)")
            t = res["midpoint_ties"]
            r = t["mean_heldout_regret_e3"]
            print(f"   4. midpoint ties in {t['folds_with_ties']} folds; the upper-score tie-break changes"
                  f" {t['folds_choice_changed']} choices ({t['folds_new_choice_equals_minimax']} equal the minimax"
                  f" subset); mean held-out regret x1e-3: minimax {r['minimax']:.4f}, midpoint {r['midpoint']:.4f},"
                  f" midpoint with the upper-score tie-break {r['midpoint_upper_tie_break']:.4f};"
                  f" share of the gap removed {t['share_of_gap_removed']:.1%}")
        for m, v in res["difference_from_minimax_e3"].items():
            p = "-" if v["p"] is None else f"{v['p']:.3f}"
            print(f"   5. {m:8s} minus minimax: {v['mean']:.4f} x1e-3, 95% CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}],"
                  f" p = {p}")
    return out


def main():
    out = checks()
    path = T / "posthoc_checks.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("\n->", path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
