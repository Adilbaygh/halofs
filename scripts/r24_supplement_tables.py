"""Data of Supplementary Tables S12-S14 and of the UB-rank rows of Tables S5 and S10 (version 1.1.0, peer review of
December 2026; docs/RULES.md, rules 35-39).

Reads only archived files: those of results/r24/ (r24_experiments.py, r24_tables.py, r24_calibration.py,
r24_try_rows.py) and the published runs exp_<data set>_folds.csv, _kstar.csv and _meta.json of results/tables/, so it
needs no source data, and writes nine files to results/tables/, which 18_supplementary.py reads:
  r24_try_rows.json      TRY rows behind the species of the main analysis, counts only (Table S12);
  r24_try_variants.csv   main analysis with the published rule and with two medians over TRY rows, k = 2 and 3: species
                         and values that change, minimax subsets that change and mean held-out regret (Table S12);
  r24_ubrank_counts.csv  per data set, the cases (outer fold and budget with k < m) in which UB-rank differs from the
                         minimax subset, and the largest training lower bound of any fold and budget (Table S13);
  r24_ubrank_cases.csv   these cases one by one (Table S13);
  r24_lower_bounds.csv   training lower bounds of the published box in the main analysis, by budget: entries with
                         u_jg > 0, how many of them have l_jg > 0 before rounding, mean l_jg/u_jg and the largest l_jg
                         (Tables S13 and S15);
  r24_box_coverage.csv   for the published box and three others, by budget: mean margin eta, held-out entries and
                         matrices inside the box, mean held-out over mean training coefficient, mean R*, and the folds
                         in which some held-out regret of the minimax subset exceeds R* (Table S14, Part 1);
  r24_box_selection.csv  for the same boxes: folds with another choice than the published one, mean held-out regret
                         and stability of the minimax subset (Table S14, Part 2);
  r24_ubrank_budgets.csv UB-rank in the main analysis at the common and at its own budget, as the rows of Table S5;
  r24_ubrank_variants.csv UB-rank in the eight data sets, as the columns of Table S10.

The rows "published" and the data sets of Table S13 are the reruns of the published analyses (ranking_*); the script
stops if one of them made another choice than the archived run (against_archive in ranking_*_meta.json). A choice counts
as changed if its set of traits differs from the published one of the same fold and budget. UB-rank is the selector
"upper" of results/r24/. Its BA and held-out regret in Tables S5 and S10 are the archived values of the minimax subset
plus the difference between UB-rank and the minimax subset in the rerun, which is 0 wherever UB-rank chose the minimax
subset (all but three cases, Table S13); its budgets are the archived k* (common budget) and its own k* of the rerun.
Regrets and R* are in units of 1e-3 (*_e3); values are rounded to six decimals, those of r24_ubrank_budgets.csv
and r24_ubrank_variants.csv to ten, so that the four or three decimals of Tables S5 and S10 are rounded once.

Run:  python scripts/r24_supplement_tables.py     (run_r24.sh; a few seconds)
"""
import json
import math

import numpy as np
import pandas as pd
from _common import ROOT

from halofs.evaluation.stats import corrected_ttest

IN, OUT = ROOT / "results/r24", ROOT / "results/tables"
DATA_SETS = ["main", "mM_only", "ssd_combined", "cap2000", "thr_lo", "thr_hi", "no_pct", "no_syn"]
SELECTORS = {"minimax": "minimax", "ubrank": "upper", "maximin": "maximin", "midpoint": "midpoint", "mrmr_g": "mrmr_g",
             "mrmr": "mrmr"}     # name in the tables: name in results/r24/
WITH_BOX = ["minimax", "ubrank", "maximin", "midpoint"]     # mRMR and mRMR-G do not use the box
MATRICES = 60       # held-out matrices of a fold: 20 resamples of the test part x 3 imputers (RULES.md, rule 21)
TOL = 1e-12         # as in halofs.evaluation.heldout.box_coverage


def read_json(name):
    return json.loads((IN / name).read_text(encoding="utf-8"))


def details(tag):
    """Records of a run of r24_experiments.py: {(rep, fold, k): record}."""
    lines = (IN / f"{tag}_details.jsonl").read_text(encoding="utf-8").splitlines()
    return {(d["rep"], d["fold"], d["k"]): d for d in map(json.loads, lines)}


def published(variant):
    """The rerun of a published analysis; its choices must be the archived ones."""
    n = read_json(f"ranking_{variant}_meta.json")["against_archive"]["different_choices"]
    if n:
        raise SystemExit(f"ranking_{variant}: {n} choices differ from the archived run")
    return details(f"ranking_{variant}")


def mean(values):
    """Mean from the exactly rounded sum, so that the last digit does not depend on the computer."""
    values = [float(v) for v in values]
    return math.fsum(values) / len(values)


def traits(d, selector):
    return set(d["methods"][SELECTORS[selector]]["features"])


def changed(D, P, k, selector):
    """Outer folds in which the selector chose another set of traits at budget k than in the published analysis P."""
    cases = [q for q in D if q[2] == k]
    if sorted(cases) != sorted(q for q in P if q[2] == k):
        raise SystemExit(f"k = {k}: other outer folds than in the published analysis")
    return sum(traits(D[q], selector) != traits(P[q], selector) for q in cases)


def heldout_regret(rows):
    """Mean held-out regret of every selector over the records of one budget."""
    return {f"regret_{s}_e3": 1e3 * mean(d["methods"][m]["regret_test"] for d in rows) for s, m in SELECTORS.items()}


def coverage(rows):
    """Coverage of the held-out matrices, R* and folds above R*. rows: one tuple per fold with the share of matrices
    inside, of entries below l and above u, R* and the largest held-out regret of the minimax subset."""
    inside = [r[0] * MATRICES for r in rows]
    if any(abs(x - round(x)) > 1e-6 for x in inside):
        raise SystemExit(f"a share of held-out matrices is not a multiple of 1/{MATRICES}")
    below, above = mean(r[1] for r in rows), mean(r[2] for r in rows)
    return {"entries_inside": 1 - below - above, "entries_above": above, "entries_below": below,
            "matrices_inside": sum(round(x) for x in inside), "matrices": MATRICES * len(rows),
            "R_star_mean_e3": 1e3 * mean(r[3] for r in rows), "folds_above_R_star": sum(r[4] > r[3] + TOL for r in rows)}


def try_tables(P):
    """r24_try_rows.json and r24_try_variants.csv."""
    counts = read_json("try_rows.json")
    s, medians = counts["sets"]["main"], counts["main_with_medians"]
    rows_json = {
        "species": s["species"],
        "species_with_several_rows": s["species_with_several_try_rows_of_their_binomial"],
        "species_level_row_first": s["of_which_the_species_level_row_is_first_in_the_file"],
        "values_from_later_rows": s["values_taken_from_a_later_row"],
        "species_trait_pairs_differing_between_rows": s["factor_between_largest_and_smallest_value"]["species_trait_pairs"],
        "species_with_only_infraspecific_rows": s["species_without_a_species_level_row"],
        "species_with_several_try_names": s["species_reached_by_several_try_binomials"]}
    none = {"species_changed": 0, "values_changed": 0}
    out = []
    for name, D, data in (("published", P, none), ("median_rows", details("try_median"), medians["median"]),
                          ("median_names", details("try_median_names"), medians["median-names"])):
        for k in (2, 3):
            rows = [d for q, d in sorted(D.items()) if q[2] == k]
            out.append({"variant": name, "k": k, "folds": len(rows), "species_changed": data["species_changed"],
                        "values_changed": data["values_changed"], "minimax_changed": changed(D, P, k, "minimax"),
                        **heldout_regret(rows)})
    return rows_json, pd.DataFrame(out)


def ubrank_tables(P):
    """r24_ubrank_counts.csv and r24_ubrank_cases.csv."""
    counts, cases = [], []
    for v in DATA_SETS:
        D = P if v == "main" else published(v)
        free = [d for _, d in sorted(D.items()) if d["k"] < d["m"]]
        differ = [d for d in free if traits(d, "ubrank") != traits(d, "minimax")]
        counts.append({"data_set": v, "outer_folds": len({q[:2] for q in D}), "cases_k_below_m": len(free),
                       "ubrank_differs": len(differ),
                       "largest_lower_bound": max(x for d in D.values() for row in d["L"] for x in row)})
        for d in differ:
            a, b = (d["methods"][SELECTORS[s]] for s in ("minimax", "ubrank"))
            cases.append({"data_set": v, "rep": d["rep"], "fold": d["fold"], "m": d["m"], "k": d["k"],
                          **{f"{s}_groups": "; ".join("+".join(d["groups"][g]) for g in sorted(x["groups"]))
                             for s, x in (("minimax", a), ("ubrank", b))},
                          "box_regret_minimax_e3": 1e3 * a["regret_box"], "box_regret_ubrank_e3": 1e3 * b["regret_box"],
                          "heldout_regret_minimax_e3": 1e3 * a["regret_test"],
                          "heldout_regret_ubrank_e3": 1e3 * b["regret_test"]})
    return pd.DataFrame(counts), pd.DataFrame(cases)


def box_tables(P):
    """r24_box_coverage.csv and r24_box_selection.csv."""
    cover, select = [], []
    ratio = {}
    for box, tag in (("published", "ranking_main"), ("miller_madow", "miller_madow"), ("size_matched", "size_matched")):
        D, summary = P if box == "published" else details(tag), read_json(f"{tag}_summary.json")["regret"]
        stability = read_json(f"{tag}_meta.json")["stability"]
        for k in sorted({q[2] for q in D}):
            rows = [d for q, d in sorted(D.items()) if q[2] == k]
            ratio[box, k] = summary[str(k)]["coverage"]["heldout_to_training_mean_entry"]
            c = coverage([(d["heldout_coverage"]["frac_inside"], d["heldout_coverage"]["frac_below"],
                           d["heldout_coverage"]["frac_above"], d["R_star"], d["methods"]["minimax"]["regret_test_max"])
                          for d in rows])
            cover.append({"box": box, "k": k, "folds": len(rows), "eta_mean": 0.0, **c,
                          "heldout_over_training": ratio[box, k]})
            index = stability[str(k)]["minimax"]
            select.append({"box": box, "k": k, "folds": len(rows),
                           **{f"changed_{s}": changed(D, P, k, s) for s in WITH_BOX}, **heldout_regret(rows),
                           "nogueira_d5_minimax": index["nogueira_d5"], "sechidis_d5_minimax": index["sechidis_d5"]})
    # The margin eta widens the published box; the scenarios behind it, and so the ratio, stay the same. With l = 0 in
    # every entry the maximin criterion shows only its tie rule (RULES.md, rule 39), so its two cells stay empty.
    F = pd.read_csv(IN / "calibration_folds.csv")
    F = F[F.chosen]
    index = read_json("calibration_summary.json")["calibrated"]
    for k, g in F.groupby("k"):
        by = {m: x.sort_values(["rep", "fold"]) for m, x in g.groupby("method")}
        x, k = by["minimax"], int(k)
        if len(x) != sum(q[2] == k for q in P) or x.duplicated(["rep", "fold"]).any():
            raise SystemExit(f"calibration_folds.csv, k = {k}: one chosen margin per outer fold expected")
        if (x.positive_lower_bounds > 0).any():
            raise SystemExit(f"calibration_folds.csv, k = {k}: a lower bound stays above 0 with the chosen margin")
        cover.append({"box": "calibrated", "k": k, "folds": len(x), "eta_mean": mean(x.eta),
                      **coverage(list(zip(x.cov_inside, x.cov_below, x.cov_above, x.R_star, x.regret_test_max))),
                      "heldout_over_training": ratio["published", k]})
        mm = index[str(k)]["selectors"]["minimax"]
        select.append({"box": "calibrated", "k": k, "folds": len(x),
                       **{f"changed_{s}": None if s == "maximin" else int(by[SELECTORS[s]].changed.sum()) for s in WITH_BOX},
                       **{f"regret_{s}_e3": None if s == "maximin" else 1e3 * mean(by[m].regret_test)
                          for s, m in SELECTORS.items()},
                       "nogueira_d5_minimax": mm["nogueira"], "sechidis_d5_minimax": mm["sechidis"]})
    cover = pd.DataFrame(cover)[["box", "k", "folds", "eta_mean", "entries_inside", "entries_above", "entries_below",
                                 "matrices_inside", "matrices", "heldout_over_training", "R_star_mean_e3",
                                 "folds_above_R_star"]]
    select = pd.DataFrame(select)[["box", "k", "folds", *(f"changed_{s}" for s in WITH_BOX), "regret_minimax_e3",
                                   "regret_maximin_e3", "regret_midpoint_e3", "regret_mrmr_g_e3", "regret_mrmr_e3",
                                   "regret_ubrank_e3", "nogueira_d5_minimax", "sechidis_d5_minimax"]]
    return cover, select.astype({f"changed_{s}": "Int64" for s in WITH_BOX})


def lower_bound_table(P):
    """r24_lower_bounds.csv: the training lower bounds of the published box in the main analysis, by budget. The bounds
    of the details files are stored with 6 decimals, so whether a lower bound is above 0 is taken from the unrounded
    count of calibration_folds.csv at eta = 0 (the published box); l_jg/u_jg is averaged over the entries with
    u_jg > 0 of a fold and then over the folds, as l_jg/u_jg of the replicates of Tables S15 and S16."""
    F = pd.read_csv(IN / "calibration_folds.csv")
    F = F[(F.eta == 0) & (F.method == "minimax")].set_index(["rep", "fold", "k"])
    rows = []
    for k in sorted({q[2] for q in P}):
        entries, positive, ratio, largest = 0, 0, [], 0.0
        for q, d in sorted(P.items()):
            if q[2] != k:
                continue
            L, U = np.asarray(d["L"], dtype=float), np.asarray(d["U"], dtype=float)
            on = U > 0
            f = F.loc[q]
            if abs(float(f["R_star"]) - float(d["R_star"])) > 1e-6:
                raise SystemExit(f"calibration_folds.csv, fold {q}: eta = 0 is not the published box")
            entries += int(on.sum())
            positive += int(f["positive_lower_bounds"])
            ratio.append(mean(L[on] / U[on]))
            largest = max(largest, float(L.max()))
        if positive > entries:
            raise SystemExit(f"k = {k}: more positive lower bounds than entries with u > 0")
        rows.append({"k": k, "folds": len(ratio), "entries_u_positive": entries, "lower_bounds_positive": positive,
                     "l_over_u_mean": mean(ratio), "l_max": largest})
    return pd.DataFrame(rows)


def at_budget(values, budget):
    """values (indexed by rep, fold and k) in each outer fold at its budget budget[rep, fold]."""
    index = pd.MultiIndex.from_tuples([(r, f, int(k)) for (r, f), k in budget.items()], names=["rep", "fold", "k"])
    out = values.reindex(index)
    if out.isna().any():
        raise SystemExit("an outer fold has no value at its budget")
    return pd.Series(out.to_numpy(), index=budget.index)


def ubrank_folds(variant, D):
    """UB-rank in every outer fold, budget k and classifier of a published analysis: BA and held-out regret are the
    archived values of the minimax subset (exp_<variant>_folds.csv) plus the difference between UB-rank and the minimax
    subset in the rerun, which is 0 wherever UB-rank chose the minimax subset, so that the UB-rank rows match the
    archived rows of the other selectors. Also: whether UB-rank chose the minimax subset, per case."""
    key = ["rep", "fold", "k", "clf"]
    A = pd.read_csv(OUT / f"exp_{variant}_folds.csv")
    R = pd.read_csv(IN / f"ranking_{variant}_folds.csv")
    arc, mm, ub = (x[x.method == m].set_index(key)[["BA", "regret_test"]].sort_index()
                   for x, m in ((A, "minimax"), (R, "minimax"), (R, "upper")))
    if not (arc.index.equals(mm.index) and arc.index.equals(ub.index)) or arc.index.duplicated().any():
        raise SystemExit(f"ranking_{variant}: other folds, budgets or classifiers than the archived run")
    same = pd.Series([traits(D[q[:3]], "ubrank") == traits(D[q[:3]], "minimax") for q in ub.index], index=ub.index)
    diff = ub - mm
    if (diff[same] != 0).to_numpy().any():
        raise SystemExit(f"ranking_{variant}: UB-rank chose the minimax subset, but its BA or regret differs")
    return arc + diff, same


def ubrank_budget_table(P):
    """r24_ubrank_budgets.csv: UB-rank in the main analysis as the rows of Table S5 (sheet 3_table1_budgets of
    07_paper_tables.py): BA at the common budget (the archived k* of the minimax subset with LR) and at UB-rank's own
    budget (k_star_upper_<classifier> of the rerun), with the corrected resampled t-tests against chance (one-sided),
    against the minimax subset at the common budget and against all six traits, and the folds in which its BA equals
    that of the minimax subset at the common budget."""
    u, _ = ubrank_folds("main", P)
    A = pd.read_csv(OUT / "exp_main_folds.csv")
    K = pd.read_csv(OUT / "exp_main_kstar.csv").set_index(["rep", "fold"]).sort_index()
    own = pd.read_csv(IN / "ranking_main_kstar.csv").set_index(["rep", "fold"]).sort_index()
    if not own.index.equals(K.index) or K.index.duplicated().any():
        raise SystemExit("ranking_main_kstar.csv: other outer folds than the archived run")
    ntr, nte = K.n_train.mean(), K.n_test.mean()
    rows = []
    for clf in ("logreg", "rf"):
        ref = at_budget(A[(A.method == "minimax") & (A.clf == clf)].set_index(["rep", "fold", "k"]).BA, K.k_star)
        base = A[(A.method == "all") & (A.clf == clf)].set_index(["rep", "fold"]).BA
        if base.index.duplicated().any():
            raise SystemExit("exp_main_folds.csv: all six traits have more than one row in an outer fold")
        for budget, kk in (("common", K.k_star), ("own", own[f"k_star_upper_{clf}"])):
            s = at_budget(u.xs(clf, level="clf").BA, kk)
            d_mm, d_all = (s - ref).to_numpy(), (s - base.reindex(s.index)).to_numpy()
            counts = kk.value_counts().sort_index()
            rows.append({"clf": clf, "budget": budget, "method": "UB-rank", "n_folds": len(s),
                         "BA": f"{s.mean():.3f} ± {s.std(ddof=1):.3f}", "BA_mean": mean(s),
                         "p_vs_chance": corrected_ttest(s.to_numpy(), ntr, nte, mu0=1 / 3, alternative="greater")[1],
                         "diff_vs_minimax_common": mean(d_mm), "p_vs_minimax_common": corrected_ttest(d_mm, ntr, nte)[1],
                         "diff_vs_all": mean(d_all), "p_vs_all": corrected_ttest(d_all, ntr, nte)[1],
                         "k_star_counts": json.dumps({int(a): int(b) for a, b in counts.items()}),
                         "folds_same_BA_as_minimax_common": int((d_mm == 0).sum())})
    return pd.DataFrame(rows)


def ubrank_variant_table():
    """r24_ubrank_variants.csv: UB-rank in the eight data sets as the columns of Table S10 (sheet 6_sensitivity of
    07_paper_tables.py): BA of LR at the archived common k* with the one-sided corrected resampled t-test against
    chance, mean held-out regret (x1e-3) at k = 2 and 3, and stability at k = 2 over the UB-rank subsets of the rerun; with the
    fold-budget cases, those in which UB-rank chose another subset than the minimax subset, and the outer folds in which
    the rerun chose another common k* than the archived run (the archived k* is used)."""
    rows = []
    for v in DATA_SETS:
        D = published(v)
        u, same = ubrank_folds(v, D)
        K = pd.read_csv(OUT / f"exp_{v}_kstar.csv").set_index(["rep", "fold"]).sort_index()
        rerun = pd.read_csv(IN / f"ranking_{v}_kstar.csv").set_index(["rep", "fold"]).sort_index()
        if not rerun.index.equals(K.index) or K.index.duplicated().any():
            raise SystemExit(f"ranking_{v}_kstar.csv: other outer folds than the archived run")
        lr, cases = u.xs("logreg", level="clf"), same.xs("logreg", level="clf")
        s = at_budget(lr.BA, K.k_star)
        index = read_json(f"ranking_{v}_meta.json")["stability"]["2"]["upper"]
        if cases.xs(2, level="k").all():   # UB-rank = minimax at k = 2: the archived stability of the minimax subset
            arc = json.loads((OUT / f"exp_{v}_meta.json").read_text(encoding="utf-8"))["stability"]["2"]["minimax"]
            if any(abs(index[x] - arc[x]) > 1e-9 for x in ("nogueira_d5", "sechidis_d5")):
                raise SystemExit(f"ranking_{v}: the stability of UB-rank differs from the archived minimax subset")
        rows.append({"Variant": v, "cases": len(cases), "cases_ubrank_differs": int((~cases).sum()),
                     "folds_rerun_other_k_star": int((rerun.k_star != K.k_star).sum()), "BA_ubrank": mean(s),
                     "p_ubrank": corrected_ttest(s.to_numpy(), K.n_train.mean(), K.n_test.mean(), 1 / 3, "greater")[1],
                     **{f"regret_k{k}_ubrank_e3": 1e3 * mean(lr.regret_test.xs(k, level="k")) for k in (2, 3)},
                     "nogueira_d5_k2_ubrank": index["nogueira_d5"], "sechidis_d5_k2_ubrank": index["sechidis_d5"]})
    return pd.DataFrame(rows)


def tables():
    """The nine files: {name: text}."""
    P = published("main")
    rows_json, variants = try_tables(P)
    counts, cases = ubrank_tables(P)
    cover, select = box_tables(P)
    out = {"r24_try_rows.json": json.dumps(rows_json, indent=1) + "\n"}
    for name, df in (("r24_try_variants.csv", variants), ("r24_ubrank_counts.csv", counts), ("r24_ubrank_cases.csv", cases),
                     ("r24_lower_bounds.csv", lower_bound_table(P)), ("r24_box_coverage.csv", cover),
                     ("r24_box_selection.csv", select), ("r24_ubrank_budgets.csv", ubrank_budget_table(P)),
                     ("r24_ubrank_variants.csv", ubrank_variant_table())):
        decimals = 10 if name in ("r24_ubrank_budgets.csv", "r24_ubrank_variants.csv") else 6
        out[name] = df.round(decimals).to_csv(index=False, lineterminator="\n")
    return out


def main():
    for name, text in tables().items():
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"results/tables/{name}")
        print(text)


if __name__ == "__main__":
    main()
