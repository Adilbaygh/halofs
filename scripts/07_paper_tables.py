"""Tables (results/tables/paper_tables.xlsx) and figures (results/figures/*.png) for the manuscript.

Revision of 5 December 2026:
* Table 1: common budget (k* of minimax + logistic regression) and BA of every method at its own k*;
  corrected t-test (Nadeau-Bengio) formula, df, fold sizes and paired differences (sheet 3b);
* group-constrained mRMR (mRMR-G); number of distinct groups covered by plain mRMR;
* stability: Nogueira (d = 6, d = 5), Sechidis (2020), group level; sensitivity to the tie-breaking rule;
* test scenarios falling inside the training box; ablation with a single common score; synthetic regimes;
* label checks and new sensitivity variants (thr_lo, thr_hi, no_pct, no_syn).
Review of 22 December 2026: the reference of Figure 1 (all six traits) is the mean over the same outer folds as
the methods at each k (sheet 2b_fig1_reference; at k = 4 only the 10 folds whose training part has four groups),
drawn as a short dashed segment at each k instead of one line over the 15 folds (RULES.md, rule 31); sheet
10c_hit_by_missing_A gives the detection of the two strongest synthetic blocks by the missingness of the
strong block (Section 6 of the manuscript; RULES.md, rule 25).
Version 1.1.0 (peer review of December 2026): Figure 1 is 1.435 in instead of 2.2 in high at the column width, with
its legend in two rows below the axes and STIX text like the manuscript's Times; the line of minimax regret also
stands for UB-rank, whose BA of LR is the same in every outer fold and at every k (checked against
results/r24/ranking_main_folds.csv; where that file does not match, as with other inputs, the line is labelled with
minimax regret alone and a message says so). Its values are unchanged.
Values are written unrounded (values read from a JSON summary keep the rounding of that file; the column BA
of sheets 2 and 3 is a "mean ± SD" text with 3 decimals, and sheet 3 also has the unrounded BA_mean);
18_supplementary.py rounds the numbers once, for display.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from _common import ROOT

from halofs.evaluation.stats import corrected_ttest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T = ROOT / "results/tables"
F = ROOT / "results/figures"
F.mkdir(parents=True, exist_ok=True)
NAMES = {"minimax": "Minimax regret", "maximin": "Maximin", "midpoint": "Midpoint", "mrmr_g": "mRMR-G",
         "mrmr": "mRMR", "random": "Random", "all": "All six traits"}
ORDER = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr", "random", "all"]
SEL = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr"]
VARIANTS = ["main", "mM_only", "ssd_combined", "cap2000", "thr_lo", "thr_hi", "no_pct", "no_syn"]


def ms(s):
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def meta(tag):
    return json.loads((T / f"exp_{tag}_meta.json").read_text(encoding="utf-8"))


def kstar(tag):
    return pd.read_csv(T / f"exp_{tag}_kstar.csv")


def sizes(tag):
    k = kstar(tag)
    return k.n_train.mean(), k.n_test.mean()


def at_budget(res, ks, method, clf, budget):
    """BA per fold: budget = 'common' (k_star) or 'own' (k_star_<method>_<clf>)."""
    r = res[(res.method == method) & (res.clf == clf)]
    if method == "all":
        return r.set_index(["rep", "fold"]).BA
    col = "k_star" if budget == "common" else f"k_star_{method}_{clf}"
    if col not in ks:
        return pd.Series(dtype=float)
    kk = ks.set_index(["rep", "fold"])[col]
    r = r.set_index(["rep", "fold"])
    return r[r.k == kk.reindex(r.index)].BA


sheets = {}
variants = [v for v in VARIANTS if (T / f"exp_{v}_folds.csv").exists()]

# 1. Data
rows = []
for v in variants:
    m = meta(v)
    rows.append({"Variant": v, "Species": m["n_species"], "Genera": m["n_genera"], "Families": m.get("n_families"),
                 "Synonym-matched": m.get("n_synonym_matched"),
                 "Classes": "/".join(str(m["classes"][c]) for c in sorted(m["classes"])),
                 "Thresholds": m.get("thresholds"), "Units": ", ".join(m.get("units") or []),
                 "m": m["m"], "Groups": "; ".join("+".join(g) for g in m["groups"]),
                 "Cap mM": m.get("max_plausible_mM"), **{f"q {t}": q for t, q in m["observed_fraction"].items()}})
sheets["1_data"] = pd.DataFrame(rows)

# 2. Main result by k
res = pd.read_csv(T / "exp_main_folds.csv")
ks_main = kstar("main")
lg = res[res.clf == "logreg"]
tab = (res[res.method.isin(SEL + ["random"])].groupby(["clf", "k", "method"])
       .agg(BA=("BA", ms), n_folds=("BA", "size"), regret_box=("regret", "mean"), regret_test=("regret_test", "mean"),
            regret_test_max=("regret_test_max", "mean"), groups_covered=("n_groups", "mean"),
            cov_inside=("cov_inside", "mean"), cov_below=("cov_below", "mean"), cov_above=("cov_above", "mean"))
       .reset_index())
sheets["2_main_by_k"] = tab

# 2b. Reference of Figure 1: all six traits (LR) on the outer folds that every method has at each k; a budget k
# is evaluated only in folds with at least k groups in the training part, so at k = 4 these are 10 of 15 folds
FIG1 = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr", "random"]
all6 = lg[lg.method == "all"].set_index(["rep", "fold"]).BA
rows = []
for k in sorted(lg.k[lg.method != "all"].unique()):
    folds = {mth: sorted(map(tuple, lg[(lg.k == k) & (lg.method == mth)][["rep", "fold"]].values.tolist()))
             for mth in FIG1}
    if any(f != folds[FIG1[0]] for f in folds.values()):
        raise ValueError(f"Figure 1: the methods are not evaluated on the same outer folds at k = {k}")
    ref = all6.reindex(pd.MultiIndex.from_tuples(folds[FIG1[0]], names=["rep", "fold"]))
    if ref.isna().any():
        raise ValueError(f"Figure 1: all six traits have no BA in a fold of k = {k}")
    rows.append({"k": int(k), "n_folds": len(ref), "BA_mean": ref.mean(), "BA_SE": ref.std() / np.sqrt(len(ref))})
fig1_ref = pd.DataFrame(rows)
sheets["2b_fig1_reference"] = fig1_ref

# 3. Table 1: common and own budgets, corrected t-test (chance = 1/3)
ntr, nte = sizes("main")
J = len(ks_main)
rows, paired = [], {}
for clf in ["logreg", "rf"]:
    for budget in ["common", "own"]:
        ref = at_budget(res, ks_main, "minimax", clf, "common")
        base = at_budget(res, ks_main, "all", clf, budget)
        for mth in ORDER:
            s = at_budget(res, ks_main, mth, clf, budget)
            if not len(s):
                continue
            if budget == "common" and clf == "logreg":
                paired[mth] = s
            t0, p0 = corrected_ttest(s.values, ntr, nte, mu0=1 / 3, alternative="greater")
            d_all = (s - base.reindex(s.index)).values
            d_mm = (s - ref.reindex(s.index)).values
            t1, p1 = corrected_ttest(d_all, ntr, nte) if mth != "all" else (np.nan, np.nan)
            ref_row = mth == "minimax" and budget == "common"   # the reference itself
            t2, p2 = corrected_ttest(d_mm, ntr, nte) if not ref_row else (np.nan, np.nan)
            kcol = "k_star" if budget == "common" else f"k_star_{mth}_{clf}"
            kd = ks_main[kcol].value_counts().sort_index().to_dict() if kcol in ks_main and mth != "all" else {}
            rows.append({"clf": clf, "budget": budget, "method": NAMES[mth], "n_folds": len(s), "BA": ms(s),
                         "BA_mean": s.mean(), "t_vs_chance": t0, "p_vs_chance": p0,
                         "diff_vs_minimax_common": float(np.nanmean(d_mm)) if not ref_row else np.nan,
                         "p_vs_minimax_common": p2 if not ref_row else np.nan,
                         "diff_vs_all": float(np.nanmean(d_all)) if mth != "all" else np.nan,
                         "p_vs_all": p1 if mth != "all" else np.nan,
                         "k_star_counts": json.dumps({int(a): int(b) for a, b in kd.items()})})
t3 = pd.DataFrame(rows)
t3.attrs["note"] = f"t = mean(d)/sqrt((1/J + n_te/n_tr) var(d)), J = {J}, df = {J - 1}, n_tr = {ntr:.1f}, n_te = {nte:.1f}"
sheets["3_table1_budgets"] = t3
pf = pd.DataFrame(paired)
pf.columns = [NAMES[c] for c in pf.columns]
pf = pf.reset_index().merge(ks_main[["rep", "fold", "n_train", "n_test", "k_star"]], on=["rep", "fold"])
for c in [NAMES[m] for m in ORDER if NAMES[m] in pf]:
    pf[f"{c} - 1/3"] = pf[c] - 1 / 3
    if c != NAMES["minimax"]:
        pf[f"{c} - Minimax"] = pf[c] - pf[NAMES["minimax"]]
pf["test_formula"] = t3.attrs["note"]
sheets["3b_paired_folds_logreg_common"] = pf

# 4. Regret: training box and independent test scenarios, paired comparison with minimax
rows = []
for k in sorted(lg.k.unique()):
    g = lg[(lg.k == k) & lg.method.isin(SEL)]
    if g.regret_test.fillna(0).sum() == 0:
        continue
    mm = g[g.method == "minimax"].set_index(["rep", "fold"])
    for mth in SEL:
        s = g[g.method == mth].set_index(["rep", "fold"])
        d = (s.regret_test - mm.regret_test.reindex(s.index)).values
        # A budget may be feasible in only some folds. Use those same pairs for the
        # correction factor, including at k = 4, where ten folds contribute.
        matched = ks_main.set_index(["rep", "fold"]).loc[s.index[np.isfinite(d)]]
        t, p = (corrected_ttest(d, matched.n_train.mean(), matched.n_test.mean())
                if mth != "minimax" else (np.nan, np.nan))
        rows.append({"k": k, "method": NAMES[mth], "n_folds": len(s), "regret_box": s.regret.mean(),
                     "regret_test_mean": s.regret_test.mean(),
                     "regret_test_max": s.regret_test_max.mean(),
                     "groups_covered": s.n_groups.mean(),
                     "folds_fewer_than_k_groups": int((s.n_groups < k).sum()),
                     "folds_lower_than_minimax": int((d < -1e-12).sum()) if mth != "minimax" else np.nan,
                     "folds_higher_than_minimax": int((d > 1e-12).sum()) if mth != "minimax" else np.nan,
                     "p_test_vs_minimax": p if mth != "minimax" else np.nan})
sheets["4_regret"] = pd.DataFrame(rows)

# 5. Stability (over the outer folds) and sensitivity to the tie-breaking rule
st = meta("main")["stability"]
rows = []
for k, d in st.items():
    for mth in SEL:
        if mth in d:
            rows.append({"k": int(k), "method": NAMES[mth], **{a: b for a, b in d[mth].items()}})
sheets["5_stability"] = pd.DataFrame(rows)
tp = T / "stability_ties_main.json"
if tp.exists():
    ti = json.loads(tp.read_text())
    rows = []
    for k, d in ti["k"].items():
        for crit, v in d.items():
            for meas in ["nogueira_d5", "sechidis_d5", "nogueira_groups"]:
                rows.append({"k": int(k), "criterion": crit, "measure": meas, "folds_with_ties": v["folds_with_ties"],
                             "deterministic": (v["deterministic"] or {}).get(meas),
                             "random_mean": v["random"][meas]["mean"], "random_q025": v["random"][meas]["q025"],
                             "random_q975": v["random"][meas]["q975"], "order_min": v["group_order"][meas]["min"],
                             "order_max": v["group_order"][meas]["max"]})
    sheets["5b_ties"] = pd.DataFrame(rows)

# 6. Sensitivity variants: one row = one variant (logistic BA at the common k*, test regret, stability)
def stab(m, k, mth, meas):
    v = (m.get("stability") or {}).get(str(k), {}).get(mth)
    return v.get(meas) if isinstance(v, dict) else None


rows = []
for v in variants:
    r = pd.read_csv(T / f"exp_{v}_folds.csv")
    kv = kstar(v)
    a, b = sizes(v)
    m = meta(v)
    row = {"Variant": v, "Species": m["n_species"], "Classes": "/".join(str(m["classes"][c]) for c in sorted(m["classes"])),
           "m": m["m"], "k_star_counts": json.dumps({int(x): int(y) for x, y in kv.k_star.value_counts().sort_index().items()})}
    for mth in ORDER:
        s = at_budget(r, kv, mth, "logreg", "common")
        row[f"BA_{mth}"] = s.mean()
        row[f"p_{mth}"] = corrected_ttest(s.values, a, b, 1 / 3, "greater")[1]
    for k in (2, 3):
        g = r[(r.clf == "logreg") & (r.k == k)]
        reg = {mth: g[g.method == mth].regret_test.mean() for mth in SEL}
        for mth in SEL:
            row[f"regret_k{k}_{mth}"] = reg[mth]
        other = {x: y for x, y in reg.items() if x != "minimax"}
        best = min(other, key=other.get)
        row[f"best_other_k{k}"] = NAMES[best]
        row[f"regret_k{k}_best_other"] = other[best]
        for mth in SEL:
            row[f"nogueira_d5_k{k}_{mth}"] = stab(m, k, mth, "nogueira_d5")
            row[f"sechidis_d5_k{k}_{mth}"] = stab(m, k, mth, "sechidis_d5")
    rows.append(row)
sheets["6_sensitivity"] = pd.DataFrame(rows)

# 7. Grouping for different tau_rho
rows = []
for t in ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7"]:
    if not (T / f"exp_tau{t}_folds.csv").exists():
        continue
    m = meta(f"tau{t}")
    r = pd.read_csv(T / f"exp_tau{t}_folds.csv")
    r = r[(r.clf == "logreg")]
    # m_train: groups in the outer training part; where m_train == k, every group method selects all groups
    # and has held-out regret 0 by construction
    r = r.merge(kstar(f"tau{t}").drop_duplicates(["rep", "fold"])[["rep", "fold", "m_train"]], on=["rep", "fold"])
    for k in [2, 3]:
        g = r[r.k == k]
        if not len(g):
            continue
        for mth in SEL:
            s = g[g.method == mth]
            rows.append({"tau_rho": float(t), "m": m["m"], "groups": "; ".join("+".join(x) for x in m["groups"]),
                         "k": k, "method": NAMES[mth], "n_folds": len(s),
                         "folds_m_train_eq_k": int((s.m_train == k).sum()), "BA": s.BA.mean(),
                         "regret_test": s.regret_test.mean(),
                         "nogueira_d5": stab(m, k, mth, "nogueira_d5"),
                         "sechidis_d5": stab(m, k, mth, "sechidis_d5")})
sheets["7_tau_rho"] = pd.DataFrame(rows)

# 8. Ablation with a single (full) score
ap = T / "ablation_fixed.csv"
if ap.exists():
    ab = pd.read_csv(ap)
    summ = pd.DataFrame(json.loads((T / "ablation_fixed.json").read_text()))
    pv = []
    for (k, v), g in ab.groupby(["k", "variant"], sort=False):
        full = ab[(ab.k == k) & (ab.variant == "full")].set_index(["rep", "fold"])
        g = g.set_index(["rep", "fold"])
        if v == "full":
            pv.append({"k": k, "variant": v, "p_regret_test_vs_full": np.nan, "p_BA_vs_full": np.nan})
            continue
        d1 = (g.regret_test_full - full.regret_test_full.reindex(g.index)).values
        d2 = (g.BA_logreg - full.BA_logreg.reindex(g.index)).values
        pv.append({"k": k, "variant": v, "p_regret_test_vs_full": corrected_ttest(d1, ntr, nte)[1],
                   "p_BA_vs_full": corrected_ttest(d2, ntr, nte)[1]})
    sheets["8_ablation_fixed"] = summ.merge(pd.DataFrame(pv), on=["k", "variant"])

# 9. Synthetic experiment (known blocks) and 10. regimes
sp = T / "synthetic_correlated_k2.json"
if sp.exists():
    sy = json.loads(sp.read_text())
    d = pd.DataFrame(sy["summary"])
    d.insert(0, "mean_ARI", sy["mean_ARI"])
    sheets["9_synthetic"] = d
rp = T / "synthetic_regimes_summary.csv"
if rp.exists():
    sheets["10_regimes"] = pd.read_csv(rp)
    rj = json.loads((T / "synthetic_regimes.json").read_text())
    rows = []
    for k, d in rj["summary"].items():
        for which in ["mean_all", "mean_when_criteria_differ"]:
            if not d.get(which):
                continue
            for mth, vals in d[which].items():
                rows.append({"k": int(k), "subset": which, "replicates": d["replicates"],
                             "replicates_with_disagreement": d["replicates_with_disagreement"],
                             "regimes_with_any_disagreement": d["regimes_with_any_disagreement"],
                             "method": NAMES[mth], **vals})
    sheets["10b_regimes_overall"] = pd.DataFrame(rows)
    # hit_AB by the missingness of the strong block A: the regime means weighted by their replicates, i.e. the mean
    # over the replicates of each level (Section 6 of the manuscript; RULES.md, rule 25)
    rows = []
    for (k, mA), g in sheets["10_regimes"].groupby(["k", "missing_A"]):
        wts = g["reps"] / g["reps"].sum()
        rows.append({"k": int(k), "missing_A": float(mA), "regimes": len(g), "replicates": int(g["reps"].sum()),
                     **{f"hit_AB_{m}": float((g[f"hit_AB_{m}"] * wts).sum()) for m in SEL}})
    sheets["10c_hit_by_missing_A"] = pd.DataFrame(rows)

# 11. Test scenarios falling inside the training box (minimax rows, so each fold and k counts once)
cv = lg[lg.method == "minimax"].groupby("k").agg(n_folds=("cov_inside", "size"), frac_matrices_inside=("cov_inside", "mean"),
                                                 frac_entries_below=("cov_below", "mean"),
                                                 frac_entries_above=("cov_above", "mean")).reset_index()
det = [json.loads(line) for line in open(T / "exp_main_details.jsonl", encoding="utf-8")]
byg = {}
for d in det:
    for gi, G in enumerate(d["groups"]):
        byg.setdefault((d["k"], "+".join(G)), []).append(d["heldout_coverage"]["outside_by_group"][gi])
cv_g = pd.DataFrame([{"k": k, "group": g, "n": len(v), "frac_outside": float(np.mean(v))}
                     for (k, g), v in sorted(byg.items())])
sheets["11_coverage"] = cv
sheets["11b_coverage_by_group"] = cv_g

# 12. Label checks
lp = T / "label_checks.json"
if lp.exists():
    sheets["12_label_rules"] = pd.DataFrame(json.loads(lp.read_text())["alternatives"])

with pd.ExcelWriter(T / "paper_tables.xlsx") as xw:
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name[:31], index=False)

# Figure 1: BA vs k (logistic regression); Figure 2: regret on the test scenarios and stability
plt.rcParams.update({"font.family": "serif", "font.size": 7})
mk = {"minimax": "o", "maximin": "s", "midpoint": "^", "mrmr_g": "v", "mrmr": "D", "random": "x"}
# Figure 1 is drawn at its printed size (one manuscript column, 2.9 in wide), so no text is below 7 pt in print. Since
# version 1.1.0 it is 1.435 in high instead of 2.2 in, and the line of minimax regret also stands for UB-rank, which
# has the same BA of LR in every outer fold at every k (results/r24/ranking_main_folds.csv, method "upper").
# With other inputs (README.md) or without that file, the line is labelled with minimax regret alone.
f1_key = ["rep", "fold", "k"]
f1_mm = lg[lg.method == "minimax"].set_index(f1_key).BA.sort_index()
f1_path = ROOT / "results/r24/ranking_main_folds.csv"
f1_ub = (pd.read_csv(f1_path).query("clf == 'logreg' and method == 'upper'").set_index(f1_key).BA.sort_index()
         if f1_path.is_file() else pd.Series(dtype=float))
f1_same = f1_ub.index.equals(f1_mm.index) and bool(np.allclose(f1_ub, f1_mm, rtol=0, atol=1e-9))
if not f1_same:
    print("Figure 1: the line of minimax regret is not labelled with UB-rank: results/r24/ranking_main_folds.csv "
          "is missing or does not give UB-rank the BA of LR of these minimax subsets in every outer fold and at every "
          "k (other inputs?); r24_experiments.py --upper-ranking reruns UB-rank on the same data")
with plt.rc_context({"font.family": "STIXGeneral", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7.4,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2}):
    fig, ax = plt.subplots(figsize=(2.9, 1.435), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.012, h_pad=0.012, hspace=0, wspace=0)
    hs = {}  # legend: the six methods and the two references
    for i, mth in enumerate(FIG1):
        g = lg[lg.method == mth].groupby("k").BA
        ax.errorbar(g.mean().index + (i - 2.5) * 0.07, g.mean(), yerr=g.std() / np.sqrt(g.count()), color=f"C{i}",
                    marker=mk[mth], ms=3, capsize=1.5, capthick=0.7, elinewidth=0.7, lw=0.7)
        hs[mth] = plt.Line2D([], [], color=f"C{i}", marker=mk[mth], ms=3, lw=0.7, label=NAMES[mth])
    hs["minimax"].set_label("Minimax, UB-rank" if f1_same else NAMES["minimax"])
    # all six traits on the same folds as the methods at each k (sheet 2b): a short dashed segment per k
    for r in fig1_ref.itertuples():
        ax.plot([r.k - 0.33, r.k + 0.33], [r.BA_mean] * 2, color="k", ls=(0, (4, 2)), lw=0.8, zorder=1)
    hs["all"] = plt.Line2D([], [], color="k", ls=(0, (4, 2)), lw=0.8, label=NAMES["all"])
    hs["chance"] = ax.axhline(1 / 3, color="gray", ls=":", lw=0.8, zorder=1, label="Chance")
    ax.set(xlabel="k: groups (traits for mRMR and Random)", ylabel="Balanced accuracy", xticks=list(fig1_ref.k),
           yticks=[0.30, 0.32, 0.34, 0.36])
    ax.xaxis.labelpad = 1
    fig.legend(handles=[hs[h] for h in ("minimax", "all", "maximin", "midpoint", "mrmr_g", "mrmr", "random", "chance")],
               ncol=4, loc="outside lower center", frameon=False, handlelength=1.3, handletextpad=0.35,
               columnspacing=0.55, labelspacing=0.25, borderpad=0.1, borderaxespad=0.2)
    fig.savefig(F / "fig1_BA_vs_k.png", dpi=600)

fig, axs = plt.subplots(1, 2, figsize=(3.15, 2.1))
kk = [2, 3]
w = 0.16
for i, mth in enumerate(SEL):
    vals = [lg[(lg.k == k) & (lg.method == mth)].regret_test.mean() * 1e3 for k in kk]
    axs[0].bar(np.arange(len(kk)) + (i - 2) * w, vals, w, label=NAMES[mth])
    axs[1].bar(np.arange(len(kk)) + (i - 2) * w, [st[str(k)][mth]["sechidis_d5"] for k in kk], w)
for a, t in zip(axs, ["(a) Held-out regret ×10$^{-3}$", "(b) Correlation-aware stability"]):
    a.set_xticks(range(len(kk)))
    a.set_xticklabels([f"k={k}" for k in kk])
    a.set_title(t, fontsize=7)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=5.5, ncol=5, loc="lower center", frameon=False, handlelength=1.2, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(F / "fig2_regret_stability.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
print("Tables:", T / "paper_tables.xlsx")
print(t3.attrs["note"])
for k, v in sheets.items():
    print("\n==", k)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(v.to_string(index=False))
