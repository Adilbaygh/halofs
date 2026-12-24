"""Supplementary material of the manuscript: Tables S1-S16 (results/supplementary/Supplementary_Material.docx).

Source: the results in results/tables/ (paper_tables.xlsx created by 07_paper_tables.py, which also holds
stability_ties_main.json, label_checks.json, exp_<variant>_meta.json, posthoc_checks.json from 19_posthoc_checks.py
and iterative_cap.json from 20_iterative_cap.py, for Table S11) and the small example (the same as in
run_toy_example.py). Version 1.1.0 adds Tables S12-S16: Tables S12-S14 from the r24_*.csv and r24_try_rows.json
files that r24_supplement_tables.py writes from results/r24/, Table S15 from the files of
21_synthetic_regimes_ubrank.py and 23_synthetic_paired_ci.py, and Table S16 from those of
22_interval_box_simulation.py; it also adds the UB-rank rows of Tables S5 and S10 (r24_ubrank_budgets.csv and
r24_ubrank_variants.csv); the note to Table S14 also reads results/r24/calibration_folds.csv. The manuscript cites
the post hoc checks and Tables S11-S16, so the script stops, before it writes anything, if posthoc_checks.json or
a file of the UB-rank rows or of Tables S12-S16 is missing, or if iterative_cap.json (all five stages, limits 10
and 200), synthetic_regimes_ubrank.json (27 regimes, 40 replicates, the result of --check) or
interval_box_simulation.json (64 regimes, 1,000 replicates, 50 of them verified) does not hold the complete run.
Only public files are read, so the script also runs in the public package. Values are rounded once, here
(the BA "mean ± SD" text of Table S5 once, in 07_paper_tables.py or r24_supplement_tables.py); values that the
scripts store rounded (the stability indices in exp_<tag>_meta.json, the ablation and synthetic JSON summaries) are shown with
their stored decimals, except that Tables S4 and S10 round stability to 2 decimals.
No author names are written (so the file is also suitable for double-blind review).

Run:  python scripts/18_supplementary.py   (after 07_paper_tables.py, 19_posthoc_checks.py, 20_iterative_cap.py
      and the scripts of run_r24.sh)
"""
import json

import numpy as np
import pandas as pd
from _common import ROOT
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

from halofs.optimization import separate_difference, solve_maximin, solve_midpoint, solve_minimax_regret
from halofs.optimization.brute_force import brute_regrets
from halofs.optimization.exact_diff import exact_difference

T = ROOT / "results/tables"
OUT = ROOT / "results/supplementary"
OUT.mkdir(parents=True, exist_ok=True)
TITLE = ("Minimax Regret Selection of Correlated Plant Trait Groups under Interval Uncertainty: "
         "A Case Study on Halophyte Salinity Records")
PT = pd.read_excel(T / "paper_tables.xlsx", sheet_name=None)
LJ = json.loads((T / "label_checks.json").read_text(encoding="utf-8"))


def required(name, script, complete=lambda d: True):
    """A result file that the manuscript cites: stop with a clear message if it is missing or incomplete."""
    path = T / name
    if not path.is_file():
        raise SystemExit(f"results/tables/{name} is missing: run python scripts/{script} first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not complete(data):
        raise SystemExit(f"results/tables/{name} does not hold the complete check: run python scripts/{script} "
                         "with its default settings")
    return data


def required_csv(name, script):
    """A result table that the manuscript cites (Tables S5, S10, S12-S16): stop with a clear message if it is missing."""
    path = T / name
    if not path.is_file():
        raise SystemExit(f"results/tables/{name} is missing: run python scripts/{script} first")
    return pd.read_csv(path)


# Post hoc checks (19_posthoc_checks.py) and the check of the iteration limit of the iterative imputer
# (20_iterative_cap.py, Table S11: all five stages, limits 10 and 200).
PH = required("posthoc_checks.json", "19_posthoc_checks.py")
IC = required("iterative_cap.json", "20_iterative_cap.py",
              lambda d: d.get("reference_cap") == 10 and d.get("caps") == [10, 200]
              and set(d.get("stages", {})) == {"main", "full", "variants", "sweep", "ablation"}
              and all(set(s.get("caps", {})) == {"10", "200"} for s in d["stages"].values()))
# UB-rank (version 1.1.0) in the main analysis and the variants: rows of Tables S5 and S10 (r24_supplement_tables.py)
UBB = required_csv("r24_ubrank_budgets.csv", "r24_supplement_tables.py")
UBV = required_csv("r24_ubrank_variants.csv", "r24_supplement_tables.py")
UB_MAIN = UBV.set_index("Variant").loc["main"]
LC = {"units": pd.DataFrame(LJ["units"]), "alternative_rules": pd.DataFrame(LJ["alternatives"])}   # counts only
TRAIT = {"plant_height": "height", "seed_mass": "seed mass", "leaf_area": "leaf area", "lma": "LMA",
         "leaf_n": "leaf nitrogen", "stem_density": "SSD"}

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Mm(297), Mm(210)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Mm(15))
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.font.size = Pt(10)
st.paragraph_format.space_after = Pt(4)


def para(text, bold=False, italic=False, size=None, align=None, after=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def heading(text):
    p = para(text, bold=True, size=11, after=3)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.keep_with_next = True
    return p


def fmt_up(v, nd):
    """v rounded up to nd decimals, for a bound stated as 'at most'."""
    return f"{np.ceil(v * 10 ** nd - 1e-9) / 10 ** nd:.{nd}f}"


def fmt(v, nd=3):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{v:.{nd}f}"


def table(df, nd=None, widths=None, size=8):
    nd = nd or {}
    df = df.copy()
    for c in df.columns:   # integer columns (repeat, fold, count) without a fractional part
        if df[c].dtype.kind == "f" and df[c].notna().any() and np.allclose(df[c].dropna() % 1, 0):
            df[c] = df[c].astype("Int64").astype(object).where(df[c].notna(), None)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c))
        r.bold = True
        r.font.size = Pt(size)
    for _, row in df.astype(object).iterrows():   # object rows keep integers as integers
        cells = t.add_row().cells
        for j, c in enumerate(df.columns):
            cells[j].text = ""
            r = cells[j].paragraphs[0].add_run(fmt(row[c], nd.get(c, 3)))
            r.font.size = Pt(size)
    for row in t.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
    hdr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    hdr.append(th)
    if widths is None:   # column width from the text length (a header may wrap onto two lines)
        lens = []
        for j, c in enumerate(df.columns):
            vals = [len(fmt(v, nd.get(c, 3))) for v in df[c]]
            head = max(len(str(c)) / 2, max((len(x) for x in str(c).split()), default=1))
            lens.append(max([head] + vals))
        widths = [min(max(n * 1.75 * size / 8 + 4, 9), 90) for n in lens]
        total = sum(widths)
        if total > 267:
            widths = [wd * 267 / total for wd in widths]
    t.autofit = False
    for j, wd in enumerate(widths):
        t.columns[j].width = Mm(wd)
    for row in t.rows:
        for j, wd in enumerate(widths):
            row.cells[j].width = Mm(wd)
    gap = doc.add_paragraph().paragraph_format
    gap.space_after = Pt(0)
    gap.line_spacing = Pt(4)
    return t


def note(text):
    p = para(text, italic=False, size=9, after=4)
    return p


def groups_text(g):
    return "; ".join("{" + ", ".join(TRAIT.get(x, x) for x in grp.split("+")) + "}" for grp in g.split("; "))


def kstar_text(v):
    """'{"1": 5, "2": 8}' -> '1 (5), 2 (8)': each chosen k* with its number of outer folds; '–' if none."""
    d = json.loads(v) if isinstance(v, str) else {}
    return ", ".join(f"{a} ({b})" for a, b in d.items()) or "–"


# ---------------------------------------------------------------- title
para("Supplementary Material", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para(TITLE, italic=True, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
note("Tables S1–S16 complement the manuscript. Tables S1–S11 were produced by the "
     "reproducibility package (command bash run_revision5.sh, about 1.75 h on 4 cores) and Tables S12–S16 by the post "
     "hoc checks that version 1.1.0 adds after the peer review (bash run_r24.sh; the files are named under each "
     "table); the corresponding files are in its results/tables folder: "
     "paper_tables.xlsx holds the values of Tables S4–S10 sheet by sheet, except the UB-rank rows of Tables S5 and S10, "
     "which come from r24_ubrank_budgets.csv and r24_ubrank_variants.csv, label_checks.json those of Tables S1 and "
     "S2, Table S3 is computed by 18_supplementary.py and Table S11 comes from iterative_cap.json. Values computed from "
     "the CSV result files, and "
     "the tie-breaking results of Table S7, are stored unrounded and rounded once here, except BA, mean ± SD in "
     "Table S5, which paper_tables.xlsx stores as this text with 3 decimals; the other stability indices "
     "(4 decimals) and the summaries in ablation_fixed.json (regrets 6 decimals, the rest 4) and in the synthetic "
     "JSON files (4 or 5 decimals) are stored rounded and are shown with their stored decimals, except that "
     "Tables S4 and S10 round stability to 2 decimals. "
     "Notation follows the manuscript: k is the budget, LR the "
     "class-balanced logistic regression, RF the random forest, BA the balanced accuracy, and p values come from the "
     "corrected resampled t-test with J = 15 outer folds (14 degrees of freedom), or J = 10 (9 degrees of freedom) "
     "at k = 4, which exists in 10 outer folds only; the t-tests of Table S16 use the 1,000 replicates of each "
     "simulated regime, with Holm's correction over its 64 regimes.")

# ---------------------------------------------------------------- S1
heading("Table S1. Unit conversion to NaCl-equivalent concentration and the plausibility filter")
u = LC["units"].copy()
u = u[u.unit != "(unparsed)"]
u.columns = ["Unit", "Factor to mM", "Records, all", "Records, matched species", "Records used, labelled species",
             "Excluded, all", "Excluded, matched species"]
table(u, nd={"Factor to mM": 4})
alt = LC["alternative_rules"].set_index("rule")
ec = alt.loc["no EC limit (5400 mM only)"]
lost = LJ["matched_all_values_excluded_count"]
note(f"Each parsed salinity value counts as one record: the export holds {int(u['Records, all'].sum()):,} of them "
     "(column 'Records, all'). "
     "Conversions: c = 10·EC for EC in dS/m; c = 1000·s/58.44 = 17.11·s for s in g/kg or PSU (1 kg of a dilute "
     "solution taken as 1 L; treating PSU as NaCl puts seawater of 35 PSU at 599 mM, an overestimate); c = s/58.44 for "
     "mg/L; c = 171.1·s for percent read as w/v. The plausibility filter removes values that are implausible for an "
     "NaCl solution near room temperature: a converted value above 5,400 mM, the molarity of a saturated NaCl solution "
     "(26.4 % w/w, density about 1.20 g/mL, about 317 g/L; the solubility of 360 g per kg of water is a molality, "
     "6.16 mol/kg, and is not used), and an EC above 250 dS/m, a screening cutoff near the conductivity of saturated "
     "NaCl solution, about 251 dS/m at 25 °C and 277 dS/m at 30 °C (CRC Handbook of Chemistry and Physics, 42nd ed., "
     "p. 2606, as tabulated in the YSI 3200 conductivity instrument manual, Appendix D), because "
     "c = 10·EC holds only for dilute solutions and maps such a solution to about 2,500 mM. Neither limit is a strict "
     "physical bound, since solubility and conductivity rise with temperature. The largest EC value kept is 203 dS/m "
     "and the smallest one "
     "that the EC limit removes is 290 dS/m, so any EC limit c with 203 ≤ c < 290 dS/m gives the same data. "
     "The filter removed "
     f"{LJ['records_excluded_all']} values ({LJ['records_excluded_matched']} of them for species matched to TRY, "
     f"and {lost} matched species lost all their values); the second table counts them by the limit that each value "
     "exceeded first (the EC limit is checked before the molar limit). Compared with the 5,400 mM rule alone, which "
     "gives the same labels as the earlier 6,100 mM rule, the EC limit removed "
     f"{int(ec['alt_only'])} labelled species and labelled {int(ec['main_only'])} more, and changed the class of "
     f"none of the {int(ec['n_common_with_main'])} species labelled under both rules (Table S2). The removed values "
     "are not listed here: 14_label_checks.py lists them with their species in label_checks.xlsx (sheet "
     "excluded_records), which it writes from the source data (README.md) and which is not in the public "
     "repository.")
by_rule, matched_by_rule = LJ["records_excluded_by_rule"], LJ["records_excluded_matched_by_rule"]
ex = pd.DataFrame([[label, by_rule.get(key, 0), matched_by_rule.get(key, 0)]
                   for key, label in (("EC", "EC above 250 dS/m"), ("molar", "NaCl equivalent above 5,400 mM"))]
                  + [["Total", LJ["records_excluded_all"], LJ["records_excluded_matched"]]],
                  columns=["Plausibility limit", "Values removed", "Of them, species matched to TRY"])
if ex.iloc[:-1, 1:].sum().tolist() != ex.iloc[-1, 1:].tolist():
    raise ValueError("the values removed by each limit do not add up to the totals in label_checks.json")
table(ex, widths=[80, 40, 60])

# ---------------------------------------------------------------- S2
heading("Table S2. Label checks and alternative labelling rules")
e = LJ["excluded"]
note(f"Of {LJ['ehaloph_species']:,} eHALOPH species, {LJ['try_matched_any']} were matched to TRY and "
     f"{LJ['matched_with_value']} had at least one retained salinity value ({LJ['synonym_matched']} matched through "
     f"synonyms). {LJ['included']} species have a unique admissible class (classes "
     f"{'/'.join(str(LJ['classes'][c]) for c in sorted(LJ['classes']))}; {LJ['included_synonym']} matched through "
     f"synonyms); {e['n']} ({100 * e['share_of_matched']:.1f} %) have records on both sides of a threshold and were "
     f"excluded (admissible class sets {', '.join(f'{a}: {b}' for a, b in e['class_sets'].items())}; all of them have at "
     f"least {e['min_records']} records; median U/L {e['median_U_over_L']}); "
     f"{LJ['matched_all_values_excluded_count']} matched species lost all their values to the plausibility filter "
     f"(Table S1). Among the labelled species, "
     f"{LJ['included_single_record']} have a single record, {LJ['included_near_threshold']} have a value within 10 % of "
     f"200 or 500 mM, {LJ['included_with_percent']} have percent records ({LJ['percent_records_in_analysis']} records) "
     f"and {LJ['included_with_over_2000']} have a value above 2,000 mM. The table compares the main labels with "
     "alternative rules; 'changed' counts species labelled under both rules whose class differs, and the last two "
     "columns count species labelled under only one rule. The record-level values, the near-threshold species and the "
     "percent records are listed in label_checks.xlsx, and species_table.csv gives the match type, records, [L, U], "
     "admissible classes and the label or exclusion reason of every matched species with a salinity record; "
     "14_label_checks.py writes both files from the TRY archive and the eHALOPH export, and they are not in the "
     "public repository because eHALOPH values have no open licence.")
a = LC["alternative_rules"].copy()
a.columns = ["Rule", "Labelled", "Classes", "Common with main", "Changed", "Main only", "Alternative only"]
table(a)

# ---------------------------------------------------------------- S3
heading("Table S3. Small verification example (p = m = 3, k = 2, w_j = 1/3) and a counterexample for Remark 1 "
        "(p = m = 4, k = 2, L = 0)")
L = np.array([[0.4, 0.3, 0.7], [0.5, 0.1, 0.6], [0.6, 0.7, 0.1]])
U = np.array([[0.5, 0.5, 0.8], [1.0, 0.6, 1.0], [0.9, 0.9, 0.5]])
w = np.full(3, 1 / 3)
res = solve_minimax_regret(L, U, w, 2, keep_matrix=True)
br = brute_regrets(L, U, w, 2)
name = lambda S: "{" + ", ".join(str(g + 1) for g in S) + "}"
note("Bounds (rows: traits, columns: groups): L = (0.4 0.3 0.7; 0.5 0.1 0.6; 0.6 0.7 0.1), "
     "U = (0.5 0.5 0.8; 1.0 0.6 1.0; 0.9 0.9 0.5).")
rows = []
for i, S in enumerate(res.sets):
    rows.append({"Subset S": name(S), "Worst score F_L(S)": res.worst_scores[i], "Midpoint score": res.mid_scores[i],
                 "Regret R(S) by (11)": res.regrets[i], "Regret by 2^9 = 512 vertices": br[i],
                 **{f"D(S, {name(T)})": res.D[i, j] for j, T in enumerate(res.sets)}})
table(pd.DataFrame(rows))
S13, S23 = (0, 2), (1, 2)
note(f"The minimax regret rule selects {name(res.best_set)} (R* = {res.best_regret:.3f}, Γ = {res.certificate:.3f}); "
     f"the maximin and midpoint rules select {name(solve_maximin(L, w, 2)[0])} and {name(solve_midpoint(L, U, w, 2)[0])}. "
     f"For S = {{1, 3}} and T = {{2, 3}} the exact difference (10) equals {exact_difference(S13, S23, L, U, w):.3f}, "
     f"whereas the separate estimate F_L(S) − F_U(T) equals {separate_difference(S13, S23, L, U, w):.3f}.")
# Counterexample for Remark 1: with L = 0 and m = 4, k = 2, the minimax subset need not be the set of the two
# groups with the largest upper scores F_U({g}) (tests/test_numeric_edges.py checks the same example).
U4 = np.array([[1.0, 0.0, 0.8, 0.0], [0.0, 0.9, 0.0, 0.7]] * 2)
L4, w4 = np.zeros_like(U4), np.full(4, 1 / 4)
res4 = solve_minimax_regret(L4, U4, w4, 2)
br4 = brute_regrets(L4, U4, w4, 2)
single = U4.T @ w4
top = tuple(sorted(np.argsort(-single, kind="stable")[:2].tolist()))
F_U = lambda S: float(w4 @ U4[:, list(S)].max(axis=1))
note("Counterexample: L = 0 and U = (1 0 0.8 0; 0 0.9 0 0.7; 1 0 0.8 0; 0 0.9 0 0.7), w_j = 1/4, k = 2. The upper "
     "scores of single groups, F_U({g}) = Σ_j w_j u_jg, are " + ", ".join(f"{v:.2f}" for v in single) + " for groups "
     "1–4. By Remark 1, R(S) is here the upper score of the two groups outside S, so the minimax subset leaves out the "
     "pair with the smallest joint upper score, which need not be the two groups with the smallest single scores:")
table(pd.DataFrame([{"Subset S": name(S), "Groups outside S": name(tuple(g for g in range(4) if g not in S)),
                     "Upper score F_U(S)": F_U(S), "Regret R(S) by (11)": res4.regrets[i],
                     "Regret over the 256 distinct vertices": br4[i]} for i, S in enumerate(res4.sets)]))
note(f"The minimax regret rule selects {name(res4.best_set)} (R* = {res4.best_regret:.2f}), whereas the two groups with "
     f"the largest upper scores, {name(top)}, have regret {res4.regrets[res4.sets.index(top)]:.2f}. Eight of the 16 "
     "entries have l_jg = u_jg = 0, so the 2^16 = 65,536 assignments of an end point to every entry give 256 distinct "
     "vertices of the box; the brute-force column maximizes over all assignments.")

# ---------------------------------------------------------------- S4
if "7_tau_rho" in PT:
    heading("Table S4. Grouping threshold sweep (τ_ρ = 0.2–0.7; 2 repeats × 5 outer folds, no inner cross-validation)")
    t = PT["7_tau_rho"].copy()
    g = t.drop_duplicates("tau_rho")[["tau_rho", "m", "groups"]].copy()
    g["groups"] = g["groups"].map(groups_text)
    g.columns = ["τ_ρ", "m", "Groups on the full data"]
    table(g, nd={"τ_ρ": 1})
    note("k runs from 1 to the number of groups m_tr of each outer training set, so a row whose k exceeds m_tr in some "
         "folds rests on fewer folds (column Folds). In the folds counted under 'Folds with m_tr = k' every group "
         "method (minimax, maximin, midpoint, mRMR-G) selects all groups and has held-out regret 0, so ties between "
         "them there are forced. The Sechidis index of a row treats trait pairs with |ρ_jl| ≥ τ_ρ of that row as "
         "similar (Table S7 uses 0.5), so at τ_ρ ≥ 0.6, where no pair of the five traits is that strongly correlated, "
         "it equals the Nogueira index. Stability needs at least two selections, so it is not defined for "
         "τ_ρ = 0.2, k = 3 (one fold).")
    folds = t.drop_duplicates(["tau_rho", "k"])[["tau_rho", "k", "n_folds", "folds_m_train_eq_k"]]
    order = [x for x in ["Minimax regret", "Maximin", "Midpoint", "mRMR-G", "mRMR"] if x in set(t.method)]
    for val, lab, nd_ in [("regret_test", "held-out regret ×10^−3", 3), ("BA", "BA of LR", 3),
                          ("sechidis_d5", "Sechidis stability", 2)]:
        if t[val].isna().all():
            continue
        w_ = t.pivot_table(index=["tau_rho", "k"], columns="method", values=val, aggfunc="first", dropna=False)
        oo = [x for x in order if x in w_.columns]
        w_ = w_[oo].reset_index().merge(folds, on=["tau_rho", "k"])
        if val == "regret_test":
            w_[oo] = w_[oo] * 1e3
        w_ = w_[["tau_rho", "k", "n_folds", "folds_m_train_eq_k"] + oo]
        w_.columns = ["τ_ρ", "k", "Folds", "Folds with m_tr = k"] + [f"{c}, {lab}" for c in oo]
        table(w_, nd={**{c: nd_ for c in w_.columns[4:]}, "τ_ρ": 1})

# ---------------------------------------------------------------- S5
heading("Table S5. Balanced accuracy at the common and own budgets, tests against chance and paired differences")
t = PT["3_table1_budgets"].copy()
parts = []   # UB-rank (version 1.1.0) after the minimax row of each classifier and budget
for (clf_, budget_), g in t.groupby(["clf", "budget"], sort=False):
    i = list(g["method"]).index("Minimax regret") + 1
    u = UBB[(UBB.clf == clf_) & (UBB.budget == budget_)]
    if len(u) != 1:
        raise SystemExit(f"r24_ubrank_budgets.csv: one UB-rank row expected for {clf_}, {budget_}")
    parts += [g.iloc[:i], u, g.iloc[i:]]
t = pd.concat(parts, ignore_index=True)
t["clf"] = t["clf"].map({"logreg": "LR", "rf": "RF"})
t["k_star_counts"] = t["k_star_counts"].map(kstar_text)
t = t[["clf", "budget", "method", "BA", "p_vs_chance", "diff_vs_minimax_common", "p_vs_minimax_common", "diff_vs_all",
       "p_vs_all", "k_star_counts"]]
t.columns = ["Classifier", "Budget", "Method", "BA, mean ± SD", "p vs 1/3 (one-sided)",
             "Difference from minimax (common)", "p", "Difference from all six", "p ", "k* (folds)"]
table(t, nd={"p vs 1/3 (one-sided)": 3, "p": 3, "p ": 3, "Difference from minimax (common)": 4,
             "Difference from all six": 4})
pf = PT["3b_paired_folds_logreg_common"].copy()
formula = pf["test_formula"].iloc[0]
u5 = UBB[(UBB.clf == "logreg") & (UBB.budget == "common")].iloc[0]
n5, f5 = int(u5["folds_same_BA_as_minimax_common"]), int(u5["n_folds"])
ub5_folds = f"all {f5}" if n5 == f5 else f"{n5} of the {f5}"
ub5_cases = (f"it chose the minimax subset in all {int(UB_MAIN['cases'])} fold-budget cases, so its BA is that of "
             "the minimax subset at the same k" if int(UB_MAIN["cases_ubrank_differs"]) == 0 else
             f"it chose another subset than the minimax subset in {int(UB_MAIN['cases_ubrank_differs'])} of the "
             f"{int(UB_MAIN['cases'])} fold-budget cases")
note("Common budget: the k* selected by inner cross-validation for the minimax subset with LR, applied to every "
     "selector; own budget: every selector and classifier choose their own k* in the same inner folds (smallest k "
     "within 0.02 of the best inner BA); k* (folds) lists each chosen k* with its number of outer folds. The "
     "own-budget minimax rows are compared with minimax at the common budget, which for LR is the same "
     "selection in every fold. Test: " + formula + ". UB-rank (version 1.1.0; scripts/r24_supplement_tables.py, "
     "results/tables/r24_ubrank_budgets.csv) is the upper-bound ranking of Table S13 in the rerun of the main "
     f"analysis (results/r24/), at the archived common k* or at its own k* chosen in the rerun; {ub5_cases}, and its "
     f"BA of LR at the common budget equals that of the minimax subset in {ub5_folds} folds below. Per-fold BA of LR "
     "at the common budget:")
cols = ["rep", "fold", "n_train", "n_test", "k_star"] + [c for c in pf.columns if c in
                                                         ("Minimax regret", "Maximin", "Midpoint", "mRMR-G", "mRMR",
                                                          "Random", "All six traits")]
pf = pf[cols].rename(columns={"rep": "Repeat", "fold": "Fold", "n_train": "n_tr", "n_test": "n_te", "k_star": "k*"})
table(pf)

# ---------------------------------------------------------------- S6
heading("Table S6. Regret on the training box and on held-out scenarios; box coverage of held-out coefficients")
t = PT["4_regret"].copy()
for c in ["regret_box", "regret_test_mean", "regret_test_max"]:
    t[c] = t[c] * 1e3
t = t[["k", "method", "n_folds", "regret_box", "regret_test_mean", "regret_test_max", "groups_covered",
       "folds_fewer_than_k_groups", "folds_lower_than_minimax", "folds_higher_than_minimax", "p_test_vs_minimax"]]
t.columns = ["k", "Method", "Folds", "Box regret ×10^−3", "Held-out regret ×10^−3 (mean)", "Held-out regret ×10^−3 (max)",
             "Groups covered", "Folds with < k groups", "Folds lower than minimax", "Folds higher than minimax",
             "p vs minimax"]
table(t, nd={"Groups covered": 2, "p vs minimax": 3})
# Box coverage by budget, fold by fold (the coverage columns are the same for every method and classifier).
fc = pd.read_csv(T / "exp_main_folds.csv")
fc = fc[(fc.method == "minimax") & (fc.clf == "logreg")].set_index(["rep", "fold", "k"])[
    ["cov_inside", "cov_below", "cov_above"]]


def same_coverage(k, ref=2):
    a, b = fc.xs(k, level="k").align(fc.xs(ref, level="k"), join="inner")
    return int((a - b).abs().max(axis=1).le(1e-12).sum()), len(a)


(s1, n1), (s3, n3), (s4, n4) = (same_coverage(k) for k in (1, 3, 4))
with (T / "exp_main_details.jsonl").open(encoding="utf-8") as f:
    cases = [json.loads(line) for line in f]
pi_zero = [d for d in cases if min(d["pi"]) == 0]
note("Held-out scenarios: 20 genus-level bootstrap resamples of the outer test species × 3 imputation rules (60 per "
     "fold), with the groups, representatives and π_g(k) of the training part; 'mean' and 'max' are the mean and the "
     "largest regret over the 60 scenarios of a fold, each averaged over the folds. An mRMR subset enters as the set of "
     "groups of its traits; "
     "with fewer than k groups it is compared with k-group competitors. Box coverage (shares of held-out coefficient "
     "entries below l_jg and above u_jg, so that the share inside reported in the manuscript is one minus their sum, "
     f"and share of held-out matrices entirely inside the box) at k = 3 equals that at k = 2 in {s3} of {n3} folds, at "
     f"k = 4 in {s4} of {n4} (k = 4 exists in these folds only, so its means differ) and at k = 1 in {s1} of {n1}: "
     "π_g(k) multiplies the training and held-out coefficients alike, so the box coverage changes with k only through "
     f"groups with π_g(k) = 0, whose coefficients are zero in both (such a group occurred in {len(pi_zero)} of the "
     f"{len(cases)} fold-budget cases of the main analysis). The plug-in mutual information "
     "on about 70 test species may be biased upwards relative to about 280 training species; Table S14 checks the "
     "box against this and other causes.")
cv = PT["11_coverage"].copy()
cv.columns = ["k", "Folds", "Matrices entirely inside", "Entries below l", "Entries above u"]
table(cv, nd={"Matrices entirely inside": 4, "Entries below l": 4, "Entries above u": 4})
cg = PT["11b_coverage_by_group"]
cg = cg[cg.k == 2].copy()
cg["group"] = cg["group"].map(lambda g: "{" + ", ".join(TRAIT.get(x, x) for x in g.split("+")) + "}")
cg = cg[["group", "n", "frac_outside"]]
cg.columns = ["Group (outer training part, k = 2)", "Folds", "Share of held-out entries outside the box"]
table(cg, nd={"Share of held-out entries outside the box": 3})
mn, rk = PH["main"], PH["upper_ranking_and_k1"]
same, cases = (sum(v[c] for v in rk.values()) for c in ("minimax_equals_upper_ranking", "cases_k_below_m"))
note(f"Post hoc checks (scripts/19_posthoc_checks.py, not pre-specified). The held-out regret of the minimax "
     f"subset exceeded R* for at least one held-out matrix in {mn['2']['folds_heldout_max_above_R_star']} of "
     f"{mn['2']['folds']} folds at k = 2 and {mn['3']['folds_heldout_max_above_R_star']} of {mn['3']['folds']} "
     f"at k = 3 ({mn['3']['folds_R_star_positive']} folds with R* > 0); Corollary 1 bounds the regret only for "
     "matrices inside the box. In "
     + ("all " if rk["main"]["minimax_equals_upper_ranking"] == rk["main"]["cases_k_below_m"]
        else f"{rk['main']['minimax_equals_upper_ranking']} of the ")
     + f"{rk['main']['cases_k_below_m']} fold-budget cases with k < m ({same} of {cases} over the eight data sets "
     "of Table S10; Table S13 lists the exceptions), the minimax subset was the set of the k groups with the "
     "largest upper score F_U({g}) = Σ_j w_j u_jg. Difference of the mean held-out regret of each selector from that of the minimax "
     "subset (×10^−3), with its 95 % confidence interval from the corrected resampled t-test (the p values above):")
names = {"maximin": "Maximin", "midpoint": "Midpoint", "mrmr_g": "mRMR-G", "mrmr": "mRMR"}
rows = [{"k": int(k), "Method": names[m], "Difference ×10^−3": v["mean"],
         "95 % CI ×10^−3": f"{fmt(v['ci95'][0])} to {fmt(v['ci95'][1])}", "p vs minimax": v["p"]}
        for k, r in mn.items() for m, v in sorted(r["difference_from_minimax_e3"].items(),
                                                  key=lambda kv: list(names).index(kv[0]))]
table(pd.DataFrame(rows), nd={"Difference ×10^−3": 3, "p vs minimax": 3})

# ---------------------------------------------------------------- S7
heading("Table S7. Selection stability over the 15 outer training sets and sensitivity to tie-breaking")
t = PT["5_stability"].copy()
t.columns = ["k", "Method", "Sets", "Nogueira (d = 6)", "Nogueira (d = 5)", "Sechidis (d = 5)", "Nogueira, groups"]
table(t, nd={c: 4 for c in t.columns[3:]})
note("Nogueira (d = 5): trait universe of the five traits that pass the observation threshold on the full data "
     "(height, leaf area, LMA, leaf nitrogen, seed mass); d = 6 adds SSD, which is never selectable. Sechidis: "
     "correlation-aware index with C_jl = |ρ_jl| (full-data pairwise Spearman correlations) for |ρ_jl| ≥ 0.5 and 0 "
     "otherwise, so among these five traits only height and seed mass (0.59) are similar; with C = I it equals the "
     "Nogueira index. A trait that fails the observation threshold in an outer training set (SSD in all 15, leaf "
     "nitrogen in 5) is coded as not selected there. Groups: "
     "Nogueira index of the selected groups matched to the full-data groups (each selected trait is mapped to the "
     "full-data group that contains it; for the group methods the selected trait is the representative of its "
     "fold-specific group, so a merged group such as {LMA, nitrogen} counts as the full-data group of its "
     "representative). Tie-breaking: the midpoint "
     "optimum was tied in some folds, and the deterministic rule returns the first tied subset in the order of the "
     "groups; 'random' draws one tied optimum uniformly (1,000 draws), 'orderings' applies the deterministic rule under "
     "all 720 orderings of the traits."
     + (f" UB-rank, the upper-bound ranking of Table S13 (version 1.1.0), chose the minimax subset in all "
        f"{int(UB_MAIN['cases'])} fold-budget cases of the main analysis, so its stability equals that of the "
        "minimax subset." if int(UB_MAIN["cases_ubrank_differs"]) == 0 else
        f" UB-rank, the upper-bound ranking of Table S13 (version 1.1.0), chose another subset than the minimax "
        f"subset in {int(UB_MAIN['cases_ubrank_differs'])} of the {int(UB_MAIN['cases'])} fold-budget cases of the "
        "main analysis."))
t2, t3 = PH["main"]["2"]["midpoint_ties"], PH["main"]["3"]["midpoint_ties"]
r2, r3 = t2["mean_heldout_regret_e3"], t3["mean_heldout_regret_e3"]
note(f"Post hoc (scripts/19_posthoc_checks.py): breaking the midpoint ties by the largest sum of the upper scores "
     f"F_U({{g}}) of the groups g in the subset, then by the group order, instead of by the group order alone, "
     f"changes the midpoint subset in {t2['folds_choice_changed']} folds at k = 2 and "
     f"{t3['folds_choice_changed']} at k = 3 (the new subset is the minimax subset in "
     f"{t2['folds_new_choice_equals_minimax']} and {t3['folds_new_choice_equals_minimax']} of the 15 folds) and "
     f"lowers the mean held-out regret of the midpoint subset from {r2['midpoint']:.3f} to "
     f"{r2['midpoint_upper_tie_break']:.3f} ×10^−3 at k = 2 and from {r3['midpoint']:.3f} to "
     f"{r3['midpoint_upper_tie_break']:.3f} ×10^−3 at k = 3 (minimax subset: {r2['minimax']:.3f} and "
     f"{r3['minimax']:.3f}), removing {100 * t2['share_of_gap_removed']:.1f} % and "
     f"{100 * t3['share_of_gap_removed']:.1f} % of the gap. The sum counts each group separately; it is not the "
     f"coverage score F_U(S).")
if "5b_ties" in PT:
    t = PT["5b_ties"].copy()
    t = t[t.k.isin([2, 3]) & (t.criterion != "minimax_R_only")]
    t["criterion"] = t["criterion"].map({"midpoint": "Midpoint", "maximin": "Maximin", "minimax": "Minimax regret"})
    t["measure"] = t["measure"].map({"nogueira_d5": "Nogueira (d = 5)", "sechidis_d5": "Sechidis",
                                     "nogueira_groups": "Nogueira, groups"})
    t["random"] = [f"{a:.4f} [{b:.4f}, {c:.4f}]" for a, b, c in zip(t.random_mean, t.random_q025, t.random_q975)]
    t["orderings"] = [f"{a:.4f}–{b:.4f}" for a, b in zip(t.order_min, t.order_max)]
    t = t[["k", "criterion", "measure", "folds_with_ties", "deterministic", "random", "orderings"]]
    t.columns = ["k", "Criterion", "Measure", "Folds with ties", "Deterministic", "Random: mean [2.5 %, 97.5 %]",
                 "Orderings: min–max"]
    table(t, nd={"Deterministic": 4})

# ---------------------------------------------------------------- S8
if "8_ablation_fixed" in PT:
    heading("Table S8. Ablation of the coefficient factors evaluated with the full score (15 outer folds)")
    t = PT["8_ablation_fixed"].copy()
    for c in [c for c in t.columns if c.startswith("regret")]:
        t[c] = t[c] * 1e3
    t = t.rename(columns={"variant": "Variant", "n_folds": "Folds", "same_as_full": "Same as full",
                          "regret_box_full": "Box regret ×10^−3", "regret_test_full": "Held-out regret ×10^−3",
                          "BA_logreg": "BA of LR", "BA_rf": "BA of RF", "nogueira_d5": "Nogueira (d = 5)",
                          "sechidis_d5": "Sechidis (d = 5)", "p_regret_test_vs_full": "p, held-out regret vs full",
                          "p_BA_vs_full": "p, BA of LR vs full"})
    table(t, nd={c: (3 if "regret ×" in c else 4) for c in t.columns})
    note("Each factor of (2) was replaced by one in turn; the ablated selection S_a was then evaluated with the full "
         "coefficient (2) on the training box and on the held-out scenarios, so all variants are compared on one score. "
         "'Same as full' counts folds in which S_a equals the full-model selection; p values compare each variant with "
         "the full model.")

# ---------------------------------------------------------------- S9
if "9_synthetic" in PT or "10_regimes" in PT:
    heading("Table S9. Synthetic benchmark with known blocks and pre-specified synthetic regimes")
    if "9_synthetic" in PT:
        t = PT["9_synthetic"].copy()
        table(t, nd={c: 4 for c in t.columns})
        note("Benchmark: 12 traits in four correlated blocks (loadings 0.75–0.90), 350 species in 60 genus-like blocks, "
             "three classes depending on blocks A (strong effect, 55 % missing) and B (weak effect); 20 replicates, each "
             "split once by genus (75 % training, 25 % test); 90 training and 20 held-out scenarios; k = 2. Ablated "
             "selections (minimax without q, r, π or ρ) are evaluated with the full held-out score.")
    if "10b_regimes_overall" in PT:
        t = PT["10b_regimes_overall"].copy()
        t["pop_regret"] = 1000 * t["pop_regret"]
        t = t.rename(columns={"pop_regret": "pop_regret ×10^−3"})
        table(t, nd={**{c: 5 for c in t.columns}, "pop_regret ×10^−3": 2})
    if "10_regimes" in PT:
        note("Regimes (configs/synthetic_regimes.yaml, fixed before the final run): training size 150, 300, 600; missing "
             "rate of the strongest block 0.3, 0.45, 0.6; signal multiplier 0.7, 1.0, 1.3; 40 replicates per regime, each "
             "with four independent random streams (loadings, training sample, population sample, selector); the selector "
             "used 15 genus-level bootstrap resamples × 2 imputation rules × extra masking of 0, 10 or 20 % (90 "
             "scenarios); population regret is computed with coefficients from 3,000 population species; 'when criteria differ' "
             "averages over replicates in which the three interval criteria did not all select the same subset. Interval "
             "width was not a design factor: at k = 2 the mean width u − l of the training box, taken over the entries "
             "with u > 0 (a group with π_g(k) = 0 has l = u = 0), was 0.037 (regime means "
             "0.013–0.075); it grew mainly with the signal (0.018, 0.036 and 0.058 for 0.7, 1.0 and 1.3) and fell with "
             "the training size (0.043, 0.036 and 0.033 for 150, 300 and 600). All 27 regimes at k = 1 and 2 follow in two "
             "parts (MM minimax, MX maximin, MD midpoint, mR mRMR, mRG mRMR-G; 'differ' is the share of replicates in which "
             "the minimax subset differs from the maximin or midpoint subset; regret is population regret ×10^-3; "
             "'optimal' is the share of replicates with a population-optimal subset; 'hit AB' is the number of the two "
             "strongest blocks (A, B) represented in the subset divided by k, averaged over replicates (at k = 2, the "
             "average share of the two blocks found); the full table is sheet 10_regimes of paper_tables.xlsx). "
             "Table S15 gives paired differences with 95 % intervals. Part 1, regret and optimality:")
        r = PT["10_regimes"].copy()
        meth = [("minimax", "MM"), ("maximin", "MX"), ("midpoint", "MD"), ("mrmr", "mR"), ("mrmr_g", "mRG")]
        base = pd.DataFrame({"k": r["k"], "n": r["n_train"], "missing A": r["missing_A"], "signal": r["signal"]})
        ta = base.copy()
        ta["width u − l"] = r["width"]
        ta["differ MX, %"] = 100 * r["diff_mm_maximin"]
        ta["differ MD, %"] = 100 * r["diff_mm_mid"]
        for m, ab in meth:
            ta[f"regret {ab}"] = 1000 * r[f"pop_regret_{m}"]
        for m, ab in meth:
            ta[f"optimal {ab}, %"] = 100 * r[f"pop_optimal_{m}"]
        nd = {c: 2 for c in ta.columns}
        nd.update({"missing A": 2, "signal": 1, "width u − l": 3})
        nd.update({c: 1 for c in ta.columns if "%" in c})
        table(ta, nd=nd, size=7)
        note("Part 2, detection of the two strongest blocks and balanced accuracy on the population sample:")
        tb = base.copy()
        for m, ab in meth:
            tb[f"hit AB {ab}, %"] = 100 * r[f"hit_AB_{m}"]
        for m, ab in meth:
            tb[f"BA {ab}"] = r[f"BA_{m}"]
        nd = {c: 3 for c in tb.columns}
        nd.update({"missing A": 2, "signal": 1})
        nd.update({c: 1 for c in tb.columns if "%" in c})
        table(tb, nd=nd, size=7)
        if "10c_hit_by_missing_A" in PT:   # quoted in Section 6 of the manuscript
            hm = PT["10c_hit_by_missing_A"]
            hm = hm[hm.k == 2].sort_values("missing_A")
            parts = ["%s %s" % (ab, ", ".join("%.2f" % v for v in hm[f"hit_AB_{m}"])) for m, ab in meth]
            note("At k = 2, 'hit AB' over all replicates of each missing rate of block A (0.3, 0.45 and 0.6; "
                 "sheet 10c_hit_by_missing_A of paper_tables.xlsx): " + "; ".join(parts) + ".")

# ---------------------------------------------------------------- S10
if "6_sensitivity" in PT:
    h = heading("Table S10. Sensitivity variants (LR at the common budget; held-out regret at k = 2 and 3, stability at k = 2)")
    h.paragraph_format.page_break_before = True
    t = PT["6_sensitivity"].copy()
    if sorted(UBV["Variant"]) != sorted(t["Variant"]):
        raise SystemExit("r24_ubrank_variants.csv: other data sets than sheet 6_sensitivity")
    t = t.merge(UBV, on="Variant", how="left", validate="one_to_one")   # UB-rank, version 1.1.0
    ab = {"minimax": "MM", "ubrank": "UB", "maximin": "MX", "midpoint": "MD", "mrmr_g": "mRG", "mrmr": "mR",
          "random": "rand", "all": "all"}
    keep = ["Variant", "Species", "Classes", "m", "k_star_counts"]
    keep += [f"BA_{m}" for m in ab if f"BA_{m}" in t]
    keep += [f"p_{m}" for m in ab if f"p_{m}" in t]
    t1 = t[keep].copy()
    t1["k_star_counts"] = t1["k_star_counts"].map(kstar_text)
    ren = {"k_star_counts": "k* (folds)"}
    ren.update({f"BA_{m}": f"BA {a}" for m, a in ab.items()})
    ren.update({f"p_{m}": f"p {a}" for m, a in ab.items()})
    t1 = t1.rename(columns=ren)
    other_k = [f"{n} outer fold{'s' if n > 1 else ''} of {v}"
               for v, n in zip(UBV["Variant"], UBV["folds_rerun_other_k_star"]) if n]
    note("Part 1: BA and one-sided p values against chance (1/3) by the corrected resampled t-test for the eight feature "
         "sets (MM minimax, UB UB-rank, MX maximin, MD midpoint, mRG mRMR-G, mR mRMR, rand random, all six traits); "
         "k* (folds) lists each chosen k* with its number of outer folds. UB-rank, the upper-bound ranking of Table S13 "
         "(version 1.1.0; scripts/r24_supplement_tables.py, results/tables/r24_ubrank_variants.csv), comes from the "
         "reruns of results/r24/ at the archived k*: its BA and held-out regret are the archived values of the minimax "
         "subset plus the difference between UB-rank and the minimax subset in the rerun, which is 0 wherever it chose "
         f"the minimax subset (all but {int(UBV['cases_ubrank_differs'].sum())} of the {int(UBV['cases'].sum())} "
         "fold-budget cases)."
         + (" The reruns chose another common k* than the archived runs in " + " and ".join(other_k) + "."
            if other_k else ""))
    table(t1, nd={c: 3 for c in t1.columns if c.startswith(("BA", "p "))}, size=7)
    t2 = pd.DataFrame({"Variant": t["Variant"]})
    for k in (2, 3):
        for m in ["minimax", "ubrank", "maximin", "midpoint", "mrmr_g", "mrmr"]:
            c = f"regret_k{k}_{m}"
            if m == "ubrank":   # stored x1e-3
                t2[f"k={k} {ab[m]}"] = t[f"{c}_e3"]
            elif c in t:
                t2[f"k={k} {ab[m]}"] = 1e3 * t[c]
        if f"best_other_k{k}" in t:
            t2[f"k={k} best other"] = t[f"best_other_k{k}"]
    note("Part 2: mean held-out regret (×10^-3) over the outer folds; 'best other' is the one of maximin, midpoint, "
         "mRMR-G and mRMR with the smallest regret.")
    table(t2, nd={c: 3 for c in t2.columns})
    t3 = pd.DataFrame({"Variant": t["Variant"]})
    # d: the traits of the stability universe (06_experiments.py extends the candidates of the full data by any
    # trait selected in an outer fold; the stored keys keep the name *_d5)
    uni = {v: json.loads((T / f"exp_{v}_meta.json").read_text(encoding="utf-8"))["stability_universe"]
           for v in t["Variant"]}
    t3["d"] = [len(uni[v]) for v in t["Variant"]]
    for m in ["minimax", "ubrank", "maximin", "midpoint", "mrmr_g", "mrmr"]:
        for ix, nm in (("nogueira", "Nogueira"), ("sechidis", "Sechidis")):
            c = f"{ix}_d5_k2_{m}"
            if c in t:
                t3[f"{nm} {ab[m]}"] = t[c]
    words = {4: "four", 5: "five", 6: "six"}
    base = uni[t["Variant"].iloc[0]]
    wider = [f"for {v} by " + " and ".join(TRAIT.get(x, x) for x in uni[v] if x not in base) + f" (d = {len(uni[v])})"
             for v in t["Variant"] if set(uni[v]) - set(base)]
    note(f"Part 3: stability at k = 2: Nogueira and Sechidis indices on the d traits of the stability universe, the "
         f"{words.get(len(base), len(base))} candidate traits of the full data (d = {len(base)}), extended by any trait "
         "that was selected in an outer fold" + (": " + "; ".join(wider) if wider else "")
         + "; UB-rank over its subsets in the reruns.")
    table(t3, nd={c: 2 for c in t3.columns if c != "d"})
    pv = t1[[c for c in t1.columns if c.startswith("p ")]].to_numpy(dtype=float)
    n_tests, (n_sets, n_feats) = int(np.isfinite(pv).sum()), pv.shape
    hits = [(v, int(n)) for v, n in zip(t1["Variant"], (pv < 0.05).sum(axis=1)) if n]
    low = ("One-sided p < 0.05 occurs " + " and ".join(
        (f"for {n} of the {n_feats} feature sets with {v}" if i == 0 else f"for {n} with {v}")
        for i, (v, n) in enumerate(hits)) if hits else "No one-sided p value is below 0.05")
    p_min = float(np.nanmin(pv))
    holm = (f"the smallest p value ({p_min:.3f}) is above the Holm threshold 0.05/{n_tests}" if p_min > 0.05 / n_tests
            else f"the smallest p value ({p_min:.3g}) is not above the Holm threshold 0.05/{n_tests}")
    note("Variants: mM_only (records in mM only), ssd_combined (gap-filled SSD), cap2000 (filter at 2,000 mM), thr_lo "
         "and thr_hi (thresholds 180/450 and 220/550 mM), no_pct (percent records removed), no_syn (synonym matches "
         "removed). Each variant changes the data (the labelled species, their labels or, for ssd_combined, the SSD "
         f"values), so BA values are descriptive comparisons of different data sets. {low}; {holm} for the "
         f"{n_tests} tests ({n_sets} data sets × {n_feats} feature sets)."
         " Table S11 repeats the variants with 200 rounds of the iterative imputer.")

# ---------------------------------------------------------------- S11
h = heading("Table S11. Iteration limit of the iterative imputer: the published 10 rounds against 200 rounds "
            "(post hoc check)")
h.paragraph_format.page_break_before = True
st, env = IC["stages"], IC["environment"]
ref, alt = str(IC["reference_cap"]), str(max(IC["caps"]))
MN = {"minimax": "Minimax", "maximin": "Maximin", "midpoint": "Midpoint", "mrmr_g": "mRMR-G", "mrmr": "mRMR"}
AB = {"minimax": "MM", "maximin": "MX", "midpoint": "MD", "mrmr_g": "mRG", "mrmr": "mR"}
STAGE = {"main": "main analysis", "full": "all species", "variants": "variants", "sweep": "threshold sweep",
         "ablation": "ablation"}
PART = {"training": "outer training parts", "test": "held-out resamples", "full_data": "all species"}

def tr(s):
    return " + ".join(TRAIT.get(x, x) for x in s.split(" + "))

def sci(v):
    return "–" if v is None else ("0" if v == 0 else f"{v:.2e}")

agree = [v for s in st.values() for v in s["against_archive"].values()]
n_cases, n_diff = sum(v["cases"] for v in agree), sum(v["different_choices"] for v in agree)
single = sum(p["single_observed_value_and_missing_entries"] for s in st.values() for p in s["samples"].values())
# mean held-out regret (x1e-3) at k = 2 and 3 of the main analysis and the seven variants, for both limits
mv = {c: {"main": st["main"]["caps"][c]["mean_heldout_regret_e3"]["main"],
          **st["variants"]["caps"][c]["mean_heldout_regret_e3"]} for c in (ref, alt)}
pub = PT["6_sensitivity"].set_index("Variant")
gap = max(abs(1e3 * pub.loc[t, f"regret_k{k}_{m}"] - mv[ref][t][k][m])
          for t in mv[ref] if t in pub.index for k in ("2", "3") for m in AB)
note("Post hoc check, not pre-specified (scripts/20_iterative_cap.py; results/tables/iterative_cap.json and "
     "results/logs/rev5_iterative_cap.log). One of the three imputation rules behind the scenarios is "
     f"scikit-learn's IterativeImputer with at most {ref} rounds (max_iter, the scikit-learn default; RULES.md, "
     "rules 14 and 33). The script repeated the main analysis, the fit on all species, the seven variants of "
     "Table S10, the threshold sweep of Table S4 and the ablation of Table S8 with the published folds, seeds and "
     f"resamples, once with {ref} and once with {alt} rounds, on {env['system']} (Python {env['python']}, NumPy "
     f"{env['numpy']}, SciPy {env['scipy']}, scikit-learn {env['scikit-learn']}). With {ref} rounds "
     + ("no choice of any selector differed from the published files" if n_diff == 0
        else f"{n_diff} choices differed from the published files")
     + f" in the {n_cases} cases (outer fold and budget, and the budgets on all species), but the bounds, R* "
     f"and regrets differed slightly (Part 7): its mean held-out regrets at k = 2 and 3 differ from the published "
     f"ones (Tables 2, S6 and S10) by at most {gap:.4f} ×10^−3. Both limits below are therefore taken from this run. The inner "
     "cross-validation uses median and 5-nearest-neighbour imputation only and was not rerun; the classifiers use "
     "median imputation only and were refitted only for the changed choices at the common budget k* (Part 5).")

rows = []
for s, v in st.items():
    f1 = v["caps"][alt]["iterative_fits"]
    for part, f in v["caps"][ref]["iterative_fits"].items():
        rows.append({"Stage": STAGE[s], "Imputed sample": PART[part], "Fits": f["distinct_fits"],
                     f"Criterion not met, {ref} rounds": f["criterion_not_met"],
                     f"Criterion not met, {alt} rounds": f1[part]["criterion_not_met"],
                     f"At the limit, {ref} rounds": f["n_iter_equals_limit"],
                     f"At the limit, {alt} rounds": f1[part]["n_iter_equals_limit"],
                     "Fewest observed values of a trait": v["samples"][part]["fewest_distinct_observed_values"]})
note("Part 1: fits of the iterative imputer. A fit that budgets, thresholds or ablations share counts once. "
     "'Criterion not met': the fit ended with scikit-learn's ConvergenceWarning; 'at the limit': n_iter_ equals the "
     "limit (a fit can also meet the criterion in its last round). The last column gives the fewest distinct "
     "observed values of a trait in a sample passed to an imputer; "
     + ("no sample had a trait with a single observed value and missing entries (RULES.md, rule 11)." if single == 0
        else f"{single} samples had a trait with a single observed value and missing entries (RULES.md, rule 11)."))
table(pd.DataFrame(rows))

rows = []
for k in st["main"]["caps"][ref]["mean_heldout_regret_e3"]["main"]:
    for c in (ref, alt):
        r = st["main"]["caps"][c]
        m, b = r["mean_heldout_regret_e3"]["main"][k], r["heldout_box"][k]
        rows.append({"k": int(k), "Rounds": int(c), **{MN[x]: m[x] for x in MN},
                     "Matrices inside the box": f"{b['matrices_inside_box']} of {b['heldout_matrices']}",
                     "Entries inside (mean)": b["mean_entrywise_coverage"],
                     "Folds with held-out regret above R*":
                         f"{b['folds_heldout_regret_above_R_star']} of {b['folds']}"})
u0, u1 = (st["main"]["caps"][c]["unrounded_bounds"]["main"] for c in (ref, alt))
nch = sum(st["main"]["caps"][alt]["changed_choices"].values())
note("Part 2: main analysis (Table 2, Section 5.3 and Table S6): mean held-out regret (×10^−3) of the five "
     "selectors, held-out matrices entirely inside the training box, mean share of held-out entries inside it, and "
     "folds in which the held-out regret of the minimax subset exceeded R* for at least one held-out matrix. "
     + (f"In the 15 outer folds no choice of the five selectors changed with {alt} rounds. " if nch == 0
        else f"{nch} choices changed with {alt} rounds (Part 4). ")
     + "On the unrounded bounds and with k < m, the minimax subset was the set of the k groups with the largest "
     f"upper scores in {u0['minimax_equals_upper_ranking']} and {u1['minimax_equals_upper_ranking']} of "
     f"{u0['cases_k_below_m']} cases ({ref} and {alt} rounds) and equal to the minimax subset with L = 0 in "
     f"{u0['minimax_equals_minimax_with_L_zero']} and {u1['minimax_equals_minimax_with_L_zero']}.")
table(pd.DataFrame(rows), nd={"Entries inside (mean)": 4, **{x: 4 for x in MN.values()}})

rows = []
for t in mv[ref]:
    for c in (ref, alt):
        row = {"Data set": t, "Rounds": int(c)}
        for k in ("2", "3"):
            row.update({f"k={k} {a}": mv[c][t][k][m] for m, a in AB.items()})
        rows.append(row)
s0, s1 = (st["variants"]["caps"][c]["main_and_variants"] for c in (ref, alt))
n_lt = sum(v["cases_k_below_m"] for v in st["variants"]["caps"][alt]["unrounded_bounds"].values())
n_mm = sum(c["method"] == "minimax" for c in st["variants"]["caps"][alt]["changed_cases"])
best, top, ub = "minimax_smallest_mean_heldout_regret", "largest_excess_over_the_best_rule_e3", "unrounded_bounds"
note("Part 3: mean held-out regret (×10^−3) at k = 2 and 3 in the main analysis and the seven variants (Section "
     "5.5 and Table S10; MM minimax, MX maximin, MD midpoint, mRG mRMR-G, mR mRMR). The minimax subset had the "
     f"smallest mean in {s0[best]['2']} and {s1[best]['2']} of the {s0['data_sets']} data sets at k = 2 ({ref} "
     f"and {alt} rounds) and in {s0[best]['3']} and {s1[best]['3']} at k = 3, and it exceeded the smallest mean by "
     f"at most {s0[top]['2']:.4f} and {s1[top]['2']:.4f} ×10^−3 at k = 2 and {s0[top]['3']:.4f} and "
     f"{s1[top]['3']:.4f} at k = 3. With {alt} rounds, {n_mm} of the {n_lt} minimax selections with k < m in the "
     "variants changed (Part 4). Over the eight data sets, the minimax subset was the set of the k groups with the "
     f"largest upper scores in {s0[ub]['minimax_equals_upper_ranking']} and {s1[ub]['minimax_equals_upper_ranking']}"
     f" of {s0[ub]['cases_k_below_m']} cases with k < m and equal to the minimax subset with L = 0 in "
     f"{s0[ub]['minimax_equals_minimax_with_L_zero']} and {s1[ub]['minimax_equals_minimax_with_L_zero']}.")
table(pd.DataFrame(rows), nd={c: 4 for c in rows[0] if c.startswith("k=")}, size=7)

rows = [{"Stage": STAGE[s], "Data set": "all species" if c["rep"] is None else c["data_set"], "Repeat": c["rep"],
         "Fold": c["fold"], "k": c["k"], "Method": MN.get(c["method"], c["method"]),
         f"{ref} rounds": tr(c["traits_reference"]), f"{alt} rounds": tr(c["traits"])}
        for s, v in st.items() for c in v["caps"][alt].get("changed_cases", [])]
none = [STAGE[s] for s, v in st.items() if not sum(v["caps"][alt].get("changed_choices", {}).values())]
note(f"Part 4: choices that differ between {ref} and {alt} rounds (repeat and fold of the outer cross-validation; "
     "the traits are the representatives of the selected groups)."
     + (" No choice changed in the " + " or the ".join(none) + "." if none else ""))
if rows:
    table(pd.DataFrame(rows))

ba = [b for s in ("main", "variants") for b in st[s]["caps"][alt].get("balanced_accuracy", [])]
if ba:
    rows = [{"Data set": b["data_set"], "Method": MN[b["method"]],
             "Classifier": {"logreg": "LR", "rf": "RF"}.get(b["classifier"], b["classifier"]),
             "Folds changed at k*": len(b["folds"]), f"Mean BA, {ref} rounds": b["mean_BA_reference"],
             f"Mean BA, {alt} rounds": b["mean_BA"], f"p, {ref} rounds": b["p_reference"], f"p, {alt} rounds": b["p"]}
            for b in ba]
    cross = sum((b["p_reference"] < 0.05) != (b["p"] < 0.05) for b in ba)
    note("Part 5: BA at the common budget k* for the changed choices of Part 4 that fall on k* of their fold (the "
         "other changes do not), with the one-sided corrected resampled t-test against chance (1/3) of Table S10; "
         f"the other folds keep their published BA. {'No' if cross == 0 else cross} p value"
         f"{'' if cross == 1 else 's'} cross{'es' if cross == 1 else ''} 0.05.")
    table(pd.DataFrame(rows), nd={c: 4 for c in rows[0] if c.startswith(("Mean", "p,"))})

rows = []
for k in st["full"]["caps"][ref]["subsets"]:
    for c in (ref, alt):
        v = st["full"]["caps"][c]["subsets"][k]
        rows.append({"k": int(k), "Rounds": int(c), **{MN[m]: tr(v[m]) for m in ("minimax", "maximin", "midpoint")},
                     "R*": v["R_star"], "2ε": v["two_eps"]})
AN = {"full": "Full score", "no_q": "Without q", "no_r": "Without r", "no_pi": "Without π", "no_rho": "Without |ρ|"}
ab0, ab1 = (st["ablation"]["caps"][c] for c in (ref, alt))
sw = [st["sweep"]["caps"][c]["minimax_smallest_or_tied"]["every_threshold"] for c in (ref, alt)]
note("Part 6: selection on all species (full_fit.json) and the ablation of Table S8 (mean held-out regret ×10^−3 "
     "of the minimax rule with one factor left out). The number of folds in which each ablated rule chose the "
     "subset of the full score " + ("did not change" if ab0["same_as_full"] == ab1["same_as_full"] else "changed")
     + ". In the threshold sweep of Table S4, the minimax subset had the smallest or a tied mean held-out regret "
     "at k = 2 and 3 for every threshold " + ("with both limits." if all(sw) else
                                              f"with {ref} rounds: {sw[0]}; with {alt} rounds: {sw[1]}."))
table(pd.DataFrame(rows), nd={"R*": 6, "2ε": 6})
rows = [{"k": int(k), "Rounds": int(c), **{AN[a]: st["ablation"]["caps"][c]["mean_heldout_regret_e3"]["main"][k][a]
                                            for a in AN}}
        for k in ab0["mean_heldout_regret_e3"]["main"] for c in (ref, alt)]
table(pd.DataFrame(rows), nd={a: 4 for a in AN.values()})

rows = []
for s, v in st.items():
    for t, a in v["against_archive"].items():
        d = a["largest_absolute_difference"]
        rows.append({"Stage": STAGE[s], "Data set": "all species" if s == "full" else t,
                     "Cases": a["cases"], "Different choices": a["different_choices"],
                     "Bounds": sci(d.get("bounds")), "R*": sci(d.get("R_star")), "2ε": sci(d.get("two_eps")),
                     "Box regret": sci(d.get("box_regret")), "Held-out regret": sci(d.get("heldout_regret"))})
note(f"Part 7: the run with {ref} rounds against the published files: cases (outer fold and budget; budget only for "
     "all species), choices that differ, and "
     "the largest absolute differences of the interval bounds (stored with 6 decimals), R*, 2ε (full_fit.json, 5 "
     "decimals), the regret on the training box (ablation) and the held-out regret. They are numerical differences "
     f"between the Linux computer of the published run and the {env['system']} computer of this run "
     "(docs/README_repro.md).")
table(pd.DataFrame(rows))

# ---------------------------------------------------------------- Tables S12-S16 (version 1.1.0)
# Post hoc checks added after the peer review of December 2026. Tables S12-S14 summarize the reruns of
# scripts/r24_experiments.py (results/r24/), written by scripts/r24_supplement_tables.py into results/tables/r24_*;
# Tables S15 and S16 come from 21_synthetic_regimes_ubrank.py, 22_interval_box_simulation.py and
# 23_synthetic_paired_ci.py. The published rows of Tables S12 and S14 repeat the archived values (Tables 2, S6 and
# S7); the script stops if the rerun of the published analysis on which the other rows rest differs from them by
# more than the numerical differences between computers (docs/README_repro.md).
MN6 = {"minimax": "Minimax", "ubrank": "UB-rank", "maximin": "Maximin", "midpoint": "Midpoint",
       "mrmr_g": "mRMR-G", "mrmr": "mRMR"}
AB6 = {"minimax": "MM", "ubrank": "UB", "maximin": "MX", "midpoint": "MD", "mrmr_g": "mRG", "mrmr": "mR"}
PUB = {"Minimax regret": "minimax", "Maximin": "maximin", "Midpoint": "midpoint", "mRMR-G": "mrmr_g", "mRMR": "mrmr"}
TOL_REGRET, TOL_STAB = 0.005, 1e-3   # x1e-3 for held-out regret; stability indices (stored with 4 decimals)


def archived(k):
    """Published values at budget k: mean held-out and box regret x1e-3 (Table 2, sheet 4_regret) and stability
    of the minimax subset (Table S7, sheet 5_stability, d = 5)."""
    r = PT["4_regret"][PT["4_regret"].k == k].set_index("method")
    s = PT["5_stability"][(PT["5_stability"].k == k) & (PT["5_stability"].method == "Minimax regret")].iloc[0]
    return ({PUB[m]: 1e3 * float(v) for m, v in r["regret_test_mean"].items()},
            1e3 * float(r.loc["Minimax regret", "regret_box"]), float(s["nogueira_d5"]), float(s["sechidis_d5"]))


def ci_text(lo, hi, nd=3):
    return f"[{fmt(float(lo), nd)}, {fmt(float(hi), nd)}]"


def excludes_zero(lo, hi):
    return bool(lo > 0 or hi < 0)


# ---------------------------------------------------------------- S12
h = heading("Table S12. TRY rows of a binomial and median aggregation of the TRY values: held-out regret at k = 2 "
            "and 3 (post hoc check)")
h.paragraph_format.page_break_before = True
TV = required_csv("r24_try_variants.csv", "r24_supplement_tables.py")
TJ = required("r24_try_rows.json", "r24_supplement_tables.py")
VAR = {"published": "published rule (Table 2)", "median_rows": "median over rows",
       "median_names": "median over names"}
rows, gap12 = [], 0.0
for _, r in TV.iterrows():
    reg = {m: float(r[f"regret_{m}_e3"]) for m in MN6}
    if r["variant"] == "published":   # the published row repeats Table 2
        if int(r["species_changed"]) or int(r["values_changed"]) or int(r["minimax_changed"]):
            raise SystemExit("r24_try_variants.csv: the published rule must change nothing")
        arc = archived(int(r["k"]))[0]
        gap12 = max([gap12] + [abs(reg[m] - arc[m]) for m in arc])
        reg = {**arc, "ubrank": arc["minimax"] if abs(reg["ubrank"] - reg["minimax"]) <= 1e-12 else reg["ubrank"]}
    rows.append({"TRY values": VAR.get(r["variant"], r["variant"]), "k": int(r["k"]), "Folds": int(r["folds"]),
                 "Species changed": int(r["species_changed"]), "Values changed": int(r["values_changed"]),
                 "Minimax subsets changed": int(r["minimax_changed"]), **{MN6[m]: reg[m] for m in MN6}})
s12 = pd.DataFrame(rows)
if gap12 > TOL_REGRET:
    raise SystemExit(f"the rerun of the published data differs from Table 2 by {gap12:.4f} x 1e-3")
rivals = [MN6[m] for m in ("maximin", "midpoint", "mrmr_g", "mrmr")]
not_lowest = [f"{v} at k = {k}" for v, k, mm, *o in zip(s12["TRY values"], s12["k"], s12["Minimax"],
                                                        *(s12[c] for c in rivals)) if not all(mm < x for x in o)]
note("Post hoc check, not pre-specified (scripts/r24_try_rows.py, r24_experiments.py and r24_supplement_tables.py; "
     "results/tables/r24_try_variants.csv and r24_try_rows.json; RULES.md, rules 1 and 36). The published data take "
     "each trait of a species from the first row of its binomial in the TRY file that has a value (RULES.md, rule 1). "
     f"Of the {TJ['species']} species of the main analysis, {TJ['species_with_several_rows']} have more than one row "
     f"under their binomial; the species-level row comes first in {TJ['species_level_row_first']} of them, and "
     f"{TJ['values_from_later_rows']} of the values used come from a later (variety or subspecies) row, although the "
     f"rows differ in {TJ['species_trait_pairs_differing_between_rows']} species-trait pairs. "
     f"{TJ['species_with_only_infraspecific_rows']} species have no species-level row and take their values from a "
     "variety or subspecies row. The variants take the median of each trait over all rows of the binomial ('median "
     "over rows') or over the rows of all TRY names that map to the species, accepted name and synonyms ('median "
     f"over names'; {TJ['species_with_several_try_names']} species are reached by more than one name), with the "
     "species, labels, outer folds, scenarios and seeds of the main analysis. 'Species changed' and 'Values changed' "
     "count the species and the species-trait values that differ from the published data; 'Minimax subsets "
     "changed' counts the outer folds in which the minimax subset differs from the published one. Mean held-out "
     "regret ×10^−3 over the outer folds as in Table 2; UB-rank is the upper-bound ranking of Table S13. The "
     "published row repeats Table 2; the variants were computed on Windows (docs/README_repro.md), where the rerun "
     f"of the published data differs from Table 2 by at most {gap12:.4f} ×10^−3. The minimax subset had a lower mean "
     "held-out regret than maximin, midpoint, mRMR-G and mRMR "
     + ("in every row." if not not_lowest else "in every row except " + ", ".join(not_lowest) + "."))
table(s12, nd={c: 3 for c in MN6.values()})

# ---------------------------------------------------------------- S13
heading("Table S13. Upper-bound ranking (UB-rank) against the minimax subset in the main analysis and the seven "
        "variants of Table S10 (post hoc check)")
UC = required_csv("r24_ubrank_counts.csv", "r24_supplement_tables.py")
UX = required_csv("r24_ubrank_cases.csv", "r24_supplement_tables.py")
for _, r in UC.iterrows():   # the same counts as the iterative-imputer check of Table S11 (10 rounds)
    stage = "main" if r["data_set"] == "main" else "variants"
    ref13 = IC["stages"][stage]["caps"][str(IC["reference_cap"])]["unrounded_bounds"].get(r["data_set"])
    if ref13 is None or (int(r["cases_k_below_m"]), int(r["ubrank_differs"])) != (
            ref13["cases_k_below_m"], ref13["cases_k_below_m"] - ref13["minimax_equals_upper_ranking"]):
        raise SystemExit(f"r24_ubrank_counts.csv, {r['data_set']}: the counts differ from iterative_cap.json")
if int(UC["ubrank_differs"].sum()) != len(UX):
    raise SystemExit("r24_ubrank_cases.csv must list every case counted in r24_ubrank_counts.csv")
n13, d13 = int(UC["cases_k_below_m"].sum()), int(UC["ubrank_differs"].sum())
box_hi = int((UX["box_regret_ubrank_e3"] > UX["box_regret_minimax_e3"] + 1e-9).sum())
ho_lo = int((UX["heldout_regret_ubrank_e3"] < UX["heldout_regret_minimax_e3"] - 1e-9).sum())
ho_hi = int((UX["heldout_regret_ubrank_e3"] > UX["heldout_regret_minimax_e3"] + 1e-9).sum())
mk = sorted({(int(a), int(b)) for a, b in zip(UX["m"], UX["k"])})
lb = UC.set_index("data_set")["largest_lower_bound"]
LB = required_csv("r24_lower_bounds.csv", "r24_supplement_tables.py").set_index("k")   # main analysis, published box
lb2 = LB.loc[2]
lb2_text = (f"all {int(lb2['entries_u_positive'])}" if int(lb2["lower_bounds_positive"]) == int(lb2["entries_u_positive"])
            else f"{int(lb2['lower_bounds_positive'])} of the {int(lb2['entries_u_positive'])}")
note("Post hoc check, not pre-specified (scripts/r24_experiments.py --upper-ranking and r24_supplement_tables.py; "
     "results/tables/r24_ubrank_counts.csv and r24_ubrank_cases.csv; RULES.md, rule 35). UB-rank selects the k groups "
     "with the largest upper scores F_U({g}) = Σ_j w_j u_jg, ties to the smaller group index; by Remark 1 it is a "
     "minimax subset when L = 0 and k = 1 or m − 1, but not in general (Table S3). It was added as a further selector "
     "to reruns of the main analysis and the seven variants with the published folds, scenarios and seeds, in which "
     "the other selectors made the archived choices. A case is an outer fold and budget with k < m, m being the number "
     f"of groups of the outer training part. UB-rank differed from the minimax subset in {d13} of {n13} cases "
     "(the counts agree with Table S11, Part 3), all with "
     + " or ".join(f"m = {a} and k = {b}" for a, b in mk)
     + f"; it had the higher box regret in {box_hi} of them, as the minimax subset minimizes it, and a held-out regret "
     f"lower in {ho_lo} and higher in {ho_hi}. The largest training lower bound l_jg of any fold and budget was "
     f"{fmt(float(lb.get('main', np.nan)), 4)} in the main analysis and {fmt(float(lb.min()), 4)}–"
     f"{fmt(float(lb.max()), 4)} over the eight data sets, so the boxes are close to the setting L = 0 of Remark 1, "
     f"although the lower bounds are not 0: at k = 2 in the main analysis, {lb2_text} training entries with u_jg > 0 "
     f"had l_jg > 0 before rounding, and l_jg/u_jg averaged {fmt(float(lb2['l_over_u_mean']), 3)} over the folds "
     "(results/tables/r24_lower_bounds.csv).")
u13 = UC.rename(columns={"data_set": "Data set", "outer_folds": "Outer folds", "cases_k_below_m": "Cases with k < m",
                         "ubrank_differs": "UB-rank differs", "largest_lower_bound": "Largest l_jg"})
table(u13, nd={"Largest l_jg": 4})
note("The cases in which UB-rank differs (repeat and fold of the outer cross-validation; the groups are given by their "
     "traits; regrets ×10^−3):")
x13 = pd.DataFrame({"Data set": UX["data_set"], "Repeat": UX["rep"], "Fold": UX["fold"], "m": UX["m"], "k": UX["k"],
                    "Minimax subset": UX["minimax_groups"].map(groups_text),
                    "UB-rank subset": UX["ubrank_groups"].map(groups_text),
                    "Box regret, minimax": UX["box_regret_minimax_e3"],
                    "Box regret, UB-rank": UX["box_regret_ubrank_e3"],
                    "Held-out regret, minimax": UX["heldout_regret_minimax_e3"],
                    "Held-out regret, UB-rank": UX["heldout_regret_ubrank_e3"]})
table(x13, nd={c: 3 for c in x13.columns if "regret" in c})

# ---------------------------------------------------------------- S14
h = heading("Table S14. Three checks of the box built from training data only: coverage of the held-out "
            "coefficients, R* and the selections (post hoc checks)")
h.paragraph_format.page_break_before = True
BC = required_csv("r24_box_coverage.csv", "r24_supplement_tables.py")
BS = required_csv("r24_box_selection.csv", "r24_supplement_tables.py")
BOX = {"published": "published (η = 0)", "miller_madow": "Miller–Madow", "size_matched": "size-matched",
       "calibrated": "calibrated η"}
order = {b: i for i, b in enumerate(BOX)}
BC = BC.sort_values(["box", "k"], key=lambda c: c.map(order).fillna(len(order)) if c.name == "box" else c)
BS = BS.sort_values(["box", "k"], key=lambda c: c.map(order).fillna(len(order)) if c.name == "box" else c)
cov_arc = PT["11_coverage"].set_index("k")
gap14 = {"entries": 0.0, "R*": 0.0, "regret": 0.0, "stability": 0.0}
rows = []
for _, r in BC.iterrows():
    k = int(r["k"])
    if r["box"] == "published" and k in cov_arc.index:   # the rerun of the published box against the archive
        a = cov_arc.loc[k]
        inside = 1 - a["frac_entries_below"] - a["frac_entries_above"]
        n_mat = int(r["matrices"])
        gap14["entries"] = max(gap14["entries"], abs(float(r["entries_inside"]) - inside),
                               abs(float(r["entries_above"]) - a["frac_entries_above"]),
                               abs(float(r["entries_below"]) - a["frac_entries_below"]))
        gap14["R*"] = max(gap14["R*"], abs(float(r["R_star_mean_e3"]) - archived(k)[1]))
        if int(round(a["frac_matrices_inside"] * n_mat)) != int(r["matrices_inside"]) or int(a["n_folds"]) != int(
                r["folds"]):
            raise SystemExit(f"r24_box_coverage.csv, published box, k = {k}: matrices or folds differ from the archive")
        if str(k) in PH["main"] and "folds_heldout_max_above_R_star" in PH["main"][str(k)] and int(
                r["folds_above_R_star"]) != PH["main"][str(k)]["folds_heldout_max_above_R_star"]:
            raise SystemExit(f"r24_box_coverage.csv, published box, k = {k}: folds above R* differ from the archive")
        r = r.copy()
        r["entries_inside"], r["entries_above"], r["entries_below"] = inside, a["frac_entries_above"], a[
            "frac_entries_below"]
        r["R_star_mean_e3"] = archived(k)[1]
    rows.append({"Box": BOX.get(r["box"], r["box"]), "k": k, "Folds": int(r["folds"]), "Mean η": float(r["eta_mean"]),
                 "Entries inside, %": 100 * float(r["entries_inside"]),
                 "Entries above u, %": 100 * float(r["entries_above"]),
                 "Entries below l, %": 100 * float(r["entries_below"]),
                 "Matrices inside": f"{int(r['matrices_inside'])} of {int(r['matrices'])}",
                 "Held-out / training": float(r["heldout_over_training"]), "Mean R* ×10^−3": float(r["R_star_mean_e3"]),
                 "Folds with held-out regret above R*": f"{int(r['folds_above_R_star'])} of {int(r['folds'])}"})
c14 = pd.DataFrame(rows)
rows = []
for _, r in BS.iterrows():
    k = int(r["k"])
    reg = {m: (float(r[f"regret_{m}_e3"]) if pd.notna(r[f"regret_{m}_e3"]) else np.nan) for m in MN6}
    nog, sec = float(r["nogueira_d5_minimax"]), float(r["sechidis_d5_minimax"])
    if r["box"] == "published":
        if any(int(r[f"changed_{m}"]) for m in ("minimax", "ubrank", "maximin", "midpoint")):
            raise SystemExit("r24_box_selection.csv: the rerun of the published box changed a selection")
        arc, _, a_nog, a_sec = archived(k)
        gap14["regret"] = max([gap14["regret"]] + [abs(reg[m] - arc[m]) for m in arc])
        gap14["stability"] = max(gap14["stability"], abs(nog - a_nog), abs(sec - a_sec))
        reg = {**arc, "ubrank": arc["minimax"] if abs(reg["ubrank"] - reg["minimax"]) <= 1e-12 else reg["ubrank"]}
        nog, sec = a_nog, a_sec
    rows.append({"Box": BOX.get(r["box"], r["box"]), "k": k, "Folds": int(r["folds"]),
                 **{f"Changed {AB6[m]}": (int(r[f"changed_{m}"]) if pd.notna(r[f"changed_{m}"]) else None)
                    for m in ("minimax", "ubrank", "maximin", "midpoint")},
                 **{AB6[m]: reg[m] for m in MN6}, "Nogueira, MM": nog, "Sechidis, MM": sec})
s14 = pd.DataFrame(rows)
if gap14["entries"] > 0.0005 or gap14["R*"] > 0.05 or gap14["regret"] > TOL_REGRET or gap14["stability"] > TOL_STAB:
    raise SystemExit(f"the rerun of the published box differs from the archive: {gap14}")
ref = s14[s14.Box == BOX["published"]].set_index("k")
stab = {b: max(abs(g.set_index("k").loc[kk, c] - ref.loc[kk, c]) for kk in g.k if kk in ref.index
               for c in ("Nogueira, MM", "Sechidis, MM")) for b, g in s14.groupby("Box") if b != BOX["published"]}
# With the calibrated margin every lower bound is 0, so the maximin choice is its tie rule's and its cells show –
# (RULES.md, rule 39); its held-out regret is that of the per-fold file of r24_calibration.py.
CF = ROOT / "results/r24/calibration_folds.csv"
if not CF.is_file():
    raise SystemExit("results/r24/calibration_folds.csv is missing: run python scripts/r24_calibration.py first")
CF = pd.read_csv(CF)
CF = CF[CF.chosen & (CF.method == "maximin")]
if (CF.positive_lower_bounds > 0).any():
    raise SystemExit("calibration_folds.csv: a lower bound stays above 0 with the chosen margin")
mx_cal = {int(k): 1e3 * float(g.regret_test.mean()) for k, g in CF.groupby("k")}


def regret14(box, row, m):
    """Mean held-out regret ×10^−3 of selector m in a row of Table S14, Part 2, with maximin from
    calibration_folds.csv where its calibrated cell is empty (shown as –)."""
    v = row[AB6[m]]
    return mx_cal[int(row["k"])] if m == "maximin" and pd.isna(v) and box == BOX["calibrated"] else v


if s14[s14.k.isin([2, 3]) & (s14.Box != BOX["calibrated"])][AB6["maximin"]].isna().any():
    raise SystemExit("r24_box_selection.csv: a maximin value is missing outside the calibrated box")
lowest = {b: all(row["MM"] < regret14(b, row, m) for _, row in g[g.k.isin([2, 3])].iterrows()
                 for m in ("maximin", "midpoint", "mrmr_g", "mrmr") if pd.notna(regret14(b, row, m)))
          for b, g in s14.groupby("Box")}
ub14 = [f"{row['Box']} at k = {row['k']} ({row['UB']:.3f} against {row['MM']:.3f})"
        for _, row in s14[s14.k.isin([2, 3])].iterrows() if abs(row["UB"] - row["MM"]) > 1e-6]
note("Post hoc checks, not pre-specified (Section 4 of the manuscript; scripts/r24_experiments.py, "
     "r24_calibration.py and r24_supplement_tables.py; results/tables/r24_box_coverage.csv and r24_box_selection.csv; "
     "RULES.md, rules 37-39). The outer folds, groups and selectors are those of the main analysis. Miller–Madow: "
     "wherever the relevance r_j is used, it is computed with the Miller–Madow corrected mutual information and class "
     "entropy (Paninski, 2003), which does not account for the species repeated in a bootstrap resample; π_g(k) and the "
     "held-out matrices therefore change with the training box, while the representatives stayed the same. The other "
     "two checks change only the training box. Size-matched: each "
     "training resample first draws n_te species of the outer training part, genus by genus, and is then used as in "
     "the main analysis, so the box describes coefficients estimated from as many species as the held-out ones. "
     "Calibrated η: per outer fold and k, the smallest η in {0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16} for which "
     "the boxes of the inner training parts (3-fold grouped cross-validation of the outer training part, boxes "
     "widened by η as in eq. (3)) cover 90 % of the entries of validation matrices built as in eq. (13) from the "
     "inner validation parts; the outer box is then widened by that η. Part 1, coverage of the held-out matrices "
     "(entries inside the box, above u_jg and below l_jg, mean over folds; held-out matrices entirely inside), "
     "Held-out / training: mean held-out coefficient divided by the mean training coefficient of the same entries; "
     "R*: minimax regret of the box; the last column counts folds in which the held-out regret of the minimax subset "
     "exceeded R* for at least one held-out matrix (Corollary 1 bounds it only inside the box). The published rows "
     "repeat Table S6 (sheets 4_regret and 11_coverage of paper_tables.xlsx; the rerun differs by at most "
     f"{gap14['entries']:.4f} in a share and {gap14['R*']:.4f} ×10^−3 in R*); Held-out / training is new. The checks "
     "ran on Windows 11; on another computer the bounds can differ in the last digits (docs/README_repro.md), which "
     "can move single held-out entries or matrices across the box boundary and change these counts slightly.")
table(c14, nd={"Mean η": 4, "Entries inside, %": 1, "Entries above u, %": 1, "Entries below l, %": 1,
               "Held-out / training": 2, "Mean R* ×10^−3": 2})
note("Part 2, selections: outer folds in which each interval criterion chose another subset than with the published "
     "box (MM minimax, UB UB-rank, MX maximin, MD midpoint), mean held-out regret ×10^−3 of every selector "
     "(mRG mRMR-G, mR mRMR; these two do not use the box, and their regret changes only with the held-out matrices of "
     "the Miller–Madow check) and the stability of the minimax subset over the outer "
     "training sets (Nogueira and Sechidis indices, d = 5, as in Table S7). The published rows repeat Tables 2, S6 "
     f"and S7 (the rerun differs by at most {gap14['regret']:.4f} ×10^−3 in a held-out regret and "
     f"{gap14['stability']:.4f} in stability). With η > 0 every lower bound of the main analysis is clipped to 0, so "
     "all maximin scores are 0 and maximin falls back to its tie rule; its calibrated cells are therefore marked –, "
     f"and the subsets of its tie rule had a mean held-out regret of {mx_cal[2]:.3f} and {mx_cal[3]:.3f} ×10^−3 at "
     "k = 2 and 3 (results/r24/calibration_folds.csv). "
     "Largest change of a stability index of the minimax subset against the published box: "
     + "; ".join(f"{b} {v:.3f}" for b, v in stab.items()) + ". The minimax subset had a lower mean held-out regret "
     "than maximin, midpoint, mRMR-G and mRMR at k = 2 and 3 with every box" + (
         "" if all(lowest.values()) else " except " + ", ".join(b for b, v in lowest.items() if not v))
     + "; that of UB-rank was the same" + (" except with " + ", ".join(ub14) if ub14 else "") + ".")
table(s14, nd={**{AB6[m]: 3 for m in MN6}, "Nogueira, MM": 3, "Sechidis, MM": 3})

# ---------------------------------------------------------------- S15
h = heading("Table S15. Paired differences in population regret in the 27 synthetic regimes of Table S9, and the "
            "upper-bound ranking (post hoc analysis)")
h.paragraph_format.page_break_before = True
RO = required_csv("synthetic_regimes_regret_overall.csv", "23_synthetic_paired_ci.py")
PO = required_csv("synthetic_regimes_paired_overall.csv", "23_synthetic_paired_ci.py")
PR = required_csv("synthetic_regimes_paired_by_regime.csv", "23_synthetic_paired_ci.py")
UO = required_csv("synthetic_regimes_ubrank_paired_overall.csv", "23_synthetic_paired_ci.py")
UR = required_csv("synthetic_regimes_ubrank_paired_by_regime.csv", "23_synthetic_paired_ci.py")
SU = required("synthetic_regimes_ubrank.json", "21_synthetic_regimes_ubrank.py --check",   # 27 regimes x 40
              lambda d: "check_against_published" in d and d.get("reps") == 40 and d.get("n_regimes") == 27
              and d.get("regimes_run") == list(range(27)))
chk = SU["check_against_published"]
# The largest difference of the numbers that 21_ --check compares; a rerun on another system lists under
# other_selection the selections that rounding changed (--max-pairs; RULES.md, rule 40), and the note names them.
largest = max(float(chk[c]) for c in ("pop_regret", "BA", "width", "two_eps", "pop_entries_in_box", "hit_AB"))
other = chk.get("other_selection", [])
same = "the published selectors gave the archived results" + (
    f" except in {len({(o['regime'], o['rep'], o['k']) for o in other})} pairs of replicate and budget, where "
    f"rounding changed {len(other)} selections" if other else "")
excl = {m: int(sum(excludes_zero(a, b) for a, b in zip(PR[PR.k == 2][f"diff_{m}_lo"], PR[PR.k == 2][f"diff_{m}_hi"])))
        for m in ("maximin", "midpoint", "mrmr_g", "mrmr")}
note("Post hoc analysis, not pre-specified (scripts/23_synthetic_paired_ci.py on the published per-replicate file "
     "results/tables/synthetic_regimes.csv; UB-rank from scripts/21_synthetic_regimes_ubrank.py, which reran the 27 "
     f"regimes with UB-rank added: {same}, largest difference {largest:.1e}; RULES.md, rules 40 and 42). "
     "Population regret ×10^−3 over all replicates "
     "(40 per regime, 1,080 per k); a paired difference is a selector's population regret minus that of the minimax "
     "subset in the same replicate, so a positive difference favours the minimax subset. Overall intervals: "
     "percentile intervals of the mean from 10,000 stratified bootstrap draws (replicates resampled within each "
     "regime) and t intervals; 'Differ' counts the replicates with a nonzero difference, of which the minimax subset "
     "was better ('MM better') or worse. Part 1, all regimes:")
rows = []
for k in (1, 2):
    ro = RO[RO.k == k].set_index("method")["mean_regret_e3"]
    rows.append({"k": k, "Method": "Minimax", "Regret": ro["minimax"], "Difference": None, "Bootstrap 95 %": "",
                 "t 95 %": "", "Differ": None, "MM better": None, "MM worse": None})
    for m in ("maximin", "midpoint", "mrmr_g", "mrmr"):
        p = PO[(PO.k == k) & (PO.method == m)].iloc[0]
        rows.append({"k": k, "Method": MN6[m], "Regret": ro[m], "Difference": p["mean_diff_e3"],
                     "Bootstrap 95 %": ci_text(p["boot_lo"], p["boot_hi"]),
                     "t 95 %": "" if pd.isna(p["t_lo"]) else ci_text(p["t_lo"], p["t_hi"]),
                     "Differ": int(p["n_nonzero"]), "MM better": int(p["n_minimax_better"]),
                     "MM worse": int(p["n_minimax_worse"])})
    u = UO[UO.k == k].iloc[0]
    rows.append({"k": k, "Method": "UB-rank", "Regret": u["pop_ubrank_e3"], "Difference": u["diff_e3"],
                 "Bootstrap 95 %": ci_text(u["boot_lo"], u["boot_hi"], 4), "t 95 %": ci_text(u["t_lo"], u["t_hi"], 4),
                 "Differ": int(u["nonzero"]), "MM better": int(u["minimax_better"]),
                 "MM worse": int(u["minimax_worse"])})
t15 = pd.DataFrame(rows).rename(columns={"Regret": "Population regret ×10^−3", "Difference": "Difference ×10^−3"})
table(t15, nd={"Population regret ×10^−3": 4, "Difference ×10^−3": 4})
u2 = UO[UO.k == 2].iloc[0]
note(f"At k = 2 the per-regime bootstrap intervals (10,000 draws; Part 2) excluded zero in {excl['maximin']} regimes "
     f"for maximin, {excl['midpoint']} for midpoint, {excl['mrmr_g']} for mRMR-G and {excl['mrmr']} for mRMR. "
     "In a rerun on Windows 11, rounding at a quantile bin edge changed the maximin subset of one replicate at k = 2 "
     "(README_repro.md), and the interval of maximin minus the minimax subset at k = 2 in Part 1 then included zero. "
     f"UB-rank differed from the minimax subset in {int(UO[UO.k == 1].iloc[0]['ubrank_differs'])} and "
     f"{int(u2['ubrank_differs'])} of the {int(u2['replicates']):,} replicates at k = 1 and 2; at k = 2 its box "
     f"regret was higher in all {int(u2['box_diff_pos'])} differing replicates (by "
     f"{fmt(float(u2['box_diff_e3']), 4)} ×10^−3 on average over all replicates) and its BA differed by "
     f"{fmt(float(u2['BA_diff']), 4)} on average. The training lower bounds were positive in "
     f"{100 * float(u2['L_pos_share']):.2f} % of the entries with u_jg > 0 (at least "
     f"{100 * float(u2['L_pos_min']):.1f} % in every replicate); l_jg/u_jg averaged {fmt(float(u2['l_over_u_mean']), 3)} "
     f"(replicate means {fmt(float(u2['l_over_u_min']), 3)}–{fmt(float(u2['l_over_u_max']), 3)}), against "
     f"{fmt(float(lb2['l_over_u_mean']), 3)} in the main analysis at k = 2, where {lb2_text} lower bounds with "
     f"u_jg > 0 were positive before rounding but at most {fmt_up(float(lb2['l_max']), 4)} (Table S13). Part 2, the 27 "
     "regimes at k = 2 (n training size, "
     "missing A the missing rate of the strongest block; MM minimax, MX maximin, MD midpoint, mRG mRMR-G, mR mRMR; "
     "differences ×10^−3 with bootstrap 95 % intervals; the k = 1 rows are in "
     "results/tables/synthetic_regimes_paired_by_regime.csv):")
p2 = PR[PR.k == 2]
t15b = pd.DataFrame({"n": p2["n_train"], "missing A": p2["missing_A"], "signal": p2["signal"],
                     "Regret MM": p2["regret_minimax_e3"]})
for m in ("maximin", "midpoint", "mrmr_g", "mrmr"):
    t15b[f"{AB6[m]} − MM"] = p2[f"diff_{m}_e3"].values
    t15b[f"95 % CI {AB6[m]}"] = [ci_text(a, b) for a, b in zip(p2[f"diff_{m}_lo"], p2[f"diff_{m}_hi"])]
table(t15b.reset_index(drop=True), nd={"missing A": 2, "signal": 1, "Regret MM": 3,
                                       **{f"{AB6[m]} − MM": 3 for m in ("maximin", "midpoint", "mrmr_g", "mrmr")}},
      size=7)
u2r = UR[UR.k == 2]
t_excl = int(sum(excludes_zero(a, b) for a, b in zip(u2r["t_lo"], u2r["t_hi"])))
note("Part 3, UB-rank in the 27 regimes at k = 2 (differing replicates of 40; difference of population regret "
     f"×10^−3 with a t 95 % interval, which excluded zero in {t_excl} regimes; mean l_jg/u_jg of the training box "
     "and share of entries with u_jg > 0 that have l_jg > 0):")
t15c = pd.DataFrame({"n": u2r["n_train"], "missing A": u2r["missing_A"], "signal": u2r["signal"],
                     "UB-rank differs": u2r["ubrank_differs"], "UB − MM": u2r["diff_e3"],
                     "t 95 %": [ci_text(a, b, 4) for a, b in zip(u2r["t_lo"], u2r["t_hi"])],
                     "MM better": u2r["minimax_better"], "MM worse": u2r["minimax_worse"],
                     "l/u": u2r["l_over_u"], "l > 0, %": 100 * u2r["L_pos_share"]})
table(t15c.reset_index(drop=True), nd={"missing A": 2, "signal": 1, "UB − MM": 4, "l/u": 3, "l > 0, %": 2}, size=7)

# ---------------------------------------------------------------- S16
h = heading("Table S16. Simulation at the level of the interval box: the minimax subset against UB-rank, maximin "
            "and the midpoint subset in 64 regimes (post hoc analysis)")
h.paragraph_format.page_break_before = True
BJ = required("interval_box_simulation.json", "22_interval_box_simulation.py",   # 64 regimes x 1,000
              lambda d: "regime_tests" in d and "verified_checks_L_zero" in d and d.get("reps") == 1000
              and d.get("verified_reps_per_regime") == 50 and d.get("verified_checks") == 3200
              and sum(o.get("replicates", 0) for o in d.get("by_spread", {}).values()) == 64000)
BX = required_csv("interval_box_simulation_summary.csv", "22_interval_box_simulation.py")
CMP = ("ubrank", "maximin", "midpoint")


def holm_reject(p, alpha=0.05):
    """Holm's step-down rejections at family-wise level alpha (as in 22_interval_box_simulation.py)."""
    p = np.asarray(p, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    for i, j in enumerate(np.argsort(p, kind="stable")):
        if p[j] > alpha / (len(p) - i):
            break
        reject[j] = True
    return reject


sig, holm16 = {}, {}
for m in CMP:   # significant regimes: the t 95 % interval excludes 0; Holm over the 64 regimes of each comparison
    d, holm16[m] = BX[f"diff_{m}_pct"], holm_reject(BX[f"p_{m}"])
    sig[m] = {"unadjusted": {"minimax_better": int((BX[f"diff_{m}_lo"] > 0).sum()),
                             "minimax_worse": int((BX[f"diff_{m}_hi"] < 0).sum())},
              "holm": {"minimax_better": int((holm16[m] & (d > 0)).sum()),
                       "minimax_worse": int((holm16[m] & (d < 0)).sum())}}
    if any(sig[m][x] != BJ["regime_tests"][m][x] for x in ("unadjusted", "holm")):
        raise SystemExit(f"interval_box_simulation.json: the significant regimes of {m} differ from the summary")
spread = sorted(BJ["by_spread"], key=float, reverse=True)
note("Post hoc analysis, not pre-specified (scripts/22_interval_box_simulation.py, seed "
     f"{BJ['seed']}; results/tables/interval_box_simulation.json and interval_box_simulation_summary.csv; RULES.md, "
     "rule 41). Model: m groups with p = 2m traits (each group a representative and one member trait), w_j = 1/p; "
     "true coefficients a_jg = c_g ρ_jg with group strength c_g ~ U(0.2, 1), ρ_jg = 1 for the representative, "
     "U(0.5, 0.9) for the member and U(0, ν) for the traits of other groups (ν sets the overlap of the groups); the "
     "estimate ĉ_g = c_g + σ_g ζ_g with σ_g = s·0.6·u_g, u_g ~ U(0.5, 1.5) and ζ_g ~ N(0, 1); "
     f"{BJ['scenarios']} scenarios a(b)_jg = clip((ĉ_g + σ_g z_bg)·clip(ρ_jg + 0.05 e_bjg, 0, 1), 0, 1) with "
     "z, e ~ N(0, 1), and the box L = min_b a(b), U = max_b a(b) (eq. (3) with η = 0). The relative spread s sets "
     "the level of the lower bounds. Regimes: m = 4, 6, 8, 10; k = 2, 3; ν = 0.2, 0.5; s = 1, 0.5, 0.25, 0.125; "
     f"{BJ['reps']:,} replicates each. The minimax, maximin and midpoint subsets were checked against halofs in the "
     f"first {BJ['verified_reps_per_regime']} replicates of every regime: halofs chose the same subsets in all "
     f"{BJ['verified_checks']:,} checks, {BJ['verified_checks_L_zero']:,} of which had every lower bound 0. A criterion "
     "is tied when several subsets share its optimal value; the ties are broken as in halofs (the minimax subset by "
     "its midpoint score and then by the group order, maximin and the midpoint subset by the group order). True "
     "regret: max_T F_A(T) − F_A(S) for the true matrix A, as a percentage of max_T F_A(T); a difference is a "
     "selector's true regret minus that of the minimax subset in the same replicate (percentage points), with a t "
     "95 % interval. Part 1, by spread (All l = 0: replicates in which every lower bound is 0; Tied: replicates with "
     "a tied optimum of the criterion, for the minimax subset before its midpoint-score rule):")
rows = []
for s in spread:
    b = BJ["by_spread"][s]
    row = {"s": float(s), "Replicates": b["replicates"], "l > 0, %": 100 * b["L_pos_share"],
           "All l = 0, %": 100 * b["L_zero_share"], "Own-group l/u": b["own_L_over_U"],
           "A entries inside, %": 100 * b["A_in_box_entries"],
           **{f"Tied {AB6[m]}, %": 100 * b["tied"][m] for m in ("minimax", "maximin", "midpoint")}}
    for m in CMP:
        row[f"{AB6[m]} differs, %"] = 100 * b[m]["differs"]
        row[f"{AB6[m]} − MM"] = b[m]["mean_diff_pct"]
        row[f"95 % CI {AB6[m]}"] = ci_text(*b[m]["ci95"], nd=2)
    rows.append(row)
t16 = pd.DataFrame(rows)
table(t16, nd={"s": 3, "l > 0, %": 1, "All l = 0, %": 1, "Own-group l/u": 3, "A entries inside, %": 1,
               **{c: 1 for c in t16.columns if c.startswith("Tied") or "differs" in c},
               **{c: 2 for c in t16.columns if "− MM" in c}}, size=7)
mean_true = {m: float(BX[f"true_{m}_pct"].mean()) for m in ("minimax", "ubrank", "maximin", "midpoint")}
final = {s: 100 * BJ["by_spread"][s]["tied"]["minimax_final"] for s in spread}
low_ub = BX[BX["diff_ubrank_pct"] < 0]
low_ub_s = sorted({float(x) for x in low_ub["s"]})
low_ub_sig = int((BX["diff_ubrank_hi"] < 0).sum())   # Holm rejects only where the interval excludes 0
equal_box = {m: int(round(1000 * float((BX[f"differs_{m}"] - BX[f"box_above_{m}"]).sum()))) for m in CMP}
differ = {m: int(round(1000 * float(BX[f"differs_{m}"].sum()))) for m in CMP}
U, H = ({m: sig[m][x] for m in CMP} for x in ("unadjusted", "holm"))
tied_after = [f"{v:.2f} % of the replicates at s = {float(s):g}" for s, v in final.items() if v > 0]
note("After its midpoint-score rule the minimax optimum stayed tied in "
     + (" and ".join(tied_after) + " and in none otherwise" if tied_after else "no replicate")
     + "; maximin is tied mostly where many lower bounds are 0, since "
     "with l = 0 in every entry all subsets have the maximin score 0. Over the 64 regimes the interval excluded zero "
     f"with the minimax subset better in {U['ubrank']['minimax_better']} regimes and worse in "
     f"{U['ubrank']['minimax_worse']} for UB-rank, better in {U['maximin']['minimax_better']} and worse in "
     f"{U['maximin']['minimax_worse']} for maximin, and better in {U['midpoint']['minimax_better']} and worse in "
     f"{U['midpoint']['minimax_worse']} for the midpoint subset; after Holm's correction over the 64 regimes of each "
     "comparison (the two-sided t-test behind the intervals), these counts are "
     f"{H['ubrank']['minimax_better']} and {H['ubrank']['minimax_worse']}, {H['maximin']['minimax_better']} and "
     f"{H['maximin']['minimax_worse']}, and {H['midpoint']['minimax_better']} and {H['midpoint']['minimax_worse']} "
     "(marked * in Part 2). "
     + (f"UB-rank had a lower mean true regret than the minimax subset in {len(low_ub)} regimes"
        + (f", all with s = {low_ub_s[0]:g}" if len(low_ub_s) == 1 else "")
        + (", none of them significantly. " if low_ub_sig == 0 else f", {low_ub_sig} of them significantly. ")
        if len(low_ub) else "UB-rank never had a lower mean true regret than the minimax subset. ")
     + "Mean true regret over all replicates, % of the optimum: "
     + ", ".join(f"{MN6[m].lower() if m != 'ubrank' else 'UB-rank'} {v:.2f}" for m, v in mean_true.items())
     + f". The midpoint subset differed from the minimax subset in {100 * BX['differs_midpoint'].mean():.1f} % of "
     "the replicates, and there its box regret R(S) was larger "
     + ("in every replicate" if equal_box["midpoint"] == 0 else f"except in {equal_box['midpoint']} replicates")
     + f"; UB-rank and maximin differed in {differ['ubrank']:,} and {differ['maximin']:,} of the 64,000 replicates "
     f"and had the same box regret as the minimax subset (a tie of R) in {equal_box['ubrank']} and "
     f"{equal_box['maximin']} of them. Part 2, the 64 regimes (true regret, % of the optimum, and differences in "
     "percentage points with t 95 % intervals, * significant after Holm's correction; 'inside, %': replicates whose "
     "whole true matrix lies in the box; R* is the minimax regret of the box):")
t16b = pd.DataFrame({"m": BX["m"], "k": BX["k"], "ν": BX["nu"], "s": BX["s"], "l > 0, %": 100 * BX["L_pos_share"],
                     "inside, %": 100 * BX["A_in_box"], "R*": BX["R_star"],
                     **{AB6[m]: BX[f"true_{m}_pct"] for m in ("minimax", "ubrank", "maximin", "midpoint")}})
for m in CMP:
    t16b[f"{AB6[m]} − MM"] = BX[f"diff_{m}_pct"]
    t16b[f"95 % CI {AB6[m]}"] = [ci_text(a, b, 2) + ("*" if r else "")
                                 for a, b, r in zip(BX[f"diff_{m}_lo"], BX[f"diff_{m}_hi"], holm16[m])]
table(t16b, nd={"ν": 1, "s": 3, "l > 0, %": 1, "inside, %": 1, "R*": 3,
                **{AB6[m]: 2 for m in ("minimax", "ubrank", "maximin", "midpoint")},
                **{f"{AB6[m]} − MM": 2 for m in CMP}}, size=7)

path = OUT / "Supplementary_Material.docx"
doc.save(path)
print("->", path)
