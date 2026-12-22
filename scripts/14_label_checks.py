"""Tables that check the salinity labels (manuscript, Section 2.1).

* Units and their conversion factors to NaCl equivalents, number of records in each unit.
* Species table (the eHALOPH species matched to TRY that have a salinity record, including those whose
  values were all removed by the filter): match type (accepted name / synonym),
  records, units, [L, U], admissible classes, label or reason for exclusion, flags
  (near a threshold, percent record, > 2000 mM; single records via n_records).
* Record table (sheet records_matched): every value of the species matched to TRY, unit, mM, whether it
  was excluded by the plausibility limits (> 5400 mM or EC > 250 dS/m, a screening cutoff) and by which rule,
  whether it lies within +-10 % of 200/500 mM.
* Excluded records (sheet excluded_records): every value removed by these limits, of all eHALOPH species,
  with the rule it failed first (EC before molarity) and whether its species is matched to TRY.
* Alternative rules and class changes: thresholds 180/450 and 220/550 mM, no percent records,
  no synonyms, mM only, 2000 mM cap, no EC limit, the earlier 6100 mM rule, no filter.
Revision of 5 December 2026: species matched to TRY whose values were all removed by the filter also
count as "matched" and are listed in the species table with the status
"excluded: all values above the plausibility limits"; "records_labelled" in the units table counts only
the records used for labelling (those that pass the filter).
Revision of 22 December 2026: label_checks.json and the console log give counts only and name no species;
the excluded records, the species that lost all their values and the percent records (those above 10 %
included) are listed only in label_checks.xlsx, which stays local like species_table.csv (README_repro.md,
"Source data").
* Description of the excluded species (|Y_i| > 1); agreement of mM-only and main labels on shared species.

Run:  python scripts/14_label_checks.py  ->  results/tables/label_checks.xlsx, .json, species_table.csv
label_checks.json also holds the unit table and the alternative rules (aggregate counts), so that
18_supplementary.py runs from the public files.
"""
import json

import numpy as np
import pandas as pd
from _common import ROOT, load_config

from halofs.data.build import build_dataset
from halofs.data.ehaloph_loader import (MAX_PLAUSIBLE_NATIVE, UNIT_TO_MM, ehaloph_records, implausible,
                                        load_ehaloph, synonym_index)
from halofs.data.labels import possible_classes
from halofs.data.taxonomy import merge_sources
from halofs.data.try_loader import load_try

cfg = load_config("configs/default.yaml")
d = cfg["data"]
THR = cfg["labels"]["thresholds"]
CAP = d["max_plausible_mM"]
NATIVE = d.get("max_plausible_native")
NATIVE_EFF = MAX_PLAUSIBLE_NATIVE if NATIVE is None else NATIVE
ALL_UNITS = list(UNIT_TO_MM)
T = ROOT / "results/tables"
T.mkdir(parents=True, exist_ok=True)

traits = load_try(ROOT / d["try_file"], ssd=d.get("try_ssd", "observed"))


def matched(units=None, cap=CAP, native=NATIVE):
    eh = load_ehaloph(ROOT / d["ehaloph_file"], "range", units or ALL_UNITS, max_plausible_mM=cap,
                      max_plausible_native=native)
    return eh, merge_sources(traits, eh, synonym_index(eh))


def labelled(m, thr):
    m = m.dropna(subset=["L"]).copy()
    m["class_set"] = [sorted(possible_classes(a, b, thr)) for a, b in zip(m.L, m.U)]
    m["label"] = [s[0] if len(s) == 1 else np.nan for s in m.class_set]
    return m


eh, m_all = matched()
m = labelled(m_all, THR)
lab = m.dropna(subset=["label"]).set_index("eh_species")["label"].astype(int)

# --- records ---
recs = ehaloph_records(ROOT / d["ehaloph_file"])
recs["exclusion"] = [implausible(v, u, c, CAP, NATIVE) if ok_ else None
                     for v, u, c, ok_ in zip(recs.value, recs.unit, recs.mM, recs.parsed)]
recs["excluded_cap"] = recs.exclusion.notna()
recs["near_threshold"] = recs.mM.apply(lambda v: any(0.9 * t <= v <= 1.1 * t for t in THR) if v == v else False)
recs["over_2000"] = recs.mM > 2000
recs["percent"] = recs.unit == "%"
sp_matched = set(m_all.eh_species)      # all species matched to TRY (including those with no value left)
sp_incl = set(lab.index)
recs["in_matched"] = recs.species.isin(sp_matched)
recs["in_analysis"] = recs.species.isin(sp_incl)

units_tab = []
for u, f in UNIT_TO_MM.items():
    r = recs[recs.unit == u]
    units_tab.append(dict(unit=u, factor_to_mM=round(f, 4), records_all=len(r),
                          records_matched=int(r.in_matched.sum()),
                          records_labelled=int((r.in_analysis & ~r.excluded_cap).sum()),
                          excluded_all=int(r.excluded_cap.sum()),
                          excluded_matched=int((r.excluded_cap & r.in_matched).sum())))
units_tab.append(dict(unit="(unparsed)", factor_to_mM=None, records_all=int((~recs.parsed).sum()),
                      records_matched=int((~recs.parsed & recs.in_matched).sum()),
                      records_labelled=0, excluded_all=0, excluded_matched=0))
units_tab = pd.DataFrame(units_tab)

# --- species table ---
ok = recs[recs.parsed & ~recs.excluded_cap]
flags = ok.groupby("species").agg(near_threshold=("near_threshold", "any"), has_percent=("percent", "any"),
                                  has_over_2000=("over_2000", "any"))
allcap = m_all[m_all.L.isna() & (m_all.n_excluded > 0)].copy()   # all values removed by the filter
allcap["class_set"], allcap["label"] = None, np.nan
sp = pd.concat([m, allcap], ignore_index=True).merge(flags, left_on="eh_species", right_index=True, how="left")
sp["status"] = np.where(sp.label.notna(), "included",
                        np.where(sp.L.isna(), "excluded: all values above the plausibility limits",
                                 "excluded: [L,U] spans a class threshold"))
ds = build_dataset(ROOT, cfg, verbose=False)
row_of = {s: i for i, s in enumerate(ds.eh_species)}
sp["row"] = sp.eh_species.map(row_of)
assert sp[sp.status == "included"].row.notna().all() and sp.row.notna().sum() == len(ds)
cols = ["row", "eh_species", "species", "genus", "match", "n_records", "units", "min_mM", "max_mM", "L", "U",
        "class_set", "label", "status", "n_excluded", "near_threshold", "has_percent", "has_over_2000"]
species_table = sp[cols].rename(columns={"species": "try_name"}).sort_values(["status", "eh_species"])
species_table.to_csv(T / "species_table.csv", index=False)

# --- alternative rules ---
def compare(name, alt):
    a = alt.dropna(subset=["label"]).set_index("eh_species")["label"].astype(int)
    common = sorted(set(a.index) & set(lab.index))
    changed = int((a.loc[common] != lab.loc[common]).sum())
    return dict(rule=name, n_labelled=len(a), classes="/".join(str(int((a == c).sum())) for c in (1, 2, 3)),
                n_common_with_main=len(common), label_changed_in_common=changed,
                main_only=len(set(lab.index) - set(a.index)), alt_only=len(set(a.index) - set(lab.index)))


alts = [compare("main (200/500 mM, all units, synonyms)", m)]
alts.append(compare("thresholds 180/450 mM (-10%)", labelled(m_all, [180, 450])))
alts.append(compare("thresholds 220/550 mM (+10%)", labelled(m_all, [220, 550])))
alts.append(compare("no percent records", labelled(matched([u for u in ALL_UNITS if u != "%"])[1], THR)))
alts.append(compare("no synonym matches", m[m.match == "name"]))
alts.append(compare("mM records only", labelled(matched(["mM"])[1], THR)))
alts.append(compare("cap 2000 mM", labelled(matched(cap=2000)[1], THR)))
alts.append(compare("no EC limit (5400 mM only)", labelled(matched(native={})[1], THR)))
alts.append(compare("earlier rule: 6100 mM, no EC limit", labelled(matched(cap=6100, native={})[1], THR)))
alts.append(compare("no plausibility filter", labelled(matched(cap=np.inf, native={})[1], THR)))
alts = pd.DataFrame(alts)

# --- excluded species ---
exc = sp[sp.status == "excluded: [L,U] spans a class threshold"]
excl = dict(n=len(exc), n_records=exc.n_records.value_counts().sort_index().to_dict(),
            min_records=int(exc.n_records.min()),
            class_sets=exc.class_set.map(lambda s: "{" + ",".join(map(str, s)) + "}").value_counts().to_dict(),
            median_U_over_L=round(float((exc.U / exc.L).median()), 2),
            share_of_matched=round(len(exc) / len(m), 4))
inc = sp[sp.status == "included"]
pct = ok[ok.percent & ok.in_analysis][["species", "token", "mM"]].sort_values("mM", ascending=False)
near = inc[inc.near_threshold.fillna(False)]
removed = recs[recs.parsed & recs.excluded_cap].sort_values(["exclusion", "mM"])[
    ["species", "token", "mM", "exclusion", "in_matched"]].copy()
removed.insert(4, "rule", removed.exclusion.str.extract(r"(mM|dS/m)$")[0].map({"mM": "molar", "dS/m": "EC"}))
if removed.rule.isna().any():
    raise ValueError("an excluded record has no recognised exclusion rule")

summary = dict(
    cap_mM=CAP, max_plausible_native=NATIVE_EFF, thresholds=THR,
    ehaloph_species=int(eh.species.nunique()), try_matched_any=int(len(m_all)),
    matched_with_value=int(len(m)), synonym_matched=int((m.match == "synonym").sum()),
    included=int(len(inc)), included_synonym=int((inc.match == "synonym").sum()),
    classes={int(c): int((inc.label == c).sum()) for c in (1, 2, 3)},
    excluded=excl,
    matched_all_values_excluded_count=int(allcap.eh_species.nunique()),
    records_excluded_all=int((recs.parsed & recs.excluded_cap).sum()),
    records_excluded_matched=int((recs.parsed & recs.excluded_cap & recs.in_matched).sum()),
    records_excluded_by_rule=recs[recs.excluded_cap].exclusion.str.extract(r"(mM|dS/m)$")[0]
    .map({"mM": "molar", "dS/m": "EC"}).value_counts().to_dict(),
    records_excluded_matched_by_rule=removed[removed.in_matched].rule.value_counts().to_dict(),
    included_single_record=int((inc.n_records == 1).sum()),
    included_near_threshold=int(len(near)),
    included_with_percent=int(inc.has_percent.fillna(False).sum()),
    percent_records_in_analysis=int(len(pct)),
    percent_over_10pct_count=int((pct.mM > 10 * UNIT_TO_MM["%"]).sum()),
    included_with_over_2000=int(inc.has_over_2000.fillna(False).sum()),
    units=units_tab.astype(object).where(units_tab.notna(), None).to_dict("records"),
    alternatives=alts.to_dict("records"))
with pd.ExcelWriter(T / "label_checks.xlsx") as xw:
    units_tab.to_excel(xw, sheet_name="units", index=False)
    alts.to_excel(xw, sheet_name="alternative_rules", index=False)
    species_table.to_excel(xw, sheet_name="species", index=False)
    recs[recs.in_matched].to_excel(xw, sheet_name="records_matched", index=False)
    removed.to_excel(xw, sheet_name="excluded_records", index=False)
    near.to_excel(xw, sheet_name="near_threshold", index=False)
    pct.to_excel(xw, sheet_name="percent_records", index=False)
(T / "label_checks.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8", newline="\n")
print(units_tab.to_string(index=False))
print(alts.to_string(index=False))
print(json.dumps({k: v for k, v in summary.items() if k not in ("alternatives", "units")}, indent=1, default=str))
