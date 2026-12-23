"""TRY rows behind the species of the analysis sets (version 1.1.0, peer review of December 2026; Table S12). Counts
only: no species name and no trait value is printed or written.

The analysis combines the rows of TRY File Archive No. 81 that share a normalised binomial trait by trait, with the
first non-missing value in file order (docs/RULES.md, rule 1; data/taxonomy.py: merge_sources). For each analysis set
of 06_experiments.py, and for all species matched to eHALOPH with a retained salinity value, this script counts
  * the species whose binomial has more than one TRY row, of any taxonomic level, and the levels of these rows;
  * those of them in which a used trait has different non-missing values in these rows, so that the file order decides,
    and in how many of them the species-level row comes first in the file and gives every value it has;
  * those whose combined record takes a value from a later row because the first row has none (the species that
    "combine a species row with an infraspecific row" in rule 1), and the number of these values;
  * the species without a species-level row, whose values come from a variety or subspecies row;
  * the size of the differences: the factor between the largest and the smallest value (median and largest over all
    differing species-trait pairs);
  * whether the data set stays the same when the file order is replaced by the rule "species-level row first": the table
    is read in reverse order, with the species-level rows moved to the front;
  * the species reached by more than one TRY binomial (accepted name and synonyms). The analysis keeps one binomial and
    does not use the values of the others (rules 1 and 29), whatever the file order; for these species the script also
    counts how many would get another value, or a value for a missing one, from the median over all their TRY rows.
For the main analysis it also counts the species and the species-trait values that change when the rows are combined
by the two medians of r24_experiments.py --try-rows (rule 36).

Run:  python scripts/r24_try_rows.py   ->  results/r24/try_rows.json   (run_r24.sh; about 20 s; needs the source files)
"""
import r24_common as r24   # first: it sets one thread per process before numpy is loaded

import copy  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

from halofs.data import build, try_loader  # noqa: E402
from halofs.data.ehaloph_loader import load_ehaloph, synonym_index  # noqa: E402
from halofs.data.taxonomy import normalize_name  # noqa: E402

exp, OUT, ROOT = r24.exp, r24.OUT, r24.ROOT
LEVEL = "Taxonomic level"


def species_rows_first(table):
    """The table in reverse file order, with its species-level rows before all others."""
    table = table.iloc[::-1]
    return table.iloc[np.argsort(table[LEVEL].to_numpy() != "species", kind="stable")]


def rows_of_a_binomial(rows, species, columns, candidates):
    """Counts over the species whose binomial has several TRY rows; `rows` is in file order."""
    out = {"species_with_several_try_rows_of_their_binomial": 0, "levels_of_these_rows": {},
           "of_which_a_used_trait_has_different_values": 0, "of_which_a_candidate_trait_has_different_values": 0,
           "of_which_the_species_level_row_is_first_in_the_file": 0, "of_which_a_later_row_fills_a_missing_value": 0,
           "values_taken_from_a_later_row": 0, "species_without_a_species_level_row": 0,
           "species_with_different_values_by_trait": dict.fromkeys(columns, 0)}
    factors = []
    for _, g in rows[rows.key.isin(species)].groupby("key"):
        out["species_without_a_species_level_row"] += not (g[LEVEL] == "species").any()
        if len(g) == 1:
            continue
        out["species_with_several_try_rows_of_their_binomial"] += 1
        name = " + ".join(f"{n} {level}" for level, n in sorted(g[LEVEL].value_counts().items()))
        out["levels_of_these_rows"][name] = out["levels_of_these_rows"].get(name, 0) + 1
        out["of_which_the_species_level_row_is_first_in_the_file"] += g[LEVEL].iloc[0] == "species"
        values = g[list(columns.values())]
        filled = int((values.iloc[0].isna() & values.notna().any()).sum())
        out["of_which_a_later_row_fills_a_missing_value"] += filled > 0
        out["values_taken_from_a_later_row"] += filled
        differ = [t for t, c in columns.items() if values[c].dropna().nunique() > 1]
        out["of_which_a_used_trait_has_different_values"] += bool(differ)
        out["of_which_a_candidate_trait_has_different_values"] += bool(set(differ) & set(candidates))
        for t in differ:
            out["species_with_different_values_by_trait"][t] += 1
            factors.append(values[columns[t]].max() / values[columns[t]].min())
    out["factor_between_largest_and_smallest_value"] = {
        "species_trait_pairs": len(factors), "median": round(float(np.median(factors)), 3),
        "largest": round(float(max(factors)), 3)} if factors else None
    return out


def several_binomials(rows, analysed, columns, species_of):
    """Counts over the eHALOPH species reached by several TRY binomials; genus rows are not used."""
    rows = rows[rows[LEVEL] != "genus"]
    rows = rows.assign(eh=rows.key.map(species_of))
    rows = rows[rows.eh.isin(analysed.index)]
    n = rows.groupby("eh").key.nunique()
    several, changed, filled = n.index[n > 1], 0, 0
    for eh in several:
        median = rows[rows.eh == eh][list(columns.values())].median().to_numpy(dtype=float)
        now = analysed.loc[eh, list(columns)].to_numpy(dtype=float)
        both = ~np.isnan(median) & ~np.isnan(now)
        changed += bool(np.any(~np.isclose(median[both], now[both], rtol=1e-9, atol=0)))
        filled += bool(np.any(~np.isnan(median) & np.isnan(now)))
    return {"species_reached_by_several_try_binomials": len(several),
            "of_which_the_median_over_all_binomials_changes_a_value": changed,
            "of_which_the_median_over_all_binomials_fills_a_missing_value": filled}


def medians_against_the_first_value(cfg, traits):
    """Species and species-trait values of the main analysis that change under the two medians of --try-rows; a value
    for a missing one counts as a change. Species, labels and genera must stay the same."""
    sets = {}
    for rule, merge in r24.MERGE.items():
        with mock.patch.object(build, "merge_sources", merge):
            sets[rule] = build.build_dataset(ROOT, cfg, verbose=False)
    first, out = sets.pop("first"), {}
    kept = ["eh_species", cfg["data"]["label_column"], cfg["data"]["block_column"]]
    for rule, ds in sets.items():
        if not ds[kept].equals(first[kept]):
            raise ValueError(f"--try-rows {rule}: other species, labels or genera than in the main analysis")
        a, b = (x[traits].to_numpy(dtype=float) for x in (first, ds))
        changed = ~np.isclose(a, b, rtol=1e-12, atol=0, equal_nan=True)
        out[rule] = {"species_changed": int(changed.any(axis=1).sum()), "values_changed": int(changed.sum()),
                     "of_which_missing_before": int((changed & np.isnan(a)).sum())}
    return out


def main():
    warnings.filterwarnings("ignore", message="Unknown extension")
    cfg = r24.load_config("configs/default.yaml")
    d, traits = cfg["data"], cfg["data"]["traits"]
    table = try_loader._read_table(ROOT / d["try_file"])
    raw = table.assign(key=table[try_loader.SPECIES_COL].map(normalize_name))
    out = {"try_rows": len(raw), "try_rows_by_level": raw[LEVEL].value_counts().to_dict(),
           "used_traits": traits, "sets": {}}
    other_order = species_rows_first(table)
    with mock.patch.object(try_loader, "_read_table", lambda path: table):      # the file is read once
        for tag, v in {"all matched species": {}, **exp.VARIANTS}.items():
            c, v = copy.deepcopy(cfg), dict(v)
            if "cap" in v:
                c["data"]["max_plausible_mM"] = v.pop("cap")
            labels = load_ehaloph(ROOT / d["ehaloph_file"], d["ehaloph_mode"], v.get("units", d["ehaloph_units"]),
                                  max_plausible_mM=c["data"]["max_plausible_mM"],
                                  max_plausible_native=d["max_plausible_native"])
            index = synonym_index(labels)
            ssd = v.get("ssd", d["try_ssd"])
            if tag == "all matched species":
                ds = build.merge_sources(try_loader.load_try(ROOT / d["try_file"], ssd=ssd), labels, index)
                ds = ds.dropna(subset=["L"])
            else:
                ds = build.build_dataset(ROOT, c, verbose=False, **v)
                with mock.patch.object(try_loader, "_read_table", lambda path: other_order):
                    again = build.build_dataset(ROOT, c, verbose=False, **v)
            columns = {t: try_loader.TRAITS[t] for t in traits}
            columns["stem_density"] = try_loader.SSD_VARIANTS[ssd]
            candidates = [t for t in traits if ds[t].notna().mean() >= c["selection"]["q_min"]]
            out["sets"][tag] = {"species": len(ds), "candidate_traits": candidates,
                                **rows_of_a_binomial(raw, set(ds["key"]), columns, candidates),
                                **several_binomials(raw, ds.set_index("eh_species"), columns, index)}
            if tag != "all matched species":
                same = all(np.array_equal(a, b, equal_nan=a.dtype.kind == "f") for a, b in
                           zip(build.to_arrays(ds, c), build.to_arrays(again, c)))
                out["sets"][tag]["same_data_with_the_rule_species_level_row_first"] = same
        out["main_with_medians"] = medians_against_the_first_value(cfg, traits)
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1, default=int)
    (OUT / "try_rows.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({t: out["sets"][t] for t in ("main", "all matched species")}, indent=1, default=int))
    print("main analysis with medians:", json.dumps(out["main_with_medians"]))
    for tag, s in out["sets"].items():
        print(f"{tag:20s} species {s['species']}, several rows {s['species_with_several_try_rows_of_their_binomial']},"
              f" different values {s['of_which_a_used_trait_has_different_values']},"
              f" species row first {s['of_which_the_species_level_row_is_first_in_the_file']},"
              f" filled from a later row {s['of_which_a_later_row_fills_a_missing_value']},"
              f" several binomials {s['species_reached_by_several_try_binomials']},"
              f" same data with the species row first {s.get('same_data_with_the_rule_species_level_row_first', '-')}")


if __name__ == "__main__":
    main()
