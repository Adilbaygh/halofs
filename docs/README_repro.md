# Reproducibility package: minimax regret selection of correlated plant trait groups

This package accompanies the manuscript "Minimax Regret Selection of Correlated Plant Trait Groups under
Interval Uncertainty: A Case Study on Halophyte Salinity Records", prepared for the International Conference
on Applied Innovations in IT (ICAIIT). It contains the code
(Python package `halofs`), configuration, every fold-level result and result table used in the paper (the
public version leaves out the two species-level tables of `results/tables/` and the species names of the fold-level
files, see "Source data"), and the commands that regenerate all tables and figures. Rules and definitions
behind each step are
listed in `RULES.md`; file checksums, software versions and source-data details are in `MANIFEST.json`.

## Contents

| Path | Content |
|---|---|
| `src/halofs/` | library: data loading and label construction, grouping, relevance, scenarios and interval bounds, exact minimax regret solver (Theorem 1), baselines (mRMR, mRMR-G, random), evaluation (CV, held-out regret, box coverage, stability, corrected t-test) |
| `scripts/` | numbered scripts; `06_experiments.py` is the main nested cross-validation |
| `configs/` | `default.yaml` (main parameters; settings fixed in the scripts, such as the lighter inner-CV selector and the held-out scenarios, are listed in `RULES.md`), `synthetic_regimes.yaml` (pre-specified synthetic grid) |
| `docs/` | this guide and `RULES.md`; `17_export_package.py` copies both into the standalone package it builds |
| `tests/` | unit tests (exact difference against box-vertex enumeration, toy example, Sechidis measure against the `stabm` example value 0.5322911, mRMR-G, unit conversion and plausibility filter) |
| `run_revision5.sh` | one command that regenerates every result except the solver run times (`10_runtime.py`) and exports a standalone copy of the public package to `results/package/`, which is not tracked (about 1.5 h on 4 cores) |
| `results/tables/species_table.csv` | not in the public version (see "Source data"; `.gitignore` keeps it out); written by `14_label_checks.py`: all 655 eHALOPH species matched to TRY with at least one retained salinity value, and the 3 matched species whose values were all removed by the plausibility filter: match type (accepted name / synonym), retained records and units, `[L, U]` in mM, admissible classes, label or exclusion reason, flags (near a threshold, percent records, records above 2000 mM); `row` is the row number used in the folds and predictions of the main analysis (the same numbering is used by `ssd_combined`, `no_syn` and the `tau` sweep; `mM_only`, `cap2000`, `thr_lo`, `thr_hi` and `no_pct` number other species sets; in a rerun, the predictions and splits give the species name in `species` / `test_species`, which the public version leaves out) |
| `results/tables/label_checks.xlsx` | not in the public version; written and kept out in the same way: unit table, alternative labelling rules and class changes, record-level values for matched species, near-threshold and percent records |
| `results/tables/exp_main_*` | main experiment: `folds.csv` (BA, regret on the training box and on held-out scenarios, per fold, `k` and method; box coverage as `cov_inside`, the share of held-out matrices entirely inside `[L, U]`, and `cov_below`, `cov_above`, the shares of entries below and above, so the share of entries inside reported in the paper is `1 - cov_below - cov_above`), `kstar.csv` (common and own `k*` per method and classifier, inner BA, fold sizes), `selections.csv`, `details.jsonl` (per fold and `k`: groups, representatives, `pi`, `L` and `U` (stored with 6 decimals), selected sets, regrets, certificate, all tied optima, held-out box coverage), `predictions.csv` (test predictions; `y_true`, `y_pred` are 0-based class codes, class = code + 1; the public version has no `species` column), `splits.json` (outer test rows and inner test rows, seeds; the public version has no `test_species`), `meta.json` (data summary and stability measures) |
| `results/tables/exp_<variant>_*` | sensitivity variants: `mM_only`, `ssd_combined`, `cap2000`, `thr_lo` (180/450 mM), `thr_hi` (220/550 mM), `no_pct`, `no_syn`, and the grouping sweep `tau0.2` ... `tau0.7` |
| `results/tables/ablation_fixed.*` | ablation of the coefficient factors, every selection evaluated with the full score |
| `results/tables/synthetic_*` | synthetic benchmark with known blocks (`synthetic_correlated_k2`) and the 27 pre-specified regimes (`synthetic_regimes*`) |
| `results/tables/stability_ties_main.json` | stability under random tie-breaking and under all orderings of the groups |
| `results/tables/runtime.json` | run time of the exact minimax regret solver for *m* = 4–12 groups (*p* = 20, *k* = 2, 3), written by `10_runtime.py` on 4 December 2026; timings depend on the machine |
| `results/tables/paper_tables.xlsx` | the values behind the tables and figures of the paper, sheet by sheet: unrounded where they are computed from the CSV files (except the column `BA` of sheets `2_main_by_k` and `3_table1_budgets`, a text "mean ± SD" with 3 decimals; sheet `3_table1_budgets` also gives the unrounded mean as `BA_mean`), and with the rounding of the source where they are read from a JSON summary (for example, the stability indices with 4 decimals from `exp_<tag>_meta.json` and the regrets with 6 decimals from `ablation_fixed.json`); the Section 2.1 counts are in `label_checks.json` and the run times in `runtime.json` |
| `results/supplementary/Supplementary_Material.docx` | Supplementary Tables S1–S10 cited in the manuscript (`18_supplementary.py`) |
| `results/figures/` | Figure 1 of the manuscript and an additional regret and stability figure (600 dpi); Figure 1 was redrawn at its printed size with larger text on 21 December 2026 (`07_paper_tables.py`; same values), on Windows 11 (`updated` in `MANIFEST.json`) |
| `results/logs/` | logs of the run that produced these files (`bash run_revision5.sh`, 7 December 2026); the log of the package export itself is written to `results/logs/package_export.log` and is not tracked |

## Source data (not redistributed)

* TRY File Archive No. 81, "The global spectrum of plant form and function: enhanced species-level trait
  dataset" (Díaz et al., 2022), version 1.0 of 12 April 2022, doi: 10.17871/TRY.81; downloaded on
  4 December 2026 as `Try202612413937480_Dataset.zip`. Its terms of use ask users to cite Díaz et al. (2022),
  Scientific Data 9: 755, doi: 10.1038/s41597-022-01774-9, and Díaz et al. (2016), Nature 529: 167–171,
  doi: 10.1038/nature16489.
* eHALOPH database (https://ehaloph.uc.pt), full export of 4 December 2026, file
  `plant-data_2026-12-04.csv` (tab-separated despite the extension; 1,305 records, 1,264 species). Cite it
  as J. Santos, M. Al-Azzawi, J. Aronson and T. J. Flowers (2016), Plant and Cell Physiology 57(1): e10,
  doi: 10.1093/pcp/pcv155, with the URL.

Place both files in `data/raw/` under these names; their SHA-256 checksums are given in `MANIFEST.json`.
eHALOPH values have no open licence, so the public version of this package (`"public": true` in
`MANIFEST.json`) leaves out the two files that hold the species-level eHALOPH values of all
matched species; `14_label_checks.py` writes them to `results/tables/` from the TRY archive and the
eHALOPH export. The public version also leaves the species names out of the fold-level files
`exp_*_predictions.csv` (column `species`) and `exp_*_splits.json` (key `test_species`), because comparing
the classes of the main analysis with those of the threshold and cap variants species by species would
narrow some species' eHALOPH values (to bands 20–50 mM wide at the class thresholds, or to values above
2000 mM); these files still give the row number and the true and predicted class of every
test row, and a rerun with the raw files writes them with the species names. We have asked the eHALOPH
team for permission to publish the species-level files. Apart from the classes of these unnamed rows, the
public files quote 21 eHALOPH values with their species: the 19 values removed by the plausibility filter
(`label_checks.json`,
`records_excluded_list`, and Supplementary Table S1; one of them also in `RULES.md`, rule 3) and the
2 percent records above 10 % (`label_checks.json`, `percent_over_10pct`, and
`results/logs/rev5_label_checks.log`). One more value is given without a species: the largest EC value kept,
203 dS/m (`RULES.md`, rule 3, the note to Table S1 and `src/halofs/data/ehaloph_loader.py`).

## Environment

Python 3.10 or later; the run in this package used the versions recorded in `MANIFEST.json`
(Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9, joblib 1.6);
`requirements-lock.txt` pins exactly these versions (use it with Python 3.13; `requirements.txt` gives
minimum versions).

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                   # or requirements-lock.txt for the exact versions
python -m pytest -q                               # unit tests
bash run_revision5.sh                             # all results except the solver run times (about 1.5 h on 4 cores)
```

The command blocks in this file are for bash; on Windows, run them in WSL (Windows Subsystem for Linux)
with a Linux Python environment. In PowerShell (not Command Prompt), the three lines before
`bash run_revision5.sh` also work if `python -m venv .venv` and `.venv\Scripts\activate` are typed as two
commands; if PowerShell refuses to run the activation script, first run
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.
A rerun writes into `results/` and overwrites the published files, the fold-level files now with the
species names; `git status` shows what changed, and `git checkout -- results` restores the published
files. `10_runtime.py` is run on its own; `run_revision5.sh` ends by exporting the public package
(`17_export_package.py --public`) to `results/package/`, which is not tracked.

Without the source data, the tables, figures and supplement can be rebuilt from the published results:

```bash
python scripts/16_stability_ties.py --tag main && python scripts/07_paper_tables.py && python scripts/18_supplementary.py
```

## Where each reported result comes from

| Manuscript item | Script | Output |
|---|---|---|
| Section 2.1 counts, label checks | `14_label_checks.py` | `label_checks.json`, `label_checks.xlsx`, `species_table.csv` |
| Full-data groups, `R*`, `Gamma`, `2 eps` | `11_full_fit.py` | `full_fit.json` |
| Section 3.3, agreement with box-vertex enumeration on 25 random instances | `tests/test_exact_diff_vs_bruteforce.py` | `rev5_tests.log` |
| Section 3.3, run times (0.04–0.86 s for *m* = 8–12, *k* = 3) | `10_runtime.py` (not part of `run_revision5.sh`) | `runtime.json` |
| Table 1, Figure 1 (BA, common and own budgets, corrected t-tests, paired differences) | `06_experiments.py --variant main --inner-rf`, `07_paper_tables.py` | `exp_main_*`, sheets `3_table1_budgets`, `3b_paired_folds_logreg_common` |
| Table 2 (held-out regret, stability), box coverage | `06_experiments.py`, `07_paper_tables.py` | sheets `4_regret`, `5_stability`, `11_coverage` |
| Tie-breaking sensitivity | `16_stability_ties.py` | `stability_ties_main.json`, sheet `5b_ties` |
| Ablation with a fixed score | `13_ablation_fixed.py` | `ablation_fixed.*`, sheet `8_ablation_fixed` |
| Synthetic benchmark and regimes | `09_synthetic_correlated.py`, `15_synthetic_regimes.py` | `synthetic_*`, sheets `9_synthetic`, `10_regimes`, `10b_regimes_overall` |
| Section 5.5 and Table S10, sensitivity analysis | `06_experiments.py --variant <v>` | `exp_<v>_*`, sheet `6_sensitivity` |
| Supplementary Tables S1–S10 | `18_supplementary.py` | `results/supplementary/Supplementary_Material.docx` |
| Grouping threshold sweep | `06_experiments.py --tau-rho <t> --no-inner --repeats 2 --tag tau<t>` | `exp_tau<t>_*`, sheet `7_tau_rho` |

All random seeds are fixed (see `RULES.md`, rules 6, 7, 15, 19, 24 and 25, and `seeds` in `MANIFEST.json`), so a
rerun with the same software versions reproduces the computed values exactly; files that also record the run
time or the time of writing differ in those fields only (`minutes` in `exp_*_meta.json` and in the 14
experiment logs that print it, the test duration in `rev5_tests.log`, the creation and modification times in
`paper_tables.xlsx` and the zip entry times in `Supplementary_Material.docx`). `paper_tables.xlsx` was
written by pandas with XlsxWriter, which pandas uses when it is installed; without it (it is not in
`requirements-lock.txt`), pandas writes the same values with openpyxl, in a file whose bytes differ. The
PNG figures can also differ in their pixels, though not in the values they show, from one operating system
to another (font rendering): `fig1_BA_vs_k.png` was drawn on Windows 11 and `fig2_regret_stability.png`
on Linux. Other versions of the numerical libraries can change the last digits.
