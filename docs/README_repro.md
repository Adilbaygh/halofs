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
| `scripts/` | numbered scripts; `06_experiments.py` is the main nested cross-validation; `verify_inputs.py` checks the two source-data files and `verify_public_results.py` audits the published fold-level results (see "Checking inputs and creating an archive") |
| `configs/` | `default.yaml` (main parameters; settings fixed in the scripts, such as the lighter inner-CV selector and the held-out scenarios, are listed in `RULES.md`), `synthetic_regimes.yaml` (pre-specified synthetic grid) |
| `docs/` | this guide and `RULES.md`; `17_export_package.py` copies both into the standalone package it builds |
| `tests/` | unit tests (exact difference against box-vertex enumeration, toy example, Sechidis measure against the `stabm` example value 0.5322911, mRMR-G, unit conversion and plausibility filter; since the code review of 21 December 2026 also cross-validation folds, ablation, public export, the corrected t-tests in `paper_tables.xlsx`, edge cases of the selectors and the tie rule of the minimax solver; since 22 December 2026 also the check of other versions of the source data, the input checks of the solvers, the name matching, the post hoc checks and the JSON format of the result files; since the fourth review of that day also numerical edge cases (selections given as NumPy arrays, integer input to the log transform, traits observed with a single value, the counterexample of Table S3) and the manifest check of `verify_public_results.py`; since the fifth review of that day also the 256 distinct vertices of Table S3, the guard that keeps a partial run of `20_iterative_cap.py` from replacing `iterative_cap.json`, the result files that `18_supplementary.py` requires and the file list of the public export; since version 1.1.0 also the code of the checks of the peer review, `tests/test_r24.py`) |
| `run_r24.sh` | the checks of version 1.1.0, added after the peer review of December 2026 (`RULES.md`, section 10; Supplementary Tables S12–S16): the reruns on the real data, which need the source data, the synthetic checks and the supplement (see "Checks of version 1.1.0") |
| `run_revision5.sh` | one command that checks the source data, regenerates every result except the solver run times (`10_runtime.py`), audits the new fold-level results and exports a standalone copy of the public package to `results/package/`, which is not tracked (about 1.75 h on 4 cores); with `OTHER_INPUTS=1`, it also runs with other versions of the source data (see "Checking inputs and creating an archive") |
| `results/tables/species_table.csv` | not in the public version (see "Source data"; `.gitignore` keeps it out); written by `14_label_checks.py`: all 655 eHALOPH species matched to TRY with at least one retained salinity value, and the 3 matched species whose values were all removed by the plausibility filter: match type (accepted name / synonym), retained records and units, `[L, U]` in mM, admissible classes, label or exclusion reason, flags (near a threshold, percent records, records above 2000 mM); `row` is the row number used in the folds and predictions of the main analysis (the same numbering is used by `ssd_combined`, `no_syn` and the `tau` sweep; `mM_only`, `cap2000`, `thr_lo`, `thr_hi` and `no_pct` number other species sets; the predictions and splits give row numbers only, also in a rerun; with `--private-species`, `06_experiments.py` writes the row-to-name map `data/interim/<tag>/fold_species_names.json`, which is never committed or exported) |
| `results/tables/label_checks.xlsx` | not in the public version; written and kept out in the same way: unit table, alternative labelling rules and class changes, record-level values for matched species, the values removed by the plausibility filter (sheet `excluded_records`), near-threshold and percent records; `label_checks.json` gives the counts |
| `results/tables/exp_main_*` | main experiment: `folds.csv` (BA, regret on the training box and on held-out scenarios, per fold, `k` and method; box coverage as `cov_inside`, the share of held-out matrices entirely inside `[L, U]`, and `cov_below`, `cov_above`, the shares of entries below and above, so the share of entries inside reported in the paper is `1 - cov_below - cov_above`), `kstar.csv` (common and own `k*` per method and classifier, inner BA, fold sizes), `selections.csv`, `details.jsonl` (per fold and `k`: groups, representatives, `pi`, `L` and `U` (stored with 6 decimals), selected sets, regrets, certificate, all tied optima, held-out box coverage), `predictions.csv` (test predictions; `y_true`, `y_pred` are 0-based class codes, class = code + 1; the public version has no `species` column), `splits.json` (outer test rows and inner test rows, seeds; the public version has no `test_species`), `meta.json` (data summary and stability measures; an undefined index is `null`, `RULES.md`, rules 23 and 30) |
| `results/tables/exp_<variant>_*` | sensitivity variants: `mM_only`, `ssd_combined`, `cap2000`, `thr_lo` (180/450 mM), `thr_hi` (220/550 mM), `no_pct`, `no_syn`, and the grouping sweep `tau0.2` ... `tau0.7` |
| `results/tables/ablation_fixed.*` | ablation of the coefficient factors, every selection evaluated with the full score |
| `results/tables/synthetic_*` | synthetic benchmark with known blocks (`synthetic_correlated_k2`) and the 27 pre-specified regimes (`synthetic_regimes*`) |
| `results/tables/stability_ties_main.json` | stability under random tie-breaking and under all orderings of the groups |
| `results/tables/posthoc_checks.json` | post hoc checks of 22 December 2026 (`19_posthoc_checks.py`, `RULES.md`, rule 28) |
| `results/tables/iterative_cap.json` | check of the iteration limit of the iterative imputer (`20_iterative_cap.py`, `RULES.md`, rule 33, Supplementary Table S11): the fits that stop at the limit, and the selections, regrets and counts of the paper recomputed with 200 rounds |
| `results/r24/` | results of the checks of version 1.1.0 on the real data (`r24_experiments.py`, `r24_calibration.py`, `r24_try_rows.py`; run on Windows 11, `RULES.md`, rules 35–39): for each run `<run>`, `<run>_folds.csv`, `<run>_kstar.csv` and `<run>_details.jsonl` in the form of the `exp_<variant>_*` files, with UB-rank as the method `upper`, `<run>_meta.json` (options, software versions, stability and, for the published settings, the comparison with the archived files) and `<run>_summary.json` (means over the folds, written by `r24_tables.py`). The runs are `ranking_main` and `ranking_<variant>` (UB-rank added to the published analyses, rule 35), `try_median` and `try_median_names` (rule 36), `miller_madow` (rule 37) and `size_matched` (rule 38). `calibration_validation.csv`, `calibration_folds.csv` and `calibration_summary.json` belong to rule 39; `try_rows.json` holds counts of TRY rows, without names. The runs also write their scenario and held-out matrices (`*_matrices.npz`, 27 MB in all), which are not archived |
| `results/tables/r24_*` | the summaries of `results/r24/` behind Supplementary Tables S12–S14 and the UB-rank rows of Tables S5 and S10 (`r24_ubrank_budgets.csv`, `r24_ubrank_variants.csv`), and the training lower bounds of the published box (`r24_lower_bounds.csv`, Tables S13 and S15), written by `r24_supplement_tables.py` |
| `results/tables/synthetic_regimes_ubrank*`, `synthetic_regimes_regret_overall.csv`, `synthetic_regimes_*paired*` | the 27 synthetic regimes with the upper-bound ranking (UB-rank) added, and the paired differences with 95 % intervals (Table S15; `RULES.md`, rules 40 and 42); the per-replicate file `synthetic_regimes_ubrank.csv` is not archived |
| `results/tables/interval_box_simulation*` | the interval-box simulation with lower bounds above zero (Table S16; `RULES.md`, rule 41): per regime, the true regrets, the paired differences with 95 % intervals and p values, ties and box regrets above `R*`; the JSON file also counts the regimes with a significant difference, unadjusted and after Holm's correction |
| `results/tables/runtime.json` | run time of the exact minimax regret solver for *m* = 4–12 groups (*p* = 20, *k* = 2, 3), written by `10_runtime.py` on 4 December 2026; timings depend on the machine |
| `results/tables/paper_tables.xlsx` | the values behind the tables and figures of the paper, sheet by sheet: unrounded where they are computed from the CSV files (except the column `BA` of sheets `2_main_by_k` and `3_table1_budgets`, a text "mean ± SD" with 3 decimals; sheet `3_table1_budgets` also gives the unrounded mean as `BA_mean`), and with the rounding of the source where they are read from a JSON summary (for example, the stability indices with 4 decimals from `exp_<tag>_meta.json` and the regrets with 6 decimals from `ablation_fixed.json`); the Section 2.1 counts are in `label_checks.json` and the run times in `runtime.json` |
| `results/supplementary/Supplementary_Material.docx` | Supplementary Tables S1–S16 cited in the manuscript (`18_supplementary.py`; Tables S12–S16 since version 1.1.0) |
| `results/figures/` | Figure 1 of the manuscript and an additional regret and stability figure (600 dpi); Figure 1 was redrawn at its printed size with larger text on 21 December 2026 (`07_paper_tables.py`; same values), on Windows 11 (`updated` in `MANIFEST.json`), and again on 22 December 2026, with the reference of all six traits taken over the same outer folds as the methods at each `k` (`RULES.md`, rule 31); in version 1.1.0 it was drawn again on Windows 11, 1.435 in instead of 2.2 in high, with its legend in two rows below the axes, STIX text and one line for minimax regret and UB-rank, which have the same BA of LR in every outer fold and at every `k` (same values); `07_paper_tables.py` names UB-rank there only if `results/r24/ranking_main_folds.csv` shows this, so with other inputs the line is labelled with minimax regret alone |
| `results/logs/` | logs of the run that produced these files (`bash run_revision5.sh`, 7 December 2026), except `rev5_tables.log`, written again on 21 December 2026 after the code review, the new `rev5_public_check.log` of that review, `rev5_result_audit.log`, written again on 22 December 2026 with the new tests, `rev5_posthoc.log` and `rev5_label_checks.log` of 22 December 2026, `rev5_iterative_cap.log` of the fourth review of that day, and `rev5_tests.log`, written again on 24 December 2026 (see `updated` in `MANIFEST.json`); the log of the package export itself is written to `results/logs/package_export.log` and is not tracked |

## Source data (not redistributed)

* TRY File Archive No. 81, "The global spectrum of plant form and function: enhanced species-level trait
  dataset" (Díaz et al., 2022), version 1.0 of 12 April 2022, doi: 10.17871/TRY.81; downloaded on
  4 December 2026 as `Try202612413937480_Dataset.zip`. Its terms of use ask users to cite Díaz et al. (2022),
  Scientific Data 9: 755, doi: 10.1038/s41597-022-01774-9, and Díaz et al. (2016), Nature 529: 167–171,
  doi: 10.1038/nature16489. The code reads only the table `Dataset/Species_mean_traits.xlsx` in the archive;
  `MANIFEST.json` gives the checksums of both the archive and this table.
* eHALOPH database (https://ehaloph.uc.pt), full export of 4 December 2026, file
  `plant-data_2026-12-04.csv` (tab-separated despite the extension; 1,305 rows, 1,264 species, 2,128 salinity
  values, each of which the code and the paper call a record). Cite it
  as J. Santos, M. Al-Azzawi, J. Aronson and T. J. Flowers (2016), Plant and Cell Physiology 57(1): e10,
  doi: 10.1093/pcp/pcv155, with the URL.

`README.md`, "Source data for a full rerun", says step by step how to download both files. Place them in
`data/raw/` under these names; their sizes and SHA-256 checksums are given in `MANIFEST.json`.
eHALOPH values have no open licence, so the public version of this package (`"public": true` in
`MANIFEST.json`) leaves out the two files that hold the species-level eHALOPH values of all
matched species; `14_label_checks.py` writes them to `results/tables/` from the TRY archive and the
eHALOPH export. The public version also leaves the species names out of the fold-level files
`exp_*_predictions.csv` (column `species`) and `exp_*_splits.json` (key `test_species`), because comparing
the classes of the main analysis with those of the threshold and cap variants species by species would
narrow some species' eHALOPH values (to bands 20–50 mM wide at the class thresholds, or to values above
2000 mM); these files still give the row number and the true and predicted class of every
test row, and a rerun writes them in the same form (see "Checking inputs and creating an archive" for a
local map of the names). We have asked the eHALOPH
team for permission to publish the species-level files. Apart from the classes of these unnamed rows, the
public files give no eHALOPH value with its species. The 19 values removed by the plausibility filter, the
3 matched species that lost all their values and the 2 percent records above 10 % are only counted
(`label_checks.json`, Supplementary Table S1 and `results/logs/rev5_label_checks.log`); `14_label_checks.py`
lists them with their species in `label_checks.xlsx` (sheets `excluded_records`, `species` and
`percent_records`), which stays local. Three EC values are given without a species, to document the EC
limit: the largest value kept, 203 dS/m, and the range of the values that only the EC limit removes,
290–450 dS/m (`RULES.md`, rule 3, the note to Table S1 and `src/halofs/data/ehaloph_loader.py`).

## Environment

Python 3.10 or later; the run in this package used the versions recorded in `MANIFEST.json`
(Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9, joblib 1.6);
`requirements-lock.txt` pins exactly these versions (use it with Python 3.13; `requirements.txt` gives
minimum versions).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt              # or requirements.txt for minimum versions
python -m pytest -q                               # unit tests
bash run_revision5.sh                             # all results except the solver run times (about 1.75 h on 4 cores)
```

The command blocks in this file are for bash. On Windows, the Python commands also work in PowerShell with
the environment's Python called directly (`.venv\Scripts\python.exe -m pytest -q`, see `README.md`), and the full
rerun works in Git Bash (part of Git for Windows): `PYTHON=.venv/Scripts/python.exe PYTHONUTF8=1 bash run_revision5.sh`
(`PYTHONUTF8=1` makes the logs UTF-8, as on Linux). A rerun writes into `results/` and overwrites the published
files; `git status` shows what changed, and `git checkout -- results` restores the published files. On Windows the
rewritten text files have CRLF line ends, so `git status` lists them even where their content is the same.
`10_runtime.py` is run on its own. `run_revision5.sh` first checks the source data (`verify_inputs.py`) and ends by
auditing the new fold-level results (`verify_public_results.py`, `tests/test_result_audit.py`) and exporting the
public package (`17_export_package.py --public --from-rerun`) to `results/package/`, which is not tracked.
It sets `PYTHONWARNINGS=ignore`, so the logs hold no warnings; among those it hides is scikit-learn's
`ConvergenceWarning` of the iterative imputer, which stops at its limit of 10 rounds in most fits (see "Iteration
limit of the iterative imputer").

Without the source data, the tables, figures and supplement can be rebuilt from the published results:

```bash
python scripts/verify_public_results.py
python scripts/16_stability_ties.py --tag main
python scripts/07_paper_tables.py
python scripts/19_posthoc_checks.py
python scripts/18_supplementary.py
```

### Checking inputs and creating an archive

`python scripts/verify_inputs.py` checks that both source-data files in `data/raw/` have the sizes and SHA-256
checksums given in `MANIFEST.json` (`raw_inputs`); a later export of either database may have the same file
name and other contents. `run_revision5.sh` runs this check before it changes any result. With
`--allow-other-inputs`, the check also accepts other versions of the two files, under the names given in
`configs/default.yaml`: it prints the size and SHA-256 checksum of each file and says whether the code reads
the same data as in the published run (for TRY, also when only the archive differs and the table
`Dataset/Species_mean_traits.xlsx` in it is the same; `raw_inputs` gives the checksums of that table). Each
file is compared only with the published file of its own setting (`try_file` or `ehaloph_file`, named in each
record of `raw_inputs`), and the two settings must name two different files (`RULES.md`, rule 32).
`OTHER_INPUTS=1 bash run_revision5.sh` runs the check in this form, then everything else, and passes the option
on to `17_export_package.py`, which records the files in the export section of the package manifest
(`raw_inputs_used`; `raw_inputs_verified` is then true only if the code read the same data as in the published
run). Results computed from other data can differ from the published ones. Use a fresh copy of the repository
for each run with other source files: a rerun overwrites the published results in `results/`,
`run_revision5.sh` starts with the tests, and some of them check the published values
(`tests/test_posthoc_checks.py`). With other data, `19_posthoc_checks.py` can also stop: it takes the
held-out regret of the subset chosen by its midpoint tie rule from a method that chose the same groups in
that fold, and stops if no method did. `07_paper_tables.py` does not stop: it names UB-rank in the legend of
Figure 1 only if `results/r24/ranking_main_folds.csv` gives UB-rank the BA of the minimax subsets in every outer
fold and at every `k`, and otherwise labels that line with minimax regret alone and says so.

`python scripts/verify_public_results.py` needs no source data. It reads the published fold-level files,
checks the row partitions of the folds, recomputes the balanced accuracy of the non-random selectors from the
predictions and replays the minimax, maximin and midpoint choices from the stored interval bounds (6 decimals)
with uniform weights; it does not retrain models, check genus membership or recompute the random subsets.
With `--check-manifest`, it first checks the size and SHA-256 checksum of every file listed in `MANIFEST.json`;
this holds for the published files, and a rerun changes some of them.

`python scripts/17_export_package.py --public` (the default) copies the code, the documentation and the
published results into `results/package/halofs_reproducibility_package/`, with a dated ZIP beside it and a
`MANIFEST.json` that lists every packaged file; the export section of that manifest records the software and
whether the source data were checked (`raw_inputs_verified`; without the source data the export still works).
The package leaves out the two source-data files, the two species-level tables and the species names of the
fold-level predictions and splits, and it gives no eHALOPH value with its species (see "Source data"). It takes
the `.py` files of `src/` and `tests/` and the `rev5_*.log` files only if `MANIFEST.json` lists them, so a local
file that is not part of the archive stays out; it prints the names it leaves out. It includes
`LICENSE`, `README.md` and `CITATION.cff`, so it names the authors: it is not a copy for double-blind review.
Before the previous export is replaced, every file listed in `MANIFEST.json` must exist and have the size and
SHA-256 checksum recorded there; otherwise the script stops with exit code 2 and exports nothing.
`run_revision5.sh` passes `--from-rerun`, which records the environment of the new run and checks only that the
listed files exist, since a new computation changes some of them. `--private` builds a
separate local copy with the two species-level tables; `06_experiments.py --private-species` writes, for the
variant and settings given, a local row-to-name map, `data/interim/<tag>/fold_species_names.json`, which no
export includes.

### Iteration limit of the iterative imputer

One of the three imputers behind the scenarios (`RULES.md`, rule 14) is scikit-learn's `IterativeImputer` with
its default limit of 10 rounds. In most fits it stops at this limit before its own convergence criterion is met
and issues a `ConvergenceWarning`, which `run_revision5.sh` keeps out of the logs. `scripts/20_iterative_cap.py`
(added after the fourth review of 22 December 2026, not pre-specified) repeats the main analysis, the fit on
all species, the seven variants, the threshold sweep and the ablation with the same folds, seeds and resamples
at 10 and at 200 rounds, counts these fits even when warnings are ignored and writes
`results/tables/iterative_cap.json` (Table S11); `run_revision5.sh` keeps its printed summary in
`rev5_iterative_cap.log`. It needs the source data and the result files of `06_experiments.py`,
`11_full_fit.py` and `13_ablation_fixed.py`, and it exits with an error, after writing its file, if the run at
10 rounds does not give the archived choices. On Windows 11 it took 7 minutes with 7 processes (`--jobs`;
`--caps`, `--stages` and `--out` choose the limits, the stages and the output file). `iterative_cap.json` holds
the complete check (all five stages, limits 10 and 200), which Table S11 needs: a run with other limits or only
some stages must write to another file with `--out`, and the script stops before any computation otherwise;
`18_supplementary.py` stops if the file is missing or incomplete. With 200 rounds no choice in the 15 outer
folds of the main analysis or in the ablation changed and the mean held-out regrets of Table 2 moved by at most
0.034 × 10^-3; on all species the maximin subset changed at `k` = 3 and the minimax subsets did not; 3 of the
274 minimax selections with `k` < `m` in the variants changed (`RULES.md`, rule 33; manuscript Section 6). The
inner cross-validation (median and KNN imputation only) was not rerun, and the classifiers (median imputation
only) were refitted only for the changed choices at the common budget `k*` (Table S11, Part 5). At 10 rounds
the check gave the published choices in all 675 cases, while its bounds, `R*` and regrets differ slightly from
the published Linux run (at most 0.003 for a bound; Table S11, Part 7; see "Where each reported result comes
from" for the differences between computers). The published results keep the pre-specified 10 rounds.

```bash
python scripts/20_iterative_cap.py                # limits 10 and 200, all stages (about 7 min with 7 processes)
python scripts/20_iterative_cap.py --caps 10 50 --stages main --out local_cap.json   # other runs: another file
```

### Checks of version 1.1.0

The peer review of the manuscript in December 2026 asked for the upper-bound ranking as a baseline, a box
calibrated on training data, a check of the bias of the plug-in mutual information on small test parts, paired
intervals and lower bounds above zero in the synthetic checks, and another way of combining the TRY rows of a
species. Version 1.1.0 adds these checks and leaves the published analysis and its result files as they were
(`RULES.md`, section 10; Supplementary Tables S12–S16). `bash run_r24.sh` runs them all (in Git Bash on
Windows: `PYTHON=.venv/Scripts/python.exe PYTHONUTF8=1 bash run_r24.sh`); like `run_revision5.sh`, it first
checks the source data, and it writes the files of version 1.1.0 and the supplement:

- the reruns on the real data (`RULES.md`, rules 35–39; about 25 minutes with 8 processes on Windows 11):
  `r24_try_rows.py` (counts of TRY rows), `r24_experiments.py --upper-ranking` for the main analysis and the seven
  variants (rule 35) and, for the main analysis, with each of the options `--try-rows median`, `--try-rows
  median-names` (rule 36), `--relevance miller-madow` (rule 37) and `--scenario-size test` (rule 38),
  `r24_calibration.py` (rule 39) and `r24_tables.py` (a summary of every run). They write to `results/r24/`, over
  the archived files (`--overwrite`; without this option they stop if the run is there). `--keep-training` also
  keeps the scenario matrices, which `r24_calibration.py` and `r24_tables.py` read;
- `21_synthetic_regimes_ubrank.py --check --max-pairs 10` (about 30 minutes on 4 cores; it writes nothing if a row,
  a flag or a balanced accuracy of the five published selectors differs from `synthetic_regimes.csv`, a value is
  missing or a selection differs in more than ten pairs of replicate and budget; see below),
  `22_interval_box_simulation.py` (10–15 minutes on 4 cores) and `23_synthetic_paired_ci.py` (under a minute); a
  shorter run of `21_` or `22_` (fewer regimes or replicates) must write to other files with `--out`;
- `r24_supplement_tables.py` and `18_supplementary.py`.

The reruns on the real data ran on Windows 11 (software versions in `updated` in `MANIFEST.json`). Their
interval bounds can differ from those of the published Linux run in the last digits (see "Where each reported
result comes from"), so `18_supplementary.py` takes the rows of the published analysis in Tables S12 and S14
from the archive and stops if the rerun departs from it by more than such differences (`RULES.md`, rule 43).
The synthetic scripts ran on Linux with Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1,
scikit-learn 1.9.1 and joblib 1.6.0; there `21_synthetic_regimes_ubrank.py` gave the published choices of the
five published selectors in all 27 regimes (values within 1e-16). On Windows 11 on 24 December 2026 it gave
another selection in three of the 2,160 pairs of replicate and budget, all with 150 training species at `k` = 2
(maximin in replicate 26 of regime 0, mRMR-G in replicate 5 of regime 4 and in replicate 39 of regime 5), and
UB-rank, which `--check` does not compare, changed in one replicate at `k` = 1 (replicate 25 of regime 8); the
interval criteria then disagree in 105 replicates at `k` = 2 instead of 104, as in the rerun of 21 December 2026
below. The cause is rounding at a bin edge. The median that fills a missing value and the middle quantile edge
of the observed values (`fit_bins`) are equal in exact arithmetic but computed by different formulas, and where
the data differ in the last digits from one system to another, the filled value can fall just below the edge
(on Windows 11 by 1–4 units in the last place, in about 1 % of the columns); all filled values of that column
then go to the lower bin, which changes its relevance `r`. Counting values within rounding of an edge as on the
edge would remove this dependence but change published values, so version 1.1.0 keeps the published rule.
`--check` lists the pairs with another selection under `other_selection` in `check_against_published` of
`synthetic_regimes_ubrank.json`, does not compare there what depends on the selection (population regret,
balanced accuracy, `hit_AB`, `pop_optimal` and the `diff_*` flags) and stops if there are more of them than
`--max-pairs` allows (0 by default; 10, or 0.5 % of the pairs, in `run_r24.sh`). The population regret, the box
width, `two_eps` and the share of population entries in the box can also differ by more than rounding (on
Windows 11 by up to 0.00086, 0.049, 0.0044 and 0.025), so `--check` records their largest differences and stops
on them only when `--tol` is given. With the selections of the Windows rerun, Table S15 would give a mean
population regret of 0.054 instead of 0.058 ×10^-3 for maximin at `k` = 2 and a stratified bootstrap interval of
maximin minus the minimax subset of [−0.0030, 0.0483] instead of [0.0035, 0.0519] ×10^-3, which includes zero
(Section 5.4 says so); the other intervals of Section 5.4, the counts of regimes whose interval excludes zero
and the interval of UB-rank at `k` = 2 stay as published, and `22_interval_box_simulation.py` (Table S16) gave
the archived values on Windows 11 as well. The per-replicate file of `21_synthetic_regimes_ubrank.py`,
`synthetic_regimes_ubrank.csv` (3.5 MB), is not archived: part 2 of `23_synthetic_paired_ci.py` (UB-rank in
Table S15) reads it and is skipped without it, so run `21_synthetic_regimes_ubrank.py` first to check that part.
`23_synthetic_paired_ci.py --check` compares a rerun with the archived files and writes nothing. Part 1 reads
the archived `synthetic_regimes.csv` and passes on any system; part 2 passes only where the rerun of
`21_synthetic_regimes_ubrank.py` gives the archived selections: on Windows 11 the changed UB-rank subset changes
its counts and intervals at `k` = 1, and part 2 fails at every `--tol` below the largest difference, 1.23.

```bash
bash run_r24.sh                                   # all checks of version 1.1.0 (needs the source data)
python scripts/21_synthetic_regimes_ubrank.py --check --max-pairs 10  # synthetic regimes with UB-rank (30 min)
python scripts/23_synthetic_paired_ci.py --check  # paired intervals of Table S15 against the archived files
```

## Where each reported result comes from

| Manuscript item | Script | Output |
|---|---|---|
| Section 2.1 counts, label checks | `14_label_checks.py` | `label_checks.json`, `label_checks.xlsx`, `species_table.csv` |
| Full-data groups, `R*`, `Gamma`, `2 eps` | `11_full_fit.py` | `full_fit.json` |
| Section 3.3, agreement with box-vertex enumeration (25 random boxes for the pairwise difference, 10 for the regret) | `tests/test_exact_diff_vs_bruteforce.py` | `rev5_tests.log` |
| Section 3.3, run times (0.04–0.86 s for *m* = 8–12, *k* = 3) | `10_runtime.py` (not part of `run_revision5.sh`) | `runtime.json` |
| Table 1, Figure 1 (BA, common and own budgets, corrected t-tests, paired differences; BA at each fixed `k` and the reference of all six traits on the same folds) | `06_experiments.py --variant main --inner-rf`, `07_paper_tables.py` | `exp_main_*`, sheets `3_table1_budgets`, `3b_paired_folds_logreg_common`, `2_main_by_k`, `2b_fig1_reference`, `fig1_BA_vs_k.png`, `rev5_tables.log`; the UB-rank line of Figure 1: `results/r24/ranking_main_folds.csv` (version 1.1.0) |
| Table 2 (held-out regret, stability), box coverage | `06_experiments.py`, `07_paper_tables.py` | sheets `4_regret`, `5_stability`, `11_coverage` |
| Tie-breaking sensitivity | `16_stability_ties.py` | `stability_ties_main.json`, sheet `5b_ties` |
| Section 5.3 and notes to Tables S6 and S7, post hoc checks (upper-score ranking, held-out regret above `R*`, midpoint ties broken by the upper score, confidence intervals) | `19_posthoc_checks.py` | `posthoc_checks.json`, `rev5_posthoc.log` |
| Ablation with a fixed score | `13_ablation_fixed.py` | `ablation_fixed.*`, sheet `8_ablation_fixed` |
| Synthetic benchmark and regimes | `09_synthetic_correlated.py`, `15_synthetic_regimes.py` | `synthetic_*`, sheets `9_synthetic`, `10_regimes`, `10b_regimes_overall`, `10c_hit_by_missing_A` |
| Section 5.5 and Table S10, sensitivity analysis | `06_experiments.py --variant <v>` | `exp_<v>_*`, sheet `6_sensitivity` |
| Section 6, iteration limit of the iterative imputer; Table S11 | `20_iterative_cap.py` | `iterative_cap.json`, `rev5_iterative_cap.log` |
| Tables 1 and 2, row UB-rank; Section 5.3, UB-rank against the minimax subset (Table S13); UB-rank rows of Tables S5 and S10 | `r24_experiments.py` (`RULES.md`, rule 35), `r24_supplement_tables.py` | `results/r24/ranking_main_*` (the summary has the BA at the common and own budgets, the held-out regret and the stability), `ranking_<variant>_*`, `r24_ubrank_counts.csv`, `r24_ubrank_cases.csv`, `r24_ubrank_budgets.csv`, `r24_ubrank_variants.csv`, `r24_lower_bounds.csv` |
| Section 2.1 and Table S12, TRY aggregation | `r24_try_rows.py`, `r24_experiments.py` (rule 36), `r24_supplement_tables.py` | `r24_try_rows.json`, `r24_try_variants.csv` |
| Sections 4 and 5.3 and Table S14, checks of the box (calibrated margin, size-matched scenarios, Miller–Madow) | `r24_experiments.py`, `r24_calibration.py` (rules 37–39), `r24_supplement_tables.py` | `r24_box_coverage.csv`, `r24_box_selection.csv` |
| Section 5.4 and Table S15, paired intervals and UB-rank in the synthetic regimes | `21_synthetic_regimes_ubrank.py`, `23_synthetic_paired_ci.py` (rules 40 and 42) | `synthetic_regimes_ubrank.json`, `_summary.csv`, `synthetic_regimes_regret_overall.csv`, `synthetic_regimes_*paired*` |
| Section 5.4 and Table S16, interval-box simulation | `22_interval_box_simulation.py` (rule 41) | `interval_box_simulation.json`, `_summary.csv` |
| Supplementary Tables S1–S16 | `18_supplementary.py` | `results/supplementary/Supplementary_Material.docx` |
| Grouping threshold sweep | `06_experiments.py --tau-rho <t> --no-inner --repeats 2 --tag tau<t>` | `exp_tau<t>_*`, sheet `7_tau_rho` |

All random seeds are fixed (see `RULES.md`, rules 6, 7, 15, 19, 24 and 25, and `seeds` in `MANIFEST.json`), so
a rerun with the same software versions draws the same folds and resamples. Exact agreement of the
floating-point values is not assured from one computer to another, even on Linux, where the published files were
computed: the processor, the numerical libraries and their threads can change the last digits, and a near-tie or
a value at a bin edge can then go the other way. Compare folds, selections, predictions and balanced accuracies directly and other values
with a tolerance. Files that also record the run time or the time of writing differ in those fields as well
(`minutes` in `exp_*_meta.json` and in the 14 experiment logs that print it, the test duration in
`rev5_tests.log`, the creation and modification times in `paper_tables.xlsx` and the zip entry times in
`Supplementary_Material.docx`). On another operating system the numerical libraries can round differently in
the last digits, and iterative steps can carry such differences further. A full rerun on Windows 11 on 21
December 2026, after the code review of that day (software versions in `updated` in `MANIFEST.json`), gave the
same folds, selections, predictions, outer-fold balanced accuracies, label checks, full-data fit and tie
results as the published files; the interval bounds and, with them, R*, the regrets and the p-values differed
in the last digits (the p-values in the third or fourth significant digit), and the box coverages by the few
held-out entries near a bound. At the published 10 rounds, the run of `20_iterative_cap.py` on the same computer
on 22 December 2026 measured these differences (Table S11, Part 7): at most 2.46 × 10^-4 in the bounds,
7.41 × 10^-6 in R* and 1.85 × 10^-5 in the held-out regrets of the main analysis, and up to 2.96 × 10^-3 in
the bounds and 2.84 × 10^-4 in R* (both in `mM_only`) and 7.48 × 10^-5 in the held-out regrets of the
variants and the threshold sweep. A few choices went the other way, mostly in the inner cross-validation: this changed some inner
balanced accuracies and, in one fold of `thr_lo`, the chosen `k*` (3 instead of 2); in the synthetic regimes,
three of the 2,160 pairs of replicate and budget gave another selection for one method, through rounding at a
bin edge (see "Checks of version 1.1.0"; at `k` = 2 the criteria then disagree in 105 replicates instead of
104). On that computer, the code before the review gave
the same results as the code after it for `mM_only` and `thr_lo`, two of the variants with such differences,
which is consistent with an effect of the operating system rather than of the review. On our Linux computer, the
code after the review reproduced the published synthetic files (`synthetic_correlated_k2.*` and
`synthetic_regimes*`) byte for byte.
The published result files are those of the Linux run of 7 December 2026; `paper_tables.xlsx` and
`rev5_tables.log` were written again from them on 21 December 2026, and `rev5_tests.log` was written again on
22 December 2026, when `19_posthoc_checks.py` added `posthoc_checks.json` and `rev5_posthoc.log` from the same
files and `18_supplementary.py` wrote `Supplementary_Material.docx` again (notes to Tables S6, S7 and S10). On the
same day, the 64 stability indices with a zero denominator in 11 `exp_<variant>_meta.json` files were changed from
`NaN`, which is not valid JSON, to `null`, as `06_experiments.py` now writes them; no other value changed
(`RULES.md`, rule 30). Also on 22 December 2026, `14_label_checks.py` wrote `label_checks.json` and
`rev5_label_checks.log` again with counts in place of the 21 eHALOPH values quoted with their species (all
other entries unchanged), and `18_supplementary.py` wrote Table S1 with these counts. After the third review
of that day, `07_paper_tables.py` added the sheets `2b_fig1_reference` (the reference of Figure 1 over the same
folds as the methods at each `k`, `RULES.md`, rule 31) and `10c_hit_by_missing_A` (detection of the two
strongest synthetic blocks by the missingness of the strong block, rule 25) to `paper_tables.xlsx` and
`rev5_tables.log`, whose other values did not change, and drew `fig1_BA_vs_k.png` again on Windows 11; `18_supplementary.py` wrote
`Supplementary_Material.docx` again (notes to Tables S1 and S9 and a column heading of Table S6). After the
fourth review of that day, `20_iterative_cap.py` added `iterative_cap.json` and `rev5_iterative_cap.log` (run
on Windows 11; see "Iteration limit of the iterative imputer"), and `18_supplementary.py` wrote
`Supplementary_Material.docx` again (Table S11, the counterexample of Table S3 and notes to Tables S1, S6 and
S10); no other result file changed. After the fifth review of that day, `18_supplementary.py` wrote
`Supplementary_Material.docx` again (notes to Tables S1, S3 and S11 and two column headings; no value changed)
and `rev5_tests.log` was written again with the new tests. `paper_tables.xlsx` was first written by pandas with XlsxWriter, which pandas uses when it is
installed; without it (it is not in
`requirements-lock.txt`), pandas writes the same values with openpyxl, in a file whose bytes differ, as for
the copy of 21 December 2026. The PNG figures can also differ in their pixels, though not in the values they
show, from one operating system to another (font rendering): `fig1_BA_vs_k.png` was drawn on Windows 11 and
`fig2_regret_stability.png` on Linux. Other versions of the numerical libraries can change the last digits.
Version 1.1.0 (peer review of December 2026) adds the scripts and result files of its checks (see "Checks of
version 1.1.0") and changes no other result file except three: `fig1_BA_vs_k.png`, drawn again lower and with UB-rank
named (same values), `Supplementary_Material.docx` (Tables S12–S16, UB-rank rows in Tables S5 and S10, and
notes to Tables S3, S5, S6, S7, S9 and S10) and `rev5_tests.log`, written again with the new tests.
