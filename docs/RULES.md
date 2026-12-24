# Computational rules and definitions (halofs, revision of 5 December 2026)

This file lists every rule that the manuscript summarises in one line. Module names refer to
`src/halofs/`; script names to `scripts/`.

## 1. Data and labels

1. **Unit of observation**: a species under its accepted eHALOPH name. Rows of TRY File Archive No. 81 at
   species and at variety or subspecies level (genus rows are dropped) are reduced to a normalised binomial
   (genus + epithet; authors and infraspecific parts removed), and rows with the same binomial are combined
   trait by trait, each trait taking the first non-missing value in file order. The binomial is matched
   first to the accepted eHALOPH name, then to the eHALOPH synonym list. If several binomials map to one
   eHALOPH species, one is kept: the accepted-name match if there is one, otherwise the synonym match
   whose binomial comes first alphabetically (rule 29); the values of the other binomials are not used
   (`data/taxonomy.py: merge_sources`). Of the 352 species of the main analysis, 3 have TRY values only
   from variety or subspecies rows (Chenopodium baccatum, Limonium delicatulum, Ludwigia adscendens);
   4 matched species combine a species row with an infraspecific row, none of them in the main analysis
   (one of them enters `thr_hi` and one `thr_lo`). The match type (`name`/`synonym`) is
   stored for every species in `species_table.csv`. TRY also gives the status of each name in The Plant List
   (`data/try_loader.py`, column `tpl_status`); it is not used for matching. Of the 352 species of the main
   analysis, 343 have an accepted name there and 9 an unresolved one (6 of them matched to eHALOPH by name and 3
   through synonyms); they are kept, and the paper names this as a limitation (Section 6).
   Check of version 1.1.0 (`scripts/r24_try_rows.py`, Table S12): 10 of the 352 species of the main analysis have
   more than one TRY row under their binomial, a species-level row and one to three variety or subspecies rows,
   whose values differ in 26 species-trait pairs. In all 10 the species-level row comes first in the file and
   already has every trait value that the later rows give, so no value of the main analysis comes from a later
   row. 6 of the 352 species are reached by more than one TRY binomial (accepted name and synonyms). Table S12
   repeats the main analysis with two other aggregations (rule 36).
2. **Salinity values**: field "Maximum salinity tolerated/tested"; every token `value unit` is parsed, and each
   parsed value is a record (the export of 4 December 2026 has 2,128 in its 1,305 rows; Table S1). "Single
   record" in the paper means a single retained value.
   Conversion to mM NaCl equivalents (`data/ehaloph_loader.py: UNIT_TO_MM`): mM ×1; dS/m ×10;
   PSU ×1000/58.44; g/kg ×1000/58.44 (taken as g/L); mg/L ×1/58.44; % ×10000/58.44 (taken as w/v,
   1 % = 10 g/L). These conversions are approximate; their effect is checked in `14_label_checks.py`.
3. **Plausibility filter** (practical screening rule; revised on 2026-12-05 after the internal review): a value
   is excluded if it is implausible for an NaCl solution near room temperature, i.e. (a) its converted
   concentration is above 5400 mM, the
   molar concentration of a saturated NaCl solution (about 26.4 % w/w, density about 1.20 g/mL, i.e. about
   317 g/L or 5.4 mol/L at 25 °C; the often quoted solubility of about 360 g per kg of water is a molality,
   6.16 mol/kg water, not a molarity), or (b) it is an EC above 250 dS/m, a cutoff near the conductivity of
   saturated NaCl solution, about 251 dS/m at 25 °C and 277 dS/m at 30 °C (251.3 and 277.4 mS/cm; CRC Handbook
   of Chemistry and Physics, 42nd ed., p. 2606, as tabulated in the YSI 3200 conductivity instrument manual;
   `configs/default.yaml: max_plausible_native`). Neither limit is a strict physical bound, since solubility
   and conductivity rise with temperature. Part (b) is needed because c = 10·EC
   holds only for dilute solutions and maps saturated brine to about 2500 mM, so the molar limit alone kept
   EC values of 290-450 dS/m. The largest EC value kept is 203 dS/m and the smallest one that the EC limit
   removes is 290 dS/m, so any EC limit `c` with 203 <= c < 290 dS/m gives the same data. The filter removes
   19 values in the whole export (10 by the EC limit, 9 by the molar limit), 15 of them for species matched to
   TRY, and 3 matched species lose all their values;
   the removed values are listed with their species only in the local `label_checks.xlsx` (sheet
   `excluded_records`). Compared with the molar limit alone (which gives the same labels as the earlier
   6100 mM rule), the EC limit removes one species of class 3 (its single record is an EC above 250 dS/m)
   and labels one more matched species (after its EC record above 250 dS/m is removed); no other label
   changes (`label_checks.xlsx`, sheet `alternative_rules`).
4. **Species interval**: `[L_i, U_i] = [min, max]` of the species' retained values (`ehaloph_mode: range`).
5. **Classes**: thresholds 200 and 500 mM; `Y_i` = classes that intersect `[L_i, U_i]`; species with
   `|Y_i| = 1` form the analysis set (352 of the 655 matched species with a retained value; the 303 others
   all have at least two records spanning a threshold). Conclusions refer to this selected subset.

## 2. Cross-validation and leakage control

6. Outer CV: `StratifiedGroupKFold` with genus as the group, 5 folds, 3 repeats (`random_state` 42, 43, 44).
   Inner CV: 3 folds of the same kind inside each outer training part (`random_state` = fold seed).
   All preprocessing, grouping, representatives, `pi`, intervals, `k` selection and classifier fitting use
   only the training part. Apart from the stratified split itself, which uses the labels of all species to
   balance the classes across folds, as any stratified cross-validation does, outer test labels are used only
   for the final evaluation: BA, macro-F1 (kept in the fold files, not reported in the manuscript) and the
   held-out regret and box coverage of rule 21.
7. Fold seed `s = 42 + 100*rep + fold`; `pi` bootstrap uses `s`, scenario bootstrap `s+1`, held-out
   scenarios `s+7`, random baseline subsets `default_rng(s)` (outer) and `default_rng(s+12345)` (inner).
   Fold and inner-split membership is stored in `results/tables/exp_<tag>_splits.json`. Row numbers index
   the data set of that run (for `main`, `ssd_combined`, `no_syn` (the 314 name-matched species, rows 0-313)
   and the `tau` sweep they equal `row` in `species_table.csv`; `mM_only`, `cap2000`, `thr_lo`, `thr_hi` and
   `no_pct` number a different species set). Splits and predictions hold row numbers only; with
   `--private-species`, `06_experiments.py` also writes a local row-to-name map,
   `data/interim/<tag>/fold_species_names.json`, which is never committed or exported (see `README_repro.md`,
   "Source data"). `y_true` and `y_pred` are 0-based class
   codes for the thresholds of that run (`thresholds` in `exp_<tag>_meta.json`): 0 = below the first
   threshold, 1 = between the thresholds, 2 = at or above the second (class label = code + 1); for the main
   analysis 0 = below 200 mM, 1 = 200 to below 500 mM, 2 = 500 mM and above, for `thr_lo` the thresholds are
   180/450 mM and for `thr_hi` 220/550 mM.

## 3. Selection pipeline (`pipeline.py`)

8. **Candidates**: traits observed in at least `q_min = 0.3` of the training species. In the main data
   stem specific density (17 % observed) never passes; leaf N (31 %) fails in some folds.
9. **Log transform**: a trait whose observed training values are all positive and have
   |skewness| > 1 (`scipy.stats.skew`) is log-transformed; the same mask is applied to test data.
   `preprocessing.apply_log` works on a float copy of its input (until the fourth review of 22 December 2026
   an integer array kept its type, so its logarithms were truncated; the trait values are floats, so no
   result changes).
10. **Grouping**: pairwise-complete Spearman |rho| (pairs with < 20 common observations, or a constant
    trait, get rho = 0); complete linkage with cut `1 - tau_rho`, `tau_rho = 0.5`. A trait is constant when
    the range of its values (`np.ptp`) is 0; until the fourth review of 22 December 2026 the code tested
    `np.std(...) == 0`, which rounding misses for some repeated values (0.1 repeated has a standard
    deviation of about 1e-17). No trait of the published runs is constant, so no result changes.
11. **Relevance** `r_j = I(X_j;Y)/H(Y)`: for the representatives (rule 12), `pi_g` (rule 13) and mRMR
    (rule 17) the trait is median-imputed, and in each scenario of rules 14 and 21 it is imputed by that
    scenario's imputer; in both cases it is discretised at quantile edges (4 bins) computed from the observed
    values of the same sample; repeated quantile edges are merged (`np.unique`), which
    can leave fewer bins; a constant (rule 10) or unobserved column gets `r = 0`. `H(Y) = 0` raises an error;
    block bootstrap samples are redrawn (up to 100 times) until all classes are present. A trait whose
    observed values in a scenario's sample are all equal is constant: after imputation its whole column is
    set to that value (`scenarios.coefficient_components`, since the fourth review of 22 December 2026),
    because the iterative imputer can fill its missing entries with other values and so give it a spread, a
    relevance and correlations that the data do not have. No published result changes: no sample passed to an
    imputer in the published runs had a trait with a single observed value and missing entries (Table S11,
    Part 1: main analysis, all species, variants, threshold sweep and ablation; the inner selector of rule 20
    uses the median and KNN imputers only, and the synthetic traits are continuous draws).
12. **Representative** of a group: `argmax q_j r_j`; ties go to the lowest column index.
13. **`pi_g(k)`**: fraction of `B = 100` genus-block bootstrap samples in which group `g` is among the
    top-`k` groups by `q r` of their representatives (stable sort: ties go to the lower group index).
    It depends on `k` and is recomputed, together with all coefficients and `L`, `U`, for every `k`;
    scores at different `k` are therefore not on a common scale.
14. **Scenarios**: 30 block-bootstrap samples × imputers {median, KNN (5 neighbours), iterative
    (`IterativeImputer`, `max_iter` 10, the scikit-learn default)} × extra masking {0, 0.1, 0.2} = 270
    matrices. The iterative imputer usually stops at this limit before its own stopping criterion is met
    (rule 33). `a_jg = q_g r_g pi_g |rho_{j,j_g}|`
    with `q` of the representative (its observed fraction in the scenario's bootstrap sample after extra
    masking), `r` of the representative (rule 11, on that sample imputed by the scenario's imputer) and
    Spearman |rho| on the same imputed matrix (constant column → 0), all recomputed in every scenario;
    clipped to [0, 1]. `L = min`, `U = max` over scenarios (`eta = 0`).
15. **Optimisation**: exact enumeration of all `C(m,k)` subsets; `D(S,T)` by Theorem 1; `R(S) = max_T -D(S,T)`.
    Minimax tie-break: smallest `R`, where values within `1e-12 * max(1, |R_min|)` of the minimum count as
    equal (so that floating-point rounding does not decide; a real difference below this tolerance would count
    as a tie as well), then larger
    midpoint score, then lexicographic order of group indices. Maximin and midpoint: first maximiser in
    lexicographic order (`np.argmax`). A separate diagnostic tolerance of 1e-9 lists all tied and near-tied
    optima (`exp_<tag>_details.jsonl`, key `ties`); their effect is analysed in `16_stability_ties.py`
    (1000 draws, each taking one tied optimum per fold uniformly at random from `default_rng(2026)`, and, for
    each of the 720 orderings of the six traits, the first tied subset when the groups are ordered by their
    first trait in that ordering).
16. **Certificate** `Gamma(S*) = min_{T != S*} D(S*,T)`. For `k = m` there is only one feasible subset,
    `R = 0` and the competitor set is empty: `Gamma` is reported as `null` (convention `+inf`).
    The certificate and the bound `R* <= 2 eps_bar` hold only for coefficient matrices inside the box.

## 4. Baselines and classifiers

17. **mRMR** (Peng et al., 2005, MID): median imputation and the discretisation of rule 11; greedy, first
    the trait with maximal `I(X_j;Y)`, then maximal `I(X_j;Y) - mean_s I(X_j;X_s)`; ties → lowest index.
    *Plain mRMR* chooses `k` traits among the candidates (two may fall into one group, so fewer than `k`
    groups can be covered; its regret is still computed against the `k`-group competitors `T in F_k`).
    The regret of every method's selection, in the box and on held-out matrices, is that of the set of groups
    to which its traits belong, scored with the coefficients of the group representatives (rules 12 and 14);
    the classifiers use the selected traits themselves, which for plain mRMR need not be representatives.
    *Group-constrained mRMR (mRMR-G)* runs the same criterion over the group representatives only and
    therefore covers exactly `k` distinct groups.
18. **Random**: 20 random `k`-trait subsets of the candidates; BA averaged. **All traits**: all 6 traits.
19. **Classifiers**: log transform (rule 9) → median imputation → standardisation →
    `LogisticRegression(class_weight="balanced", C=1, max_iter=2000)` (lbfgs, multinomial) or
    `RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=s)`.
20. **Choice of k** (manuscript Section 4): `BA_inner(k)` averaged over the 3 inner folds, with a lighter selector
    (`B = 50`, 10 resamples, median + KNN, extra masking {0, 0.1, 0.2}: 60 scenarios);
    `k* = min{k : BA_inner(k) >= max - 0.02}`, candidates `1..m_tr` with `m_tr` the number of groups of the
    outer training part (an inner training part with fewer than `k` groups uses all of them). *Common budget*: the `k*` of minimax + logistic regression, applied to all methods.
    *Own budget*: `k*` chosen separately for every method and classifier in the same inner folds.

## 5. Evaluation

21. **Held-out regret**: 20 block-bootstrap samples of the outer test part × 3 imputers (no extra masking),
    training groups, representatives, `pi` and log mask kept; `reg_b(S) = max_{T in F_k} F_b(T) - F_b(S)`.
    Box coverage of these matrices is stored per fold and `k`: the fraction of matrices fully inside `[L, U]`
    (`cov_inside` in `exp_<tag>_folds.csv`) and the shares of entries below and above (`cov_below`, `cov_above`);
    the share of entries inside, the "box coverage" of the paper, is `1 - cov_below - cov_above`. Test-part matrices are estimated from about 70 species, so the plug-in mutual
    information may be biased upwards relative to the training part (about 280 species); version 1.1.0 checks
    this and other causes of the low coverage (rules 37-39, Table S14).
22. **Corrected resampled t-test** (Nadeau and Bengio, 2003; Bouckaert and Frank, 2004):
    `t = mean(d) / sqrt((1/J + n_te/n_tr) var(d))`, `df = J - 1 = 14` for `J = 15` folds (`J = 10`,
    `df = 9` at `k = 4`, which exists in 10 folds), `n_tr`, `n_te` the mean sizes of the folds in each comparison. Error bars in Fig. 1 are plain standard errors across folds (descriptive only); its reference of all six traits follows rule 31.
23. **Stability** over the outer training parts in which `k <= m_tr` (all 15 for `k <= 3`; 10 for `k = 4` in
    the main data, where the group-level index is degenerate: 9 of the 10 sets cover every full-data group, and it
    is undefined when all sets do): Nogueira et al. (2018) over `d = 6` (all traits) or
    `d = 5` (candidates in the full data, extended by any trait selected in an outer training part: SSD in
    `ssd_combined`, where `d = 6`; the stored keys keep the names `nogueira_d5` and `sechidis_d5`); Sechidis et al. (2020) with similarity `C_ij = |rho_ij|` if
    `|rho_ij| >= tau_rho` (the run's `tau_rho`: 0.5 in the main analysis, the row's value in the grouping sweep,
    where for `tau_rho >= 0.6` no pair is similar and the index equals the Nogueira index), else 0 (full-data pairwise Spearman on the `d = 5` candidates; among them only plant
    height and seed mass are similar, |rho| = 0.59; the SSD-LMA pair, |rho| = 0.59 on 36 species, lies outside this
    universe); a trait that fails the observation threshold in an outer training part (SSD in all 15, leaf nitrogen
    in 5 in the main data) is coded as not selected there; group-level Nogueira, where every selected trait is mapped to its full-data
    group (fold-specific group numbers are never compared directly). An index is undefined when it rests on fewer
    than two sets or its denominator is zero (for the Nogueira index: every set holds all `d` items, or none);
    `exp_<tag>_meta.json` stores it as `null` (rule 30). An index of 0 is defined.

## 6. Synthetic data

24. `09_synthetic_correlated.py`: 4 latent factors × 3 traits, two informative factors; ablated selectors
    are evaluated with the full score, informative-block recovery and BA. Selector: `q_min` 0.3, 15
    genus-block bootstrap samples × 2 imputers (median, KNN) × extra masking {0, 0.1, 0.2} (90 scenarios);
    held-out: 10 resamples of the test part × 2 imputers (20 scenarios). Replicate `r` uses seed `1000 + r`
    for the data, `r` for the 75/25 block split, the `pi` bootstrap and the classifier, `r + 1` for the
    training scenarios and `r + 5` for the held-out scenarios. `10_runtime.py` draws its random instances
    from `default_rng(0)`.
25. `15_synthetic_regimes.py` with `configs/synthetic_regimes.yaml`: 27 regimes (training size × missingness
    of the strong block × signal), 40 replicates, `k = 1, 2`; population regret from an independent sample
    of 3000 with the training groups, representatives, `pi` and log mask. The selector uses 15 genus-block
    bootstrap samples × 2 imputers (median, KNN) × extra masking {0, 0.1, 0.2} (90 scenarios), as in rule 24.
    Each replicate has four independent random streams, `SeedSequence([2026, regime, rep]).spawn(4)`, for the
    loadings, the training sample, the population sample and the selector.
    Since the third review of 22 December 2026, sheet `10c_hit_by_missing_A` of `paper_tables.xlsx` gives, for each
    `k` and level of missingness of the strong block, the mean `hit_AB` of each method over the replicates (the
    regime means of sheet `10_regimes` weighted by their replicates); Section 6 of the manuscript and a note to
    Table S9 quote it at `k = 2` (minimax regret 0.9639, 0.7875 and 0.5181 at 0.3, 0.45 and 0.6; mRMR 0.9764,
    0.9597 and 0.9125).

## 7. Checks added after the review of 22 December 2026

26. **Solver inputs** (`minimax.py`): `L` and `U` finite, of the same shape `p × m`, with `0 <= L <= U <= 1`
    (tolerance 1e-12); `w` of length `p`, finite, nonnegative and summing to 1 (tolerance 1e-9); `regret_of`
    takes a set `S` of at most `k` distinct groups, for which `R(S) >= 0` because a feasible `k`-set that contains
    `S` covers at least as much. Invalid input raises `ValueError` (NaN would otherwise pass the comparisons
    silently). The published inputs all satisfy these conditions, so no result changes. Since the third review of
    22 December 2026, the budget `k` and the number of groups `m` must be integers (`optimization/coverage.py:
    feasible_sets`) and a tolerance a finite nonnegative number (`minimax.py: check_tolerance`); a boolean, which
    Python counts as the integer 0 or 1, is rejected for all three, and `L` and `U` need at least one row and one
    column. The held-out evaluation (`evaluation/heldout.py`) checks its inputs in the same way: the scenario
    matrices finite, of shape `(B, p, m)` with entries in `[0, 1]` (the coefficients (2) are clipped to this
    range), the weights as above, `S` at most `k` distinct integer groups, and for `box_coverage` a finite box
    `0 <= L <= U <= 1` of shape `(p, m)`. An empty selection still gives `NaN` (no regret), as in the published
    results. Since the fourth review of 22 December 2026, `S` may be any iterable of group indices, such as a
    tuple, a list or a NumPy array (`coverage.as_group_tuple`); a string, a bytes object, a scalar and a 0-d
    array are rejected, and `regret_of` checks `k` before `S`. Before, `heldout_regret` took a NumPy array
    with one element for an empty selection (`NaN`) and stopped on a longer one, and `regret_of` checked `S`
    first; the published runs passed tuples, so no result changes.
27. **Column order of the classifier inputs**: `evaluate_subset` keeps the selector's order of the traits.
    Logistic regression does not depend on it; the random forest does (its feature subsampling follows the
    column order), so the same traits in another order can give a slightly different RF score. All selections of
    the main analysis are in ascending order (`tests/test_posthoc_checks.py`), so this does not arise there. In five
    sensitivity variants the same trait set was selected in different orders in one fold and budget and gave
    different RF scores in 23 cases (`mM_only` 6, `cap2000` 1, `thr_lo` 3, `thr_hi` 10, `no_syn` 3); the paper
    reports RF results only for the main analysis, and Table S10 uses LR. The published runs are kept as computed.
28. **Post hoc checks** (`19_posthoc_checks.py`; not pre-specified): on the archived endpoints (six decimals) and
    `w_j = 1/p`, (a) how often the minimax subset is the set of the `k` groups with the largest upper score
    `F_U({g})` (ties: group order), (b) how often the three interval criteria agree at `k = 1`, (c) the folds in
    which the held-out regret of the minimax subset exceeds `R*` for some held-out matrix, (d) the midpoint ties
    (diagnostic tolerance 1e-9) broken by the largest sum of singleton upper scores, `sum over g in S of F_U({g})`,
    then by the group order, instead of by the group order alone (this sum counts each group separately and is
    not the coverage score `F_U(S)`), with the held-out regret of the new choice taken from a method that chose
    the same groups in that fold, and (e) 95 % confidence intervals of the differences in mean held-out
    regret from the minimax subset, with the variance of the corrected t-test of rule 22.
29. **Names** (`data/taxonomy.py`, `data/ehaloph_loader.py`): a hybrid written with a separate x or the
    multiplication sign keeps its epithet (`Genus x epithet`) in the TRY binomial, the eHALOPH name and the
    synonym list; 2 TRY binomials and 7 accepted eHALOPH names of the source files are hybrids, and none of them
    is matched, before or after this rule. When several TRY binomials reach one eHALOPH species only through
    synonyms, the alphabetically first is kept (rule 1); this concerns 1 species, which is in none of the eight
    analysis sets, and the published runs had kept its other binomial, so no result changes
    (a rerun of `14_label_checks.py` gives the other TRY name for it in `species_table.csv`). The rows of the
    analysis tables are in the order of numpy's quicksort of the match type, as in the published runs; pandas
    sorts a text column with another, stable routine when pyarrow is installed, which would change the row
    order and, since the random draws go by row position, the numbers, so the code calls numpy directly. A
    synonym listed under two eHALOPH species goes to the alphabetically first of them (`synonym_index`); in
    the export of 4 December 2026 this decides the label of one of the 352 species of the main analysis, whose
    other candidate species is in another class.
30. **JSON result files**: every `.json` and `.jsonl` file in `results/tables/` is standard JSON (RFC 8259),
    without `NaN` or `Infinity` (`tests/test_result_audit.py`). `06_experiments.py` writes an undefined
    stability index (rule 23) as `null` and writes its metadata with `allow_nan=False`. Before 22 December 2026 it
    wrote an index with a zero denominator as `NaN`: 64 values in 11 metadata files (`cap2000`, `no_pct`,
    `no_syn`, `thr_lo`, `thr_hi` and the grouping sweep `tau0.2` ... `tau0.7`; 44 group-level and 10 trait-level
    Nogueira values, 10 Sechidis values); none of them is used in the paper, the supplement or `paper_tables.xlsx`.
    They were set to `null` in the files; recomputed from the published selections with the current code, the stability
    values of all 14 metadata files are those stored (`tests/test_result_audit.py`). The logs keep the console
    output of the original runs, where such an index is printed as `NaN`.
31. **Reference of Figure 1** (`07_paper_tables.py`, sheet `2b_fig1_reference`): at each budget `k`, the dashed
    segment for all six traits is their mean LR balanced accuracy over the same outer folds as the six methods
    (`k` is evaluated only in folds whose training part has at least `k` groups): the 15 folds at `k = 1-3`
    (0.3375, standard error 0.0183) and the 10 folds with four groups at `k = 4` (0.3171, 0.0245). Until the third
    review of 22 December 2026 the figure drew the mean over all 15 folds as one line, so at `k = 4` the methods (10 folds)
    were compared with another set of folds; on the same 10 folds minimax regret, mRMR and random selection gave
    0.3152, 0.3211 and 0.3175. Table 1 is not affected: it compares every method at the common or own budget
    chosen in each of the 15 folds (`tests/test_result_audit.py`).
32. **Source-data check** (`scripts/verify_inputs.py`): each record of `raw_inputs` in `MANIFEST.json` names its
    setting in `configs/default.yaml` (`try_file` or `ehaloph_file`); each configured file is compared only with
    the published file of its own setting, and the two settings must name two different files. Until the third
    review of 22 December 2026 a file was compared with both published files, so with `--allow-other-inputs` a copy of the
    eHALOPH export given as the TRY file would have been reported as published data.

## 8. Check added after the fourth review of 22 December 2026

33. **Iteration limit of the iterative imputer** (`scripts/20_iterative_cap.py`; not pre-specified): scikit-learn's
    `IterativeImputer` stops after `max_iter` rounds even when its own stopping criterion (tolerance `tol` = 1e-3,
    relative to the largest absolute observed value) is not met, and then issues a `ConvergenceWarning`, which
    `run_revision5.sh` keeps out of the logs (`PYTHONWARNINGS=ignore`). In the main analysis this happened in
    1,257 of the 1,350 fits on outer training parts, 205 of the 300 fits on held-out resamples and 87 of the 90
    fits on all species (a fit shared by several budgets counts once). `20_iterative_cap.py` repeats the main
    analysis, the fit on all species, the seven variants, the threshold sweep and the ablation with the same
    folds, seeds and resamples at 10 and at 200 rounds (`--caps`), counts the fits that end with a
    `ConvergenceWarning` even when warnings are ignored, checks that the run at 10 rounds gives the archived
    choices (if not, it writes its file and exits with an error) and writes `results/tables/iterative_cap.json`
    (Table S11). With 200 rounds, 2, 12 and 1 of these fits still stopped before the criterion was met; no
    choice of any selector changed in the 15 outer folds of the main analysis or in the ablation, and the mean
    held-out regrets of Table 2 moved by at most 0.034e-3. The maximin subset on all species changed at k = 3;
    in the variants 10 choices changed (3 of the 274 minimax selections with k < m, all at k = 2) and in the
    threshold sweep 2 (no minimax selection); the minimax subset then had the smallest mean held-out regret in
    6 instead of 7 of the 8 data sets at k = 3 (manuscript Section 5.5), and no p value of Table S10 crossed
    0.05. The published results keep the pre-specified limit of 10 rounds. The check ran on Windows 11 on 22 December
    2026, so both limits are taken from that run; at 10 rounds it gave the published choices in all 675 cases,
    but its bounds, R* and regrets differ slightly from those of the published Linux run (at most 0.003 for a
    bound and 0.0003 for R*, both in the variant `mM_only`, and 7.5e-5 for a held-out regret; Table S11,
    Part 7). The inner cross-validation uses median and KNN imputation only and was not rerun; logistic
    regression and the random forest use median imputation only and were refitted only for the changed choices
    that fall on the common budget k* of their fold (Table S11, Part 5). `results/tables/iterative_cap.json`
    holds the complete check (all five stages, limits 10 and 200): the script stops before any computation if
    a run with other limits or only some stages would write to it (such a run takes `--out`), and
    `18_supplementary.py` stops if the file is missing or incomplete.

## 9. Check added on 23 December 2026

34. **Export check** (`17_export_package.py`): before `results/package/` is replaced, every file listed in
    `MANIFEST.json` must exist and, without `--from-rerun`, have the size and SHA-256 checksum recorded there;
    otherwise the script stops with exit code 2 and leaves the previous export as it was. Until then a missing
    module of `src/` was left out without a message, and a result file changed after the archive was packaged
    with its new checksum, so that the package agreed with its own manifest. After a new computation
    (`--from-rerun`, passed by `run_revision5.sh`) only the presence of the listed files is checked.

## 10. Checks added in version 1.1.0 (peer review of December 2026)

None of these checks was pre-specified; the published results keep the rules above. Rules 35-39 repeat the main
analysis, and rule 35 also the variants of Table S10, with the published folds and seeds; each rule names what it
changes. They reuse `06_experiments.py` (`scripts/r24_common.py`) and change no module of `src/`; their results are
in `results/r24/`, summarised by `scripts/r24_supplement_tables.py` in `results/tables/r24_*`. They ran on Windows 11
in December 2026, so their interval bounds can differ slightly from the published Linux values
(`docs/README_repro.md`, "Where each reported result comes from"); `18_supplementary.py` therefore takes the
published rows of Tables S12 and S14 from the archive (rule 43).

35. **Upper-bound ranking (UB-rank)** (`r24_experiments.py --upper-ranking`; selector `upper` in `results/r24/`): the
    `k` groups with the largest single-group upper score `F_U({g}) = sum_j w_j u_jg`, ties to the lower group index
    (the rule of `19_posthoc_checks.py`), added as a sixth selector in the main analysis and the seven variants of
    Table S10 and evaluated like the others (BA at the common and own budgets, held-out regret, box regret,
    stability). The other selectors gave the archived choices and outer-fold predictions in every fold
    (`against_archive` in `ranking_*_meta.json`). UB-rank chose the minimax subset in 311 of the 314 cases with
    `k < m` (all 40 of the main analysis); the 3 others, all at `k = 2` with `m = 4` (`ssd_combined`, `cap2000`,
    `thr_lo`), are listed in Table S13. With `L = 0` UB-rank is a minimax subset for `k = 1` and `k = m - 1` (Remark 1
    of the manuscript); the largest training lower bound was 0.0024 in the main analysis and 0.0023-0.0046 over the
    eight data sets, yet at `k = 2` all 259 training entries of the main analysis with `u_jg > 0` had `l_jg > 0`
    before rounding (mean `l_jg/u_jg` 0.011; `r24_lower_bounds.csv`). Tables S5 and S10 give UB-rank rows
    (`r24_ubrank_budgets.csv`, `r24_ubrank_variants.csv`): its BA and held-out regret are the archived values of the
    minimax subset in the same fold, budget and classifier plus the difference between UB-rank and the minimax subset
    in the rerun (0 wherever UB-rank chose the minimax subset), at the archived common `k*` and at its own `k*` chosen
    in the rerun (the reruns chose another common `k*` than the archived run in one outer fold of `thr_lo`; the
    archived one is kept); its stability is that of its subsets in the reruns.
36. **TRY aggregation** (`r24_try_rows.py`, `r24_experiments.py --try-rows`): the main analysis repeated with two
    other ways of combining TRY rows (rule 1): `median_rows` (`--try-rows median`), the median of each trait over the
    rows of a binomial, and `median_names` (`--try-rows median-names`), the median over the rows of all TRY binomials
    of the species (accepted name and synonyms). Species, labels, folds and seeds are those of the main analysis; 25
    trait values of 10 species change with `median_rows` and 39 values of 16 species with `median_names` (2 of them
    missing before). Table S12 also gives the minimax subsets that change and the mean held-out regret of the six
    selectors at `k = 2, 3`.
37. **Miller-Madow correction** (`r24_experiments.py --relevance miller-madow`): in `r_j = I(X_j;Y)/H(Y)` (rule 11)
    each plug-in entropy, that is, `H(X_j)`, `H(Y)` and `H(X_j,Y)` of the mutual information and the class entropy,
    gets the Miller-Madow term `(K - 1)/(2n)` (`K` occupied cells, `n` rows of the sample, natural logarithms), and
    the ratio is clipped to `[0, 1]`. The correction applies wherever `r_j` is used: representatives, `pi_g(k)`,
    training scenarios and held-out matrices; mRMR and mRMR-G keep their plug-in criterion (rule 17). A species counts
    in `n` as often as a bootstrap resample holds it, so the correction does not account for repeated species. The
    representatives stayed the same in every fold. Table S14 gives the coverage, `R*` and the choices.
38. **Size-matched training scenarios** (`r24_experiments.py --scenario-size test`): each of the 30 training resamples
    of rule 14 first draws, genus by genus and without replacement, a subsample of the training part with as many
    species as the outer test part (`n_te`; the last genus is cut at random to reach this size), and rule 14 is then
    applied to it. Groups, representatives, `pi_g(k)` and the held-out matrices of rule 21 stay the published ones.
    This gives the training box the sampling variability of matrices estimated from `n_te` species (in the inner folds
    of rule 20, from as many species as the inner validation part). Table S14.
39. **Calibrated margin** (`r24_calibration.py`): for every outer fold and budget `k`, `eta` of
    eq. (3) is the smallest value of 0 and `0.0025 * 2^i`, `i = 0, ..., 6`, at which the boxes of the inner training
    parts (the three genus-grouped inner folds of rule 6, with the lighter selector of rule 20) contain at least 90 %
    of the entries of validation matrices built as in rule 21 from the inner validation parts (pooled over the inner
    folds); the box of the outer training part is then widened by that `eta`. Table S14 gives `eta`, the coverage,
    `R*` and the choices. The maximin choices are left out: `eta` was at least 0.0025 in every fold, above every
    training lower bound of the main analysis (rule 35), so every `l_jg` is 0 after widening and the maximin criterion
    only reflects its tie rule; the note to Table S14 gives the mean held-out regret of these choices from
    `calibration_folds.csv`.
40. **Synthetic regimes with UB-rank** (`21_synthetic_regimes_ubrank.py`): the 27 regimes of
    rule 25 rerun with the same replicates, random streams and selector settings and UB-rank added; `--check`
    compares the five published selectors with `synthetic_regimes.csv` in the regimes and replicates run and stops
    before writing anything if a row or a flag differs, a balanced accuracy differs by more than 1e-9, a number of
    any selector is missing or infinite, or a selection differs in more pairs of replicate and budget than
    `--max-pairs` allows (default 0; 10 in `run_r24.sh`; on Windows 11, rounding at a quantile bin edge changed the
    selection in 3 of the 2,160 pairs, `README_repro.md`). It lists these pairs, does not compare there what depends
    on the selection (regret, BA, `hit_AB`, `pop_optimal` and the `diff_*` flags), records the largest difference of
    the other numbers, which can exceed rounding on another system, and stops on them only when `--tol` is given (on
    Linux: the same choices, and values within 1e-16). It writes
    `synthetic_regimes_ubrank.json` and `_summary.csv`; its per-replicate file `synthetic_regimes_ubrank.csv`
    (3.5 MB, about 30 minutes on 4 cores) is not archived. In these regimes the lower bounds are positive
    (`l/u` about 0.06 at `k = 2`). A run of fewer regimes or replicates (`--only`, `--reps`) must write to other
    files (`--out`) and stops otherwise; `18_supplementary.py` stops unless `synthetic_regimes_ubrank.json` holds
    all 27 regimes with 40 replicates and the result of `--check`.
41. **Interval-box simulation** (`22_interval_box_simulation.py`): 64 regimes (`m` 4-10,
    `k` 2-3, two levels of overlap between groups, four levels of the relative spread that set the lower bounds
    from near zero to about half the upper bounds), 1,000 replicates each, seed 20261223; true regret of the
    minimax, UB-rank, maximin and midpoint subsets for a known coefficient matrix, and box regret (eq. (11)).
    The first 50 replicates of every regime are recomputed with `halofs.optimization`, and the run stops on any
    difference; halofs chose the same subsets in all 3,200, but in 552 of them every lower bound was 0, so that all
    subsets tie for maximin. Each replicate therefore also records whether the optimum of each criterion is tied
    (several subsets within 1e-12 of it; for the minimax subset before and after its midpoint-score rule; for UB-rank
    its `k`-th and `(k+1)`-th single-group upper scores) and whether every lower bound is 0; the summary gives these
    shares, the share of replicates in which a selector's box regret exceeds `R*` and the two-sided p value of the
    paired t-test behind each 95 % interval, and `regime_tests` in the JSON file counts the regimes with a significant
    difference, unadjusted (the interval excludes 0) and after Holm's correction over the 64 regimes of each
    comparison. A run with other `--reps` or `--verify` must write to other files (`--out`) and stops otherwise;
    `18_supplementary.py` stops unless `interval_box_simulation.json` holds 1,000 replicates of each regime, 50 of
    them verified. Table S16.
42. **Paired differences** (`23_synthetic_paired_ci.py`): from `synthetic_regimes.csv` (rule 25), the
    mean paired difference in population regret between each method and the minimax subset, overall and per
    regime, with stratified bootstrap (10,000 draws, replicates resampled within regimes) and t intervals; from
    the per-replicate file of rule 40, the same for UB-rank (skipped when that file is absent). `--check` compares a
    rerun with the archived files (largest difference `--tol`, default 1e-9); part 2 passes only where the rerun of
    rule 40 gives the archived selections (not on Windows 11, `README_repro.md`). Table S15.
43. **Archived and rerun values in Tables S12-S16** (`18_supplementary.py`): the rows of the published analysis
    in Tables S12 and S14 repeat the archived values (sheets `4_regret`, `5_stability` and `11_coverage` of
    `paper_tables.xlsx` and `posthoc_checks.json`), and the other rows come from the reruns of rules 35-39. The
    script stops if the rerun of the published analysis on which they rest differs from the archive by more than
    0.005e-3 in a mean held-out regret, 0.05e-3 in mean `R*`, 0.0005 in a coverage share or 0.001 in a stability
    index, or if it changed a published choice.
