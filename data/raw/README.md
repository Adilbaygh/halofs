# Raw data (placed here manually)

| File | Source | Note |
|---|---|---|
| `Try202612413937480_Dataset.zip` | TRY File Archive No. 81 (Díaz et al., 2022), doi: 10.17871/TRY.81 | Contains `Species_mean_traits.xlsx`: 46,047 rows (44,956 species, 922 varieties or subspecies, 169 genera); all 6 traits are complete in 2,214 rows (with SSD combined) and in 1,304 rows (with SSD observed) |
| `plant-data_2026-12-04.csv` | eHALOPH v7 export, https://ehaloph.uc.pt (Santos et al., 2016, doi: 10.1093/pcp/pcv155) | Tab-separated, 1,305 rows; multiple values in a cell are separated by ` \|`; salinity in mixed units |

How to download both files and what to name them: `README.md` in the repository root, "Source data for a full
rerun". `scripts/verify_inputs.py` checks that they are the files of the published run; with other versions of
the files (for example, a newer eHALOPH export), use `scripts/verify_inputs.py --allow-other-inputs` and
`OTHER_INPUTS=1 bash run_revision5.sh`, whose results can differ from the published ones.

Rules (manuscript Section 2.1):
* Unit of observation: a species under its accepted eHALOPH name. TRY rows of one binomial (a species with its varieties or subspecies) are combined trait by trait (first non-missing value in file order); the binomial is matched to the accepted name, then to an eHALOPH synonym; if several binomials map to one species, one is kept (the accepted-name match where there is one) and the trait values of the other binomials are not used (`RULES.md`, rule 1).
* EC records (dS/m) are converted to NaCl-equivalent concentration with the fixed dilute-solution factor c = 10·EC, whatever the medium (the export does not record whether an EC was measured in a soil extract or a solution); EC values above 250 dS/m are excluded by a screening cutoff near the conductivity of saturated NaCl solution, and the effect of the approximation is checked with the mM-only variant (`RULES.md`, rules 2-3; Tables S2 and S10).
* A species absent from eHALOPH is not automatically labelled "non-tolerant".
* `[L_i, U_i]` is the range `[min, max]` of a species' retained values of the field "Maximum salinity tolerated/tested" (`ehaloph_mode: range`); each value is the highest salinity at which the species was grown or tested in one source, so the interval and the classes describe recorded test levels, not tolerance limits (manuscript, Section 2.1).

The column names of the TRY file are checked against the `TRAITS` dictionary in `src/halofs/data/try_loader.py`.
