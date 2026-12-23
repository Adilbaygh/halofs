#!/bin/bash
# Version 1.1.0 (peer review of December 2026): the checks behind Supplementary Tables S12-S16 (docs/RULES.md,
# section 10; docs/README_repro.md, "Checks of version 1.1.0"). None of them was pre-specified, and none changes
# the published analysis: the reruns on the real data write to results/r24/, their summaries and the synthetic
# checks to results/tables/, and 18_supplementary.py writes the supplement again. Figure 1, which names UB-rank
# since version 1.1.0, is drawn by 07_paper_tables.py (run_revision5.sh).
# Needs the source data (README.md, "Source data") and the published results. It runs python3, or the interpreter
# named in $PYTHON (in Git Bash on Windows: PYTHON=.venv/Scripts/python.exe PYTHONUTF8=1 bash run_r24.sh).
set -e
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
PY="${PYTHON:-python3}"
L=results/logs
mkdir -p $L results/tables results/r24
rm -f $L/r24_done.flag
"$PY" scripts/verify_inputs.py || { echo "source files missing or changed: see README.md, Source data" >&2; exit 1; }
trap 'echo "run_r24.sh stopped; see the newest log in $L/" >&2' ERR
# Reruns on the real data with the published folds, seeds and scenarios (RULES.md, rules 35-39); they ran on
# Windows 11 in December 2026.
RUN="scripts/r24_experiments.py --upper-ranking --overwrite"
"$PY" scripts/r24_try_rows.py > $L/r24_try_rows.log 2>&1
"$PY" $RUN --try-rows median --tag try_median > $L/r24_try_median.log 2>&1
"$PY" $RUN --keep-training --variant main mM_only ssd_combined cap2000 thr_lo thr_hi no_pct no_syn > $L/r24_ranking.log 2>&1
"$PY" scripts/r24_calibration.py --overwrite > $L/r24_calibration.log 2>&1   # reads the matrices of the run before
"$PY" $RUN --try-rows median-names --tag try_median_names > $L/r24_try_median_names.log 2>&1
"$PY" $RUN --keep-training --relevance miller-madow --tag miller_madow > $L/r24_miller_madow.log 2>&1
"$PY" $RUN --keep-training --scenario-size test --tag size_matched > $L/r24_size_matched.log 2>&1
"$PY" scripts/r24_tables.py ranking_main ranking_mM_only ranking_ssd_combined ranking_cap2000 ranking_thr_lo \
  ranking_thr_hi ranking_no_pct ranking_no_syn try_median try_median_names miller_madow size_matched \
  > $L/r24_tables.log 2>&1
"$PY" scripts/r24_supplement_tables.py > $L/r24_supplement_tables.log 2>&1
# Synthetic checks (rules 40-42); they ran on Linux in December 2026. 21_ also writes the per-replicate file that
# part 2 of 23_ reads (synthetic_regimes_ubrank.csv, not archived). --max-pairs 10 (0.5 % of the 2,160 pairs of
# replicate and budget): on Windows 11 rounding at a bin edge changed the selection in 3 pairs; --check lists such
# pairs in synthetic_regimes_ubrank.json and stops if there are more (docs/RULES.md, rule 40).
"$PY" scripts/21_synthetic_regimes_ubrank.py --check --max-pairs 10 > $L/r24_synthetic_regimes_ubrank.log 2>&1  # 30 min
"$PY" scripts/22_interval_box_simulation.py > $L/r24_interval_box_simulation.log 2>&1             # about 15 min
"$PY" scripts/23_synthetic_paired_ci.py > $L/r24_synthetic_paired_ci.log 2>&1
"$PY" scripts/18_supplementary.py > $L/r24_supplementary.log 2>&1
echo done > $L/r24_done.flag
