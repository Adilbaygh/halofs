# Minimax regret selection of correlated plant trait groups

Code and results for the manuscript "Minimax Regret Selection of Correlated Plant Trait Groups under
Interval Uncertainty: A Case Study on Halophyte Salinity Records" by Adilbay Kudaybergenov and Nargiza
Oteshova (Karakalpak State University named after Berdakh, Nukus, Uzbekistan), prepared for the
International Conference on Applied Innovations in IT (ICAIIT).

Version 1.1.0 adds the checks asked for by the peer review of the manuscript in December 2026
(Supplementary Tables S12–S16 and UB-rank rows in Tables S5 and S10; `docs/RULES.md`, section 10) and leaves
the published analysis as it was. All versions are archived on Zenodo under the concept DOI
[10.5281/zenodo.25511592](https://doi.org/10.5281/zenodo.25511592), which the manuscript cites and which leads
to the newest version; version 1.0.0 is [10.5281/zenodo.25511593](https://doi.org/10.5281/zenodo.25511593).

## Start here

| File | What it holds |
|---|---|
| `docs/README_repro.md` | contents of the repository, how to rerun everything, and the script behind each table and figure of the manuscript |
| `docs/RULES.md` | every computational rule and definition that the manuscript summarises in one line |
| `MANIFEST.json` | SHA-256 checksums of the repository files, software versions, random seeds, and checksums of the two source-data files |
| `results/supplementary/Supplementary_Material.docx` | Supplementary Tables S1–S16 cited in the manuscript |
| `results/tables/paper_tables.xlsx` | the values behind the tables and figures of the manuscript and Supplementary Tables S4–S10, sheet by sheet |
| `results/tables/iterative_cap.json` | Table S11: the post hoc check of 10 against 200 rounds of the iterative imputer |
| `run_r24.sh`, `results/r24/` | the checks of version 1.1.0 (Tables S12–S16): upper-bound ranking, other aggregations of the TRY rows, calibrated and size-matched boxes, the Miller–Madow correction, paired intervals in the synthetic regimes and an interval-box simulation (`docs/README_repro.md`, "Checks of version 1.1.0") |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt              # exact versions (Python >= 3.12); minimum versions: requirements.txt
python -m pytest -q                               # unit tests
python scripts/verify_public_results.py --check-manifest   # checks the published files (no source data needed)
bash run_revision5.sh                             # all results except the solver run times (about 1.75 h on 4 cores)
bash run_r24.sh                                   # the checks of version 1.1.0 (Tables S12-S16)
```

On Windows, in PowerShell, create the environment with `python -m venv .venv` and call its Python directly:
`.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`, `.venv\Scripts\python.exe -m pytest -q` and
`.venv\Scripts\python.exe scripts\verify_public_results.py --check-manifest`. The full rerun needs bash: in Git Bash (part of Git for
Windows), run `PYTHON=.venv/Scripts/python.exe PYTHONUTF8=1 bash run_revision5.sh` in the repository folder.

The full rerun also needs the two source-data files described in the next section. A rerun writes into
`results/` and overwrites the published files there; `git status` shows what changed, and
`git checkout -- results` restores the published files.

## Source data for a full rerun

The two source-data files are not part of this repository, but both can be downloaded free of charge;
`docs/README_repro.md`, "Source data", gives their versions and how to cite them.

1. TRY: register (free) on the TRY website, https://www.try-db.org, and sign in. In the TRY File Archive,
   https://www.try-db.org/TryWeb/Data.php, download dataset No. 81, "The global spectrum of plant form and
   function" (Díaz et al., 2022, doi: 10.17871/TRY.81); downloading means accepting TRY's terms of use. Put the
   zip file in `data/raw/` without unpacking it: the code reads the table `Dataset/Species_mean_traits.xlsx` in it.
2. eHALOPH: open https://ehaloph.uc.pt/listplants with no search filter, click "Export", choose the separator
   "Tab" in the "Export Plant Data" window and click "Export" again. Put the downloaded text file in `data/raw/`;
   it is tab-separated, whatever its extension. If the export of the whole list fails, try again. Our export of
   4 December 2026 has 1,305 rows (1,264 species) with 2,128 salinity values.
3. Rename the two files to the names that `configs/default.yaml` gives (`try_file`, `ehaloph_file`), that is,
   `Try202612413937480_Dataset.zip` and `plant-data_2026-12-04.csv`, the names of the files of the published run.
4. `python scripts/verify_inputs.py` checks that the two files are the files of the published run (sizes and
   SHA-256 checksums in `MANIFEST.json`, `raw_inputs`); `run_revision5.sh` runs this check before it writes
   any result.

eHALOPH is revised from time to time, and a new TRY download need not be the same file byte for byte, so your
files can differ from those of the published run. Such files can be used under the names of step 3 or under
their own names, written into `configs/default.yaml`, with the option `--allow-other-inputs`:
`python scripts/verify_inputs.py --allow-other-inputs` gives the size and SHA-256 checksum of each file and says
whether the code reads the same data as in the published run (for TRY, also the same table in an archive packed
anew), and `OTHER_INPUTS=1 bash run_revision5.sh` (in Git Bash on Windows,
`OTHER_INPUTS=1 PYTHON=.venv/Scripts/python.exe PYTHONUTF8=1 bash run_revision5.sh`) reruns everything with these
files and records them in the manifest of the exported package (`raw_inputs_used`). Results computed from other
data can differ from the published ones. Use a fresh copy of the repository for each run with other files,
because a rerun overwrites the published results; `docs/README_repro.md` says which checks then stop.

Two derived files that hold the species-level eHALOPH values of all matched species,
`results/tables/species_table.csv` and `results/tables/label_checks.xlsx`, are not included either, because
eHALOPH values have no open licence; `scripts/14_label_checks.py` writes them from the TRY archive and the
eHALOPH export, and `.gitignore` keeps them out of the repository. For the same reason, the fold-level
predictions and splits in `results/tables/` give row numbers but no species names, also after a rerun;
`scripts/06_experiments.py --private-species` writes the names to a separate local file,
`data/interim/<tag>/fold_species_names.json`, which `.gitignore` and the package export leave out. We have
asked the eHALOPH team for permission to publish the species-level files. Apart
from the classes of these unnamed rows, the public files give no eHALOPH value with its species; the values
removed by the plausibility filter are only counted (`docs/README_repro.md`, "Source data").

## Checking the files

`MANIFEST.json` lists the SHA-256 checksum of every file in this repository except `README.md`, `LICENSE`,
`CITATION.cff`, `.gitignore`, `.gitattributes` and `MANIFEST.json` itself. The repository's `.gitattributes`
turns off line-ending conversion, so a clone on any operating system gives the same bytes and the checksums
match.

## How to cite

Cite this repository as given in `CITATION.cff` (on GitHub: "Cite this repository"), with the DOI of its
Zenodo records, 10.5281/zenodo.25511592 (all versions; version 1.0.0: 10.5281/zenodo.25511593). Please also
cite the source data, that is, TRY as
described in `docs/README_repro.md`, "Source data", and eHALOPH as J. Santos, M. Al-Azzawi, J. Aronson and
T. J. Flowers (2016), Plant and Cell Physiology 57(1): e10, doi: 10.1093/pcp/pcv155, with
https://ehaloph.uc.pt.

## Licence

The code, that is, the Python package, scripts, tests, configuration and shell script (`src/`, `scripts/`,
`tests/`, `configs/`, `run_revision5.sh`, `run_r24.sh`, `pyproject.toml` and the two requirements files), is released
under the MIT License (`LICENSE`); the words "associated documentation files" in `LICENSE` do not extend it
to the documentation, results or supplement. The documentation, result tables, figures, logs and the
supplementary material are released under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The source data are not part of this repository
and keep their own terms (`docs/README_repro.md`, "Source data"). Values and classes derived from eHALOPH,
that is, the classes in the fold-level results and the three EC values given without a species to document
the plausibility filter (`docs/README_repro.md`, "Source data"), are not covered by these licences.
