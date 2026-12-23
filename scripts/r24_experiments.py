"""Reruns behind Supplementary Tables S12-S14: 06_experiments.py with the options of r24_common.py (version 1.1.0,
peer review of December 2026; docs/RULES.md, rules 35-38).

The outer folds, seeds, repeats (3) and settings are those of the published runs: outer split 42 + rep; fold seed
s = 42 + 100*rep + fold; inner split and pi bootstrap s; scenarios s + 1 (with --scenario-size test the genus subsample
and the bootstrap of a resample are drawn from the same stream); held-out matrices s + 7; random subsets
default_rng(s) in the outer and default_rng(s + 12345) in the inner folds.

Run (run_r24.sh; each line writes results/r24/<tag>_*, over the files of an earlier run only with --overwrite):
  python scripts/r24_experiments.py --upper-ranking --keep-training --variant main mM_only ...      with the eight data
      sets of Table S10: main mM_only ssd_combined cap2000 thr_lo thr_hi no_pct no_syn (tags ranking_<variant>)
  python scripts/r24_experiments.py --upper-ranking --try-rows median --tag try_median
  python scripts/r24_experiments.py --upper-ranking --try-rows median-names --tag try_median_names
  python scripts/r24_experiments.py --upper-ranking --keep-training --relevance miller-madow --tag miller_madow
  python scripts/r24_experiments.py --upper-ranking --keep-training --scenario-size test --tag size_matched
Needs the two source files (README.md, Source data) and the archived results/tables/exp_<variant>_* files.

Files of a run (UB-rank is the method "upper"):
  <tag>_folds.csv      one row per outer fold, k, selector and classifier, as exp_<tag>_folds.csv;
  <tag>_kstar.csv      budgets chosen by the inner CV and BA_inner, as exp_<tag>_kstar.csv;
  <tag>_details.jsonl  one line per outer fold and k, as exp_<tag>_details.jsonl: groups, representatives, pi, bounds L
                       and U (six decimals), choices, regrets and the held-out entry coverage;
  <tag>_matrices.npz   for every outer fold and k ("r<rep>f<fold>k<k>_*"): L and U unrounded, the 60 held-out matrices
                       and, with --keep-training, the 270 training scenario matrices. No data and no species. Read by
                       r24_tables.py and r24_calibration.py; not archived (27 MB with those of the calibration);
  <tag>_meta.json      settings, versions, run time, stability and, for a run with the published settings, the comparison
                       with the archived files of 06_experiments.py.
"""
import r24_common as r24   # first: it sets one thread per process before numpy is loaded

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

exp, OUT = r24.exp, r24.OUT
TABLES = r24.ROOT / "results/tables"
FOLD = ["rep", "fold"]


def stability_of(sel, X, cfg):
    """stability_report of 06_experiments.py with the reference groups and similarities of the full data."""
    kept, _, _, groups = exp.fit_groups(X, cfg)
    C = exp.similarity_matrix(exp.pairwise_spearman_abs(X, cfg["selection"].get("min_pairs", 20)),
                              cfg["selection"]["tau_rho"])
    ref = [[int(kept[j]) for j in G] for G in groups]
    return exp.stability_report(sel, X.shape[1], [int(j) for j in kept], C, ref)[0], ref


def largest(a, b):
    """Largest absolute difference of two numeric columns that are missing in the same places."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise ValueError("missing values in different places")
    d = np.abs(a - b)
    return float(np.nanmax(d)) if np.isfinite(d).any() else 0.0


def against_archive(tag, folds, kstar, det, pred):
    """The five published selectors, random subsets and all six traits against the archived files of this data set."""
    key = [*FOLD, "k", "method", "clf"]
    old = pd.read_csv(TABLES / f"exp_{tag}_folds.csv").set_index(key).sort_index()
    new = folds[folds.method != "upper"].set_index(key).sort_index()
    if not new.index.equals(old.index):
        raise ValueError(f"{tag}: folds, budgets, methods or classifiers differ from the archived run")
    ks_old = pd.read_csv(TABLES / f"exp_{tag}_kstar.csv").set_index(FOLD)
    ks_new = kstar.set_index(FOLD)[[c for c in ks_old if c != "test_support"]]
    lines = (TABLES / f"exp_{tag}_details.jsonl").read_text(encoding="utf-8").splitlines()
    dold = {(d["rep"], d["fold"], d["k"]): d for d in map(json.loads, lines)}
    dnew = {(d["rep"], d["fold"], d["k"]): d for d in det}
    if dold.keys() != dnew.keys():
        raise ValueError(f"{tag}: other fold-budget cases than in the archived run")
    pkey = [*FOLD, "k", "method", "clf", "row"]
    pold = pd.read_csv(TABLES / f"exp_{tag}_predictions.csv").set_index(pkey).sort_index()
    pnew = pred[pred.method != "upper"].set_index(pkey).sort_index()
    if not pnew.index.equals(pold.index) or not (pnew.y_true == pold.y_true).all():
        raise ValueError(f"{tag}: other species or labels in the test parts than in the archived run")
    cases = [(q, m) for q in dold for m in dold[q]["methods"]]
    return {
        "rows": len(old), "fold_budget_cases": len(dold), "choices": len(cases),
        "different_choices": sum(dnew[q]["methods"][m]["features"] != dold[q]["methods"][m]["features"] for q, m in cases),
        "different_groups_representatives_or_pi": sum(dnew[q][a] != dold[q][a] for q in dold for a in ("groups", "reps", "pi")),
        "different_budgets_k_star": int(sum((ks_new[c] != ks_old[c]).sum() for c in ks_new if c.startswith("k_star"))),
        "different_predictions": int((pnew.y_pred != pold.y_pred).sum()), "predictions": len(pold),
        "largest_absolute_difference": {
            **{c: largest(new[c], old[c]) for c in ("BA", "MacroF1", "regret", "regret_test", "regret_test_max",
                                                    "cov_inside", "cov_below", "cov_above")},
            "BA_inner": max(largest(ks_new[c], ks_old[c]) for c in ks_new if c.startswith("BA_inner")),
            "bounds": max(largest(np.ravel(dnew[q][b]), np.ravel(dold[q][b])) for q in dold for b in "LU"),
            "R_star": max(abs(dnew[q]["R_star"] - dold[q]["R_star"]) for q in dold)}}


def write_run(tag, variant, results, X, cfg, opts, args, inner, minutes):
    parts = [[row for out, _ in results for row in out[i]] for i in (0, 1, 3, 4)]
    folds, sel, det, pred = pd.DataFrame(parts[0]), pd.DataFrame(parts[1]), parts[2], pd.DataFrame(parts[3])
    kstar = pd.DataFrame([out[2] for out, _ in results])
    stab, ref = stability_of(sel, X, cfg)
    traits = cfg["data"]["traits"]
    meta = {"tag": tag, "variant": variant, "options": {**opts, "try_rows": args.try_rows}, "repeats": 3,
            "seeds": "outer split 42 + rep; fold seed s = 42 + 100 rep + fold; pi s, scenarios s + 1, held-out s + 7",
            "inner_classifiers": inner, "n_species": len(X), "n_train_mean": float(kstar.n_train.mean()),
            "n_test_mean": float(kstar.n_test.mean()),
            "groups_all_species": [[traits[j] for j in G] for G in ref], "stability": stab, "minutes": round(minutes, 1),
            "versions": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__}}
    published = opts["relevance"] == "plugin" and opts["scenario_size"] == "train" and args.try_rows == "first"
    if published:
        meta["against_archive"] = against_archive(variant, folds, kstar, det, pred)
    folds.to_csv(OUT / f"{tag}_folds.csv", index=False, lineterminator="\n")
    kstar.to_csv(OUT / f"{tag}_kstar.csv", index=False, lineterminator="\n")
    with open(OUT / f"{tag}_details.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(d, default=float) + "\n" for d in det)
    arrays = {f"r{out[2]['rep']}f{out[2]['fold']}k{k}_{name}": v for out, rec in results for k, x in rec.items()
              for name, v in x.items() if name != "train" or args.keep_training}
    np.savez_compressed(OUT / f"{tag}_matrices.npz", **arrays)
    (OUT / f"{tag}_meta.json").write_text(json.dumps(meta, indent=1, default=float, allow_nan=False) + "\n",
                                          encoding="utf-8", newline="\n")
    print(f"[{tag}] {len(X)} species, {len(det)} fold-budget cases, {minutes:.1f} min")
    if published:
        print("   against the archive:", json.dumps(meta["against_archive"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", nargs="+", default=["main"], choices=list(exp.VARIANTS))
    ap.add_argument("--upper-ranking", action="store_true", help="add the upper-bound ranking as a selector")
    ap.add_argument("--relevance", default="plugin", choices=["plugin", "miller-madow"])
    ap.add_argument("--scenario-size", default="train", choices=["train", "test"])
    ap.add_argument("--try-rows", default="first", choices=list(r24.MERGE))
    ap.add_argument("--inner", nargs="*", default=None, choices=["logreg", "rf"],
                    help="classifiers of the inner CV (default: those of the published run; none: no inner CV)")
    ap.add_argument("--tag", default=None, help="name of the result files (default: ranking_<variant>)")
    ap.add_argument("--keep-training", action="store_true", help="also keep the 270 training scenario matrices")
    ap.add_argument("--overwrite", action="store_true", help="replace the files of an earlier run with the same name")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.tag and len(args.variant) > 1:
        ap.error("--tag names one run; give one --variant with it")
    tags = {v: args.tag or f"ranking_{v}" for v in args.variant}
    if not args.overwrite and (taken := [t for t in tags.values() if (OUT / f"{t}_meta.json").exists()]):
        ap.error(f"results/r24 already holds the run {', '.join(taken)}: choose another --tag, or --overwrite")
    opts = {"upper": args.upper_ranking, "relevance": args.relevance, "scenario_size": args.scenario_size}
    t0 = time.time()
    loaded = dict(zip(args.variant, Parallel(n_jobs=min(args.jobs, len(args.variant)))(
        delayed(r24.load)(v, args.try_rows) for v in args.variant)))
    inner = {v: args.inner if args.inner is not None else
             json.loads((TABLES / f"exp_{v}_meta.json").read_text(encoding="utf-8"))["inner_classifiers"]
             for v in args.variant}
    tasks = [(v, split) for v in args.variant for split in loaded[v][2]]
    done = Parallel(n_jobs=args.jobs)(delayed(r24.run_fold)(loaded[v][1], loaded[v][0], split, inner[v], opts)
                                      for v, split in tasks)
    minutes = (time.time() - t0) / 60
    OUT.mkdir(parents=True, exist_ok=True)
    for v in args.variant:
        cfg, (X, _, _), _ = loaded[v]
        write_run(tags[v], v, [r for (u, _), r in zip(tasks, done) if u == v], X, cfg, opts, args, inner[v], minutes)


if __name__ == "__main__":
    main()
