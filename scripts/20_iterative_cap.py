"""Does the iteration limit of the iterative imputer matter? Post hoc check of the review of 22 December 2026.

One of the three imputers behind the scenarios of eqs. (2)-(3) is scikit-learn's IterativeImputer with max_iter = 10
(RULES.md, rule 14). Most of its fits reach this limit before the stopping criterion is met. This script repeats the
archived analyses with other limits and compares them with the limit 10 of the same run. The check was not
pre-specified, and no published result is computed from it.

Run:  python scripts/20_iterative_cap.py                 (limits 10 and 200, all stages; about 7 min with 7 processes)
      python scripts/20_iterative_cap.py --caps 10 50 200 --stages main full --jobs 4 --out local_cap.json
Needs the two source files (README.md, Source data) and, in results/tables, the archived files of 06_experiments.py,
11_full_fit.py and 13_ablation_fixed.py. Writes results/tables/iterative_cap.json, the input of Table S11, which holds
the complete check (all five stages, limits 10 and 200): a run with other limits or only some stages must write to
another file (--out) and stops otherwise. run_revision5.sh keeps the printed summary in
results/logs/rev5_iterative_cap.log.

Stages, with the folds, seeds, repeats and settings of the archived runs:
  main      main analysis (06_experiments.py), 15 outer folds, all budgets 1..m;
  full      selection on all species (11_full_fit.py), k = 1, 2, 3;
  variants  the seven sensitivity variants (06_experiments.py --variant), 15 outer folds each;
  sweep     tau_rho = 0.2, ..., 0.7 (06_experiments.py --tau-rho), 10 outer folds;
  ablation  q, r, pi or |rho| left out (13_ablation_fixed.py), 15 outer folds, k = 2 and 3.
The inner cross-validation uses median and KNN imputation only. It does not depend on the limit and is not rerun; the
budgets k* are the archived ones. The classifiers use median imputation only; they are refitted only for a changed
choice that falls on the common budget k* of its fold (balanced accuracy, below).

Contents of the JSON file, for every stage:
  * samples: over all distinct samples passed to an imputer, the fewest distinct observed values of a trait, and the
    samples in which a trait has a single distinct observed value and missing entries (iterative imputation can then
    return values that differ from the observed one in the last digits);
  * against_archive: the limit 10 of this run against the archived files. The check passes if no choice differs; the
    numerical differences between the computer of the archived run and the computer of this run are recorded only;
  * caps: for every limit, the distinct iterative fits (a fit shared by budgets, thresholds or ablations counts once),
    those that did not meet the stopping criterion (ConvergenceWarning) and those with n_iter_ equal to the limit (a
    fit can also meet the criterion in the last round); the choices that differ from the limit 10; the mean held-out
    regret and the other numbers that the paper reports for this stage. Balanced accuracy is recomputed only where a
    changed choice falls on the common budget k* of its fold, with the one-sided test against 1/3 of Table S10.
"""
import argparse
import importlib
import json
import os
import platform
import sys
import time
import warnings
from ast import literal_eval
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from unittest import mock

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per process; read when numpy is imported

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

REFERENCE = 10  # max_iter in halofs.preprocessing.make_imputer
STAGES = ["main", "full", "variants", "sweep", "ablation"]
PARTS = ["training", "test", "full_data"]
TAUS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
N_TEST = 20     # bootstrap resamples of the test part (--test-scenarios of 06_experiments.py and 13_ablation_fixed.py)
EPS = 1e-12


# ---------------------------------------------------------------- worker processes

def modules(root):
    """06_experiments.py and 13_ablation_fixed.py as modules. ROOT/scripts and ROOT/src are put at the front of
    sys.path here, because python -I leaves out the folder of the script."""
    for p in (str(root / "src"), str(root / "scripts")):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return importlib.import_module("06_experiments"), importlib.import_module("13_ablation_fixed")


def load(root, tag):
    """A data set of 06_experiments.py: configuration, (X, y, blocks), {(rep, fold): (tr, te, rep, fold, seed)}."""
    exp, _ = modules(root)
    cfg, v = exp.load_config("configs/default.yaml"), dict(exp.VARIANTS[tag])
    if "cap" in v:
        cfg["data"]["max_plausible_mM"] = v.pop("cap")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y, blocks = exp.to_arrays(exp.build_dataset(root, cfg, verbose=False, **v), cfg)
    splits = {}
    for rep in range(3):
        parts = exp.outer_splits(y, blocks, cfg["evaluation"]["outer_splits"], cfg["seed"] + rep)
        for fold, (tr, te) in enumerate(parts):
            splits[rep, fold] = (tr, te, rep, fold, cfg["seed"] + 100 * rep + fold)
    return cfg, (X, y, blocks), splits


def no_score(*args, **kwargs):
    """Stands in for the classifiers, which do not depend on the limit."""
    return {"BA": np.nan, "MacroF1": np.nan, "support": {}, "pred": []}


class Recorder:
    """Sets the iteration limit inside the package and counts the imputer fits.

    scenarios.coefficient_components holds the parts of eq. (2) that do not depend on k, pi, tau_rho or the ablation.
    The budgets, thresholds and ablations of a fold use the same seeds and therefore the same samples, so its results
    are kept: every distinct fit is made and counted once, and the median and KNN parts are shared by the limits.
    """

    def __init__(self):
        self.cap, self.part = REFERENCE, "training"
        self.fits, self.kept, self.samples, self.unrounded = [], {}, {}, {}

    def note(self, X):
        """Distinct observed values per trait in a sample that is passed to an imputer."""
        key = (self.part, X.shape, X.tobytes())
        if key not in self.samples:
            observed = ~np.isnan(X)
            n = [np.unique(X[observed[:, j], j]).size for j in range(X.shape[1])]
            single = any(v == 1 and not observed[:, j].all() for j, v in enumerate(n))
            self.samples[key] = (min(n), single)

    def imputer(self, base):
        """A subclass of a scikit-learn imputer that reports to this recorder; the iterative one gets the limit."""
        rec = self

        class Recorded(base):
            def fit_transform(self, X, y=None, **kwargs):
                rec.note(X)
                if not hasattr(self, "max_iter"):
                    return super().fit_transform(X, y, **kwargs)
                self.max_iter = rec.cap
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    out = super().fit_transform(X, y, **kwargs)
                unmet = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                rec.fits.append((rec.part, int(self.n_iter_), unmet))
                return out

        return Recorded

    def components(self, plain):
        def run(Xs, ys, imputer, n_bins, seed):
            cap = self.cap if imputer == "iterative" else None
            key = (self.part, imputer, cap, seed, n_bins, Xs.shape, Xs.tobytes(), ys.tobytes())
            if key not in self.kept:
                self.kept[key] = plain(Xs, ys, imputer, n_bins, seed)
            return self.kept[key]
        return run

    def on_test_part(self, plain):
        def run(*args, **kwargs):
            self.part = "test"
            try:
                return plain(*args, **kwargs)
            finally:
                self.part = "training"
        return run

    def with_unrounded_box(self, plain):
        """fit_selector that also notes, for k < m and on the unrounded bounds, whether the minimax subset is the set
        of the k groups with the largest upper score F_U({g}) (ties: group order), and whether L = 0 gives it too."""
        from halofs.optimization import solve_minimax_regret

        def run(X, y, blocks, k, cfg, seed=0):
            fs = plain(X, y, blocks, k, cfg, seed)
            U, w, best = fs.intervals.U, fs.extras["w"], tuple(fs.result.best_set)
            if k < len(fs.groups):
                top = np.argsort(-(w @ U), kind="stable")[:k]
                zero = solve_minimax_regret(np.zeros_like(U), U, w, k)
                self.unrounded[k] = {"upper_ranking": tuple(sorted(top.tolist())) == best,
                                     "L_zero": tuple(zero.best_set) == best}
            return fs
        return run

    @contextmanager
    def installed(self, exp, abl):
        """The replacements above in the package and in the two scripts; all are undone on exit."""
        from halofs import preprocessing, scenarios
        imputers = {c: self.imputer(getattr(preprocessing, c))
                    for c in ("SimpleImputer", "KNNImputer", "IterativeImputer")}
        with (mock.patch.multiple(preprocessing, **imputers),
              mock.patch.object(scenarios, "coefficient_components", self.components(scenarios.coefficient_components)),
              mock.patch.multiple(exp, fit_selector=self.with_unrounded_box(exp.fit_selector),
                                  heldout_scenarios=self.on_test_part(exp.heldout_scenarios), evaluate_subset=no_score),
              mock.patch.multiple(abl, heldout_scenarios=self.on_test_part(abl.heldout_scenarios),
                                  evaluate_subset=no_score)):
            yield


def fold_cases(exp, rec, data, cfg, split):
    """06_experiments.py on one outer fold: the details of every budget, as in exp_<tag>_details.jsonl."""
    X, y, blocks = data
    tr, te, rep, fold, seed = split
    rec.unrounded = {}
    det = exp.run_fold(X, y, blocks, tr, te, cfg, None, rep, fold, seed, False, N_TEST, [], cfg["data"]["traits"])[3]
    return {(rep, fold, d["k"]): {**d, "unrounded": rec.unrounded.get(d["k"])} for d in det}


def ablation_cases(abl, data, cfg, split):
    """13_ablation_fixed.py on one outer fold; the "methods" are the minimax rule with one factor left out."""
    X, y, blocks = data
    tr, te, rep, fold, seed = split
    traits, out = cfg["data"]["traits"], {}
    for r in abl.one(X, y, blocks, tr, te, cfg, rep, fold, seed, [2, 3], N_TEST):
        out.setdefault((rep, fold, r["k"]), {"methods": {}})["methods"][r["variant"]] = {
            "groups": r["groups"], "features": [traits[f] for f in r["features"]], "same_as_full": r["same_as_full"],
            "regret_box": r["regret_box_full"], "regret_test": r["regret_test_full"]}
    return out


def full_cases(rec, data, cfg):
    """11_full_fit.py: the interval criteria on all species."""
    from halofs.pipeline import fit_selector
    rec.part = "full_data"
    traits, out = cfg["data"]["traits"], {}
    for k in (1, 2, 3):
        fs = fit_selector(*data, k, cfg, cfg["seed"])
        sets = {"minimax": fs.result.best_set, "maximin": fs.extras["maximin_set"],
                "midpoint": fs.extras["midpoint_set"]}
        out[None, None, k] = {
            "methods": {m: {"groups": list(S), "features": [traits[f] for f in fs.features(m)]}
                        for m, S in sets.items()},
            "R_star": fs.result.best_regret, "two_eps": float(fs.extras["regret_bound_2eps"])}
    return out


def run_task(root, stage, cfgs, data, split, caps):
    """One outer fold (stage full: all species) with every limit; returns choices, regrets and counts, no data.

    Returns ({cap: {"cases": {data set: {(rep, fold, k): case}}, "fits": [(part, n_iter_, criterion not met)]}},
    [(part, fewest distinct observed values, single value and missing entries)])."""
    exp, abl = modules(root)
    rec, out = Recorder(), {}
    with warnings.catch_warnings(), rec.installed(exp, abl):
        warnings.simplefilter("ignore")
        for cap in caps:
            rec.cap, rec.fits, cases = cap, [], {}
            for tag, cfg in cfgs.items():
                if stage == "full":
                    cases[tag] = full_cases(rec, data, cfg)
                elif stage == "ablation":
                    cases[tag] = ablation_cases(abl, data, cfg, split)
                else:
                    cases[tag] = fold_cases(exp, rec, data, cfg, split)
            out[cap] = {"cases": cases, "fits": rec.fits}
    return out, [(key[0], *v) for key, v in rec.samples.items()]


# ---------------------------------------------------------------- summaries

def fits_of(results, cap):
    """Distinct iterative fits by part: all, criterion not met, n_iter_ equal to the limit."""
    out = {}
    for part in PARTS:
        f = [x for per_cap, _ in results for x in per_cap[cap]["fits"] if x[0] == part]
        if f:
            out[part] = {"distinct_fits": len(f), "criterion_not_met": sum(unmet for _, _, unmet in f),
                         "n_iter_equals_limit": sum(n == cap for _, n, _ in f)}
    if not out:
        raise RuntimeError("no iterative fit was recorded: make_imputer no longer uses preprocessing.IterativeImputer")
    return out


def samples_of(results):
    out = {}
    for part in PARTS:
        s = [(least, single) for _, samples in results for p, least, single in samples if p == part]
        if s:
            out[part] = {"distinct_samples": len(s), "fewest_distinct_observed_values": min(v for v, _ in s),
                         "single_observed_value_and_missing_entries": sum(v for _, v in s)}
    return out


def archived(stage, tag, tables, traits):
    """The archived cases of a data set in the form of run_task."""
    if stage == "full":
        J = json.loads((tables / "full_fit.json").read_text(encoding="utf-8"))
        names = {"minimax": "S_star", "maximin": "S_maximin", "midpoint": "S_midpoint"}
        return {(None, None, int(k)): {"methods": {m: {"features": v[s]} for m, s in names.items()},
                                       "R_star": v["R_star"], "two_eps": v["two_eps"]} for k, v in J.items()}
    if stage == "ablation":
        out = {}
        for r in pd.read_csv(tables / "ablation_fixed.csv").itertuples():
            out.setdefault((r.rep, r.fold, r.k), {"methods": {}})["methods"][r.variant] = {
                "features": [traits[f] for f in literal_eval(r.features)], "regret_box": r.regret_box_full,
                "regret_test": r.regret_test_full}
        return out
    lines = (tables / f"exp_{tag}_details.jsonl").read_text(encoding="utf-8").splitlines()
    return {(d["rep"], d["fold"], d["k"]): d for d in map(json.loads, lines)}


def numbers(stage, d):
    """The numbers of a case that are compared with the archive (bounds: six decimals; full_fit.json: five)."""
    if stage == "full":
        return {"R_star": round(d["R_star"], 5), "two_eps": round(d["two_eps"], 5)}
    x = [d["methods"][m] for m in sorted(d["methods"])]
    if stage == "ablation":
        return {"box_regret": [v["regret_box"] for v in x], "heldout_regret": [v["regret_test"] for v in x]}
    return {"bounds": [d["L"], d["U"]], "R_star": d["R_star"], "heldout_regret": [v["regret_test"] for v in x]}


def against_archive(stage, new, old):
    if new.keys() != old.keys() or any(d.get(a) != old[q].get(a) for q, d in new.items() for a in ("groups", "reps")):
        raise ValueError(f"{stage}: folds, groups or representatives differ from the archived run"
                         " (other source files?)")
    gap = {}
    for q, d in new.items():
        now, then = numbers(stage, d), numbers(stage, old[q])
        for name in now:
            gap[name] = max(gap.get(name, 0.0), float(np.abs(np.subtract(now[name], then[name])).max()))
    different = sum(x["features"] != old[q]["methods"][m]["features"]
                    for q, d in new.items() for m, x in d["methods"].items())
    return {"cases": len(new), "different_choices": different,
            "largest_absolute_difference": {name: float(f"{v:.3g}") for name, v in gap.items()}}


def changes(tag, ref, new):
    """The choices that differ from the limit 10."""
    out = []
    for q in sorted(new):
        for m, x in new[q]["methods"].items():
            old = ref[q]["methods"][m]
            if x["features"] != old["features"]:
                out.append({"data_set": tag, "rep": q[0], "fold": q[1], "k": q[2], "method": m,
                            "groups_reference": old["groups"], "groups": x["groups"],
                            "traits_reference": " + ".join(old["features"]), "traits": " + ".join(x["features"])})
    return out


def by_k(D):
    """{k: the cases with this budget, in the order of the folds}."""
    return {k: [D[q] for q in sorted(D) if q[2] == k] for k in sorted({q[2] for q in D})}


def mean_regret(D):
    """{k: {method: mean held-out regret over the folds}}."""
    return {k: {m: float(np.mean([d["methods"][m]["regret_test"] for d in rows])) for m in rows[0]["methods"]}
            for k, rows in by_k(D).items()}


def excess(means):
    """Mean held-out regret of minimax above the smallest mean of the five methods; at most EPS: smallest or tied."""
    return means["minimax"] - min(means.values())


def heldout_box(D, matrices):
    """Held-out matrices against the training box, by k; matrices -- their number per fold."""
    out = {}
    for k, rows in by_k(D).items():
        cov = [d["heldout_coverage"] for d in rows]
        out[k] = {"folds": len(rows), "heldout_matrices": matrices * len(rows),
                  "matrices_inside_box": round(sum(matrices * c["frac_inside"] for c in cov)),
                  "mean_entrywise_coverage": round(float(np.mean([1 - c["frac_below"] - c["frac_above"]
                                                                  for c in cov])), 4),
                  "folds_heldout_regret_above_R_star": sum(
                      d["methods"]["minimax"]["regret_test_max"] > d["R_star"] + EPS for d in rows)}
    return out


def unrounded_counts(D):
    x = [d["unrounded"] for d in D.values() if d["k"] < d["m"]]
    return {"cases_k_below_m": len(x), "minimax_equals_upper_ranking": sum(v["upper_ranking"] for v in x),
            "minimax_equals_minimax_with_L_zero": sum(v["L_zero"] for v in x)}


def main_and_variants(D):
    """Section 5.5 and the ranking counts over the main data set and the seven variants."""
    means = [mean_regret(d) for d in D.values()]
    counts = [unrounded_counts(d) for d in D.values()]
    return {"data_sets": len(D),
            "minimax_smallest_mean_heldout_regret": {k: sum(excess(m[k]) <= EPS for m in means) for k in (2, 3)},
            "largest_excess_over_the_best_rule_e3": {k: round(1e3 * max(excess(m[k]) for m in means), 4)
                                                     for k in (2, 3)},
            "unrounded_bounds": {name: sum(c[name] for c in counts) for name in counts[0]}}


def balanced_accuracy(exp, tables, tag, data_set, cases):
    """Table S10 for the changed choices that fall on the common budget k* of their fold; BA_reference is archived."""
    cfg, (X, y, blocks), splits = data_set
    traits, clfs = cfg["data"]["traits"], cfg["evaluation"]["classifiers"]
    ks = pd.read_csv(tables / f"exp_{tag}_kstar.csv").set_index(["rep", "fold"])
    ba = pd.read_csv(tables / f"exp_{tag}_folds.csv").set_index(["method", "clf", "rep", "fold", "k"]).BA
    cases = [c for c in cases if c["k"] == ks.k_star[c["rep"], c["fold"]]]
    out = []
    for method in dict.fromkeys(c["method"] for c in cases):
        for clf in clfs:
            old = pd.Series({q: ba[(method, clf, *q, int(ks.k_star[q]))] for q in ks.index})
            new, folds = old.copy(), []
            for c in (c for c in cases if c["method"] == method):
                q = c["rep"], c["fold"]
                tr, te, *_, seed = splits[q]
                feats = [traits.index(t) for t in c["traits"].split(" + ")]
                new[q] = exp.evaluate_subset(X[tr], y[tr], X[te], y[te], feats, clf, seed, **exp.clf_opts(cfg))["BA"]
                folds.append({"rep": q[0], "fold": q[1], "k": c["k"], "BA_reference": old[q], "BA": new[q]})
            p = [chance_test(s, ks) for s in (old, new)]
            out.append({"data_set": tag, "method": method, "classifier": clf, "folds": folds,
                        "mean_BA_reference": round(old.mean(), 4), "mean_BA": round(new.mean(), 4),
                        "p_reference": round(p[0], 4), "p": round(p[1], 4)})
    return out


def chance_test(ba, ks):
    """One-sided corrected t-test of the balanced accuracy against chance, 1/3 (07_paper_tables.py, sheet 6)."""
    from halofs.evaluation.stats import corrected_ttest
    return corrected_ttest(ba.values, ks.n_train.mean(), ks.n_test.mean(), 1 / 3, "greater")[1]


def report(stage, results, caps, tables, traits):
    """The JSON object of a stage and its cases {cap: {data set: {(rep, fold, k): case}}}."""
    D = {cap: {} for cap in caps}
    for per_cap, _ in results:
        for cap in caps:
            for tag, cases in per_cap[cap]["cases"].items():
                D[cap].setdefault(tag, {}).update(cases)
    ref = D[REFERENCE]
    out = {"samples": samples_of(results),
           "against_archive": {tag: against_archive(stage, d, archived(stage, tag, tables, traits))
                               for tag, d in ref.items()},
           "caps": {}}
    for cap in caps:
        r = out["caps"][cap] = {"iterative_fits": fits_of(results, cap)}
        if stage == "variants":
            r["iterative_fits_by_data_set"] = {
                tag: fits_of([x for x in results if tag in x[0][cap]["cases"]], cap) for tag in ref}
        if cap != REFERENCE:
            cases = [c for tag in ref for c in changes(tag, ref[tag], D[cap][tag])]
            methods = next(iter(next(iter(ref.values())).values()))["methods"]
            r["changed_choices"] = {m: sum(c["method"] == m for c in cases) for m in methods}
            r["changed_cases"] = cases
        if stage == "full":
            r["subsets"] = {k: {**{m: " + ".join(x["features"]) for m, x in d["methods"].items()},
                                "R_star": round(d["R_star"], 6), "two_eps": round(d["two_eps"], 6)}
                            for (_, _, k), d in D[cap]["main"].items()}
            continue
        r["mean_heldout_regret_e3"] = {tag: {k: {m: round(1e3 * v, 4) for m, v in x.items()}
                                             for k, x in mean_regret(d).items()} for tag, d in D[cap].items()}
        if stage == "ablation":
            r["same_as_full"] = {k: {m: sum(d["methods"][m]["same_as_full"] for d in rows)
                                     for m in rows[0]["methods"]} for k, rows in by_k(D[cap]["main"]).items()}
        if stage == "sweep":
            small = {tag: {k: excess(x) <= EPS for k, x in mean_regret(d).items() if k in (2, 3)}
                     for tag, d in D[cap].items()}
            r["minimax_smallest_or_tied"] = {**small, "every_threshold": all(v for x in small.values()
                                                                              for v in x.values())}
        if stage in ("main", "variants"):
            r["unrounded_bounds"] = {tag: unrounded_counts(d) for tag, d in D[cap].items()}
    return out, D


# ---------------------------------------------------------------- output

def show(stage, s):
    """Printed summary of a stage."""
    a = s["against_archive"].values()
    print(f"\n[{stage}] {len(a)} data set{'s' if len(a) > 1 else ''}, {sum(v['cases'] for v in a)} fold-budget cases")
    for part, v in s["samples"].items():
        print(f"  {part} samples passed to an imputer: {v['distinct_samples']}, fewest distinct observed values of a"
              f" trait {v['fewest_distinct_observed_values']}, with a single observed value and missing entries"
              f" {v['single_observed_value_and_missing_entries']}")
    gap = {n: max(v["largest_absolute_difference"][n] for v in a) for v in a for n in v["largest_absolute_difference"]}
    print(f"  limit {REFERENCE} against the archived files: {sum(v['different_choices'] for v in a)} different choices;"
          " largest differences " + ", ".join(f"{n} {x:.2g}" for n, x in gap.items()))
    for cap, r in s["caps"].items():
        print(f"  limit {cap}: " + "; ".join(
            f"{part} fits {f['distinct_fits']}, criterion not met {f['criterion_not_met']}, n_iter_ at the limit"
            f" {f['n_iter_equals_limit']}" for part, f in r["iterative_fits"].items()))
        for k, v in r.get("subsets", {}).items():
            print(f"    k = {k}: " + "; ".join(f"{n} {x}" for n, x in v.items()))
        if stage in ("main", "ablation"):
            for k, v in r["mean_heldout_regret_e3"]["main"].items():
                print(f"    k = {k}: mean held-out regret x1e-3 " + ", ".join(f"{m} {x:.4f}" for m, x in v.items()))
        for k, v in r.get("heldout_box", {}).items():
            print(f"    k = {k}: held-out matrices inside the box {v['matrices_inside_box']}/{v['heldout_matrices']},"
                  f" entries inside {v['mean_entrywise_coverage']:.4f}, folds with held-out regret above R*"
                  f" {v['folds_heldout_regret_above_R_star']}/{v['folds']}")
        if stage == "main":
            u = r["unrounded_bounds"]["main"]
            print(f"    unrounded bounds, k < m: minimax = upper ranking {u['minimax_equals_upper_ranking']}, = minimax"
                  f" with L = 0 {u['minimax_equals_minimax_with_L_zero']} of {u['cases_k_below_m']}")
        if r.get("main_and_variants"):
            v = r["main_and_variants"]
            u = v["unrounded_bounds"]
            for k in (2, 3):
                print(f"    k = {k}: minimax has the smallest mean held-out regret in"
                      f" {v['minimax_smallest_mean_heldout_regret'][k]} of {v['data_sets']} data sets, largest excess"
                      f" {v['largest_excess_over_the_best_rule_e3'][k]:.4f} x1e-3")
            print("    unrounded bounds, k < m, with main: minimax = upper ranking"
                  f" {u['minimax_equals_upper_ranking']}, = minimax with L = 0"
                  f" {u['minimax_equals_minimax_with_L_zero']} of {u['cases_k_below_m']}")
        if stage == "sweep":
            print("    minimax smallest or tied at k = 2 and 3 for every threshold:",
                  "yes" if r["minimax_smallest_or_tied"]["every_threshold"] else "no")
        if cap != REFERENCE:
            print(f"    changed choices against the limit {REFERENCE}: "
                  + (", ".join(f"{m} {n}" for m, n in r["changed_choices"].items() if n) or "none"))
            for c in r["changed_cases"]:
                where = "all species" if c["rep"] is None else f"{c['data_set']} rep {c['rep']} fold {c['fold']}"
                print(f"      {where}, k = {c['k']}, {c['method']}: {c['traits_reference']} -> {c['traits']}")
            for b in r.get("balanced_accuracy", []):
                print(f"      BA at k*, {b['data_set']}, {b['method']}, {b['classifier']}:"
                      f" mean {b['mean_BA_reference']:.4f} -> {b['mean_BA']:.4f},"
                      f" one-sided p {b['p_reference']:.4f} -> {b['p']:.4f}")


def clean(x):
    """Standard JSON: string keys, Python numbers, null for a missing value."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--caps", type=int, nargs="+", default=[10, 200],
                    help=f"iteration limits; {REFERENCE}, the published one, is always included")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--jobs", type=int, default=7, help="number of processes")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="project root")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/tables/iterative_cap.json of the project (Table S11), which only the complete "
                         "check (all stages, limits 10 and 200) may write")
    args = ap.parse_args()
    root, caps, stages = args.root.resolve(), sorted({REFERENCE, *args.caps}), [s for s in STAGES if s in args.stages]
    if caps[0] < 1:
        ap.error("--caps must be positive")
    if not (root / "src/halofs").is_dir():
        ap.error("--root is not the project root (no src/halofs in it)")
    t0, tables = time.time(), root / "results/tables"
    path = (args.out or tables / "iterative_cap.json").resolve()
    if (caps != [REFERENCE, 200] or stages != STAGES) and path == (tables / "iterative_cap.json").resolve():
        ap.error("results/tables/iterative_cap.json is the input of Table S11 and holds the complete check (all "
                 "stages, limits 10 and 200); write a run with other limits or stages to another file with --out")
    exp, _ = modules(root)

    # data sets, then one task per stage and outer fold, the longest tasks first
    tags = list(exp.VARIANTS) if "variants" in stages else ["main"]
    sets = dict(zip(tags, Parallel(n_jobs=args.jobs)(delayed(load)(root, tag) for tag in tags)))
    cfg, data, splits = sets["main"]
    sweep = {}
    for tau in TAUS:
        sweep[f"tau{tau}"] = deepcopy(cfg)
        sweep[f"tau{tau}"]["selection"]["tau_rho"] = tau
    todo = {"sweep": [(sweep, data, s) for (rep, _), s in splits.items() if rep < 2],
            "full": [({"main": cfg}, data, None)],
            "ablation": [({"main": cfg}, data, s) for s in splits.values()],
            "main": [({"main": cfg}, data, s) for s in splits.values()],
            "variants": [({tag: c}, d, s) for tag, (c, d, sp) in sets.items() if tag != "main" for s in sp.values()]}
    tasks = [(stage, *t) for stage in todo if stage in stages for t in todo[stage]]
    done = Parallel(n_jobs=args.jobs)(delayed(run_task)(root, *t, caps) for t in tasks)

    out, D = {}, {}
    for stage in stages:
        results = [r for t, r in zip(tasks, done) if t[0] == stage]
        out[stage], D[stage] = report(stage, results, caps, tables, cfg["data"]["traits"])
    for cap in caps:
        if "main" in stages:
            matrices = N_TEST * len(cfg["scenarios"]["imputers"])
            out["main"]["caps"][cap]["heldout_box"] = heldout_box(D["main"][cap]["main"], matrices)
        if "main" in stages and "variants" in stages:
            both = {**D["main"][cap], **D["variants"][cap]}
            out["variants"]["caps"][cap]["main_and_variants"] = main_and_variants(both)
        for stage in [s for s in ("main", "variants") if s in stages and cap != REFERENCE]:
            r = out[stage]["caps"][cap]
            r["balanced_accuracy"] = [b for tag in D[stage][cap] for b in balanced_accuracy(
                exp, tables, tag, sets[tag], [c for c in r["changed_cases"] if c["data_set"] == tag])]

    res = {"description": "Post hoc check of the iteration limit (max_iter) of the iterative imputer: the archived"
                          " analyses with other limits, compared with the published limit 10"
                          " (scripts/20_iterative_cap.py).",
           "pre_specified": False, "caps": caps, "reference_cap": REFERENCE,
           "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                           "scikit-learn": sklearn.__version__, "system": platform.system()},
           "runtime_s": round(time.time() - t0), "stages": out}
    path.write_text(json.dumps(clean(res), indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

    print(f"Iteration limit of the iterative imputer: {', '.join(map(str, caps))} (published: {REFERENCE})."
          " Post hoc check, not pre-specified.")
    for stage in stages:
        show(stage, out[stage])
    failed = [s for s in stages if any(v["different_choices"] for v in out[s]["against_archive"].values())]
    print(f"\nThe limit {REFERENCE} gives the archived choices:", "no, see " + ", ".join(failed) if failed else "yes")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
