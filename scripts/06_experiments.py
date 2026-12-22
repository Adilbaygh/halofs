"""Full experiment for the results section of the manuscript (protocol in Section 4).

* Outer CV: StratifiedGroupKFold by genus, repeated R times (seed + rep).
* In each outer fold, k is selected by inner CV with the k* rule of Section 4 (disabled by --no-inner):
    - common budget k*: chosen with minimax + the logistic model and applied to all methods;
    - own k* of each method: in the same inner folds, a separate BA_inner(k) and k* rule for every method
      (and every classifier, including the random forest when --inner-rf is given).
  Candidate k: 1..m_tr, m_tr -- the number of groups in the outer training part (k* > m_tr cannot occur);
  if the inner training part has fewer than k groups, all of them are taken (k_eff = min(k, m_in)).
* Methods are compared at the same k (1..m_tr):
    minimax, maximin, midpoint      -- k distinct GROUPS (the representative trait of each group);
    mrmr_g (group-constrained mRMR) -- exactly k distinct groups among the same representatives;
    mrmr (plain)                    -- k TRAITS among the candidate traits that pass q_min;
                                       if two traits share a group, the number of distinct groups is below k
                                       (column n_groups); its regret is computed against k-group competitors:
                                       R(S) = max_{T in F_k} max_{A in U} [F_A(T) - F_A(S)];
    random (mean of 20 subsets)     -- k traits among the candidate traits;
    all                             -- all p traits.
* Decision loss of each method's subset:
    regret      -- R(S) on the training box (favours minimax, because the selection is made on this box);
    regret_test -- mean, over independent scenarios built from the species of the TEST part, of
                   reg_b(S) = max_T F(T) - F(S) (evaluation/heldout.py); regret_test_max -- the maximum.
  The coverage of the test scenarios by the training box (box_coverage) is also stored.
* Stability over the selections on the outer training parts (meta.json):
    Nogueira (trait level: d = 6 traits and d = 5 candidate traits), the Sechidis (2020) correlation-aware
    index (C: |rho| >= tau_rho on the full data), group-level Nogueira (each selected trait is mapped to
    its reference group on the full data). An undefined index is stored as null (RULES.md, rule 23).
* Variants: main | mM_only | ssd_combined | cap2000 | thr_lo | thr_hi | no_pct | no_syn.
* For the reproducibility package: exp_{tag}_details.jsonl (per fold and k: groups, representatives,
  pi, L, U, selections, regret, certificate, ties, box coverage), exp_{tag}_predictions.csv,
  exp_{tag}_splits.json (outer and inner folds, seeds). These files use row indices only.
  --private-species saves a separate local row-to-name map under data/interim/{tag}/.

Seeds: outer split seed+rep; fold seed s = seed + 100*rep + fold; inner split s;
pi bootstrap s; scenarios s+1; test scenarios s+7; outer random subsets default_rng(s);
inner random subsets default_rng(s + 12345).

Run:
  python scripts/06_experiments.py --variant main --repeats 3 --inner-rf
  python scripts/06_experiments.py --variant main --tau-rho 0.3 --no-inner --repeats 2 --tag tau0.3
"""
import argparse
import copy
import json
import re
import time

import numpy as np
import pandas as pd
from _common import ROOT, load_config
from joblib import Parallel, delayed

from halofs.baselines import mrmr, mrmr_groups, random_subset
from halofs.data.build import build_dataset, to_arrays
from halofs.evaluation.cv import evaluate_subset, outer_splits
from halofs.evaluation.heldout import box_coverage, heldout_regret, heldout_scenarios
from halofs.evaluation.metrics import select_k
from halofs.evaluation.stability_index import (group_indicators, indicators, nogueira_stability,
                                               sechidis_stability, similarity_matrix)
from halofs.grouping import pairwise_spearman_abs
from halofs.optimization.minimax import regret_of
from halofs.pipeline import fit_groups, fit_selector

ALL_UNITS = ["mM", "dS/m", "PSU", "g/kg", "mg/L", "%"]
VARIANTS = {"main": {}, "mM_only": {"units": ["mM"]}, "ssd_combined": {"ssd": "combined"},
            "cap2000": {"cap": 2000},
            "thr_lo": {"thresholds": [180, 450]}, "thr_hi": {"thresholds": [220, 550]},
            "no_pct": {"units": [u for u in ALL_UNITS if u != "%"]},
            "no_syn": {"exclude_synonym": True}}
METHODS = ["minimax", "maximin", "midpoint", "mrmr", "mrmr_g"]
GROUP_METHODS = ["minimax", "maximin", "midpoint", "mrmr_g"]   # exactly k distinct groups
TIE_TOL = 1e-9


def light(cfg):
    """Lighter configuration for inner CV (used only to select k)."""
    c = copy.deepcopy(cfg)
    c["selection"]["B_baseline"] = 50
    c["scenarios"]["n_resamples"] = 10
    c["scenarios"]["imputers"] = ["median", "knn"]
    return c


def clf_opts(cfg):
    """Classifier input: the same log-transform rule as in the selector."""
    c = cfg["selection"]
    return dict(log=c.get("log_transform", True), skew_threshold=c.get("skew_threshold", 1.0))


def interval_subsets(fs, X, y, k, nb):
    """Selections of the interval methods and of mRMR-G (ORIGINAL column indices)."""
    rep_cols = [int(fs.kept[r]) for r in fs.reps]
    return {"minimax": fs.features("minimax"), "maximin": fs.features("maximin"),
            "midpoint": fs.features("midpoint"), "mrmr_g": mrmr_groups(X, y, rep_cols, k, nb)}


def inner_k(X, y, blocks, cfg, ks, seed, clfs):
    """Inner-CV choice of k*: BA_inner(k) and k* for every (method, classifier) pair.

    ks -- the candidates (at most m_tr of the outer training part). If the inner training part
    has m_in < k groups, the group methods take all m_in groups; the trait methods
    (mrmr, random) take min(k, number of candidate traits) traits. Hence the BA_inner value
    of every k is a mean over all inner folds.
    Returns: (k_star, ba, inner_splits), k_star[(method, clf)], ba[(method, clf)][k].
    """
    lc = light(cfg)
    nb = cfg["selection"]["n_bins"]
    rng = np.random.default_rng(seed + 12345)
    acc = {}
    splits = outer_splits(y, blocks, cfg["evaluation"]["inner_splits"], seed)
    for itr, ite in splits:
        cand_in, _, _, groups_in = fit_groups(X[itr], lc)
        m_in = len(groups_in)
        cache = {}
        for k in ks:
            ke = min(k, m_in)
            if ke < 1:
                continue
            if ke not in cache:
                fs = fit_selector(X[itr], y[itr], blocks[itr], ke, lc, seed)
                subs = interval_subsets(fs, X[itr], y[itr], ke, nb)
                cache[ke] = {(mth, clf): evaluate_subset(X[itr], y[itr], X[ite], y[ite], f, clf, seed,
                                                         **clf_opts(cfg))["BA"]
                             for mth, f in subs.items() for clf in clfs}
            vals = dict(cache[ke])
            kt = min(k, len(cand_in))
            f_mrmr = [int(cand_in[j]) for j in mrmr(X[itr][:, cand_in], y[itr], kt, nb)]
            rand = [[int(cand_in[j]) for j in random_subset(len(cand_in), kt, rng)] for _ in range(20)]
            for clf in clfs:
                vals[("mrmr", clf)] = evaluate_subset(X[itr], y[itr], X[ite], y[ite], f_mrmr, clf, seed,
                                                      **clf_opts(cfg))["BA"]
                vals[("random", clf)] = float(np.mean([evaluate_subset(X[itr], y[itr], X[ite], y[ite], f, clf,
                                                                       seed, **clf_opts(cfg))["BA"] for f in rand]))
            for key, v in vals.items():
                acc.setdefault(key, {}).setdefault(k, []).append(v)
    ba = {key: {k: float(np.mean(v)) for k, v in d.items()} for key, d in acc.items()}
    k_star = {key: select_k(d, cfg["selection"]["delta_acc"]) for key, d in ba.items()}
    return k_star, ba, splits


def tied_sets(values, sets, best):
    """Subsets whose value equals the optimum up to the relative tolerance TIE_TOL."""
    tol = TIE_TOL * max(1.0, abs(best))
    return [list(sets[i]) for i in np.flatnonzero(np.abs(np.asarray(values) - best) <= tol)]


def run_fold(X, y, blocks, tr, te, cfg, ks, rep, fold, seed, do_inner, n_test_scen, inner_clfs, traits):
    rows, sel_rows, det_rows, pred_rows = [], [], [], []
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    nb = cfg["selection"]["n_bins"]
    cand, _, _, groups_tr = fit_groups(X[tr], cfg)   # candidate traits that pass q_min, and the groups
    m_tr = len(groups_tr)                           # number of groups in the outer training part
    ks = list(range(1, m_tr + 1))                 # candidate k: 1..m_tr (from the outer training part only)
    if do_inner:
        k_own, ba_inner, inner = inner_k(X[tr], y[tr], blocks[tr], cfg, ks, seed, inner_clfs)
        k_star = k_own[("minimax", "logreg")]       # common budget
    else:
        k_own, ba_inner, inner, k_star = {}, {}, [], np.nan

    def record_pred(k, method, clf, r):
        pred_rows.extend(dict(rep=rep, fold=fold, k=k, method=method, clf=clf, row=int(i),
                              y_true=int(t), y_pred=int(pp)) for i, t, pp in zip(te, y[te], r["pred"]))

    for k in ks:
        try:
            fs = fit_selector(X[tr], y[tr], blocks[tr], k, cfg, seed)
        except ValueError as exc:
            raise ValueError(f"Outer selection failed (rep={rep}, fold={fold}, k={k}): {exc}") from exc
        L, U, w = fs.intervals.L, fs.intervals.U, fs.extras["w"]
        scen = heldout_scenarios(fs, X[te], y[te], blocks[te], cfg, n_test_scen, seed + 7)
        cov = box_coverage(scen, L, U)
        subsets = interval_subsets(fs, X[tr], y[tr], k, nb)
        subsets["mrmr"] = [int(cand[j]) for j in mrmr(X[tr][:, cand], y[tr], k, nb)]
        subsets = {m: subsets[m] for m in METHODS}
        det = dict(rep=rep, fold=fold, k=k, seed=seed, m=len(fs.groups),
                   groups=[[traits[int(fs.kept[j])] for j in G] for G in fs.groups],
                   reps=[traits[int(fs.kept[j])] for j in fs.reps], pi=np.round(fs.pi, 4).tolist(),
                   L=np.round(L, 6).tolist(), U=np.round(U, 6).tolist(),
                   rows=[traits[int(j)] for j in fs.kept], n_scenarios=int(fs.intervals.scenarios.shape[0]),
                   R_star=fs.result.best_regret, Gamma=fs.result.certificate,
                   two_eps=float(fs.extras["regret_bound_2eps"]), heldout_coverage=cov, methods={})
        # ties: the optimal subsets under each criterion (group indices)
        res = fs.result
        det["ties"] = {"minimax_regret": tied_sets(res.regrets, res.sets, res.regrets.min()),
                       "maximin": tied_sets(res.worst_scores, res.sets, res.worst_scores.max()),
                       "midpoint": tied_sets(res.mid_scores, res.sets, res.mid_scores.max())}
        mm_tied = [i for i, S in enumerate(res.sets) if list(S) in det["ties"]["minimax_regret"]]
        det["ties"]["minimax_after_tiebreak"] = tied_sets(res.mid_scores[mm_tied], [res.sets[i] for i in mm_tied],
                                                          res.mid_scores[mm_tied].max())
        for method, feats in subsets.items():
            S = fs.group_set(feats)
            R = regret_of(S, L, U, w, k) if S else np.nan
            Rt, Rt_max = heldout_regret(scen, S, k, w)
            Rt_rel, _ = heldout_regret(scen, S, k, w, relative=True)
            det["methods"][method] = dict(features=[traits[f] for f in feats], groups=list(S) if S else None,
                                          regret_box=R, regret_test=Rt, regret_test_max=Rt_max)
            for clf in cfg["evaluation"]["classifiers"]:
                r = evaluate_subset(X[tr], y[tr], X[te], y[te], feats, clf, seed, **clf_opts(cfg))
                record_pred(k, method, clf, r)
                det["methods"][method][f"BA_{clf}"] = r["BA"]
                rows.append(dict(rep=rep, fold=fold, k=k, method=method, clf=clf, BA=r["BA"],
                                 MacroF1=r["MacroF1"], regret=R, regret_test=Rt,
                                 regret_test_max=Rt_max, regret_test_rel=Rt_rel, n_groups=len(S) if S else 0,
                                 n_features=len(feats), k_star=k_star,
                                 cov_inside=cov["frac_inside"], cov_below=cov["frac_below"],
                                 cov_above=cov["frac_above"]))
            sel_rows.append(dict(rep=rep, fold=fold, k=k, method=method, features=feats,
                                 groups=list(S) if S else None))
        det_rows.append(det)
        for clf in cfg["evaluation"]["classifiers"]:
            rs = [evaluate_subset(X[tr], y[tr], X[te], y[te], [int(cand[j]) for j in random_subset(len(cand), k, rng)],
                                  clf, seed, **clf_opts(cfg))
                  for _ in range(20)]
            rows.append(dict(rep=rep, fold=fold, k=k, method="random", clf=clf,
                             BA=np.mean([r["BA"] for r in rs]), MacroF1=np.mean([r["MacroF1"] for r in rs]),
                             regret=np.nan, n_features=k, k_star=k_star))
    for clf in cfg["evaluation"]["classifiers"]:
        r = evaluate_subset(X[tr], y[tr], X[te], y[te], list(range(p)), clf, seed, **clf_opts(cfg))
        record_pred(p, "all", clf, r)
        rows.append(dict(rep=rep, fold=fold, k=p, method="all", clf=clf, BA=r["BA"],
                         MacroF1=r["MacroF1"], regret=np.nan, n_features=p, k_star=k_star))
    kinfo = dict(rep=rep, fold=fold, seed=seed, k_star=k_star,
                 **{f"k_star_{m}_{c}": v for (m, c), v in k_own.items()},
                 **{f"BA_inner_{m}_{c}_k{k}": v for (m, c), d in ba_inner.items() for k, v in d.items()},
                 n_train=len(tr), n_test=len(te), m_train=m_tr, n_candidates=len(cand),
                 test_support=np.bincount(y[te], minlength=3).tolist())
    split = dict(rep=rep, fold=fold, seed=seed, test_rows=[int(i) for i in te],
                 inner_test_rows=[[int(tr[i]) for i in ite] for _, ite in inner])
    return rows, sel_rows, kinfo, det_rows, pred_rows, split


def _stability_value(value: float) -> float | None:
    """An index as stored in meta.json: rounded to 4 decimals, or None (JSON null) when it is undefined.

    The index functions return NaN when the denominator is zero (every set holds all items of the universe, or
    none); JSON has no NaN (RULES.md, rules 23 and 30). A value of 0 is defined and is kept.
    """
    return None if np.isnan(value) else round(float(value), 4)


def stability_report(sel: pd.DataFrame, p: int, universe: list[int], C: np.ndarray,
                     ref_groups: list[list[int]]) -> dict:
    """Stability of the selections on the outer training parts (per k and method).

    nogueira_d6 -- all p original traits (the column of a trait that fails the q_min filter is zero);
    nogueira_d5 -- the candidate traits that pass q_min on the full data (universe);
    sechidis_d5 -- on the same universe, with C = the full-data similarity |rho| >= tau_rho;
    nogueira_groups -- at the level of the full-data reference groups.
    An index is None (null in meta.json) when fewer than two sets exist or its denominator is zero.
    """
    uni = list(universe)
    extra = sorted({int(f) for fs in sel.features for f in fs} - set(uni))
    uni = uni + extra                       # extend the universe if a selection lies outside it
    pos = {j: i for i, j in enumerate(uni)}
    ref = [list(G) for G in ref_groups] + [[j] for j in extra]
    Cu = C[np.ix_(uni, uni)]
    out = {}
    for (k, m), g in sel.groupby(["k", "method"]):
        feats = [list(f) for f in g.features]
        if len(feats) < 2:              # k occurs in only one outer fold: the index is undefined
            out.setdefault(int(k), {})[m] = dict(n_sets=len(feats), nogueira_d6=None, nogueira_d5=None,
                                                 sechidis_d5=None, nogueira_groups=None)
            continue
        Zu = indicators([[pos[int(j)] for j in f] for f in feats], len(uni))
        out.setdefault(int(k), {})[m] = dict(
            n_sets=len(feats),
            nogueira_d6=_stability_value(nogueira_stability(indicators(feats, p))),
            nogueira_d5=_stability_value(nogueira_stability(Zu)),
            sechidis_d5=_stability_value(sechidis_stability(Zu, Cu)),
            nogueira_groups=_stability_value(nogueira_stability(group_indicators(feats, ref))))
    return out, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", default="main", choices=list(VARIANTS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--tau-rho", type=float, default=None, help="grouping threshold tau_rho")
    ap.add_argument("--ablate", nargs="*", default=[], choices=["q", "r", "pi", "rho"])
    ap.add_argument("--no-inner", action="store_true", help="do not select k* by inner CV")
    ap.add_argument("--inner-rf", action="store_true", help="also select each method's own k* for the random forest")
    ap.add_argument("--test-scenarios", type=int, default=20, help="number of test-part bootstrap resamples")
    ap.add_argument("--tag", default=None, help="name of the result files (default: variant)")
    ap.add_argument("--private-species", action="store_true",
                    help="save a private row-to-species map under data/interim/<tag>/ only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    v = dict(VARIANTS[args.variant])
    if "cap" in v:
        cfg["data"]["max_plausible_mM"] = v.pop("cap")
    if args.tau_rho is not None:
        cfg["selection"]["tau_rho"] = args.tau_rho
    if args.ablate:
        cfg["selection"]["ablate"] = args.ablate
    tag = args.tag or args.variant
    if args.private_species and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
        ap.error("--private-species requires a simple tag, e.g. 'main' or 'tau0.3'")
    inner_clfs = ["logreg", "rf"] if args.inner_rf else ["logreg"]
    t0 = time.time()
    print(f"[{tag}] data:")
    ds = build_dataset(ROOT, cfg, **v)
    X, y, blocks = to_arrays(ds, cfg)
    traits = cfg["data"]["traits"]
    # m (number of groups) follows from the q_min filter and grouping on the full data; k = 1..m
    probe = fit_selector(X, y, blocks, 1, light(cfg), cfg["seed"])
    ks = list(range(1, len(probe.groups) + 1))
    tasks = []
    for rep in range(args.repeats):
        for fold, (tr, te) in enumerate(outer_splits(y, blocks, cfg["evaluation"]["outer_splits"], cfg["seed"] + rep)):
            tasks.append((tr, te, rep, fold, cfg["seed"] + 100 * rep + fold))
    out = Parallel(n_jobs=args.jobs)(delayed(run_fold)(X, y, blocks, tr, te, cfg, ks, rep, fold, s,
                                                       not args.no_inner, args.test_scenarios, inner_clfs, traits)
                                     for tr, te, rep, fold, s in tasks)
    res = pd.DataFrame([r for o in out for r in o[0]])
    sel = pd.DataFrame([r for o in out for r in o[1]])
    folds = pd.DataFrame([o[2] for o in out])
    od = ROOT / "results/tables"
    od.mkdir(parents=True, exist_ok=True)
    res.to_csv(od / f"exp_{tag}_folds.csv", index=False)
    sel.to_csv(od / f"exp_{tag}_selections.csv", index=False)
    folds.to_csv(od / f"exp_{tag}_kstar.csv", index=False)
    with open(od / f"exp_{tag}_details.jsonl", "w", encoding="utf-8") as fh:
        for o in out:
            for d in o[3]:
                fh.write(json.dumps(d, default=float) + "\n")
    pd.DataFrame([r for o in out for r in o[4]]).to_csv(od / f"exp_{tag}_predictions.csv", index=False)
    (od / f"exp_{tag}_splits.json").write_text(json.dumps([o[5] for o in out]), encoding="utf-8")
    if args.private_species:
        private_dir = ROOT / "data/interim" / tag
        private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        names = {str(i): str(name) for i, name in enumerate(ds["eh_species"])}
        (private_dir / "fold_species_names.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    # stability: reference groups and similarity matrix from the full data
    rho_full = pairwise_spearman_abs(X, cfg["selection"].get("min_pairs", 20))
    C = similarity_matrix(rho_full, cfg["selection"]["tau_rho"])
    ref_groups = [[int(probe.kept[j]) for j in G] for G in probe.groups]
    stab, extra = stability_report(sel, X.shape[1], [int(j) for j in probe.kept], C, ref_groups)
    meta = dict(variant=args.variant, tag=tag, tau_rho=cfg["selection"].get("tau_rho"),
                ablate=args.ablate, inner_cv=not args.no_inner, inner_classifiers=inner_clfs,
                max_plausible_mM=cfg["data"]["max_plausible_mM"],
                max_plausible_native=cfg["data"].get("max_plausible_native"),
                thresholds=v.get("thresholds", cfg["labels"]["thresholds"]),
                units=v.get("units", cfg["data"].get("ehaloph_units")),
                exclude_synonym=bool(v.get("exclude_synonym", False)),
                n_species=len(ds), n_genera=int(ds["genus"].nunique()),
                n_families=int(ds["family"].nunique()) if "family" in ds else None,
                n_synonym_matched=int((ds["match"] == "synonym").sum()) if "match" in ds else None,
                classes=ds["label"].value_counts().sort_index().to_dict(), m=len(ks),
                groups=[[traits[int(probe.kept[j])] for j in G] for G in probe.groups],
                observed_fraction={t: round(float(np.mean(~np.isnan(X[:, i]))), 3)
                                   for i, t in enumerate(traits)},
                stability_universe=[traits[int(j)] for j in probe.kept] + [traits[j] for j in extra],
                similarity_C=np.round(C, 10).tolist(),
                stability=stab,
                m_train_counts={int(a): int(b) for a, b in folds["m_train"].value_counts().sort_index().items()},
                folds_per_k={int(k): int(n) for k, n in res[(res.clf == "logreg") & (res.method == "minimax")]
                             .groupby("k").size().items()},
                repeats=args.repeats, outer_splits=cfg["evaluation"]["outer_splits"],
                minutes=round((time.time() - t0) / 60, 1))
    # allow_nan=False: standard JSON only (rule 30); a NaN left anywhere in meta stops the run here
    (od / f"exp_{tag}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str,
                                                        allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("similarity_C",)}, ensure_ascii=False, default=str,
                     allow_nan=False))
    print(res[res.clf == "logreg"].groupby(["k", "method"])[["BA", "regret", "regret_test", "n_groups"]]
          .mean().round(4).to_string())
    if not args.no_inner:
        print("k* (common) across folds:", folds["k_star"].value_counts().to_dict())
        for c in [c for c in folds.columns if c.startswith("k_star_")]:
            print(f"  {c}:", folds[c].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
