"""Summaries of the runs of r24_experiments.py (version 1.1.0; docs/RULES.md, rules 35-38).

Run:  python scripts/r24_tables.py <tag> [<tag> ...] [--reference main]     (run_r24.sh: all runs)
Reads results/r24/<tag>_* (with the matrices, which are not archived) and the archived files of 06_experiments.py;
writes results/r24/<tag>_summary.json. UB-rank, the upper-bound ranking, is the selector "upper".

Per run, by budget k and selector:
  regret     mean box regret, mean and mean largest held-out regret (x 1e-3), mean relative held-out regret; mean
             difference of the held-out regret from minimax with its 95 % interval and p value (corrected resampled
             t-test, as in Section 4); folds in which the largest held-out regret of the minimax choice exceeds R*;
  stability  Nogueira and Sechidis indices over the outer training parts, and Nogueira at group level;
  coverage   held-out matrices against the training box: entries inside, above u and below l, matrices inside; if the
             training scenario matrices were kept, also the mean over the folds of the ratio between the mean entry of
             the held-out matrices and the mean entry of the training scenarios (1: the same scale), for all scenarios
             and for those without extra masking, which the held-out matrices do not have;
  accuracy   BA of LR and RF at the common budget k* (minimax with LR; "common" as chosen by the inner CV of this run,
             "common_archived" as in the archived run of the same data set) and at the own budget of each selector,
             one-sided corrected t-test against 1/3;
  ranking    fold-budget cases with k < m in which UB-rank and minimax choose different groups;
  changes    choices that differ from the reference data set of the archive (default: the variant of the run; off with
             --reference none), by groups and by traits, and changed representatives;
  exchange   only for runs with another relevance or scenario size, against ranking_main (same data and groups): mean
             held-out regret (x 1e-3) of the choices of this run on the held-out matrices of the main run, and of the
             choices of the main run on the held-out matrices of this run.
For runs with the published settings the ranking is also evaluated on the archived files alone (part "archive"): its subset
follows from the archived bounds (six decimals), and its regrets and BA are those archived for a selector with the same
traits in the same order.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _common import ROOT, load_config
from scipy import stats

from halofs.evaluation.heldout import heldout_regret
from halofs.evaluation.stats import corrected_ttest

OUT, TABLES = ROOT / "results/r24", ROOT / "results/tables"
METHODS = ["minimax", "maximin", "midpoint", "mrmr_g", "mrmr", "upper"]
FOLD = ["rep", "fold"]


def details(path):
    return {(d["rep"], d["fold"], d["k"]): d for d in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}


def groups(d, method):
    return tuple(sorted(d["methods"][method]["groups"]))


def paired(diff, n_train, n_test):
    """Mean paired difference, 95 % interval and p value with the variance of the corrected resampled t-test (no
    interval for a budget that exists in one fold only)."""
    diff = np.asarray(diff, dtype=float)
    J, mean = len(diff), float(diff.mean())
    out = {"mean": mean, "ci95": None, "p": None, "folds_lower": int((diff < -1e-12).sum()),
           "folds_higher": int((diff > 1e-12).sum())}
    if J > 1:
        half = stats.t.ppf(0.975, J - 1) * np.sqrt((1 / J + n_test / n_train) * diff.var(ddof=1))
        out.update(ci95=[mean - half, mean + half], p=corrected_ttest(diff, n_train, n_test)[1])
    return out


def regret_part(folds, kstar):
    out, sizes = {}, kstar.set_index(FOLD)
    lr = folds[(folds.clf == "logreg") & folds.method.isin(METHODS)]
    for k, g in lr.groupby("k"):
        by = {m: x.set_index(FOLD).sort_index() for m, x in g.groupby("method")}
        n = sizes.loc[by["minimax"].index]
        out[int(k)] = {"folds": len(n), "selectors": {m: {
            "box_e3": 1e3 * by[m].regret.mean(), "heldout_e3": 1e3 * by[m].regret_test.mean(),
            "heldout_largest_e3": 1e3 * by[m].regret_test_max.mean(), "heldout_relative": by[m].regret_test_rel.mean(),
            **({} if m == "minimax" else {"minus_minimax_e3": paired(
                1e3 * (by[m].regret_test - by["minimax"].regret_test), n.n_train.mean(), n.n_test.mean())})}
            for m in METHODS if m in by}}
        x = by["minimax"]
        out[int(k)]["coverage"] = {"entries_inside": 1 - (x.cov_below + x.cov_above).mean(), "above_u": x.cov_above.mean(),
                                   "below_l": x.cov_below.mean(), "matrices_inside": x.cov_inside.mean()}
        # R* is the box regret of the minimax choice; the tolerance is that of the coverage
        out[int(k)]["folds_largest_heldout_regret_above_R_star"] = int((x.regret_test_max > x.regret + 1e-12).sum())
    return out


def scale_part(path, D):
    """{k: means over the folds of mean held-out entry / mean training entry, for all training scenarios and for those
    without extra masking}, or None if no training matrix was kept."""
    masks, ratios = load_config("configs/default.yaml")["scenarios"]["extra_mask"], {}
    if masks[0] != 0:
        raise ValueError("the first level of extra_mask is expected to be 0")
    with np.load(path) as z:
        for r, f, k in D:
            key = f"r{r}f{f}k{k}"
            if f"{key}_train" not in z:
                return None
            train, mean = z[f"{key}_train"], z[f"{key}_test"].mean()     # the masking level varies fastest
            ratios.setdefault(k, []).append((mean / train.mean(), mean / train[::len(masks)].mean()))
    return {k: np.mean(v, axis=0) for k, v in sorted(ratios.items())}


def accuracy_part(folds, kstar, kstar_archived):
    """BA at k*: common budget of this run, common budget of the archived run of the data set, own budgets."""
    ks, archived = kstar.set_index(FOLD), kstar_archived.set_index(FOLD)
    a, b, out = kstar.n_train.mean(), kstar.n_test.mean(), {}
    for clf in ("logreg", "rf"):
        r = folds[folds.clf == clf].set_index([*FOLD, "k", "method"]).BA.sort_index()
        for budget in ("common", "common_archived", "own"):
            rows = {}
            for m in [*METHODS, "random"]:
                col = "k_star" if budget != "own" else f"k_star_{m}_{clf}"
                source = archived if budget == "common_archived" else ks
                if col not in source or source[col].isna().any() or m not in r.index.get_level_values("method"):
                    continue
                # a fold can have fewer groups in this run than in the archived one: then all of them are taken
                k = np.minimum(source[col].astype(int), ks.m_train)
                s = np.array([r[(*q, k[q], m)] for q in ks.index])
                rows[m] = {"mean": s.mean(), "sd": s.std(ddof=1),
                           "p_above_chance": corrected_ttest(s, a, b, 1 / 3, "greater")[1],
                           "budgets": {int(i): int(n) for i, n in k.value_counts().sort_index().items()}}
            if rows:
                out[f"{clf}_{budget}"] = rows
        six = folds[(folds.clf == clf) & (folds.method == "all")].BA
        out[f"{clf}_all_six_traits"] = {"mean": six.mean(), "sd": six.std(ddof=1)}
    return out


def ranking_part(D):
    cases = [(q, d) for q, d in sorted(D.items()) if d["k"] < d["m"]]
    differ = [{"rep": q[0], "fold": q[1], "k": q[2], "m": d["m"],
               **{m: {"groups": groups(d, m), "traits": " + ".join(d["methods"][m]["features"]),
                      "box_regret_e3": 1e3 * d["methods"][m]["regret_box"],
                      "heldout_regret_e3": 1e3 * d["methods"][m]["regret_test"]} for m in ("minimax", "upper")}}
              for q, d in cases if groups(d, "upper") != groups(d, "minimax")]
    return {"cases_k_below_m": len(cases), "different_from_minimax": len(differ), "cases": differ}


def changes_part(D, ref):
    """Choices against the archived run, over the fold-budget cases that both have."""
    both = sorted(set(D) & set(ref))
    named = {q: [set(map(tuple, d["groups"])) for d in (D[q], ref[q])] for q in both}
    out = {"cases_in_both": len(both), "cases_only_here": len(set(D) - set(ref)), "cases_only_in_archive": len(set(ref) - set(D)),
           "cases_other_groups_of_traits": sum(a != b for a, b in named.values()),
           "cases_other_representatives": sum(D[q]["reps"] != ref[q]["reps"] for q in both), "selectors": {}}
    for m in METHODS:
        old = m if m != "upper" else None
        by_k = {}
        for q in both:
            if m != "mrmr" and D[q]["k"] >= D[q]["m"] and ref[q]["k"] >= ref[q]["m"]:
                continue        # one feasible subset of groups only
            was = ref[q]["methods"][old] if old else ref[q]["upper"]
            x = by_k.setdefault(q[2], {"cases": 0, "other_groups": 0, "other_traits": 0})
            x["cases"] += 1

            def as_traits(d, chosen):
                return {tuple(d["groups"][g]) for g in chosen}
            x["other_groups"] += as_traits(D[q], D[q]["methods"][m]["groups"]) != as_traits(ref[q], was["groups"])
            x["other_traits"] += set(D[q]["methods"][m]["features"]) != set(was["features"])
        out["selectors"][m] = by_k
    return out


def exchange_part(tag, D, base="ranking_main"):
    """{k: {selector: [this run's choice on the main matrices, main choice on this run's matrices]}}, x 1e-3."""
    B, out = details(OUT / f"{base}_details.jsonl"), {}
    if D.keys() != B.keys() or any(D[q]["groups"] != B[q]["groups"] for q in D):
        raise ValueError(f"{tag} and {base} have different folds or groups")
    with np.load(OUT / f"{tag}_matrices.npz") as here, np.load(OUT / f"{base}_matrices.npz") as there:
        for (r, f, k), d in sorted(D.items()):
            key = f"r{r}f{f}k{k}_test"
            w = np.full(here[key].shape[1], 1.0 / here[key].shape[1])
            for m in METHODS:
                pair = [heldout_regret(there[key], groups(d, m), k, w)[0],
                        heldout_regret(here[key], groups(B[r, f, k], m), k, w)[0]]
                out.setdefault(k, {}).setdefault(m, []).append(pair)
    return {k: {m: (1e3 * np.mean(v, axis=0)).tolist() for m, v in by.items()} for k, by in out.items()}


def add_archived_ranking(D):
    """The ranking of every archived case, from its archived bounds; values of a selector with the same traits."""
    for d in D.values():
        score = np.full(len(d["U"]), 1.0 / len(d["U"])) @ np.asarray(d["U"], dtype=float)
        S = sorted(int(g) for g in np.argsort(-score, kind="stable")[:d["k"]])
        feats = [d["reps"][g] for g in S]
        same = next((m for m in METHODS[:5] if d["methods"][m]["features"] == feats), None)
        d["upper"] = {**(d["methods"][same] if same else {}), "groups": S, "features": feats, "from": same}
    return D


def archive_part(D, kstar):
    """Mean regrets and BA of the ranking and of minimax in the archived run."""
    ks, out = kstar.set_index(FOLD), {"cases": len(D), "values_found": sum(d["upper"]["from"] is not None for d in D.values())}
    for name, get in (("upper", lambda d: d["upper"]), ("minimax", lambda d: d["methods"]["minimax"])):
        rows = pd.DataFrame([{"rep": q[0], "fold": q[1], "k": q[2], **{c: get(d).get(c, np.nan) for c in (
            "regret_box", "regret_test", "regret_test_max", "BA_logreg", "BA_rf")}} for q, d in D.items()])
        at = rows[rows.k == ks.k_star.reindex(pd.MultiIndex.from_frame(rows[FOLD])).to_numpy()]
        out[name] = {"by_k": {int(k): {"box_e3": 1e3 * g.regret_box.mean(), "heldout_e3": 1e3 * g.regret_test.mean(),
                                       "heldout_largest_e3": 1e3 * g.regret_test_max.mean()} for k, g in rows.groupby("k")},
                     "BA_common": {c: at[f"BA_{c}"].mean() for c in ("logreg", "rf")}}
    out["different_from_minimax"] = sum(tuple(d["upper"]["groups"]) != groups(d, "minimax") for d in D.values() if d["k"] < d["m"])
    return out


def rounded(x):
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if np.isfinite(x) else None
    return int(x) if isinstance(x, np.integer) else x


def summary(tag, reference):
    folds, kstar = pd.read_csv(OUT / f"{tag}_folds.csv"), pd.read_csv(OUT / f"{tag}_kstar.csv")
    meta = json.loads((OUT / f"{tag}_meta.json").read_text(encoding="utf-8"))
    D, reference = details(OUT / f"{tag}_details.jsonl"), reference or meta["variant"]
    out = {"tag": tag, "variant": meta["variant"], "options": meta["options"], "n_species": meta["n_species"],
           "regret": regret_part(folds, kstar), "stability": meta["stability"],
           "accuracy": accuracy_part(folds, kstar, pd.read_csv(TABLES / f"exp_{meta['variant']}_kstar.csv"))}
    if scale := scale_part(OUT / f"{tag}_matrices.npz", D):
        for k, (every, unmasked) in scale.items():
            out["regret"][k]["coverage"].update(heldout_to_training_mean_entry=every,
                                                heldout_to_training_mean_entry_no_extra_masking=unmasked)
    if "upper" in next(iter(D.values()))["methods"]:
        out["ranking"] = ranking_part(D)
    if meta["options"]["relevance"] != "plugin" or meta["options"]["scenario_size"] != "train":
        out["exchange"] = exchange_part(tag, D)
    if reference != "none":
        archived = add_archived_ranking(details(TABLES / f"exp_{reference}_details.jsonl"))
        out["changes_against_archive"] = {"reference": reference, **changes_part(D, archived)}
        if "against_archive" in meta:
            out["archive"] = archive_part(archived, pd.read_csv(TABLES / f"exp_{reference}_kstar.csv"))
            out["against_archive"] = meta["against_archive"]
    return rounded(out)


def show(s):
    print(f"\n== {s['tag']}  {s['options']}  ({s['n_species']} species)")
    for k, r in s["regret"].items():
        c = r["coverage"]
        print(f" k = {k} ({r['folds']} folds): entries inside {c['entries_inside']:.3f}, above u {c['above_u']:.3f}, below l"
              f" {c['below_l']:.3f}, matrices inside {c['matrices_inside']:.4f}"
              + (f", held-out/training mean entry {c['heldout_to_training_mean_entry']:.3f}, without extra masking"
                 f" {c['heldout_to_training_mean_entry_no_extra_masking']:.3f}"
                 if "heldout_to_training_mean_entry" in c else "")
              + f"; largest held-out regret of minimax above R* in {r['folds_largest_heldout_regret_above_R_star']} folds")
        for m, x in r["selectors"].items():
            st, d = s["stability"][k][m], x.get("minus_minimax_e3")
            index = " ".join(f"{st[i]:.2f}" if st[i] is not None else "-" for i in ("nogueira_d5", "sechidis_d5", "nogueira_groups"))
            text = "" if d is None or d["ci95"] is None else (
                f"  minus minimax {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                f" p {'-' if d['p'] is None else format(d['p'], '.3f')}")
            print(f"   {m:9s} box {x['box_e3']:6.2f}  held-out {x['heldout_e3']:6.3f} (largest {x['heldout_largest_e3']:6.2f},"
                  f" relative {x['heldout_relative']:.4f})  stability {index}{text}")
    for name, rows in s["accuracy"].items():
        print(f" BA {name}: " + ("; ".join(f"{m} {x['mean']:.3f} ± {x['sd']:.3f} (p {x['p_above_chance']:.2f})"
                                          for m, x in rows.items()) if "mean" not in rows else f"{rows['mean']:.3f} ± {rows['sd']:.3f}"))
    if "ranking" in s:
        r = s["ranking"]
        print(f" ranking differs from minimax in {r['different_from_minimax']} of {r['cases_k_below_m']} cases with k < m")
        for c in r["cases"]:
            print("  ", json.dumps(c))
    if "changes_against_archive" in s:
        c = s["changes_against_archive"]
        print(" changes against the archived", c["reference"], json.dumps({k: v for k, v in c.items() if k != "selectors"}))
        for m, by_k in c["selectors"].items():
            print(f"   {m:9s} " + "; ".join(f"k={k}: groups {x['other_groups']}, traits {x['other_traits']} of {x['cases']}"
                                            for k, x in by_k.items()))
    for k, by in s.get("exchange", {}).items():
        print(f" k = {k}: held-out regret of this run's choices on the main matrices / of the main choices on these matrices: "
              + "; ".join(f"{m} {a:.3f} / {b:.3f}" for m, (a, b) in by.items()))
    if "archive" in s:
        print(" archived files:", json.dumps(s["archive"]))
        print(" against archive:", json.dumps(s["against_archive"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--reference", default=None, help="archived data set for the changes (default: the run's variant)")
    args = ap.parse_args()
    for tag in args.tags:
        s = summary(tag, args.reference)
        (OUT / f"{tag}_summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8", newline="\n")
        show(s)


if __name__ == "__main__":
    sys.exit(main())
