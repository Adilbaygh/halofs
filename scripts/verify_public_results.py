"""Read-only audit of archived results. Run: python scripts/verify_public_results.py [--check-manifest]

Check row partitions and nonrandom balanced accuracy (BA) against public predictions.
Replay three decision rules using six-decimal interval endpoints and uniform weights.
The zero-lower-bound replay is descriptive only. This does not retrain models, verify
genus membership, or reconstruct random-subset predictions from the restricted data.
With --check-manifest, first check that every file listed in MANIFEST.json has the size and
SHA-256 checksum recorded there; this holds for the published files, and a rerun changes some of them.
"""
import argparse
import hashlib
import json
from collections import Counter
from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd
from _common import ROOT, load_config

from halofs.optimization.bounds import regret_upper_bound
from halofs.optimization.minimax import solve_maximin, solve_midpoint, solve_minimax_regret

TABLES = ROOT / "results/tables"
KEY = ["rep", "fold", "k", "method", "clf"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def replay(d, counts):
    k, m = d["k"], d["m"]
    key = (d["rep"], d["fold"], k)
    L, U = np.asarray(d["L"]), np.asarray(d["U"])
    check(L.shape == U.shape == (len(d["rows"]), m), f"{key}: interval shape")
    w = np.full(len(L), 1 / len(L))
    mm = solve_minimax_regret(L, U, w, k)
    decisions = {"minimax": mm.best_set, "maximin": solve_maximin(L, w, k)[0],
                 "midpoint": solve_midpoint(L, U, w, k)[0]}
    for method, result in decisions.items():
        archived = tuple(d["methods"][method]["groups"])
        check(result == archived, f"{key}: {method} replay {result} != archived {archived}")
    # Endpoint rounding error is <= 0.5e-6 per score, or <= 1e-6 for a difference.
    for name, value in (("R_star", mm.best_regret), ("two_eps", regret_upper_bound(L, U, w))):
        check(abs(value - d[name]) <= 1.01e-6, f"{key}: {name} {value} != archived {d[name]}")
    counts["solver cases"] += 1
    if k < m:
        counts["k<m"] += 1
        zero = solve_minimax_regret(np.zeros_like(L), U, w, k)
        counts["same minimax (L=0)"] += int(zero.best_set == mm.best_set)


def verify(tag, counts):
    def path(suffix):
        return TABLES / f"exp_{tag}_{suffix}"

    meta = json.loads(path("meta.json").read_text(encoding="utf-8"))
    splits = json.loads(path("splits.json").read_text(encoding="utf-8"))
    sizes = pd.read_csv(path("kstar.csv")).set_index(["rep", "fold"])
    check(sizes.index.is_unique, "duplicate kstar fold")
    folds = pd.read_csv(path("folds.csv"))
    pred = pd.read_csv(path("predictions.csv"))
    repeats, nf = range(meta["repeats"]), range(meta["outer_splits"])
    universe = set(range(meta["n_species"]))
    tests = {(s["rep"], s["fold"]): sorted(s["test_rows"]) for s in splits}
    check(len(tests) == len(splits) and set(tests) == set(product(repeats, nf)) == set(sizes.index),
          "missing, duplicate or unexpected fold")
    for r in repeats:
        check(sorted(i for f in nf for i in tests[r, f]) == sorted(universe),
              f"repeat {r}: test folds do not partition all rows")
    for s in splits:
        rf = (s["rep"], s["fold"])
        train = universe.difference(tests[rf])
        check(len(train) == sizes.at[rf, "n_train"] and len(tests[rf]) == sizes.at[rf, "n_test"],
              f"{rf}: train/test size mismatch")
        inner = s["inner_test_rows"]
        check(sorted(i for fold in inner for i in fold) == (sorted(train) if meta["inner_cv"] else []),
              f"{rf}: inner test folds do not partition outer training rows")

    # Inner scores are archived as means. Check the recorded choice at each budget.
    if meta["inner_cv"]:
        delta = load_config(ROOT / "configs/default.yaml")["selection"]["delta_acc"]
        for rf, row in sizes.iterrows():
            check(row.k_star == row.k_star_minimax_logreg, f"{rf}: wrong common budget")
            for c in sizes.columns:
                if not c.startswith("k_star_"):
                    continue
                scores = [row[f"BA_inner_{c[7:]}_k{k}"] for k in range(1, int(row.m_train)+1)]
                check(np.isfinite(scores).all(), f"{rf}: missing inner scores for {c}")
                best = min(k for k, ba in enumerate(scores, 1) if ba >= max(scores)-delta)
                check(row[c] == best, f"{rf}: {c} inconsistent with inner scores")
                counts["inner choices"] += 1

    cases = {(r, f, k) for (r, f), m in sizes.m_train.items() for k in range(1, m + 1)}
    detail_rows = []
    for line in path("details.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        key = (d["rep"], d["fold"], d["k"])
        check(key in cases and d["m"] == sizes.at[key[:2], "m_train"], f"{key}: unexpected details")
        cases.remove(key)
        replay(d, counts)
        cov = d["heldout_coverage"]
        for method, row in d["methods"].items():
            for clf in ("logreg", "rf"):
                detail_rows.append((*key, method, clf, row["BA_"+clf], row["regret_box"],
                                    row["regret_test"], row["regret_test_max"],
                                    cov["frac_inside"], cov["frac_below"], cov["frac_above"]))
    check(not cases, f"missing details: {sorted(cases)[:3]}")

    cols = ["BA", "regret", "regret_test", "regret_test_max", "cov_inside", "cov_below", "cov_above"]
    detail = pd.DataFrame(detail_rows, columns=KEY+cols).set_index(KEY).sort_index()
    official = folds.loc[~folds.method.isin(["random","all"])].set_index(KEY)[cols].sort_index()
    check(detail.index.equals(official.index) and
          np.allclose(detail.to_numpy(), official.to_numpy(), atol=1e-12, rtol=0),
          "fold BA, regret or coverage differs from detailed results")
    counts["detail rows"] += len(detail)
    random = folds.loc[folds.method == "random"].set_index(KEY).BA
    reference = folds.loc[folds.method == "minimax"].set_index(KEY).BA
    check(random.index.is_unique and random.index.droplevel("method").sort_values().equals(
          reference.index.droplevel("method").sort_values()) and random.between(0,1).all(),
          "missing, duplicate or invalid random aggregate")
    scores = folds.loc[folds.method != "random"].set_index(KEY).BA
    check(scores.index.is_unique, "duplicate nonrandom BA")
    methods = ("minimax", "maximin", "midpoint", "mrmr", "mrmr_g")
    expected = set()
    for (r, f), m in sizes.m_train.items():
        for clf in ("logreg", "rf"):
            expected.add((r, f, len(meta["observed_fraction"]), "all", clf))
            expected.update((r, f, k, method, clf) for k in range(1, m + 1) for method in methods)
    check(set(scores.index) == expected, f"unexpected score keys: {list(set(scores.index) ^ expected)[:3]}")
    check(not pred.isna().any().any() and pred.groupby("row").y_true.nunique().eq(1).all(),
          "missing prediction fields or inconsistent true labels")
    groups = pred.groupby(KEY, sort=False).indices
    check(set(groups) == expected, f"unexpected prediction keys: {list(set(groups) ^ expected)[:3]}")
    rows, y, yp = (pred[c].to_numpy() for c in ("row", "y_true", "y_pred"))
    classes = range(len(meta["classes"]))
    check(pred.y_true.isin(classes).all() and pred.y_pred.isin(classes).all(), "invalid class code")
    for key, score in scores.items():
        idx = groups[key]
        check(sorted(rows[idx]) == tests[key[:2]], f"{key}: incorrect or duplicate test rows")
        yy = y[idx]
        n = np.bincount(yy)
        hits = np.bincount(yy, weights=yy == yp[idx])
        ba = np.mean(hits[n > 0] / n[n > 0])
        check(abs(ba - score) < 1e-12, f"{key}: BA {ba} != archived {score}")
    counts.update(variants=1, folds=len(splits), predictions=len(pred), BA=len(scores))
    if tag == "main":
        main = folds.query('method == "minimax" and clf == "logreg"')
        for k in (2, 3):
            block = main[main.k == k]
            print(f"k={k}, folds={len(block)}, mean held-out regret={block.regret_test.mean():.10f}, "
                  f"matrix coverage={block.cov_inside.mean():.4%}, "
                  f"mean within-fold entry coverage={(1-block.cov_above-block.cov_below).mean():.4%}")
        print("Main minimax mean BA by k (available folds only)")
        print(folds[folds.method == "minimax"].groupby(["k", "clf"]).BA.agg(["size", "mean"]).round(6))


def check_manifest(root=ROOT):
    """Compare every file listed in root/MANIFEST.json with its recorded size and SHA-256 checksum."""
    records = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    problems = []
    for rec in records:
        path = root / rec["path"]
        if not path.is_file():
            problems.append(f"{rec['path']} missing")
            continue
        data = path.read_bytes()
        if ("bytes" in rec and len(data) != rec["bytes"]) or hashlib.sha256(data).hexdigest() != rec["sha256"]:
            problems.append(f"{rec['path']} differs")
    if problems:
        more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise SystemExit(f"FAILED MANIFEST.json: {', '.join(problems[:5])}{more}")
    print(f"PASS MANIFEST.json: {len(records)} files with the recorded size and SHA-256 checksum")
    return len(records)


def main():
    ap = argparse.ArgumentParser(description="Read-only audit of the archived results.")
    ap.add_argument("--check-manifest", action="store_true",
                    help="also check the size and SHA-256 checksum of every file listed in MANIFEST.json")
    if ap.parse_args().check_manifest:
        check_manifest()
    counts = Counter()
    for tag in import_module("17_export_package").VARIANTS:
        try:
            verify(tag, counts)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise SystemExit(f"FAILED {tag}: {exc}") from exc
    print("PASS:", ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
