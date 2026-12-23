"""Checks of the synthetic scripts of version 1.1.0 (scripts/21_synthetic_regimes_ubrank.py and
22_interval_box_simulation.py; docs/RULES.md, rules 40 and 41), tested on the archived files and on changed copies
of them. Nothing is recomputed and no source file is needed."""
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
ubrank = importlib.import_module("21_synthetic_regimes_ubrank")
box = importlib.import_module("22_interval_box_simulation")
T = ROOT / "results/tables"


# ---------------------------------------------------------------- 21_synthetic_regimes_ubrank.py --check

def rerun(regime=0, reps=2):
    """The archived rows of the published selectors in the first replicates of a regime, as a rerun gives them,
    with UB-rank (here a copy of the minimax rows) and the columns that only the rerun has."""
    old = pd.read_csv(T / "synthetic_regimes.csv")
    df = old[(old.regime == regime) & (old.rep < reps)]
    df = pd.concat([df, df[df.method == "minimax"].assign(method="ubrank")], ignore_index=True)
    return df.assign(box_regret=0.5, R_star=0.5, L_pos_share=1.0, L_max=0.01, U_max=0.9, L_over_U=0.02)


def test_check_passes_on_the_archived_rows_of_the_regimes_run():
    out = ubrank.check_published(rerun(), [0], 2)
    assert list(out) == ubrank.SELECTIONS + ubrank.NUMBERS + ubrank.FLAGS + ["other_selection"]
    assert not any(out.values())


@pytest.mark.parametrize("change, message", [
    (lambda df: df.drop(index=0), "rows differ"),
    (lambda df: df.assign(features=df.features.where(df.index != 0, "[0]")), "features: 1 rows differ"),
    (lambda df: df.assign(BA=df.BA + np.where(df.index == 0, 1e-6, 0.0)), "BA: largest difference"),
    (lambda df: df.assign(pop_regret=df.pop_regret.where(df.index != 0, np.nan)), "pop_regret: 1 values missing"),
    (lambda df: df.assign(pop_optimal=~df.pop_optimal.astype(bool)), "pop_optimal:"),
    (lambda df: df.assign(box_regret=np.where(df.method == "ubrank", np.inf, 0.5)), "(ubrank)"),
])
def test_check_stops_on_any_difference(change, message):
    with pytest.raises(SystemExit, match=re.escape(message)):
        ubrank.check_published(change(rerun()), [0], 2)


@pytest.mark.parametrize("column", ["pop_regret", "width", "two_eps", "pop_entries_in_box", "hit_AB"])
def test_other_numbers_are_recorded_and_stop_the_check_only_with_tol(column):
    df = rerun()
    df[column] = df[column] + np.where(df.index == 0, 1e-6, 0.0)
    assert ubrank.check_published(df, [0], 2)[column] == pytest.approx(1e-6, rel=1e-6)
    assert ubrank.check_published(df, [0], 2, tol=1e-5)[column] == pytest.approx(1e-6, rel=1e-6)
    with pytest.raises(SystemExit, match=re.escape(f"{column}: largest difference")):
        ubrank.check_published(df, [0], 2, tol=1e-9)


def test_balanced_accuracy_stops_the_check_whatever_tol():
    df = rerun()
    df["BA"] = df["BA"] + np.where(df.index == 0, 1e-6, 0.0)
    with pytest.raises(SystemExit, match=re.escape("BA: largest difference 1e-06 > 1e-09")):
        ubrank.check_published(df, [0], 2, tol=1e-3)


def changed_pair(df, rep=0, k=2, method="maximin"):
    """Another selection of one method in one pair of replicate and budget, as rounding at a bin edge on another
    system gives it: the selection, its regret, BA, hit_AB and pop_optimal change, and so do the diff_* flags of the
    pair."""
    df = df.copy()
    pair = (df.regime == 0) & (df.rep == rep) & (df.k == k)
    row = pair & (df.method == method)
    assert row.sum() == 1
    df.loc[row, ["features", "groups", "true_blocks"]] = ["[0, 99]", "[0, 9]", "[0, 9]"]
    df.loc[row, "BA"] += 0.04
    df.loc[row, "pop_regret"] += 0.01
    df.loc[row, "hit_AB"] = 1.0 - df.loc[row, "hit_AB"]
    df.loc[row, "pop_optimal"] = ~df.loc[row, "pop_optimal"].astype(bool)
    for c in ("diff_minimax_maximin", "diff_maximin_midpoint"):
        df.loc[pair, c] = ~df.loc[pair, c].astype(bool)
    return df


def test_another_selection_stops_the_check_unless_max_pairs_allows_it():
    df, old = changed_pair(rerun()), rerun()
    with pytest.raises(SystemExit, match=re.escape("selections differ in 1 pairs of replicate and budget (regime, "
                                                   "rep, k), more than --max-pairs 0: (0, 0, 2)")):
        ubrank.check_published(df, [0], 2)
    out = ubrank.check_published(df, [0], 2, max_pairs=1)
    assert (out["features"], out["groups"], out["true_blocks"]) == (1, 1, 1)
    assert out["BA"] == out["pop_regret"] == out["hit_AB"] == 0.0
    assert out["pop_optimal"] == out["diff_minimax_maximin"] == out["diff_maximin_midpoint"] == 0
    archived = old[(old.rep == 0) & (old.k == 2) & (old.method == "maximin")].features.item()
    assert out["other_selection"] == [dict(regime=0, rep=0, k=2, method="maximin", archive=archived,
                                           rerun="[0, 99]")]


@pytest.mark.parametrize("change, message", [
    (lambda df: changed_pair(df, rep=1, method="mrmr"), "selections differ in 2 pairs"),
    (lambda df: df.assign(diff_minimax_midpoint=df.diff_minimax_midpoint.astype(bool)
                          ^ ((df.rep == 1) & (df.k == 1) & (df.method == "mrmr"))),
     "diff_minimax_midpoint: 1 rows differ"),
    (lambda df: df.assign(m=df.m + ((df.rep == 0) & (df.k == 2))), "m: 5 rows differ"),
    (lambda df: df.assign(BA=df.BA + np.where((df.rep == 0) & (df.k == 2) & (df.method == "minimax"), 1e-6, 0.0)),
     "BA: largest difference"),
])
def test_max_pairs_spares_only_what_depends_on_the_other_selection(change, message):
    df = change(changed_pair(rerun()))
    with pytest.raises(SystemExit, match=re.escape(message)):
        ubrank.check_published(df, [0], 2, max_pairs=1)


def test_pair_level_numbers_are_compared_where_a_selection_differs():
    df = changed_pair(rerun())
    df["width"] = df["width"] + np.where((df.rep == 0) & (df.k == 2), 1e-6, 0.0)
    assert ubrank.check_published(df, [0], 2, max_pairs=1)["width"] == pytest.approx(1e-6, rel=1e-6)
    with pytest.raises(SystemExit, match=re.escape("width: largest difference")):
        ubrank.check_published(df, [0], 2, tol=1e-9, max_pairs=1)


def test_the_options_reach_the_check(monkeypatch):
    seen = {}

    def stop(df, regimes_run, reps, tol=None, max_pairs=0):
        seen.update(regimes_run=regimes_run, reps=reps, tol=tol, max_pairs=max_pairs)
        raise SystemExit("stopped by the test")
    df = rerun()
    monkeypatch.setattr(ubrank, "check_published", stop)
    monkeypatch.setattr(ubrank, "one", lambda ri, regime, rep, *args: (
        df[(df.regime == ri) & (df.rep == rep)].to_dict("records"), []))
    monkeypatch.setattr(sys, "argv", ["21", "--only", "0", "--reps", "2", "--jobs", "1", "--check", "--max-pairs",
                                      "3", "--tol", "0.5", "--out", "test_the_options_reach_the_check"])
    with pytest.raises(SystemExit, match="stopped by the test"):
        ubrank.main()
    assert seen == dict(regimes_run=[0], reps=2, tol=0.5, max_pairs=3)


def test_check_stops_before_anything_is_written(monkeypatch, tmp_path):
    df = rerun()
    df.loc[0, "groups"] = "[9]"
    monkeypatch.setattr(ubrank, "one", lambda ri, regime, rep, *args: (
        df[(df.regime == ri) & (df.rep == rep)].to_dict("records"), [{"regime": ri, "rep": rep}]))
    keep, out = tmp_path / "bounds.jsonl", "test_check_stops_before_writing"
    monkeypatch.setattr(sys, "argv", ["21", "--only", "0", "--reps", "2", "--jobs", "1", "--check",
                                      "--keep", str(keep), "--out", out])
    with pytest.raises(SystemExit, match=re.escape("groups: 1 rows differ")):
        ubrank.main()
    assert not keep.exists() and not list(T.glob(f"{out}*"))


# ---------------------------------------------------------------- 22_interval_box_simulation.py

def test_holm_rejects_step_down():
    # sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, 0.03 > 0.05/2, so the last two are kept
    assert box.holm([0.01, 0.04, 0.03, 0.005]).tolist() == [True, False, False, True]
    assert not box.holm([0.03, 0.04]).any() and box.holm([0.02, 0.03]).all()


def test_ties_are_counted_with_the_tolerance_of_the_selectors():
    assert box.n_tied_max(np.array([1.0, 1.0 - 1e-13, 0.5])) == 2
    assert box.n_tied_regret(np.array([0.2, 0.2, 0.3]), np.array([0.4, 0.5, 0.9])) == (2, 1)
    assert box.n_tied_regret(np.array([0.2, 0.2 + 1e-14, 0.3]), np.array([0.5, 0.5, 0.9])) == (2, 2)


def test_regime_counts_of_the_box_simulation_follow_from_its_summary():
    """The p values and the t intervals of the summary agree, and the counts of the JSON file follow from them."""
    summ = pd.read_csv(T / "interval_box_simulation_summary.csv")
    meta = json.loads((T / "interval_box_simulation.json").read_text(encoding="utf-8"))
    assert box.regime_tests(summ) == meta["regime_tests"]
    for m in ("ubrank", "maximin", "midpoint"):
        outside = (summ[f"diff_{m}_lo"] > 0) | (summ[f"diff_{m}_hi"] < 0)
        assert (outside == (summ[f"p_{m}"] < 0.05)).all(), m
    assert meta["verified_checks"] == 64 * meta["verified_reps_per_regime"] > meta["verified_checks_L_zero"] > 0
