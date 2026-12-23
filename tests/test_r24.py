"""Code of the checks of version 1.1.0 on the real data (scripts/r24_*.py; docs/RULES.md, rules 35-39), tested on
invented data and, at the end, on the archived files of results/r24/. No source file (TRY, eHALOPH) is needed."""
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import r24_calibration as calibration  # noqa: E402
import r24_common as r24  # noqa: E402
import r24_supplement_tables as supplement  # noqa: E402
import r24_try_rows as try_rows  # noqa: E402

from halofs import pipeline, scenarios, stability  # noqa: E402
from halofs.optimization import solve_minimax_regret  # noqa: E402
from halofs.optimization.coverage import coverage_score  # noqa: E402
from halofs.relevance import entropy, mutual_information, normalized_relevance  # noqa: E402


def invented(n=150, seed=0):
    """n records in 40 blocks with six positive traits, three classes and 20 % missing values."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = np.exp(rng.normal(size=(n, 6)) * 0.5 + 0.4 * y[:, None] * np.array([1, 1, 0, 0, 0.5, 0]))
    X[rng.random(X.shape) < 0.2] = np.nan
    return X, y, np.array([f"g{b:02d}" for b in rng.integers(0, 40, n)], dtype=object)


def config():
    cfg = r24.load_config("configs/default.yaml")
    cfg["selection"]["B_baseline"] = 10
    cfg["scenarios"].update(n_resamples=2, imputers=["median", "knn"])
    cfg["evaluation"]["classifiers"] = ["logreg"]   # the random forest is covered by the comparison with the archive
    return cfg


# ---------------------------------------------------------------- upper-bound ranking

def test_upper_ranking_orders_by_score_and_breaks_ties_by_index():
    U = np.array([[0.1, 0.4, 0.2, 0.4], [0.3, 0.0, 0.2, 0.0]])
    w = np.array([0.5, 0.5])                                  # scores 0.2, 0.2, 0.2, 0.2: all tied
    assert r24.upper_ranking(U, w, 2) == (0, 1)
    U[0, 3] = 0.5                                             # group 3 has the largest score now
    assert r24.upper_ranking(U, w, 2) == (0, 3)
    assert r24.upper_ranking(U, w, 4) == (0, 1, 2, 3)


def test_minimax_with_zero_lower_bounds_and_disjoint_rows_is_the_ranking():
    """With L = 0 and groups that cover different traits, F_U is a sum over groups and both rules agree."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        U = np.diag(rng.uniform(0.01, 0.9, 5))
        w = rng.dirichlet(np.ones(5))
        for k in (1, 2, 3, 4):
            assert solve_minimax_regret(np.zeros_like(U), U, w, k).best_set == r24.upper_ranking(U, w, k)


def test_common_margin_adds_itself_to_every_regret_when_lower_bounds_are_zero():
    rng = np.random.default_rng(2)
    for _ in range(20):
        U, w = rng.uniform(0, 0.5, (5, 4)), rng.dirichlet(np.ones(5))
        for k in (1, 2, 3):
            a = solve_minimax_regret(np.zeros_like(U), U, w, k)
            b = solve_minimax_regret(np.zeros_like(U), U + 0.08, w, k)
            assert np.allclose(b.regrets, a.regrets + 0.08, atol=1e-12) and a.best_set == b.best_set
            assert r24.upper_ranking(U, w, k) == r24.upper_ranking(U + 0.08, w, k)
            # Remark 1: the regret is the upper score of the best competitor outside S
            for S, value in zip(a.sets, a.regrets):
                rest = [g for g in range(4) if g not in S]
                best = max(coverage_score(U, Q, w) for r in range(1, min(k, len(rest)) + 1) for Q in combinations(rest, r))
                assert value == pytest.approx(best, abs=1e-12)


# ---------------------------------------------------------------- Miller-Madow correction

def test_miller_madow_information_is_the_sum_of_corrected_entropies():
    rng = np.random.default_rng(3)
    for n in (12, 40, 200):
        x, y = rng.integers(0, 4, n), rng.integers(0, 3, n)

        def corrected(v):
            return entropy(v) + (len(np.unique(v)) - 1) / (2 * n)

        assert r24.miller_madow_information(x, y) == pytest.approx(
            corrected(x) + corrected(y) - corrected(4 * y + x), abs=1e-12)
        full = len(np.unique(4 * y + x)) == len(np.unique(x)) * len(np.unique(y))
        if full:   # every cell occupied: the correction is (Kx - 1)(Ky - 1)/(2n)
            assert mutual_information(x, y) - r24.miller_madow_information(x, y) == pytest.approx(
                (len(np.unique(x)) - 1) * (len(np.unique(y)) - 1) / (2 * n), abs=1e-12)


def test_miller_madow_relevance_removes_most_of_the_bias_of_independent_data():
    rng = np.random.default_rng(4)
    plain, corrected = [], []
    for _ in range(300):
        X, y = rng.normal(size=(70, 1)), np.arange(70) % 3
        plain.append(normalized_relevance(X, y, 4)[0])
        corrected.append(r24.miller_madow_relevance(X, y, 4)[0])
    assert min(corrected) == 0 and max(corrected) <= 1
    assert np.mean(corrected) < 0.5 * np.mean(plain)          # clipped at 0, so the mean stays above 0


# ---------------------------------------------------------------- scenarios of the size of the test part

def test_genus_subsample_has_the_exact_size_and_cuts_at_most_one_genus():
    _, y, blocks = invented()
    for seed in range(50):
        idx = r24.genus_subsample(blocks, y, 37, np.random.default_rng(seed))
        assert len(idx) == 37 == len(set(idx.tolist())) and set(y[idx]) == {0, 1, 2}
        inside, total = pd.Series(blocks[idx]).value_counts(), pd.Series(blocks).value_counts()
        assert (inside < total[inside.index]).sum() <= 1
    assert sorted(r24.genus_subsample(blocks, y, len(y), np.random.default_rng(0))) == list(range(len(y)))
    with pytest.raises(ValueError):
        r24.genus_subsample(blocks, y, len(y) + 1, np.random.default_rng(0))


# ---------------------------------------------------------------- TRY rows

def test_median_over_the_rows_and_over_the_names_of_a_species():
    traits = pd.DataFrame({"species": ["Aus bus", "Aus bus var. minor", "Aus cus", "Dus eus"], "genus": ["Aus"] * 3 + ["Dus"],
                           "family": "F", "plant_height": [1.0, 3.0, 9.0, 2.0], "seed_mass": [np.nan, 4.0, 6.0, np.nan]})
    labels = pd.DataFrame({"species": ["Aus bus", "Dus eus"], "L": [1.0, 2.0], "U": [1.0, 2.0]})
    names = {"Aus bus": "Aus bus", "Aus cus": "Aus bus", "Dus eus": "Dus eus"}      # Aus cus is a synonym
    got = {m: f(traits, labels, names).set_index("eh_species") for m, f in r24.MERGE.items()}
    assert got["first"].loc["Aus bus", ["plant_height", "seed_mass"]].tolist() == [1.0, 4.0]
    assert got["median"].loc["Aus bus", ["plant_height", "seed_mass"]].tolist() == [2.0, 4.0]
    assert got["median-names"].loc["Aus bus", ["plant_height", "seed_mass"]].tolist() == [3.0, 5.0]
    for x in got.values():
        assert list(x.index) == list(got["first"].index) and x.loc["Dus eus", "plant_height"] == 2.0


def test_counts_of_the_try_rows_of_a_binomial():
    below = "variety or subspecies"
    rows = pd.DataFrame({"key": ["Aus bus"] * 3 + ["Cus dus"] * 2 + ["Eus fus"],
                         try_rows.LEVEL: ["species", below, below, "species", below, below],
                         "h": [1.0, 3.0, 2.0, 5.0, 5.0, 4.0], "s": [np.nan, 4.0, np.nan, 6.0, np.nan, 1.0]})
    got = try_rows.rows_of_a_binomial(rows, set(rows.key), {"plant_height": "h", "seed_mass": "s"}, ["seed_mass"])
    assert got["species_with_several_try_rows_of_their_binomial"] == 2
    assert got["levels_of_these_rows"] == {f"1 species + 2 {below}": 1, f"1 species + 1 {below}": 1}
    assert got["of_which_a_used_trait_has_different_values"] == 1
    assert got["of_which_a_candidate_trait_has_different_values"] == 0
    assert got["of_which_the_species_level_row_is_first_in_the_file"] == 2
    assert got["of_which_a_later_row_fills_a_missing_value"] == got["values_taken_from_a_later_row"] == 1
    assert got["species_without_a_species_level_row"] == 1
    assert got["factor_between_largest_and_smallest_value"] == {"species_trait_pairs": 1, "median": 3.0, "largest": 3.0}


# ---------------------------------------------------------------- margin of the box

def test_margin_added_afterwards_is_the_margin_of_eq_3():
    X, y, blocks = invented()
    cfg = config()
    w = None
    for k in (1, 2):
        plain = pipeline.fit_selector(X, y, blocks, k, cfg, 7)
        w = plain.extras["w"]
        for eta in (0.0025, 0.02, 0.16):
            cfg["scenarios"]["eta"] = eta
            direct = pipeline.fit_selector(X, y, blocks, k, cfg, 7)
            cfg["scenarios"]["eta"] = 0.0
            L, U = calibration.with_margin(plain.intervals.L, plain.intervals.U, eta)
            assert np.array_equal(L, direct.intervals.L) and np.array_equal(U, direct.intervals.U)
            res, sets = calibration.select(L, U, w, k)
            assert res.best_regret == direct.result.best_regret and sets["minimax"] == direct.result.best_set
            assert sets["maximin"] == direct.extras["maximin_set"] and sets["midpoint"] == direct.extras["midpoint_set"]


def test_smallest_margin_and_coverage():
    assert calibration.smallest_margin([0.5, 0.7, 0.9, 0.95, 1, 1, 1, 1]) == calibration.GRID[2]
    assert calibration.smallest_margin([0.5] * 8) is None
    scen = np.array([[[0.0, 0.3]], [[0.2, 0.5]]])
    ok = calibration.inside(scen, *calibration.with_margin(np.array([[0.1, 0.35]]), np.array([[0.2, 0.4]]), 0.05))
    assert ok.tolist() == [[[False, True]], [[True, False]]]


# ---------------------------------------------------------------- the options in a whole fold

def fold(opts, inner=()):
    X, y, blocks = invented()
    cfg = config()
    tr, te = r24.exp.outer_splits(y, blocks, 5, 42)[0]
    return r24.run_fold((X, y, blocks), cfg, (tr, te, 0, 0, 42), list(inner), opts), cfg, (X, y, blocks), (tr, te)


def test_without_options_the_published_fold_function_gives_the_same_results():
    (out, record), cfg, (X, y, blocks), (tr, te) = fold({}, ["logreg"])
    plain = r24.exp.run_fold(X, y, blocks, tr, te, cfg, None, 0, 0, 42, True, r24.N_TEST, ["logreg"], cfg["data"]["traits"])
    assert repr(out) == repr(plain) and set(record) == {d["k"] for d in out[3]}


def test_the_ranking_is_added_and_the_other_selectors_stay_as_they_are():
    (out, record), *_ = fold({"upper": True}, ["logreg"])
    (plain, _), *_ = fold({}, ["logreg"])
    assert repr([r for r in out[0] if r["method"] != "upper"]) == repr(plain[0])
    assert {k: v for k, v in out[2].items() if "upper" not in k} == plain[2] and "k_star_upper_logreg" in out[2]
    for d in out[3]:
        U = record[d["k"]]["U"]
        assert tuple(d["methods"]["upper"]["groups"]) == r24.upper_ranking(U, np.full(len(U), 1 / len(U)), d["k"])


@pytest.mark.parametrize("opts", [{"relevance": "miller-madow"}, {"scenario_size": "test"}])
def test_options_are_undone_and_change_the_scenarios(opts):
    before = (pipeline.normalized_relevance, scenarios.normalized_relevance, stability.normalized_relevance,
              pipeline.build_intervals, scenarios.coefficient_components, r24.exp.fit_selector, r24.exp.METHODS)
    (_, changed), *_ = fold(opts)
    (_, plain), *_ = fold({})
    after = (pipeline.normalized_relevance, scenarios.normalized_relevance, stability.normalized_relevance,
             pipeline.build_intervals, scenarios.coefficient_components, r24.exp.fit_selector, r24.exp.METHODS)
    assert all(a is b for a, b in zip(before, after))
    assert any(not np.array_equal(changed[k]["train"], plain[k]["train"]) for k in plain)
    if "scenario_size" in opts:    # groups, representatives, pi and the held-out matrices stay as published
        assert all(np.array_equal(changed[k]["test"], plain[k]["test"]) for k in plain)
    with pytest.raises(ValueError):
        fold({next(iter(opts)): "other"})


# ---------------------------------------------------------------- the archived files

def test_tables_of_the_supplement_follow_from_the_archived_runs():
    """r24_supplement_tables.py gives the archived results/tables/r24_* files from results/r24/ and the archived
    runs of the main analysis and its variants (exp_*_folds.csv, _kstar.csv and _meta.json)."""
    for name, text in supplement.tables().items():
        assert (ROOT / "results/tables" / name).read_bytes() == text.encode("utf-8"), name


@pytest.mark.parametrize("script", ["r24_experiments.py", "r24_calibration.py"])
def test_an_archived_run_is_replaced_only_with_overwrite(script):
    """Both scripts stop before any computation if the run is already in results/r24/."""
    run = subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script)], capture_output=True, text=True)
    assert run.returncode == 2 and "results/r24 already holds" in run.stderr and "--overwrite" in run.stderr
