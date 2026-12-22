"""Input checks of the solvers and of the held-out evaluation (RULES.md, rule 26): invalid boxes, scenarios,
weights, budgets, tolerances or subsets raise ValueError."""
import numpy as np
import pytest

from halofs.evaluation.heldout import box_coverage, heldout_regret
from halofs.optimization.coverage import feasible_sets
from halofs.optimization.minimax import regret_of, solve_maximin, solve_midpoint, solve_minimax_regret

L = np.array([[0.1, 0.2, 0.0], [0.0, 0.3, 0.1]])
U = np.array([[0.4, 0.5, 0.2], [0.2, 0.6, 0.3]])
W = np.array([0.5, 0.5])


def test_valid_inputs_still_solve():
    res = solve_minimax_regret(L, U, W, 2)
    assert res.best_regret >= 0
    assert solve_maximin(L, W, 2)[0] in res.sets and solve_midpoint(L, U, W, 2)[0] in res.sets
    assert regret_of((1,), L, U, W, 2) >= 0  # fewer than k groups, as for some mRMR subsets


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_bounds_are_rejected(bad):
    for lo, hi in ((L.copy(), U), (L, U.copy())):
        (lo if lo is not L else hi)[0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            solve_minimax_regret(lo, hi, W, 2)
        with pytest.raises(ValueError, match="finite"):
            solve_midpoint(lo, hi, W, 2)
    lo = L.copy()
    lo[1, 2] = bad
    with pytest.raises(ValueError, match="finite"):
        solve_maximin(lo, W, 2)


@pytest.mark.parametrize("w", [[0.5, 0.6], [1.5, -0.5], [1.0], [0.5, np.nan], [1 / 3, 1 / 3, 1 / 3]])
def test_invalid_weights_are_rejected(w):
    for call in (lambda: solve_minimax_regret(L, U, w, 2), lambda: solve_maximin(L, w, 2),
                 lambda: solve_midpoint(L, U, w, 2), lambda: regret_of((0, 1), L, U, w, 2)):
        with pytest.raises(ValueError, match="weights"):
            call()


@pytest.mark.parametrize("S", [(0, 1, 2), (0, 0), (3,), (-1,)])
def test_invalid_subsets_are_rejected(S):
    with pytest.raises(ValueError, match="distinct groups"):
        regret_of(S, L, U, W, 2)


def test_interval_calls_require_upper_bounds():
    for call in (lambda: solve_minimax_regret(L, None, W, 2), lambda: solve_midpoint(L, None, W, 2),
                 lambda: regret_of((0, 1), L, None, W, 2)):
        with pytest.raises(ValueError, match="U is required"):
            call()
    assert solve_maximin(L, W, 2)[0] in solve_minimax_regret(L, U, W, 2).sets


@pytest.mark.parametrize("tol", [np.nan, np.inf, -1e-6, True, np.bool_(False), "0"])
def test_invalid_solver_tolerance(tol):
    with pytest.raises(ValueError, match="tol"):
        solve_minimax_regret(L, U, W, 2, tol=tol)


@pytest.mark.parametrize("m,k", [(3, True), (True, 1), (3, np.bool_(True)), (3, 2.0), (3.0, 2), (3, "2")])
def test_budget_and_group_count_must_be_integers(m, k):
    with pytest.raises(ValueError, match="integers"):
        feasible_sets(m, k)
    if type(m) is int:   # the budget k of a solver call
        with pytest.raises(ValueError, match="integers"):
            solve_minimax_regret(L, U, W, k)
    assert feasible_sets(np.int64(3), np.int32(2)) == feasible_sets(3, 2)


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0, 0)])
def test_empty_bounds_are_rejected(shape):
    with pytest.raises(ValueError, match="at least one row"):
        solve_minimax_regret(np.zeros(shape), np.zeros(shape), np.full(shape[0], 1 / max(shape[0], 1)), 1)


SC = np.stack([U, (L + U) / 2])   # two held-out scenario matrices, B x p x m


def test_heldout_regret_valid_and_empty_selection():
    mean, worst = heldout_regret(SC, (1,), 1, W)
    assert 0 <= mean <= worst
    assert heldout_regret(SC, (np.int64(1), 2), 2, W)[0] >= 0
    for S in (None, ()):   # no selection: NaN, as in the published results
        assert all(np.isnan(heldout_regret(SC, S, 2, W)))


@pytest.mark.parametrize("bad", ["nan", "inf", "above_one", "negative", "two_dims", "empty"])
def test_heldout_scenarios_are_checked(bad):
    sc = SC.copy()
    if bad in ("nan", "inf"):
        sc[0, 0, 0] = np.nan if bad == "nan" else np.inf
    elif bad == "above_one":
        sc[1, 1, 2] = 1.5
    elif bad == "negative":
        sc[0, 1, 0] = -0.1
    elif bad == "two_dims":
        sc = sc[0]
    else:
        sc = sc[:0]
    with pytest.raises(ValueError, match="scenario"):
        heldout_regret(sc, (0,), 1, W)
    with pytest.raises(ValueError, match="scenario"):
        box_coverage(sc, L, U)


@pytest.mark.parametrize("S,k", [((True,), 1), ((0, 0), 2), ((3,), 1), ((-1,), 1), ((0, 1), 1), ((0.0,), 1),
                                 ((0,), True), ((0,), 4)])
def test_heldout_subset_and_budget_are_checked(S, k):
    with pytest.raises(ValueError):
        heldout_regret(SC, S, k, W)


@pytest.mark.parametrize("w", [[0.5, 0.6], [1.0], [0.5, np.nan], [1.5, -0.5]])
def test_heldout_weights_are_checked(w):
    with pytest.raises(ValueError, match="weights"):
        heldout_regret(SC, (0,), 1, w)


def test_box_coverage_checks_the_box_and_tolerance():
    assert box_coverage(SC, L, U)["frac_inside"] == 1.0
    for lo, hi in ((U, L), (L[:, :2], U[:, :2]), (L - 0.5, U), (L, U + 1)):
        with pytest.raises(ValueError, match="L and U|0 <= L"):
            box_coverage(SC, lo, hi)
    lo = L.copy()
    lo[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        box_coverage(SC, lo, U)
    for tol in (True, -1.0, np.nan):
        with pytest.raises(ValueError, match="tol"):
            box_coverage(SC, L, U, tol=tol)


@pytest.mark.parametrize("g", [0.5, True, "0"])
def test_invalid_group_index_type(g):
    with pytest.raises(ValueError, match="integer group indices"):
        regret_of((g,), L, U, W, 2)
