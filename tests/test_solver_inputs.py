"""Input checks of the solvers (RULES.md, rule 26): invalid boxes, weights or subsets raise ValueError."""
import numpy as np
import pytest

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


@pytest.mark.parametrize("tol", [np.nan, np.inf, -1e-6])
def test_invalid_solver_tolerance(tol):
    with pytest.raises(ValueError, match="tol"):
        solve_minimax_regret(L, U, W, 2, tol=tol)


@pytest.mark.parametrize("g", [0.5, True, "0"])
def test_invalid_group_index_type(g):
    with pytest.raises(ValueError, match="integer group indices"):
        regret_of((g,), L, U, W, 2)
