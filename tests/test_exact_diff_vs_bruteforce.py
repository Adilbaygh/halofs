"""Theorem 1 and Corollary 1: eqs. (10) and (11) compared with enumeration of the interval box vertices."""
import numpy as np
import pytest

from halofs.optimization import exact_difference, separate_difference, solve_minimax_regret
from halofs.optimization.brute_force import brute_difference, brute_regrets
from halofs.optimization.coverage import feasible_sets


def random_box(rng, p, m):
    a, b = rng.random((p, m)), rng.random((p, m))
    return np.minimum(a, b), np.maximum(a, b)


@pytest.mark.parametrize("seed", range(25))
def test_exact_difference_matches_vertices(seed):
    rng = np.random.default_rng(seed)
    p, m = (3, 4) if seed % 2 else (4, 3)
    L, U = random_box(rng, p, m)
    w = rng.dirichlet(np.ones(p))
    k = 1 + seed % (m - 1)
    for S in feasible_sets(m, k):
        for T in feasible_sets(m, k):
            d = exact_difference(S, T, L, U, w)
            assert d == pytest.approx(brute_difference(S, T, L, U, w), abs=1e-12)
            assert separate_difference(S, T, L, U, w) <= d + 1e-12   # separate (conservative) bound
        assert exact_difference(S, S, L, U, w) == 0.0                 # D(S,S)=0


@pytest.mark.parametrize("seed", range(10))
def test_regret_matches_vertices(seed):
    rng = np.random.default_rng(100 + seed)
    L, U = random_box(rng, 3, 4)
    w = rng.dirichlet(np.ones(3))
    res = solve_minimax_regret(L, U, w, 2)
    np.testing.assert_allclose(res.regrets, brute_regrets(L, U, w, 2), atol=1e-12)
    assert np.all(res.regrets >= 0)
