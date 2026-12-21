"""Bound of eq. (12) and the zero-width case."""
import numpy as np
import pytest

from halofs.optimization import regret_upper_bound, solve_midpoint, solve_minimax_regret
from halofs.optimization.minimax import regret_of


@pytest.mark.parametrize("seed", range(20))
def test_bound_eq12(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.random((5, 6)), rng.random((5, 6))
    L, U = np.minimum(a, b), np.maximum(a, b)
    w = np.full(5, 0.2)
    res = solve_minimax_regret(L, U, w, 3)
    S_mid, _ = solve_midpoint(L, U, w, 3)
    assert 0 <= res.best_regret <= regret_of(S_mid, L, U, w, 3) + 1e-12
    assert regret_of(S_mid, L, U, w, 3) <= regret_upper_bound(L, U, w) + 1e-12


def test_zero_width_nominal_regret_zero():
    rng = np.random.default_rng(0)
    A = rng.random((4, 5))
    res = solve_minimax_regret(A, A, np.full(4, 0.25), 2)
    assert res.best_regret == pytest.approx(0.0)
    assert res.certificate >= 0


def test_pairwise_spearman_ignores_missing():
    import numpy as np
    from halofs.grouping import pairwise_spearman_abs
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    X = np.column_stack([x, x + 0.1 * rng.normal(size=200)])
    X[rng.random(200) < 0.5, 0] = np.nan
    assert pairwise_spearman_abs(X)[0, 1] > 0.9


def test_corrected_ttest_wider_than_naive():
    import numpy as np
    from scipy import stats
    from halofs.evaluation.stats import corrected_ttest
    d = np.random.default_rng(1).normal(0.02, 0.05, 15)
    _, p = corrected_ttest(d, 280, 70)
    assert p > stats.ttest_1samp(d, 0).pvalue


def test_heldout_regret_zero_for_best_set():
    import numpy as np
    from halofs.evaluation.heldout import heldout_regret
    A = np.array([[[0.9, 0.1, 0.0], [0.8, 0.2, 0.1]]])
    w = np.array([0.5, 0.5])
    assert heldout_regret(A, (0,), 1, w)[0] == 0.0
    assert heldout_regret(A, (2,), 1, w)[0] > 0
