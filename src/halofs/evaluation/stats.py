"""Corrected t-test for comparing repeated cross-validation results.

A plain Wilcoxon or t-test treats the folds as independent, but the training
parts overlap, so the variance is underestimated and the p-value comes out too
small. The Nadeau and Bengio (2003) correction (for r x K repeated CV, following
Bouckaert and Frank, 2004):

    t = mean(d) / sqrt((1/J + n_te/n_tr) * var(d)),  df = J - 1,

with J the number of non-missing fold differences (J = rK when every fold contributes).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def corrected_ttest(d: np.ndarray, n_train: float, n_test: float, mu0: float = 0.0,
                    alternative: str = "two-sided") -> tuple[float, float]:
    d = np.asarray(d, dtype=float) - mu0
    d = d[~np.isnan(d)]
    J = len(d)
    var = d.var(ddof=1)
    if J < 2 or var == 0:
        return float("nan"), float("nan")
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    if alternative == "greater":
        p = stats.t.sf(t, J - 1)
    elif alternative == "less":
        p = stats.t.cdf(t, J - 1)
    else:
        p = 2 * stats.t.sf(abs(t), J - 1)
    return float(t), float(p)
