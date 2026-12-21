import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

from halofs.data.labels import possible_classes
from halofs.evaluation import balanced_accuracy, macro_f1, nogueira_stability, select_k
from halofs.relevance import normalized_relevance


def test_ba_f1_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    assert balanced_accuracy(y, p) == pytest.approx(balanced_accuracy_score(y, p))
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro"))


def test_nogueira_perfect_and_undefined():
    Z = np.array([[1, 1, 0, 0]] * 5)
    assert nogueira_stability(Z) == pytest.approx(1.0)
    assert np.isnan(nogueira_stability(np.ones((3, 4))))


def test_select_k_rule():
    assert select_k({1: 0.70, 2: 0.79, 3: 0.80}, 0.02) == 2


def test_possible_classes_eq1():
    assert possible_classes(1.0, 2.0, [5.0, 10.0]) == {1}
    assert possible_classes(4.0, 6.0, [5.0, 10.0]) == {1, 2}
    assert possible_classes(12.0, np.inf, [5.0, 10.0]) == {3}


def test_relevance_bounds():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    X = np.column_stack([y + rng.normal(0, 0.1, 300), rng.normal(size=300)])
    r = normalized_relevance(X, y, 4)
    assert 0 <= r[1] < r[0] <= 1
