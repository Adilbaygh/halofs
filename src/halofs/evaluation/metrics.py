"""Balanced accuracy (BA), macro-F1 (kept in the fold files; not reported) and the inner-CV choice of k* (Section 4)."""

from __future__ import annotations

import numpy as np


def _confusion(y_true, y_pred, classes):
    tp = np.array([np.sum((y_true == c) & (y_pred == c)) for c in classes], dtype=float)
    fn = np.array([np.sum((y_true == c) & (y_pred != c)) for c in classes], dtype=float)
    fp = np.array([np.sum((y_true != c) & (y_pred == c)) for c in classes], dtype=float)
    return tp, fn, fp


def balanced_accuracy(y_true, y_pred, classes=None) -> float:
    """Balanced accuracy (Section 4): BA = (1/C) sum_c TP_c / (TP_c + FN_c)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true) if classes is None else classes
    tp, fn, _ = _confusion(y_true, y_pred, classes)
    return float(np.mean(np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)))


def macro_f1(y_true, y_pred, classes=None) -> float:
    """Macro-F1, kept in the fold files (not reported in the manuscript).

    MacroF1 = (1/C) sum_c 2TP_c / (2TP_c + FP_c + FN_c).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred])) if classes is None else classes
    tp, fn, fp = _confusion(y_true, y_pred, classes)
    den = 2 * tp + fp + fn
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)))


def select_k(ba_inner: dict[int, float], delta_acc: float) -> int:
    """Inner-CV choice of k* (Section 4): k* = min{k : BA_inner(k) >= max_h BA_inner(h) - delta_acc}."""
    best = max(ba_inner.values())
    return min(k for k, v in ba_inner.items() if v >= best - delta_acc)
