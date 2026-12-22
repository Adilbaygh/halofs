"""Section 4: outer cross-validation grouped by genus, and the classifiers."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..preprocessing import apply_log, log_transform_mask, make_imputer
from .metrics import balanced_accuracy, macro_f1


def make_classifier(name: str, seed: int = 0):
    """Main: regularized multiclass logistic model; additional: random forest."""
    if name == "logreg":
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed)
    else:
        raise ValueError(name)
    return make_pipeline(make_imputer("median"), StandardScaler(), clf)


def outer_splits(y: np.ndarray, blocks: np.ndarray, n_splits: int, seed: int = 0):
    """No species or genus is in the training and the test part at the same time."""
    n_splits = min(n_splits, len(np.unique(blocks)), np.bincount(y).min() if y.min() >= 0 else n_splits)
    cv = StratifiedGroupKFold(n_splits=max(2, n_splits), shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, blocks))


def evaluate_subset(X_tr, y_tr, X_te, y_te, features: list[int], clf_name: str = "logreg",
                    seed: int = 0, log: bool = True, skew_threshold: float = 1.0) -> dict:
    """Train the classifier on the selected traits and evaluate it on the test part.

    log=True: the rule used in the selector is also applied to the classifier input -- traits that
    are positive with |skewness| > skew_threshold in the training part are log-transformed, and the
    same mask is applied to the test part (test data are not used to determine the mask).
    This is followed by median imputation and standardization (the make_classifier pipeline).
    The columns keep the order of `features`, the selector's output order. Logistic regression does not
    depend on it; the random forest does, through its feature subsampling, so the same traits in another order
    can give a slightly different RF score (RULES.md, rule 27).
    """
    A_tr, A_te = X_tr[:, features], X_te[:, features]
    if log:
        mask = log_transform_mask(A_tr, skew_threshold)
        A_tr, A_te = apply_log(A_tr, mask), apply_log(A_te, mask)
    clf = make_classifier(clf_name, seed).fit(A_tr, y_tr)
    pred = clf.predict(A_te)
    classes = np.unique(y_tr)
    return {"BA": balanced_accuracy(y_te, pred, classes),
            "MacroF1": macro_f1(y_te, pred, classes),
            "support": {int(c): int((y_te == c).sum()) for c in classes},
            "pred": np.asarray(pred).tolist()}   # predictions for the test species (reproducibility package)
