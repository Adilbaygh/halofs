"""Shared parts of the checks of version 1.1.0 on the real data (scripts/r24_*.py; peer review of December 2026).

No published module or file is changed: 06_experiments.py is imported as a module, and every option below is off by
default and is switched on by a temporary replacement inside the worker process, as in 20_iterative_cap.py.

Options (docs/RULES.md, rules 35-38)
  upper          (rule 35) the upper-bound ranking, UB-rank, as a sixth selector, named "upper" in the result files: the
                 k groups with the largest single-group upper score F_U({g}) = sum_j w_j u_jg, ties by group index; in
                 the outer folds and in the inner CV;
  try_rows       (rule 36) "first": the first non-missing value of the TRY rows of a binomial in file order, as
                 published; "median": the median over these rows; "median-names": the median over the rows of all TRY
                 binomials (accepted name and synonyms) of the eHALOPH species;
  relevance      (rule 37) "plugin": r_j = I(X_j;Y)/H(Y) as published; "miller-madow": both terms with the Miller-Madow
                 correction, clipped to [0, 1], wherever r_j is used (representatives, pi, training scenarios, held-out
                 matrices). mRMR and mRMR-G keep their own plug-in criterion;
  scenario_size  (rule 38) "train": scenarios from bootstrap samples of the training part, as published; "test": each of
                 the 30 resamples first draws a genus-level subsample of the training part with as many species as the
                 test part of the fold and then the genus bootstrap sample of this subsample. Groups, representatives
                 and pi still come from the whole training part, as for the held-out matrices.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")   # one thread per process; read when numpy is imported

import hashlib  # noqa: E402
import importlib  # noqa: E402
import warnings  # noqa: E402
from contextlib import ExitStack, contextmanager  # noqa: E402
from itertools import product  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
from _common import ROOT, load_config  # noqa: E402

from halofs import pipeline, scenarios, stability  # noqa: E402
from halofs.data import build  # noqa: E402
from halofs.data.taxonomy import merge_sources, normalize_name  # noqa: E402
from halofs.data.try_loader import TRAITS  # noqa: E402
from halofs.preprocessing import mask_extra  # noqa: E402
from halofs.relevance import entropy, fit_bins, mutual_information  # noqa: E402
from halofs.resampling import block_bootstrap  # noqa: E402

exp = importlib.import_module("06_experiments")
OUT = ROOT / "results/r24"
METHODS = [*exp.METHODS, "upper"]
N_TEST = 20      # bootstrap resamples of the test part, as in 06_experiments.py (--test-scenarios)


# ---------------------------------------------------------------- upper-bound ranking

def upper_ranking(U, w, k):
    """The k groups with the largest upper score F_U({g}) = sum_j w_j u_jg; ties go to the smaller group index."""
    order = np.argsort(-(np.asarray(w, dtype=float) @ np.asarray(U, dtype=float)), kind="stable")
    return tuple(sorted(int(g) for g in order[:k]))


def with_upper_ranking(plain):
    """interval_subsets of 06_experiments.py with the ranking added (representatives in group order)."""
    def subsets(fs, X, y, k, nb):
        chosen = upper_ranking(fs.intervals.U, fs.extras["w"], k)
        return {**plain(fs, X, y, k, nb), "upper": [int(fs.kept[fs.reps[g]]) for g in chosen]}
    return subsets


# ---------------------------------------------------------------- Miller-Madow correction

def miller_madow_information(xd, y):
    """I(X;Y) with each entropy corrected by (K - 1)/(2n), K the number of occupied cells (Miller, 1955)."""
    n, K = len(y), [len(np.unique(v, axis=0)) for v in (xd, y, np.column_stack([xd, y]))]
    return mutual_information(xd, y) + (K[0] + K[1] - K[2] - 1) / (2 * n)


def miller_madow_relevance(X, y, n_bins, bins=None):
    """relevance.normalized_relevance with the corrected information and the corrected class entropy."""
    H = entropy(y)
    if H <= 0:
        raise ValueError("H(Y) > 0 is required (at least two classes)")
    H += (len(np.unique(y)) - 1) / (2 * len(y))
    r = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        edges = bins[j] if bins is not None else fit_bins(X[:, j], n_bins)
        if edges.size == 0 or np.nanmin(X[:, j]) == np.nanmax(X[:, j]):
            continue
        r[j] = miller_madow_information(np.digitize(X[:, j], edges), y) / H
    return np.clip(r, 0.0, 1.0)


# ---------------------------------------------------------------- training scenarios of the size of the test part

def genus_subsample(blocks, y, size, rng, max_tries=100):
    """Rows of `size` species: whole genera in random order, without replacement; the last genus is cut at random to
    reach the size exactly. Redrawn until every class is present, as in block_bootstrap."""
    if not 1 <= size <= len(y):
        raise ValueError(f"size = {size}, but there are {len(y)} species")
    _, code = np.unique(blocks, return_inverse=True)
    rows = [np.flatnonzero(code == g) for g in range(code.max() + 1)]
    classes = np.unique(y)
    for _ in range(max_tries):
        idx = np.concatenate([rng.permutation(rows[g]) for g in rng.permutation(len(rows))])[:size]
        if np.array_equal(np.unique(y[idx]), classes):
            return idx
    raise RuntimeError("No subsample containing all classes was found")


def subsampled_intervals(size):
    """scenarios.build_intervals with a genus subsample of `size` species before every bootstrap sample."""
    def build_intervals(X, y, blocks, reps, pi, n_resamples, imputers, extra_mask, eta, n_bins, seed=0, ablate=()):
        rng = np.random.default_rng(seed)
        mats, meta = [], []
        for b in range(n_resamples):
            sub = genus_subsample(blocks, y, size, rng)
            idx = sub[block_bootstrap(blocks[sub], y[sub], rng)]
            for imp, frac in product(imputers, extra_mask):
                Xs = mask_extra(X[idx], frac, rng)
                mats.append(scenarios.scenario_coefficients(Xs, y[idx], reps, pi, imp, n_bins, seed + b, ablate))
                meta.append({"resample": b, "imputer": imp, "extra_mask": frac})
        S = np.stack(mats)
        return scenarios.IntervalModel(np.maximum(0.0, S.min(axis=0) - eta), np.minimum(1.0, S.max(axis=0) + eta), S, meta)
    return build_intervals


# ---------------------------------------------------------------- TRY rows of a species

def _median_over(traits, group):
    """Every row gets the median of its group, so the first value taken later by merge_sources is this median."""
    cols = [c for c in TRAITS if c in traits]
    return traits.assign(**traits.groupby(group)[cols].transform("median"))


def merge_row_median(traits, labels, name_index=None):
    return merge_sources(_median_over(traits, traits["species"].map(normalize_name)), labels, name_index)


def merge_name_median(traits, labels, name_index):
    key = traits["species"].map(normalize_name)
    return merge_sources(_median_over(traits, key.map(name_index).fillna(key)), labels, name_index)


MERGE = {"first": merge_sources, "median": merge_row_median, "median-names": merge_name_median}


def load(variant="main", try_rows="first"):
    """Data set of 06_experiments.py --variant <variant> --repeats 3: configuration, (X, y, blocks) and the outer
    splits (tr, te, rep, fold, fold seed)."""
    cfg, v = load_config("configs/default.yaml"), dict(exp.VARIANTS[variant])
    if "cap" in v:
        cfg["data"]["max_plausible_mM"] = v.pop("cap")
    with warnings.catch_warnings(), mock.patch.object(build, "merge_sources", MERGE[try_rows]):
        warnings.simplefilter("ignore")
        X, y, blocks = build.to_arrays(build.build_dataset(ROOT, cfg, verbose=False, **v), cfg)
    splits = [(tr, te, rep, fold, cfg["seed"] + 100 * rep + fold) for rep in range(3) for fold, (tr, te)
              in enumerate(exp.outer_splits(y, blocks, cfg["evaluation"]["outer_splits"], cfg["seed"] + rep))]
    return cfg, (X, y, blocks), splits


# ---------------------------------------------------------------- switching the options on

def cached(function):
    """The same function with its results kept by the content of the arguments. Speed only: the budgets of a fold use
    the same samples, and the selectors and the random draws often give the same subset."""
    kept = {}

    def part(a):
        if isinstance(a, np.ndarray):
            return a.shape, a.dtype.str, hashlib.sha256(a.tobytes()).digest()
        return tuple(a) if isinstance(a, list) else a

    def run(*args, **kwargs):
        key = (*map(part, args), *((name, part(v)) for name, v in sorted(kwargs.items())))
        if key not in kept:
            kept[key] = function(*args, **kwargs)
        return kept[key]
    return run


@contextmanager
def options(n_train, n_test, upper=False, relevance="plugin", scenario_size="train"):
    """The functions of 06_experiments.py with the chosen options, for one outer fold of n_train and n_test species.

    Yields {k: bounds, training scenarios and held-out matrices of the outer fit}. All replacements are undone on exit.
    """
    record = {}
    plain_heldout, plain_fit = exp.heldout_scenarios, exp.fit_selector

    def heldout(fs, *args, **kwargs):
        scen = plain_heldout(fs, *args, **kwargs)
        record[fs.k] = {"L": fs.intervals.L, "U": fs.intervals.U, "train": fs.intervals.scenarios, "test": scen}
        return scen

    def sized_fit(X, y, blocks, k, cfg, seed=0):
        # outer fit: as many species as the test part; inner fit: as many as the inner validation part
        size = n_test if len(X) == n_train else n_train - len(X)
        with mock.patch.object(pipeline, "build_intervals", subsampled_intervals(size)):
            return plain_fit(X, y, blocks, k, cfg, seed)

    with ExitStack() as on:
        on.enter_context(mock.patch.object(scenarios, "coefficient_components", cached(scenarios.coefficient_components)))
        on.enter_context(mock.patch.multiple(exp, evaluate_subset=cached(exp.evaluate_subset), heldout_scenarios=heldout))
        if upper:
            on.enter_context(mock.patch.multiple(exp, METHODS=METHODS,
                                                 interval_subsets=with_upper_ranking(exp.interval_subsets)))
        if relevance == "miller-madow":
            for module in (pipeline, scenarios, stability):
                on.enter_context(mock.patch.object(module, "normalized_relevance", miller_madow_relevance))
        elif relevance != "plugin":
            raise ValueError(f"unknown relevance: {relevance}")
        if scenario_size == "test":
            on.enter_context(mock.patch.object(exp, "fit_selector", sized_fit))
        elif scenario_size != "train":
            raise ValueError(f"unknown scenario size: {scenario_size}")
        yield record


def run_fold(data, cfg, split, inner_clfs, opts):
    """run_fold of 06_experiments.py with the options; returns its six results and the record of the outer fits."""
    X, y, blocks = data
    tr, te, rep, fold, seed = split
    with warnings.catch_warnings(), options(len(tr), len(te), **opts) as record:
        warnings.simplefilter("ignore")
        out = exp.run_fold(X, y, blocks, tr, te, cfg, None, rep, fold, seed, bool(inner_clfs), N_TEST, inner_clfs,
                           cfg["data"]["traits"])
    return out, record
