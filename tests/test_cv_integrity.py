"""Regression tests for the experimental scripts using only synthetic inputs."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def experiments(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("06_experiments")


def test_ari_uses_only_retained_traits(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    syn = importlib.import_module("09_synthetic_correlated")
    # Indices in groups refer to the filtered array; true groups use the original indices.
    kept = [0, 2, 3, 4, 5, 8, 9, 11]
    assert syn.grouping_ari(kept, [[0, 1], [2, 3, 4], [5], [6, 7]]) == 1.0
    assert syn.grouping_ari(kept, [[0, 2], [1, 3, 4], [5], [6, 7]]) < 1.0
    assert syn.grouping_ari(range(12), syn.TRUE_GROUPS) == 1.0
    with pytest.raises(ValueError, match="cover"):
        syn.grouping_ari(kept, [[0, 1], [2, 3, 4], [5]])
    with pytest.raises(ValueError, match="partition"):
        syn.grouping_ari(kept, [[0, 1], [2, 3, 4], [5, 6], [6, 7]])


def test_outer_fold_does_not_silently_skip_selector_failure(experiments, monkeypatch):
    def bad_selector(*args):
        raise ValueError("bad input")

    monkeypatch.setattr(experiments, "fit_groups", lambda *args: (np.arange(1), None, None, [[0]]))
    monkeypatch.setattr(experiments, "fit_selector", bad_selector)
    with pytest.raises(ValueError, match="rep=2, fold=1, k=1.*bad input"):
        experiments.run_fold(np.ones((6, 1)), np.arange(6) % 3, np.arange(6),
                             np.arange(3), np.arange(3, 6), {"selection": {"n_bins": 4}},
                             [1], 2, 1, 42, False, 1, ["logreg"], ["trait"])


@pytest.mark.parametrize("private", [False, True])
def test_fold_files_use_row_ids_only(experiments, monkeypatch, tmp_path, private):
    cfg = experiments.load_config(ROOT / "configs/default.yaml")
    cfg["data"]["traits"] = ["a", "b", "c"]
    cfg["selection"]["B_baseline"] = 2
    cfg["scenarios"].update(n_resamples=1, imputers=["median"], extra_mask=[0.0])
    cfg["evaluation"].update(classifiers=["logreg"], outer_splits=2)
    ds = pd.DataFrame(np.random.default_rng(12).random((90, 3)), columns=cfg["data"]["traits"])
    ds["eh_species"] = [f"Confidential name {i}" for i in range(len(ds))]
    ds["genus"] = np.arange(len(ds)) // 3
    ds["label"] = np.arange(len(ds)) % 3
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    monkeypatch.setattr(experiments, "load_config", lambda *args: cfg)
    monkeypatch.setattr(experiments, "build_dataset", lambda *args, **kwargs: ds)
    args = ["06_experiments.py", "--repeats", "1", "--jobs", "1", "--no-inner",
            "--test-scenarios", "1", "--tag", "tau0.3"]
    monkeypatch.setattr(sys, "argv", args + (["--private-species"] if private else []))
    experiments.main()

    tables = tmp_path / "results/tables"
    pred = pd.read_csv(tables / "exp_tau0.3_predictions.csv")
    assert list(pred.columns) == ["rep", "fold", "k", "method", "clf", "row", "y_true", "y_pred"]
    splits = json.loads((tables / "exp_tau0.3_splits.json").read_text(encoding="utf-8"))
    assert len(splits) == 2
    for s in splits:
        assert set(s) == {"rep", "fold", "seed", "test_rows", "inner_test_rows"}
        assert set(s["test_rows"]) == set(pred.loc[pred.fold == s["fold"], "row"])
    assert sorted(i for s in splits for i in s["test_rows"]) == list(range(len(ds)))
    assert all("Confidential name" not in f.read_text(encoding="utf-8") for f in tables.iterdir())
    mapping = tmp_path / "data/interim/tau0.3/fold_species_names.json"
    assert mapping.exists() == private
    if private:
        assert json.loads(mapping.read_text(encoding="utf-8")) == {str(i): v for i, v in enumerate(ds["eh_species"])}


def test_private_map_cannot_escape_interim(experiments, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["06_experiments.py", "--private-species", "--tag", "../../results"])
    with pytest.raises(SystemExit) as exc:
        experiments.main()
    assert exc.value.code == 2
