"""A fixed ablation budget can be infeasible; other selector errors must be visible."""
import importlib
from pathlib import Path

import numpy as np
import pytest


def test_ablation_skips_only_infeasible_budgets(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    ablation = importlib.import_module("13_ablation_fixed")

    def failing_selector(*args):
        raise ValueError("invalid selector input")

    monkeypatch.setattr(ablation, "n_groups", lambda *args: 2)
    monkeypatch.setattr(ablation, "fit_selector", failing_selector)
    args = (np.ones((6, 2)), np.arange(6) % 3, np.arange(6), np.arange(3),
            np.arange(3, 6), {"selection": {}}, 2, 1, 42)
    with pytest.warns(RuntimeWarning, match="rep=2, fold=1, k=3, m=2"):
        assert ablation.one(*args, [3], 1) == []
    with pytest.raises(ValueError, match="rep=2, fold=1, k=2.*invalid selector input"):
        ablation.one(*args, [2], 1)
