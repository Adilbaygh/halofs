"""Synthetic data for testing the pipeline. Not for biological conclusions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n: int = 300, p: int = 6, n_classes: int = 3, missing: float = 0.15,
                   n_genera: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, n)
    latent = rng.normal(size=(n, 3)) + y[:, None] * np.array([0.9, 0.0, 0.5])
    mix = np.array([[1, 0, 0], [0.9, 0.2, 0], [0, 1, 0], [0, 0.8, 0.3], [0, 0, 1], [0.3, 0, 0.9]])
    X = np.exp(latent @ mix[:p].T * 0.5 + rng.normal(scale=0.3, size=(n, p)))
    X[rng.random(X.shape) < missing] = np.nan
    cols = [f"x{j+1}" for j in range(p)]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "species", [f"Genus{g} sp{i}" for i, g in enumerate(rng.integers(0, n_genera, n))])
    df["genus"] = df["species"].str.split(" ").str[0]
    df["label"] = y
    return df
