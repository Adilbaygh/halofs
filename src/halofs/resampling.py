"""Resampling by taxonomic blocks (Section 2.2): a species/genus is never split."""

from __future__ import annotations

import numpy as np


def block_bootstrap(blocks: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                    max_tries: int = 100) -> np.ndarray:
    """Draw blocks with replacement; checks that all classes are present."""
    uniq = np.unique(blocks)
    classes = np.unique(y)
    pos = {b: np.flatnonzero(blocks == b) for b in uniq}
    for _ in range(max_tries):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pos[b] for b in chosen])
        if np.array_equal(np.unique(y[idx]), classes):
            return idx
    raise RuntimeError("No resample containing all classes was found")
