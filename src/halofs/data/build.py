"""TRY + eHALOPH -> analysis table (main analysis and sensitivity variants)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .ehaloph_loader import load_ehaloph, synonym_index
from .labels import assign_labels
from .taxonomy import merge_sources
from .try_loader import load_try


def build_dataset(root: Path, cfg: dict, ssd: str | None = None,
                  units: list[str] | None = None, mode: str | None = None,
                  verbose: bool = True, thresholds: list[float] | None = None,
                  exclude_synonym: bool = False) -> pd.DataFrame:
    """thresholds -- class thresholds (default: cfg labels.thresholds); exclude_synonym=True --
    only species matched by their accepted name (those found through a synonym are excluded)."""
    d = cfg["data"]
    traits = load_try(root / d["try_file"], ssd=ssd or d.get("try_ssd", "observed"))
    labels = load_ehaloph(root / d["ehaloph_file"], mode or d.get("ehaloph_mode", "range"),
                          units or d.get("ehaloph_units"),
                          max_plausible_mM=d.get("max_plausible_mM", 5400),
                          max_plausible_native=d.get("max_plausible_native"))
    merged = merge_sources(traits, labels, synonym_index(labels)).dropna(subset=["L"])
    if exclude_synonym:
        merged = merged[merged["match"] == "name"]
    ds = assign_labels(merged, thresholds or cfg["labels"]["thresholds"])
    ds = ds.drop(columns=[c for c in ("class_set", "synonyms", "units") if c in ds.columns])
    if verbose:
        print(f"  matched {len(merged)} (via synonym: {(merged.match == 'synonym').sum()}), "
              f"labelled {len(ds)}, classes {ds['label'].value_counts().sort_index().to_dict()}")
    return ds.reset_index(drop=True)


def to_arrays(ds: pd.DataFrame, cfg: dict):
    d = cfg["data"]
    X = ds[d["traits"]].to_numpy(dtype=float)
    y = np.unique(ds[d["label_column"]].to_numpy(), return_inverse=True)[1]
    blocks = ds[d["block_column"]].to_numpy()
    return X, y, blocks
