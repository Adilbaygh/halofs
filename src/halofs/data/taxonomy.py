"""Matching of taxonomic names (TRY <-> eHALOPH <-> project species list)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def normalize_name(name: str) -> str:
    """Simple normalization: remove authors, var./subsp. and extra whitespace.

    TODO: match synonyms against an external name list such as WCVP/WFO.
    """
    if not isinstance(name, str):
        return ""
    s = re.sub(r"\s+", " ", name.strip())
    parts = s.split(" ")
    return " ".join(parts[:2]).capitalize() if len(parts) >= 2 else s.capitalize()


def genus_of(name: str) -> str:
    """Taxonomic block gamma_i: the genus."""
    return normalize_name(name).split(" ")[0]


def merge_sources(traits: pd.DataFrame, labels: pd.DataFrame,
                  name_index: dict[str, str] | None = None) -> pd.DataFrame:
    """Intersection of TRY and eHALOPH; each species stays a single row.

    name_index -- any name in eHALOPH (accepted or synonym) -> eHALOPH species name
    (ehaloph_loader.synonym_index). A TRY name is looked up first by accepted name, then by
    synonym; the route by which it was found is recorded in the `match` column.
    """
    t = traits.assign(key=traits["species"].map(normalize_name))
    t = t.groupby("key", as_index=False).first()  # var./subsp. -> species: first non-missing value per column, in file order
    idx = name_index or {normalize_name(s): s for s in labels["species"]}
    accepted = set(labels["species"])
    t["eh_species"] = t["key"].map(idx)
    t["match"] = np.where(t["key"].isin(accepted), "name",
                          np.where(t["eh_species"].notna(), "synonym", None))
    t = t.dropna(subset=["eh_species"])
    # If several TRY names map to one eHALOPH species, the one found by accepted name is kept
    t = t.sort_values("match").drop_duplicates("eh_species")
    l = labels.rename(columns={"species": "eh_species"})
    l = l.drop(columns=[c for c in ("genus", "family") if c in l.columns and c in t.columns])
    merged = t.merge(l, on="eh_species", how="inner")
    merged["genus"] = merged["eh_species"].map(genus_of)
    return merged.reset_index(drop=True)
