"""Matching of taxonomic names (TRY <-> eHALOPH <-> project species list)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def normalize_name(name: str) -> str:
    """Simple normalization: remove authors, var./subsp. and extra whitespace.

    A hybrid written with the multiplication sign or a separate x keeps its epithet
    ("Genus x epithet", RULES.md, rule 29); none of them is matched in the published data.
    TODO: match synonyms against an external name list such as WCVP/WFO.
    """
    if not isinstance(name, str):
        return ""
    s = re.sub(r"\s+", " ", name.replace("\u00d7", " x ").strip())
    parts = s.split(" ")
    n = 3 if len(parts) >= 3 and parts[1].lower() == "x" else 2
    return " ".join(parts[:n]).capitalize() if len(parts) >= 2 else s.capitalize()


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
    # Row order of the analysis tables: numpy's quicksort of the match type, as in the published runs.
    # pandas sorts a text column with another, stable routine when pyarrow is installed, which would give
    # another row order and so other random masks (RULES.md, rule 29).
    t = t.iloc[np.argsort(t["match"].to_numpy(dtype=object), kind="quicksort")]
    # If several TRY names map to one eHALOPH species, the one found by accepted name is kept, otherwise
    # the alphabetically first of those found by synonym; the rows keep the order above
    kept = t.sort_values(["match", "key"], kind="stable").drop_duplicates("eh_species").index
    t = t[t.index.isin(kept)]
    l = labels.rename(columns={"species": "eh_species"})
    l = l.drop(columns=[c for c in ("genus", "family") if c in l.columns and c in t.columns])
    merged = t.merge(l, on="eh_species", how="inner")
    merged["genus"] = merged["eh_species"].map(genus_of)
    return merged.reset_index(drop=True)
