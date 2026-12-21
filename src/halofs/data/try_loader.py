"""TRY File Archive No 81 (Diaz et al., 2022) -- 6 species-level traits.

The downloaded archive (for example, data/raw/Try2026..._Dataset.zip) is read directly:
the Dataset/Species_mean_traits.xlsx inside it (46 047 rows, 32 columns).
References.xlsx is not needed by the model.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

SPECIES_COL = "Species name standardized against TPL"
MEMBER = "Dataset/Species_mean_traits.xlsx"

# Internal name -> TRY 81 column. TRY 81 has three SSD columns (SSD_VARIANTS); two are compared:
#   "SSD observed"  -- measured values only (9 284 rows); the mask m_ij is then correct.
#   "SSD combined"  -- measured + imputed by TRY (11 350 rows).
# Only "combined" yields the 2 214 rows with all 6 traits present, but an imputed value
# would then count as "observed" in the observed fraction q_j. Main model: observed.
TRAITS = {
    "plant_height": "Plant height (m)",
    "stem_density": "SSD observed (mg/mm3)",
    "leaf_area": "Leaf area (mm2)",
    "lma": "LMA (g/m2)",
    "leaf_n": "Nmass (mg/g)",
    "seed_mass": "Diaspore mass (mg)",
}
SSD_VARIANTS = {"observed": "SSD observed (mg/mm3)",
                "imputed": "SSD imputed (mg/mm3)",
                "combined": "SSD combined (mg/mm3)"}


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return pd.read_excel(io.BytesIO(z.read(MEMBER)))
    if path.suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_try(path: str | Path, ssd: str = "observed",
             trait_columns: dict[str, str] | None = None) -> pd.DataFrame:
    """DataFrame with columns [species, genus, family, <6 traits>, n_obs_*].

    Species and variety/subspecies rows are kept (the 169 "genus" rows are dropped; taxonomy.merge_sources
    later combines the rows of one binomial); names whose TPL status is not "accepted" are kept and marked
    in the `tpl_status` column.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put the TRY 81 archive in data/raw/.")
    df = _read_table(path)
    traits = dict(trait_columns or TRAITS)
    traits["stem_density"] = SSD_VARIANTS[ssd]
    missing = [c for c in [SPECIES_COL, *traits.values()] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found in the TRY file: {missing}")
    df = df[df["Taxonomic level"] != "genus"]
    out = pd.DataFrame({"species": df[SPECIES_COL], "genus": df["Genus"],
                        "family": df["Family"], "tpl_status": df["Status according to TPL"]})
    for name, col in traits.items():
        out[name] = df[col].to_numpy()
        n_col = col.split(" (")[0].replace(" observed", "").replace(" combined", "") + " (n.o.)"
        if n_col in df.columns:
            out[f"n_obs_{name}"] = df[n_col].to_numpy()
    # var./subsp. rows are combined with their species in taxonomy.merge_sources
    return out.reset_index(drop=True)
