"""eHALOPH (v7) export -> species-level salt tolerance interval.

The export file (for example, data/raw/plant-data_2026-12-04.csv) is TAB-separated even though
its name ends in .csv; multiple values in one cell are separated by " |".
The "Maximum salinity tolerated/tested" column holds values from different sources
in mixed units: mM, dS/m, PSU, g/kg, mg/L, %.

NOTE (Section 2.1): the conversion between NaCl concentration and EC is approximate.
Therefore:
  * the conversion factors are stated explicitly in UNIT_TO_MM and can be overridden through `factors`;
  * the units used for each species are stored (`units`);
  * `allowed_units` is used for a sensitivity analysis restricted to mM records.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

SAL_COL = "Maximum salinity tolerated/tested"
OPT_COL = "Optimal Salinity"

NACL_G_PER_MOL = 58.44
# 1 unit -> mM NaCl equivalent (approximate).
UNIT_TO_MM = {
    "mM": 1.0,
    "dS/m": 10.0,                         # 4 dS/m ≈ 40 mM NaCl (Munns & Tester, 2008)
    "g/kg": 1000.0 / NACL_G_PER_MOL,      # ≈ g/L, NaCl equivalent
    "PSU": 1000.0 / NACL_G_PER_MOL,       # ≈ g/kg salt; seawater at 35 PSU -> ~600 mM (an overestimate)
    "mg/L": 1.0 / NACL_G_PER_MOL,
    "%": 10000.0 / NACL_G_PER_MOL,        # 1% (w/v) = 10 g/L
}
# Screening cutoff on the unit's own scale (revision of 5 December 2026; wording of 22 December 2026).
# c = 10*EC is approximately valid only for dilute solutions. The electrical conductivity of saturated NaCl
# solution is about 251 dS/m at 25 C and 277 dS/m at 30 C (251.3 and 277.4 mS/cm; CRC Handbook of Chemistry
# and Physics, 42nd ed., p. 2606, as tabulated in the YSI 3200 conductivity instrument manual), which
# c = 10*EC converts to only ~2500 mM, so the 5400 mM limit alone would let through values of 250-540 dS/m.
# EC values above 250 dS/m are therefore removed as implausible for an NaCl solution near room temperature:
# a screening rule, not a physical bound (a hotter saturated solution conducts more). In the export, the
# largest value kept is 203 dS/m and the smallest value above it is 290 dS/m, so any cutoff c with
# 203 <= c < 290 dS/m gives the same data.
MAX_PLAUSIBLE_NATIVE = {"dS/m": 250.0}
_UNIT_ALIASES = {"ds/m": "dS/m", "ds m-1": "dS/m", "mmol": "mM", "mm": "mM",
                 "psu": "PSU", "g/l": "g/kg", "mg/l": "mg/L"}

_VALUE_RE = re.compile(r"^\s*([\d]+(?:[.,]\d+)?)\s*(.*?)\s*$")


def split_multi(cell) -> list[str]:
    """Split a cell separated by ' |' into a list."""
    if not isinstance(cell, str):
        return []
    return [p.strip().strip('"').strip() for p in cell.split("|") if p.strip().strip('"').strip()]


def parse_salinity(token: str) -> tuple[float, str] | None:
    """'25 dS/m' -> (25.0, 'dS/m'). Unrecognized unit -> None."""
    m = _VALUE_RE.match(token)
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    unit = m.group(2).strip()
    unit = _UNIT_ALIASES.get(unit.lower(), unit)
    return (val, unit) if unit in UNIT_TO_MM else None


def to_mm(val: float, unit: str, factors: dict[str, float] | None = None) -> float:
    return val * (factors or UNIT_TO_MM)[unit]


def implausible(val: float, unit: str, mM: float, max_plausible_mM: float = 5400.0,
                max_plausible_native: dict[str, float] | None = None) -> str | None:
    """Reason for exclusion if the value fails the plausibility screen, otherwise None.

    "> mM" -- the converted value exceeds the molarity of saturated NaCl solution (5400 mM);
    "> native" -- the value exceeds the screening cutoff in its own unit (250 dS/m for EC,
    MAX_PLAUSIBLE_NATIVE; see the comment there).
    max_plausible_native=None -> MAX_PLAUSIBLE_NATIVE; {} -> no unit limit is applied.
    """
    native = MAX_PLAUSIBLE_NATIVE if max_plausible_native is None else max_plausible_native
    if unit in native and val > native[unit]:
        return f"> {native[unit]:g} {unit}"
    if mM > max_plausible_mM:
        return f"> {max_plausible_mM:g} mM"
    return None


def binomial(genus: str, species: str) -> str:
    """Genus + epithet; a hybrid sign is written as a separate x, as in taxonomy.normalize_name."""
    epithet = re.sub(r"\s+", " ", str(species).replace("\u00d7", " x ")).strip().lower()
    return f"{str(genus).strip().capitalize()} {epithet}"


def parse_synonyms(cell) -> list[str]:
    """List of synonyms; a trailing period is removed and only genus + species epithet are kept
    (a hybrid keeps its epithet: "Genus x epithet", as in taxonomy.normalize_name)."""
    out = []
    for s in split_multi(cell):
        parts = s.rstrip(".").replace("\u00d7", " x ").split()
        if len(parts) >= 2 and parts[0][0].isupper():
            hybrid = len(parts) >= 3 and parts[1].lower() == "x"
            out.append(f"{parts[0].capitalize()} x {parts[2].lower()}" if hybrid
                       else f"{parts[0].capitalize()} {parts[1].lower()}")
    return out


def read_ehaloph_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (put the eHALOPH export in data/raw/).")
    df = pd.read_csv(path, sep="\t", dtype=str, encoding="utf-8")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    need = {"Genus", "Species", SAL_COL, "Synonyms"}
    if not need.issubset(df.columns):
        raise KeyError(f"eHALOPH file is missing the columns {need - set(df.columns)}")
    return df


def load_ehaloph(path: str | Path, mode: str = "strict",
                 allowed_units: list[str] | None = None,
                 factors: dict[str, float] | None = None,
                 max_plausible_mM: float = 5400.0,
                 max_plausible_native: dict[str, float] | None = None) -> pd.DataFrame:
    """Species-level table: species, family, synonyms, L, U (mM NaCl equiv.), n_records, units.

    mode -- rule for constructing [L_i, U_i] (Section 2.1):
      "range":  L = min, U = max -- spread across sources; used in the analysis
                (configs/default.yaml: ehaloph_mode).
      "strict": L = max(values), U = +inf, because "the highest salinity tested" is not a true
                upper bound (rule of the original problem statement; not used in the analysis).
      "point":  L = U = max -- simplified variant; for comparison only.
    Infraspecific rows are merged into their species.

    max_plausible_mM -- screening cutoff: a converted value above it is excluded as implausible for an NaCl
    solution near room temperature (a practical rule, not a strict physical bound: solubility rises with
    temperature; RULES.md, rule 3).
    The limit is the MOLARITY of saturated NaCl solution: the solubility at 25 C is ~360 g / kg water
    (this is a molality: 360/58.44 = 6.16 mol/kg water), mass fraction ~26.4 %, density ~1.20 g/mL,
    hence ~317 g/L, i.e. ~5.4 mol/L = 5400 mM. All conversions (UNIT_TO_MM) give approximately
    mmol/L, so the molar limit is used (revision of 5 December 2026; the earlier value of 6100
    confused molality with molarity -- the analysis set does not change).
    For example, "45 %" (7700 mM) and "350 g/kg" (5989 mM) would be excluded (invented values). 2000 mM is only a
    sensitivity variant.
    max_plausible_native -- screening cutoff on the unit's own scale (default MAX_PLAUSIBLE_NATIVE:
    EC > 250 dS/m is excluded, because c = 10*EC is wrong at high concentrations and the molar limit
    has no physical basis for EC; the cutoff lies near the conductivity of saturated NaCl solution at
    25 C, about 251 dS/m; revision of 5 December 2026). Excluded values are counted in `n_excluded`.
    """
    allowed = set(allowed_units or UNIT_TO_MM)
    raw = read_ehaloph_raw(path)
    rows = []
    for _, r in raw.iterrows():
        vals, units, excluded = [], [], 0
        for tok in split_multi(r[SAL_COL]):
            p = parse_salinity(tok)
            if p and p[1] in allowed:
                v = to_mm(*p, factors)
                if implausible(p[0], p[1], v, max_plausible_mM, max_plausible_native):
                    excluded += 1
                    continue
                vals.append(v)
                units.append(p[1])
        rows.append({"species": binomial(r["Genus"], r["Species"]),
                     "family": r.get("Family"), "genus": str(r["Genus"]).strip().capitalize(),
                     "plant_type": r.get("Plant Type"),
                     "photosynthesis": r.get("Photosynthetic Pathway"),
                     "synonyms": parse_synonyms(r["Synonyms"]),
                     "vals": vals, "units": units, "excluded": excluded})
    df = pd.DataFrame(rows)
    agg = df.groupby("species", as_index=False).agg(
        family=("family", "first"), genus=("genus", "first"),
        plant_type=("plant_type", "first"), photosynthesis=("photosynthesis", "first"),
        synonyms=("synonyms", lambda s: sorted({x for l in s for x in l})),
        vals=("vals", lambda s: [x for l in s for x in l]),
        units=("units", lambda s: sorted({x for l in s for x in l})),
        n_excluded=("excluded", "sum"))
    agg["n_records"] = agg["vals"].map(len)
    agg["max_mM"] = agg["vals"].map(lambda v: max(v) if v else np.nan)
    agg["min_mM"] = agg["vals"].map(lambda v: min(v) if v else np.nan)
    if mode == "strict":
        agg["L"], agg["U"] = agg["max_mM"], np.where(agg["max_mM"].notna(), np.inf, np.nan)
    elif mode == "range":
        agg["L"], agg["U"] = agg["min_mM"], agg["max_mM"]
    elif mode == "point":
        agg["L"], agg["U"] = agg["max_mM"], agg["max_mM"]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    agg["only_mM"] = agg["units"].map(lambda u: u == ["mM"])
    return agg.drop(columns="vals")


def ehaloph_records(path: str | Path, factors: dict[str, float] | None = None) -> pd.DataFrame:
    """Record-level table (each value in a cell) -- for the verification tables.

    Columns: species, record (export row), token (original text), value, unit, mM
    (via UNIT_TO_MM), parsed (whether the unit was recognized).
    """
    raw = read_ehaloph_raw(path)
    rows = []
    for i, r in raw.iterrows():
        sp = binomial(r["Genus"], r["Species"])
        for tok in split_multi(r[SAL_COL]):
            p = parse_salinity(tok)
            rows.append({"species": sp, "record": int(i), "token": tok,
                         "value": p[0] if p else np.nan, "unit": p[1] if p else None,
                         "mM": to_mm(*p, factors) if p else np.nan, "parsed": p is not None})
    return pd.DataFrame(rows)


def synonym_index(eh: pd.DataFrame) -> dict[str, str]:
    """Any name (accepted or synonym) -> the species name in eHALOPH.

    A synonym listed under several species goes to the first of them in the table's (alphabetical)
    order; in the export of 4 December 2026 this decides the label of one species of the main analysis
    (RULES.md, rule 29)."""
    idx = {}
    for sp, syns in zip(eh["species"], eh["synonyms"]):
        for s in syns:
            idx.setdefault(s, sp)
    for sp in eh["species"]:
        idx[sp] = sp  # the accepted name takes precedence over a synonym
    return idx
