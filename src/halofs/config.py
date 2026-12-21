"""Load the YAML configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("paths", {})
    for key, val in list(cfg["paths"].items()):
        p = Path(val)
        cfg["paths"][key] = p if p.is_absolute() else PROJECT_ROOT / p
    return cfg
