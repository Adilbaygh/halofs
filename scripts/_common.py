import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from halofs.config import load_config  # noqa: E402


def load_dataset(cfg):
    d = cfg["data"]
    path = ROOT / d["dataset"]
    if not path.exists():
        raise SystemExit(f"{path} not found; the published scripts build the data with halofs.data.build.")
    df = pd.read_csv(path)
    X = df[d["traits"]].to_numpy(dtype=float)
    y = df[d["label_column"]].to_numpy()
    y = np.unique(y, return_inverse=True)[1]
    blocks = df[d["block_column"]].to_numpy()
    return df, X, y, blocks
