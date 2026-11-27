"""NASA C-MAPSS loader: parsing, RUL labels, validation, constant-sensor detection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
OP_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
ID_COLS = ["engine_id", "cycle"]
COLUMNS = ID_COLS + OP_COLS + SENSOR_COLS  # 26 columns, matches the raw files


@dataclass
class CMapssSubset:
    name: str
    train: pd.DataFrame      # full run-to-failure trajectories, with 'rul' column
    test: pd.DataFrame       # trajectories truncated before failure
    rul_test: pd.Series      # true RUL at last test cycle, index = engine_id


def find_file(raw_dir: str | Path, filename: str) -> Path:
    """Locate a file anywhere under raw_dir (Kaggle zips nest folders differently)."""
    raw_dir = Path(raw_dir)
    matches = sorted(raw_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"'{filename}' not found under '{raw_dir}'. Run `python scripts/download_data.py` "
            "or download the dataset manually into that folder."
        )
    return matches[0]


def read_cmapss_file(path: str | Path) -> pd.DataFrame:
    """Read a whitespace-separated C-MAPSS file (handles trailing spaces)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")  # drop empty columns from trailing whitespace
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(ID_COLS).reset_index(drop=True)


def add_train_rul(df: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """RUL = (last cycle of the engine) - (current cycle). Optionally capped.

    Always stores the uncapped value in 'rul_raw'; 'rul' is the (capped) training target.
    """
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    out["rul_raw"] = max_cycle - out["cycle"]
    out["rul"] = out["rul_raw"].clip(upper=cap) if cap is not None else out["rul_raw"]
    return out


def load_subset(subset: str = "FD001", raw_dir: str | Path = "data/raw",
                rul_cap: int | None = None) -> CMapssSubset:
    subset = subset.upper()
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got '{subset}'")

    train = read_cmapss_file(find_file(raw_dir, f"train_{subset}.txt"))
    test = read_cmapss_file(find_file(raw_dir, f"test_{subset}.txt"))

    rul_vals = pd.read_csv(find_file(raw_dir, f"RUL_{subset}.txt"), header=None, sep=r"\s+")[0]
    engine_ids = sorted(test["engine_id"].unique())
    if len(rul_vals) != len(engine_ids):
        raise ValueError(f"RUL_{subset}.txt has {len(rul_vals)} rows but test has {len(engine_ids)} engines")
    rul_test = pd.Series(rul_vals.values, index=pd.Index(engine_ids, name="engine_id"), name="rul_true")

    return CMapssSubset(subset, add_train_rul(train, rul_cap), test, rul_test)


def validate_frame(df: pd.DataFrame) -> dict:
    """Data-quality report: missing values, duplicates, non-finite, cycle gaps."""
    feats = OP_COLS + SENSOR_COLS
    gaps = 0
    for _, g in df.groupby("engine_id"):
        c = g["cycle"].to_numpy()
        if c[0] != 1 or not np.all(np.diff(c) == 1):
            gaps += 1
    return {
        "rows": int(len(df)),
        "engines": int(df["engine_id"].nunique()),
        "missing_values": int(df[COLUMNS].isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_engine_cycle_keys": int(df.duplicated(ID_COLS).sum()),
        "non_finite_values": int((~np.isfinite(df[feats].to_numpy(dtype=float))).sum()),
        "engines_with_cycle_gaps": gaps,
        "min_cycles_per_engine": int(df.groupby("engine_id").size().min()),
        "max_cycles_per_engine": int(df.groupby("engine_id").size().max()),
    }


def find_constant_columns(train: pd.DataFrame, tol: float = 1e-8) -> list[str]:
    """Operating settings / sensors with (near-)zero variance in training data."""
    stds = train[OP_COLS + SENSOR_COLS].std()
    return stds[stds < tol].index.tolist()
